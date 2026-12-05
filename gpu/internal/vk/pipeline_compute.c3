module gpu::internal::vk @private;

import gpu::internal @public;
import gpu @public;
import vk;
import std::thread;
import std::atomic::types;
import std::core::env;

alias ComputePipelineCreateFn @private = fn vk::Result (
    void* user_data,
    vk::Device device,
    vk::PipelineCache pipeline_cache,
    vk::ComputePipelineCreateInfo* create_info,
    vk::Pipeline* pipeline,
);
alias PipelineCacheInsertFn @private = fn uint? (
    void*,
    VkDeviceState*,
    PipelineCacheEntry,
);

// Concrete slot table avoids a c3c 0.8.0 generic-instantiation codegen failure.
const uint PIPELINE_FREE_NONE = 0;

struct PipelineSlot {
    vk::Pipeline                    pipeline;
    vk::PipelineLayout              layout;
    vk::IndirectCommandsLayoutEXT   generated_dispatch_layout;
    gpu::RayTracingPipelineInfo     ray_tracing_info;
    uint                            entry;
}

struct PipelineCell {
    PipelineSlot value;
    uint         generation;
    uint         next_free;
    bool         used;
}

struct PipelineTable {
    PipelineCell[] slots;
    ulong          owner;
    uint           free_head;
    uint           next_new;
}

struct ComputePipelineCreateOps @private {
    ShaderModuleCreateOps   shader_module;
    void*                   user_data;
    ComputePipelineCreateFn create;
    PipelineCacheInsertFn   insert_cache_entry;
}

fn gpu::PipelineHandle? PipelineTable.alloc(&self, PipelineSlot value) {
    uint idx;
    bool found = false;
    while (self.free_head != PIPELINE_FREE_NONE) {
        idx = self.free_head - 1;
        self.free_head = self.slots[idx].next_free;
        if (can_allocate_handle_generation(self.slots[idx].generation)) {
            found = true;
            break;
        }
        self.slots[idx].next_free = PIPELINE_FREE_NONE;
    }
    if (!found) {
        if (self.next_new >= self.slots.len) return gpu::SLOT_TABLE_FULL~;
        idx = self.next_new++;
        self.slots[idx].generation = 0;
    }
    self.slots[idx].value = value;
    self.slots[idx].generation = next_handle_generation(self.slots[idx].generation)!;
    self.slots[idx].used = true;
    return (gpu::PipelineHandle){
        .owner      = self.owner,
        .index      = idx,
        .generation = self.slots[idx].generation,
    };
}

<* Look up a slot without terminating: null unless `h` is live. *>
fn PipelineCell* PipelineTable.find_cell(&self, gpu::PipelineHandle h) {
    if (h.owner != self.owner || h.index >= self.slots.len) return null;
    if (!self.slots[h.index].used || self.slots[h.index].generation != h.generation) return null;
    return &self.slots[h.index];
}

fn PipelineCell* PipelineTable.get_cell(&self, gpu::PipelineHandle h) {
    if (h.owner != self.owner) abort("gpu: foreign PipelineHandle");
    PipelineCell* cell = self.find_cell(h);
    if (cell == null) abort("gpu: stale PipelineHandle");
    return cell;
}

fn PipelineSlot* PipelineTable.get(&self, gpu::PipelineHandle h) {
    return &self.get_cell(h).value;
}

fn void? PipelineTable.free(&self, gpu::PipelineHandle h) {
    self.get(h);
    uint idx = h.index;
    self.slots[idx].used = false;
    if (!should_recycle_handle_generation(self.slots[idx].generation)) {
        self.slots[idx].generation = HANDLE_GENERATION_MAX;
        self.slots[idx].next_free = PIPELINE_FREE_NONE;
        return;
    }
    self.slots[idx].generation = next_handle_generation(self.slots[idx].generation)!;
    self.slots[idx].next_free = self.free_head;
    self.free_head = idx + 1;
}

fn uint PipelineTable.available_count(&self) {
    uint count = (uint)self.slots.len - self.next_new;
    for (uint next = self.free_head; next != PIPELINE_FREE_NONE; next = self.slots[next - 1].next_free) {
        if (can_allocate_handle_generation(self.slots[next - 1].generation)) count++;
    }
    return count;
}

fn bool pipeline_handle_capacity_available(VkDeviceState* state, usz required) {
    state.resource_mutex.lock()!!;
    defer state.resource_mutex.unlock();
    return (usz)state.pipelines.available_count() >= required;
}

fn vk::Result create_compute_pipeline_real(
    void* user_data,
    vk::Device device,
    vk::PipelineCache pipeline_cache,
    vk::ComputePipelineCreateInfo* info,
    vk::Pipeline* out_pipeline,
) @private {
    (void)user_data;
    return vk::create_compute_pipelines(
        device:            device,
        pipeline_cache:    pipeline_cache,
        create_info_count: 1,
        p_create_infos:    info,
        p_allocator:       null,
        p_pipelines:       out_pipeline,
    );
}

fn uint? insert_pipeline_cache_entry_real(
    void* user_data,
    VkDeviceState* state,
    PipelineCacheEntry value,
) @private {
    (void)user_data;
    return insert_entry(state, value);
}

fn ComputePipelineCreateOps compute_pipeline_create_ops_real() @private {
    return {
        .shader_module      = shader_module_create_ops_real(),
        .create             = &create_compute_pipeline_real,
        .insert_cache_entry = &insert_pipeline_cache_entry_real,
    };
}

<* Consume one retained shader identity, transferring it to a new cache entry
   or releasing it on an existing entry or fault. *>
fn gpu::PipelineHandle? create_compute_pipeline_from_module(
    VkDeviceState* state,
    gpu::ComputePipelineDesc* desc,
    PreparedShaderIdentity* prepared_shader,
    ComputePipelineCreateOps* create_ops,
) {
    PipelineKey key = build_compute_key(prepared_shader.id);
    ulong hash = hash_key(&key);
    {
        state.resource_mutex.lock()!!;
        defer state.resource_mutex.unlock();
        uint hit = find_entry(state, hash, &key);
        if (hit != PIPELINE_ENTRY_NONE) {
            PipelineCacheEntry* entry = &state.pipeline_cache.entries[hit];
            entry.refcount++;
            if (try handle = state.pipelines.alloc({
                .pipeline                  = entry.pipeline,
                .layout                    = entry.layout,
                .generated_dispatch_layout = entry.generated_dispatch_layout,
                .entry                     = hit,
            })) {
                release_prepared_shader_locked(state, prepared_shader);
                return handle;
            }
            entry.refcount--;
            release_prepared_shader_locked(state, prepared_shader);
            return gpu::SLOT_TABLE_FULL~;
        }
    }

    ShaderIdentityInput code;
    shader_store_input_for_retained_id(
        state:      state,
        id:         prepared_shader.id,
        debug_name: desc.shader.debug_name,
        reflection: desc.shader.reflection,
        out_input:  &code,
    );
    PipelineShaderModule shader = create_pipeline_shader_module_with_ops(
        state:          state,
        code:           &code,
        operation:      "create_compute_pipeline",
        rejected_field: "ComputePipelineDesc.shader",
        create_ops:      &create_ops.shader_module,
    )!;
    defer destroy_pipeline_shader_module(state, &shader);

    vk::ComputePipelineCreateInfo pipe_info = vk::compute_pipeline_create_info();
    pipe_info.stage = vk::pipeline_shader_stage_create_info()
        .set_stage(vk::ShaderStageFlagBits.COMPUTE_BIT)
        .set_mod(shader.shader_module)
        .set_name(&shader.entry_point[0]);
    pipe_info.layout = state.compute_layout;

    vk::Pipeline pipeline;
    check_pipeline_create_device_result(
        state: state,
        result: create_ops.create(
            user_data:      create_ops.user_data,
            device:         state.device,
            pipeline_cache: state.driver_cache,
            create_info:    &pipe_info,
            pipeline:       &pipeline,
        ),
    )!;
    set_object_name(
        state:         state,
        object_type:   vk::ObjectType.PIPELINE,
        object_handle: (ulong)pipeline,
        name:          desc.debug_name,
    );

    state.resource_mutex.lock()!!;
    defer state.resource_mutex.unlock();
    uint entry_index;
    uint raced = find_entry(state, hash, &key);
    if (raced != PIPELINE_ENTRY_NONE) {
        vk::destroy_pipeline(state.device, pipeline, null);
        state.pipeline_cache.entries[raced].refcount++;
        release_prepared_shader_locked(state, prepared_shader);
        entry_index = raced;
    } else if (try idx = create_ops.insert_cache_entry(
        create_ops.user_data,
        state,
        {
            .hash                      = hash,
            .key                       = key,
            .pipeline                  = pipeline,
            .layout                    = state.compute_layout,
            .generated_dispatch_layout = state.generated_dispatch_layout,
            .push_block_size           = shader.push_block_size,
            .inline_root_offset        = shader.inline_root_offset,
            .push_pointer_alignment    = shader.pointer_alignment,
        },
    )) {
        transfer_prepared_shader(prepared_shader);
        entry_index = idx;
    } else {
        vk::destroy_pipeline(state.device, pipeline, null);
        return gpu::SLOT_TABLE_FULL~;
    }

    PipelineCacheEntry* entry = &state.pipeline_cache.entries[entry_index];
    if (try handle = state.pipelines.alloc({
        .pipeline                  = entry.pipeline,
        .layout                    = entry.layout,
        .generated_dispatch_layout = entry.generated_dispatch_layout,
        .entry                     = entry_index,
    })) {
        return handle;
    }
    release_entry(state, entry_index);
    return gpu::SLOT_TABLE_FULL~;
}

fn gpu::PipelineHandle? vk_create_compute_pipeline_with_ops(
    VkDeviceState* state,
    gpu::ComputePipelineDesc* desc,
    ComputePipelineCreateOps* create_ops,
) {
    state.pipeline_creation_mutex.lock()!!;
    defer state.pipeline_creation_mutex.unlock();
    ShaderIdentityInput shader_input;
    normalize_shader_input(
        state:          state,
        desc:           &desc.shader,
        role:           gpu::internal::ShaderRole.COMPUTE,
        operation:      "create_compute_pipeline",
        rejected_field: "ComputePipelineDesc.shader",
        out_input:      &shader_input,
    )!;
    if (!pipeline_handle_capacity_available(state, 1)) {
        return gpu::SLOT_TABLE_FULL~;
    }
    PreparedShaderIdentity prepared;
    {
        state.resource_mutex.lock()!!;
        defer state.resource_mutex.unlock();
        prepared = prepare_shader_identity_locked(state, &shader_input)!;
    }
    defer release_prepared_shaders(state, (&prepared)[:1]);
    return create_compute_pipeline_from_module(
        state:           state,
        desc:            desc,
        prepared_shader: &prepared,
        create_ops:      create_ops,
    );
}

fn gpu::PipelineHandle? vk_create_compute_pipeline(
    VkDeviceState* state,
    gpu::ComputePipelineDesc* desc,
) {
    ComputePipelineCreateOps create_ops = compute_pipeline_create_ops_real();
    return vk_create_compute_pipeline_with_ops(
        state:      state,
        desc:       desc,
        create_ops: &create_ops,
    );
}

<* @require desc != null : "desc must not be null"
   @require gpu::internal::shader_entry_point_valid(desc.shader.entry_point) : "desc.shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long" *>
fn gpu::PipelineHandle? create_compute_pipeline_with_root_abi_evidence(
    gpu::Device* device,
    gpu::ComputePipelineDesc* desc,
) @feat(TESTING) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    ComputePipelineCreateOps create_ops = compute_pipeline_create_ops_real();
    create_ops.shader_module.allow_alternate_root_abi = true;
    gpu::PipelineHandle pipeline = vk_create_compute_pipeline_with_ops(
        state:      operation.state,
        desc:       desc,
        create_ops: &create_ops,
    )!;
    gpu::internal::retain_device_children(&operation);
    return pipeline;
}

fn void? vk_destroy_pipeline(
    VkDeviceState* state,
    gpu::PipelineHandle handle,
) {
    state.resource_mutex.lock()!!;
    defer state.resource_mutex.unlock();
    PipelineSlot* slot = state.pipelines.get(handle);
    if (generated_scratch_references_pipeline(state, handle)) {
        return gpu::RESOURCE_IN_USE~;
    }
    uint entry_index = slot.entry;
    state.pipelines.free(handle)!;
    release_entry(state, entry_index);
}

module gpu::internal::vk @private;

import gpu::internal @public;
import gpu @public;
import vk;
import spvreflect;
import c3sl;
import std::sort;
import std::core::env;
import std::core::mem;
import std::core::mem::alloc;

typedef ShaderId = uint;

alias ShaderModuleCreateFn @private = fn vk::Result (
    void* user_data,
    vk::Device device,
    vk::ShaderModuleCreateInfo* create_info,
    vk::ShaderModule* shader_module,
);

const ShaderId SHADER_ID_INVALID = (ShaderId)uint::max;
const uint SHADER_FREE_NONE = 0;
const uint SHADER_STORE_MAX_PIPELINE_CAPACITY = 0x20000000;
const spvreflect::ShaderStage SPV_SHADER_STAGE_TASK_EXT = (spvreflect::ShaderStage)0x40;
const spvreflect::ShaderStage SPV_SHADER_STAGE_MESH_EXT = (spvreflect::ShaderStage)0x80;

struct ShaderIdentityInput {
    char[]                    spirv;
    uint*                     spirv_words;
    char[gpu::internal::SHADER_ENTRY_POINT_CAP] entry_point;
    ZString                   debug_name;
    ulong                     hash;
    gpu::internal::ShaderRole role;
    c3sl::EntryReflection*    reflection;
}

struct ShaderStoreEntry {
    ulong                             hash;
    uint[]                            spirv_words;
    usz                               spirv_byte_size;
    char[gpu::internal::SHADER_ENTRY_POINT_CAP] entry_point;
    gpu::internal::ShaderRole         role;
    uint                              refcount;
    uint                              next_free;
    uint                              next_in_bucket;
    bool                              used;
}

struct ShaderStore {
    ShaderStoreEntry[] entries;
    uint[]             bucket_heads;
    uint               free_head;
    uint               next_new;
}

struct PreparedShaderIdentity {
    ShaderId id;
    bool     retained;
}

struct PipelineShaderModule {
    vk::ShaderModule shader_module;
    char[gpu::internal::SHADER_ENTRY_POINT_CAP] entry_point;
    uint push_block_size;
    uint inline_root_offset;
    PushPointerAlignment pointer_alignment;
}

struct ShaderModuleCreateOps @private {
    void*                   user_data;
    ShaderModuleCreateFn    create;
    bool allow_alternate_root_abi @feat(TESTING);
}

<* Borrow the bytes of a live shader store entry.
   @require entry != null && entry.used && entry.spirv_words.ptr != null : "Entry must own live word storage." *>
fn char[] shader_entry_bytes(ShaderStoreEntry* entry) @private {
    return ((char*)entry.spirv_words.ptr)[:entry.spirv_byte_size];
}

fn uint shader_store_bucket(ulong hash, uint bucket_count) {
    return (uint)((hash ^ (hash >> 32)) & (ulong)(bucket_count - 1));
}

fn void link_shader_store_entry(ShaderStore* store, uint index) {
    uint bucket = shader_store_bucket(
        store.entries[index].hash,
        (uint)store.bucket_heads.len,
    );
    store.entries[index].next_in_bucket = store.bucket_heads[bucket];
    store.bucket_heads[bucket] = index + 1;
}

fn bool unlink_shader_store_entry(ShaderStore* store, uint index) {
    uint bucket = shader_store_bucket(
        store.entries[index].hash,
        (uint)store.bucket_heads.len,
    );
    uint* current = &store.bucket_heads[bucket];
    while (*current != index + 1) {
        if (*current == 0) return false;
        current = &store.entries[*current - 1].next_in_bucket;
    }
    *current = store.entries[index].next_in_bucket;
    return true;
}

fn bool shader_store_entry_equals(
    ShaderStoreEntry* entry,
    ShaderIdentityInput* input,
) {
    char[] entry_spirv = shader_entry_bytes(entry);
    if (entry.role != input.role
        || entry_spirv.len != input.spirv.len
        || ((ZString)&entry.entry_point[0]).str_view()
            != ((ZString)&input.entry_point[0]).str_view()) return false;
    return mem::equals(entry_spirv, input.spirv);
}

<* @require input == null || input.spirv.len % uint::size == 0 : "SPIR-V byte length must be word-aligned." *>
fn ShaderId? retain_shader_identity_locked(
    VkDeviceState* state,
    ShaderIdentityInput* input,
) {
    assert(input != null, "shader identity input must be present");
    ShaderStore* store = &state.shader_store;
    uint bucket = shader_store_bucket(
        input.hash,
        (uint)store.bucket_heads.len,
    );
    for (uint current = store.bucket_heads[bucket]; current != 0; ) {
        ShaderStoreEntry* entry = &store.entries[current - 1];
        if (entry.hash == input.hash
            && shader_store_entry_equals(entry, input)) {
            if (entry.refcount == uint::max) return gpu::SLOT_TABLE_FULL~;
            entry.refcount++;
            return (ShaderId)(current - 1);
        }
        current = entry.next_in_bucket;
    }

    uint index;
    if (store.free_head != SHADER_FREE_NONE) {
        index = store.free_head - 1;
        store.free_head = store.entries[index].next_free;
    } else if (store.next_new < store.entries.len) {
        index = store.next_new++;
    } else {
        return gpu::SLOT_TABLE_FULL~;
    }

    uint[] spirv_words = alloc::new_array(
        state.host_allocator,
        uint,
        (sz)(input.spirv.len / uint::size),
    );
    mem::copy(spirv_words.ptr, input.spirv.ptr, input.spirv.len);
    ShaderStoreEntry entry = {
        .hash            = input.hash,
        .spirv_words     = spirv_words,
        .spirv_byte_size = input.spirv.len,
        .role            = input.role,
        .refcount        = 1,
        .used            = true,
    };
    String entry_point = ((ZString)&input.entry_point[0]).str_view();
    mem::copy(
        &entry.entry_point[0],
        entry_point.ptr,
        entry_point.len,
    );
    entry.entry_point[entry_point.len] = 0;
    store.entries[index] = entry;
    link_shader_store_entry(store, index);
    return (ShaderId)index;
}

fn void release_shader_identity_locked(
    VkDeviceState* state,
    ShaderId id,
) {
    uint index = (uint)id;
    assert(index < state.shader_store.next_new, "shader id must be inside the shader store");
    ShaderStoreEntry* entry = &state.shader_store.entries[index];
    assert(entry.used && entry.refcount > 0, "shader store entry must be live");
    entry.refcount--;
    if (entry.refcount > 0) return;
    bool unlinked = unlink_shader_store_entry(&state.shader_store, index);
    assert(unlinked, "shader store entry must be linked in its bucket");
    alloc::free(state.host_allocator, entry.spirv_words.ptr);
    *entry = { .next_free = state.shader_store.free_head };
    state.shader_store.free_head = index + 1;
}

fn PreparedShaderIdentity? prepare_shader_identity_locked(
    VkDeviceState* state,
    ShaderIdentityInput* input,
) {
    return {
        .id       = retain_shader_identity_locked(state, input)!,
        .retained = true,
    };
}

fn void release_prepared_shader_locked(
    VkDeviceState* state,
    PreparedShaderIdentity* prepared,
) {
    if (!prepared.retained) return;
    release_shader_identity_locked(state, prepared.id);
    prepared.retained = false;
}

fn void transfer_prepared_shader(PreparedShaderIdentity* prepared) {
    prepared.retained = false;
}

fn void release_prepared_shaders(
    VkDeviceState* state,
    PreparedShaderIdentity[] prepared,
) {
    state.resource_mutex.lock()!!;
    defer state.resource_mutex.unlock();
    foreach (&identity : prepared) {
        release_prepared_shader_locked(state, identity);
    }
}

fn void shader_store_input(
    ShaderStoreEntry* entry,
    ZString debug_name,
    c3sl::EntryReflection* reflection,
    ShaderIdentityInput* out_input,
) {
    *out_input = {
        .spirv       = shader_entry_bytes(entry),
        .spirv_words = entry.spirv_words.ptr,
        .debug_name  = debug_name,
        .hash        = entry.hash,
        .role        = entry.role,
        .reflection  = reflection,
    };
    mem::copy(
        &out_input.entry_point[0],
        &entry.entry_point[0],
        out_input.entry_point.len,
    );
}

<* The caller retains `id` while using the borrowed output. *>
fn void shader_store_input_for_retained_id(
    VkDeviceState* state,
    ShaderId id,
    ZString debug_name,
    c3sl::EntryReflection* reflection,
    ShaderIdentityInput* out_input,
) {
    shader_store_input(
        entry:      &state.shader_store.entries[(uint)id],
        debug_name: debug_name,
        reflection: reflection,
        out_input:  out_input,
    );
}

fn uint shader_store_live_count(VkDeviceState* state) {
    uint count = 0;
    foreach (&entry : state.shader_store.entries[:state.shader_store.next_new]) {
        if (entry.used) count++;
    }
    return count;
}

fn bool shader_store_index_consistent(VkDeviceState* state) {
    ShaderStore* store = &state.shader_store;
    uint linked = 0;
    foreach (bucket, head : store.bucket_heads) {
        for (uint current = head; current != 0; ) {
            ShaderStoreEntry* entry = &store.entries[current - 1];
            if (!entry.used
                || shader_store_bucket(entry.hash, (uint)store.bucket_heads.len)
                    != (uint)bucket) return false;
            linked++;
            current = entry.next_in_bucket;
        }
    }
    return linked == shader_store_live_count(state);
}

fn void create_shader_store(VkDeviceState* state, uint pipeline_capacity) {
    assert(
        pipeline_capacity > 0 && pipeline_capacity <= SHADER_STORE_MAX_PIPELINE_CAPACITY,
        "pipeline capacity must be within the shader store limit"
    );
    uint entry_capacity = pipeline_capacity * 3;
    state.shader_store.entries = mem::new_array(
        ShaderStoreEntry,
        entry_capacity,
    );
    state.shader_store.bucket_heads = mem::new_array(
        uint,
        next_pow2(entry_capacity * 2),
    );
}

fn void destroy_shader_store(VkDeviceState* state) {
    if (state.shader_store.entries.ptr != null) {
        foreach (&entry : state.shader_store.entries[:state.shader_store.next_new]) {
            if (entry.used && entry.spirv_words.ptr != null) {
                alloc::free(state.host_allocator, entry.spirv_words.ptr);
            }
        }
        mem::free(state.shader_store.entries.ptr);
        state.shader_store.entries = {};
    }
    if (state.shader_store.bucket_heads.ptr != null) {
        mem::free(state.shader_store.bucket_heads.ptr);
        state.shader_store.bucket_heads = {};
    }
    state.shader_store.free_head = 0;
    state.shader_store.next_new = 0;
}

<* Fault SHADER_INVALID on any set other than 0 or a set-0 binding that breaks
   the heap convention; buffers-only shaders pass. *>
fn void? check_heap_convention(
    spvreflect::ShaderModule* reflect_module,
    ZString entry_point,
    bool acceleration_structures_enabled,
) @private {
    uint count = 0;
    if (reflect_module.enumerate_entry_point_descriptor_bindings(
        entry_point: entry_point,
        count:       &count,
        bindings:    null,
    ) != spvreflect::ReflectResult.RESULT_SUCCESS) {
        return gpu::SHADER_INVALID~;
    }
    if (count == 0) return;

    @pool() {
        spvreflect::DescriptorBinding*[] bindings =
            mem::talloc_array(spvreflect::DescriptorBinding*, (sz)count);
        if (reflect_module.enumerate_entry_point_descriptor_bindings(
            entry_point: entry_point,
            count:       &count,
            bindings:    bindings.ptr,
        )
            != spvreflect::ReflectResult.RESULT_SUCCESS) {
            return gpu::SHADER_INVALID~;
        }
        foreach (binding : bindings) {
            if (binding.set_index() != HEAP_SET) return gpu::SHADER_INVALID~;
            int descriptor_type = (int)binding.descriptor_type();
            switch (binding.binding_index()) {
                case HEAP_BINDING_SAMPLED_2D:
                case HEAP_BINDING_SAMPLED_3D:
                case HEAP_BINDING_SAMPLED_CUBE:
                    if (descriptor_type != (int)vk::DescriptorType.SAMPLED_IMAGE) {
                        return gpu::SHADER_INVALID~;
                    }
                case HEAP_BINDING_STORAGE_2D:
                case HEAP_BINDING_STORAGE_3D:
                    if (descriptor_type != (int)vk::DescriptorType.STORAGE_IMAGE) {
                        return gpu::SHADER_INVALID~;
                    }
                case HEAP_BINDING_SAMPLERS:
                    if (descriptor_type != (int)vk::DescriptorType.SAMPLER) {
                        return gpu::SHADER_INVALID~;
                    }
                case HEAP_BINDING_ACCELERATION_STRUCTURES:
                    if (descriptor_type
                        != (int)vk::DescriptorType.ACCELERATION_STRUCTURE_KHR) {
                        return gpu::SHADER_INVALID~;
                    }
                    if (!acceleration_structures_enabled) {
                        return gpu::UNSUPPORTED_FEATURE~;
                    }
                default:
                    return gpu::SHADER_INVALID~;
            }
        }
    };
}


fn gpu::internal::ShaderRole? shader_role_from_spv(
    spvreflect::ShaderStage stage,
) @private {
    switch (stage) {
        case SPV_SHADER_STAGE_TASK_EXT:
            return gpu::internal::ShaderRole.TASK;
        case SPV_SHADER_STAGE_MESH_EXT:
            return gpu::internal::ShaderRole.MESH;
        case spvreflect::ShaderStage.SHADER_STAGE_COMPUTE:
            return gpu::internal::ShaderRole.COMPUTE;
        case spvreflect::ShaderStage.SHADER_STAGE_VERTEX:
            return gpu::internal::ShaderRole.VERTEX;
        case spvreflect::ShaderStage.SHADER_STAGE_FRAGMENT:
            return gpu::internal::ShaderRole.FRAGMENT;
        case spvreflect::ShaderStage.SHADER_STAGE_RAYGEN_KHR:
            return gpu::internal::ShaderRole.RAY_GENERATION;
        case spvreflect::ShaderStage.SHADER_STAGE_MISS_KHR:
            return gpu::internal::ShaderRole.MISS;
        case spvreflect::ShaderStage.SHADER_STAGE_CLOSEST_HIT_KHR:
            return gpu::internal::ShaderRole.CLOSEST_HIT;
        case spvreflect::ShaderStage.SHADER_STAGE_ANY_HIT_KHR:
            return gpu::internal::ShaderRole.ANY_HIT;
        case spvreflect::ShaderStage.SHADER_STAGE_INTERSECTION_KHR:
            return gpu::internal::ShaderRole.INTERSECTION;
        case spvreflect::ShaderStage.SHADER_STAGE_CALLABLE_KHR:
            return gpu::internal::ShaderRole.CALLABLE;
        default:
            return gpu::SHADER_INVALID~;
    }
}

fn vk::ShaderStageFlagBits? shader_role_to_vk(
    gpu::internal::ShaderRole role,
) {
    switch (role) {
        case gpu::internal::ShaderRole.COMPUTE:
            return vk::ShaderStageFlagBits.COMPUTE_BIT;
        case gpu::internal::ShaderRole.VERTEX:
            return vk::ShaderStageFlagBits.VERTEX_BIT;
        case gpu::internal::ShaderRole.FRAGMENT:
            return vk::ShaderStageFlagBits.FRAGMENT_BIT;
        case gpu::internal::ShaderRole.RAY_GENERATION:
            return vk::ShaderStageFlagBits.RAYGEN_BIT_KHR;
        case gpu::internal::ShaderRole.MISS:
            return vk::ShaderStageFlagBits.MISS_BIT_KHR;
        case gpu::internal::ShaderRole.CLOSEST_HIT:
            return vk::ShaderStageFlagBits.CLOSEST_HIT_BIT_KHR;
        case gpu::internal::ShaderRole.ANY_HIT:
            return vk::ShaderStageFlagBits.ANY_HIT_BIT_KHR;
        case gpu::internal::ShaderRole.INTERSECTION:
            return vk::ShaderStageFlagBits.INTERSECTION_BIT_KHR;
        case gpu::internal::ShaderRole.CALLABLE:
            return vk::ShaderStageFlagBits.CALLABLE_BIT_KHR;
        case gpu::internal::ShaderRole.TASK:
            return vk::ShaderStageFlagBits.TASK_BIT_EXT;
        case gpu::internal::ShaderRole.MESH:
            return vk::ShaderStageFlagBits.MESH_BIT_EXT;
        default:
            return gpu::SHADER_INVALID~;
    }
}

fn gpu::internal::RootAbiSpec root_abi_for_role(
    gpu::internal::ShaderRole role,
) @private {
    switch (role) {
        case gpu::internal::ShaderRole.COMPUTE:
            return gpu::internal::ROOT_PUSH_ABI;
        case gpu::internal::ShaderRole.VERTEX:
        case gpu::internal::ShaderRole.FRAGMENT:
        case gpu::internal::ShaderRole.TASK:
        case gpu::internal::ShaderRole.MESH:
            return gpu::internal::GRAPHICS_ROOT_PUSH_ABI;
        case gpu::internal::ShaderRole.RAY_GENERATION:
        case gpu::internal::ShaderRole.MISS:
        case gpu::internal::ShaderRole.CLOSEST_HIT:
        case gpu::internal::ShaderRole.ANY_HIT:
        case gpu::internal::ShaderRole.INTERSECTION:
        case gpu::internal::ShaderRole.CALLABLE:
            return gpu::internal::ROOT_PUSH_ABI;
    }
}

fn bool has_type_flag(
    spvreflect::TypeFlags flags,
    spvreflect::TypeFlags flag,
) @private {
    return ((uint)flags & (uint)flag) != 0;
}

enum RootAbiMismatch : int {
    NONE,
    REFLECTION,
    BLOCK_COUNT,
    BLOCK_MISSING,
    BLOCK_OFFSET,
    BLOCK_SIZE,
    MEMBER_COUNT,
    MEMBER_MISSING,
    MEMBER_OFFSET,
    MEMBER_SIZE,
    MEMBER_WIDTH,
    MEMBER_SIGNEDNESS,
    MEMBER_KIND,
    MEMBER_AGGREGATE,
}

fn RootAbiMismatch root_member_mismatch(
    spvreflect::BlockVariable* member,
    gpu::internal::RootAbiMemberSpec* expected,
    bool allow_alternate,
) @private {
    if (member == null) return RootAbiMismatch.MEMBER_MISSING;
    if (member.byte_offset() != expected.offset) {
        return RootAbiMismatch.MEMBER_OFFSET;
    }
    if (member.byte_size() != expected.size) {
        return RootAbiMismatch.MEMBER_SIZE;
    }
    spvreflect::TypeFlags flags = member.type_flags();
    bool reference = has_type_flag(
        flags,
        spvreflect::TypeFlags.TYPE_FLAG_REF,
    );
    if (allow_alternate && reference) {
        // Buffer references reflect as struct pointers, so scalar struct/member checks do not apply.
        bool incompatible_reference_shape = has_type_flag(
            flags,
            spvreflect::TypeFlags.TYPE_FLAG_VECTOR,
        )
            || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_MATRIX)
            || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_ARRAY)
            || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_BOOL)
            || member.vector_component_count() != 0
            || member.matrix_column_count() != 0
            || member.matrix_row_count() != 0
            || member.array_dimension_count() != 0;
        return incompatible_reference_shape
            ? RootAbiMismatch.MEMBER_AGGREGATE
            : RootAbiMismatch.NONE;
    }
    bool aggregate = has_type_flag(
        flags,
        spvreflect::TypeFlags.TYPE_FLAG_VECTOR,
    )
        || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_MATRIX)
        || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_ARRAY)
        || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_STRUCT)
        || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_BOOL)
        || has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_REF)
        || member.vector_component_count() != 0
        || member.matrix_column_count() != 0
        || member.matrix_row_count() != 0
        || member.array_dimension_count() != 0
        || member.member_count() != 0;
    if (aggregate) return RootAbiMismatch.MEMBER_AGGREGATE;
    if (member.scalar_width() != expected.scalar_width) {
        return RootAbiMismatch.MEMBER_WIDTH;
    }
    if (!allow_alternate
        && member.scalar_is_signed() != expected.scalar_signed) {
        return RootAbiMismatch.MEMBER_SIGNEDNESS;
    }
    bool integer = has_type_flag(flags, spvreflect::TypeFlags.TYPE_FLAG_INT);
    bool float_scalar = has_type_flag(
        flags,
        spvreflect::TypeFlags.TYPE_FLAG_FLOAT,
    );
    if (integer != expected.integer
        || float_scalar == expected.integer) {
        return RootAbiMismatch.MEMBER_KIND;
    }
    return RootAbiMismatch.NONE;
}

fn ZString root_abi_mismatch_invariant(
    RootAbiMismatch mismatch,
) @private {
    switch (mismatch) {
        case RootAbiMismatch.REFLECTION:
            return "selected-entry push-constant reflection must succeed";
        case RootAbiMismatch.BLOCK_COUNT:
            return "selected-entry push block count must be zero or one";
        case RootAbiMismatch.BLOCK_MISSING:
            return "selected-entry push block must be present";
        case RootAbiMismatch.BLOCK_OFFSET:
            return "selected-entry push block offset must be zero";
        case RootAbiMismatch.BLOCK_SIZE:
            return "selected-entry push block must cover the root header and fit ROOT_PUSH_CAPACITY";
        case RootAbiMismatch.MEMBER_COUNT:
            return "selected-entry push block must declare every root header member";
        case RootAbiMismatch.MEMBER_MISSING:
            return "selected-entry push member must be present";
        case RootAbiMismatch.MEMBER_OFFSET:
            return "selected-entry push header members must match the root ABI and inline members must start at or after the root header";
        case RootAbiMismatch.MEMBER_SIZE:
            return "selected-entry push member size must match the root ABI";
        case RootAbiMismatch.MEMBER_WIDTH:
            return "selected-entry push member scalar width must match the root ABI";
        case RootAbiMismatch.MEMBER_SIGNEDNESS:
            return "selected-entry push member signedness must match the root ABI";
        case RootAbiMismatch.MEMBER_KIND:
            return "selected-entry push member scalar kind must match the root ABI";
        case RootAbiMismatch.MEMBER_AGGREGATE:
            return "selected-entry push member must be a flat scalar";
        case RootAbiMismatch.NONE:
            return "selected-entry push constants must match the root ABI";
    }
}

fn RootAbiMismatch root_push_abi_mismatch(
    spvreflect::ShaderModule* reflect_module,
    ZString entry_point,
    gpu::internal::ShaderRole role,
    bool allow_alternate = false,
    uint* block_size_out = null,
    uint* inline_offset_out = null,
) @private {
    gpu::internal::RootAbiSpec expected = root_abi_for_role(role);
    if (block_size_out != null) *block_size_out = 0;
    if (inline_offset_out != null) *inline_offset_out = expected.block_size;
    uint count = 0;
    if (reflect_module.enumerate_entry_point_push_constant_blocks(
        entry_point,
        &count,
        null,
    )
        != spvreflect::ReflectResult.RESULT_SUCCESS) {
        return RootAbiMismatch.REFLECTION;
    }
    if (count == 0) return RootAbiMismatch.NONE;
    if (count != 1) return RootAbiMismatch.BLOCK_COUNT;

    spvreflect::BlockVariable*[1] blocks;
    if (reflect_module.enumerate_entry_point_push_constant_blocks(
        entry_point,
        &count,
        &blocks[0],
    )
        != spvreflect::ReflectResult.RESULT_SUCCESS) {
        return RootAbiMismatch.REFLECTION;
    }
    spvreflect::BlockVariable* block = blocks[0];
    if (block == null) return RootAbiMismatch.BLOCK_MISSING;
    if (block.byte_offset() != 0) return RootAbiMismatch.BLOCK_OFFSET;
    if (block.byte_size() < expected.block_size
        || block.byte_size() > gpu::ROOT_PUSH_CAPACITY) {
        return RootAbiMismatch.BLOCK_SIZE;
    }
    if (block.member_count() < expected.member_count) {
        return RootAbiMismatch.MEMBER_COUNT;
    }
    for (uint i = 0; i < expected.member_count; i++) {
        RootAbiMismatch mismatch =
            root_member_mismatch(
                block.member(i),
                &expected.members[i],
                allow_alternate,
            );
        if (mismatch != RootAbiMismatch.NONE) return mismatch;
    }
    for (uint i = expected.member_count; i < block.member_count(); i++) {
        spvreflect::BlockVariable* member = block.member(i);
        if (member == null) return RootAbiMismatch.MEMBER_MISSING;
        if (member.byte_offset() < expected.block_size) {
            return RootAbiMismatch.MEMBER_OFFSET;
        }
    }
    if (block_size_out != null) *block_size_out = block.byte_size();
    return RootAbiMismatch.NONE;
}

<* Fault SHADER_INVALID unless the selected entry declares no push block or
   one block that starts with the schema-generated root header for its
   pipeline role and fits ROOT_PUSH_CAPACITY. *>
fn void? check_root_push_abi(
    spvreflect::ShaderModule* reflect_module,
    ZString entry_point,
    gpu::internal::ShaderRole role,
) @private {
    if (root_push_abi_mismatch(
        reflect_module:  reflect_module,
        entry_point:     entry_point,
        role:            role,
        allow_alternate: false,
    ) != RootAbiMismatch.NONE) return gpu::SHADER_INVALID~;
}

fn void copy_entry_point(char* dst, ZString source) @private {
    usz i = 0;
    while (i < gpu::internal::SHADER_ENTRY_POINT_CAP - 1
        && source[i] != 0) {
        dst[i] = source[i];
        i++;
    }
    assert(i > 0 && source[i] == 0, "shader entry_point must be between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long");
    dst[i] = 0;
}

fn vk::Result create_shader_module_real(
    void* user_data,
    vk::Device device,
    vk::ShaderModuleCreateInfo* info,
    vk::ShaderModule* out_shader,
) @private {
    (void)user_data;
    return vk::create_shader_module(
        device:          device,
        p_create_info:   info,
        p_allocator:     null,
        p_shader_module: out_shader,
    );
}

fn ShaderModuleCreateOps shader_module_create_ops_real() @private {
    return { .create = &create_shader_module_real };
}

fn fault report_shader_contract_failure(
    VkDeviceState* state,
    ZString operation,
    fault public_fault,
    ZString debug_name,
    ZString rejected_field,
    ZString invariant,
) @private {
    return report_contract_failure(
        state:               state,
        operation:           operation,
        public_fault:        public_fault,
        resource_kind:       gpu::DebugResourceKind.SHADER,
        has_public_identity: false,
        index:               0,
        generation:          0,
        debug_name:          debug_name,
        rejected_field:      rejected_field,
        invariant:           invariant,
        backend_text:        null,
    );
}

fn void? normalize_shader_input(
    VkDeviceState* state,
    gpu::ShaderDesc* desc,
    gpu::internal::ShaderRole role,
    ZString operation,
    ZString rejected_field,
    ShaderIdentityInput* out_input,
) {
    assert(desc != null, "shader descriptor must be present");
    if (desc.spirv.ptr == null
        || desc.spirv.len < gpu::internal::SPIRV_HEADER_SIZE
        || desc.spirv.len % uint::size != 0) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     desc.debug_name,
            rejected_field: rejected_field,
            invariant:      "SPIR-V must contain a word-aligned header",
        )~;
    }
    uint magic;
    mem::copy(&magic, desc.spirv.ptr, uint::size);
    if (magic != gpu::internal::SPIRV_MAGIC) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     desc.debug_name,
            rejected_field: rejected_field,
            invariant:      "SPIR-V magic must be valid",
        )~;
    }
    bool needs_scalar_block_layout = desc.needs_scalar_block_layout
        || (desc.reflection != null && desc.reflection.needs_scalar_block_layout);
    if (needs_scalar_block_layout && !state.caps.scalar_block_layout) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::UNSUPPORTED_FEATURE,
            debug_name:     desc.debug_name,
            rejected_field: rejected_field,
            invariant:      "needs_scalar_block_layout requires DeviceCaps.scalar_block_layout",
        )~;
    }

    *out_input = {
        .spirv      = desc.spirv,
        .debug_name = desc.debug_name,
        .hash       = gpu::internal::shader_identity_hash(desc.spirv),
        .role       = role,
        .reflection = desc.reflection,
    };
    ZString entry_point =
        desc.entry_point == null ? "main" : desc.entry_point;
    copy_entry_point(&out_input.entry_point[0], entry_point);
}

<* The first difference between the reflection data of a c3sl entry point and
   its SPIR-V, or null when they agree: the stage, the workgroup size, the push
   block size, and the set, binding, and descriptor type of each binding. *>
fn ZString entry_reflection_mismatch(
    c3sl::EntryReflection* reflection,
    gpu::internal::ShaderRole role,
    spvreflect::ShaderModule* reflect_module,
    ZString entry_point,
    uint push_block_size,
    uint[] words,
) {
    if (reflection.stage != (uint)shader_role_stage(role)) {
        return "reflection stage must match the pipeline field";
    }
    if (reflection.local_size != gpu::internal::spirv_local_size(words, entry_point.str_view())) {
        return "reflection workgroup size must match the SPIR-V";
    }
    if (reflection.push_size != push_block_size) {
        return "reflection push block size must match the SPIR-V";
    }
    uint count = 0;
    if (reflect_module.enumerate_entry_point_descriptor_bindings(
        entry_point: entry_point,
        count:       &count,
        bindings:    null,
    ) != spvreflect::ReflectResult.RESULT_SUCCESS || count != reflection.bindings.len) {
        return "reflection bindings must match the SPIR-V";
    }
    if (count == 0) return null;
    @pool() {
        spvreflect::DescriptorBinding*[] reflected = mem::talloc_array(spvreflect::DescriptorBinding*, (sz)count);
        if (reflect_module.enumerate_entry_point_descriptor_bindings(
            entry_point: entry_point,
            count:       &count,
            bindings:    reflected.ptr,
        ) != spvreflect::ReflectResult.RESULT_SUCCESS) {
            return "reflection bindings must match the SPIR-V";
        }
        c3sl::ReflectedBinding[] found = mem::talloc_array(c3sl::ReflectedBinding, (sz)count);
        foreach (index, binding : reflected) {
            found[index] = {
                .set             = binding.set_index(),
                .binding         = binding.binding_index(),
                .descriptor_type = (uint)binding.descriptor_type(),
            };
        }
        sort::quicksort(found, &compare_reflected_bindings);
        foreach (index, binding : found) {
            c3sl::ReflectedBinding expected = reflection.bindings[index];
            if (binding.set != expected.set || binding.binding != expected.binding
                || binding.descriptor_type != expected.descriptor_type) {
                return "reflection bindings must match the SPIR-V";
            }
        }
    };
    return null;
}

<* The order of c3sl reflection data: the set, the binding, then the
   descriptor type. *>
fn int compare_reflected_bindings(c3sl::ReflectedBinding* a, c3sl::ReflectedBinding* b) {
    if (a.set != b.set) return a.set < b.set ? -1 : 1;
    if (a.binding != b.binding) return a.binding < b.binding ? -1 : 1;
    if (a.descriptor_type != b.descriptor_type) return a.descriptor_type < b.descriptor_type ? -1 : 1;
    return 0;
}

<* The ShaderStages bit of a shader role. Pure. *>
fn gpu::ShaderStages shader_role_stage(gpu::internal::ShaderRole role) @private {
    switch (role) {
        case COMPUTE:        return { .compute = true };
        case VERTEX:         return { .vertex = true };
        case FRAGMENT:       return { .fragment = true };
        case RAY_GENERATION: return { .ray_generation = true };
        case MISS:           return { .miss = true };
        case CLOSEST_HIT:    return { .closest_hit = true };
        case ANY_HIT:        return { .any_hit = true };
        case INTERSECTION:   return { .intersection = true };
        case CALLABLE:       return { .callable = true };
        case TASK:           return { .task = true };
        case MESH:           return { .mesh = true };
    }
}

<* Fault UNSUPPORTED_FEATURE when the module declares an optional-feature
   capability the device lacks, or uses subgroup operations that the device
   does not support in the stage. *>
fn void? check_optional_capabilities(
    VkDeviceState* state,
    ZString operation,
    ZString debug_name,
    ZString rejected_field,
    gpu::internal::ShaderRole role,
    uint[] words,
) @private {
    uint subgroup_operations = gpu::internal::spirv_subgroup_operations(words);
    if ((subgroup_operations & ~(uint)state.caps.subgroups.operations) != 0) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::UNSUPPORTED_FEATURE,
            debug_name:     debug_name,
            rejected_field: rejected_field,
            invariant:      "subgroup operation groups require DeviceCaps.subgroups.operations",
        )~;
    }
    if (subgroup_operations != 0
        && ((uint)shader_role_stage(role) & (uint)state.caps.subgroups.stages) == 0
        && gpu::internal::spirv_has_group_operation(words)) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::UNSUPPORTED_FEATURE,
            debug_name:     debug_name,
            rejected_field: rejected_field,
            invariant:      "subgroup operations require the stage in DeviceCaps.subgroups.stages",
        )~;
    }

    if (gpu::internal::spirv_declares_capability(words, gpu::internal::SPIRV_CAPABILITY_INT64_ATOMICS)) {
        gpu::internal::Int64AtomicMemory memory = gpu::internal::spirv_int64_atomic_memory(words);
        if ((memory.buffer && !state.caps.int64_buffer_atomics)
            || (memory.shared && !state.caps.int64_shared_atomics)) {
            return report_shader_contract_failure(
                state:          state,
                operation:      operation,
                public_fault:   gpu::UNSUPPORTED_FEATURE,
                debug_name:     debug_name,
                rejected_field: rejected_field,
                invariant:      "Int64Atomics requires DeviceCaps.int64_buffer_atomics or int64_shared_atomics",
            )~;
        }
    }

    if (!state.caps.clip_distance && gpu::internal::spirv_declares_capability(
        words,
        gpu::internal::SPIRV_CAPABILITY_CLIP_DISTANCE,
    )) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::UNSUPPORTED_FEATURE,
            debug_name:     debug_name,
            rejected_field: rejected_field,
            invariant:      "ClipDistance requires DeviceCaps.clip_distance",
        )~;
    }

    if (!state.caps.sample_rate_shading && gpu::internal::spirv_declares_capability(
        words,
        gpu::internal::SPIRV_CAPABILITY_SAMPLE_RATE_SHADING,
    )) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::UNSUPPORTED_FEATURE,
            debug_name:     debug_name,
            rejected_field: rejected_field,
            invariant:      "SampleRateShading requires DeviceCaps.sample_rate_shading",
        )~;
    }
}

<* Reflect one normalized shader and create its temporary native module. *>
fn PipelineShaderModule? create_pipeline_shader_module_with_ops(
    VkDeviceState* state,
    ShaderIdentityInput* code,
    ZString operation,
    ZString rejected_field,
    ShaderModuleCreateOps* create_ops,
) {
    PipelineShaderModule shader;
    mem::copy(
        &shader.entry_point[0],
        &code.entry_point[0],
        shader.entry_point.len,
    );

    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module =
        (spvreflect::ShaderModule*)&module_storage;
    if (spvreflect::create_shader_module(
        code.spirv.len,
        code.spirv.ptr,
        reflect_module,
    ) != spvreflect::ReflectResult.RESULT_SUCCESS) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      "SPIR-V reflection must succeed",
        )~;
    }
    defer reflect_module.destroy();

    spvreflect::EntryPoint* entry =
        reflect_module.get_entry_point((ZString)&shader.entry_point[0]);
    if (entry == null) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      "entry point must exist in SPIR-V module",
        )~;
    }
    gpu::internal::ShaderRole? reflected_role_optional =
        shader_role_from_spv(entry.stage());
    if (catch reflected_role_optional) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      "reflected execution model must be supported",
        )~;
    }
    gpu::internal::ShaderRole reflected_role = reflected_role_optional;
    if (reflected_role != code.role) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      "reflected execution model must match the pipeline field",
        )~;
    }
    ZString selected_entry_point = (ZString)&shader.entry_point[0];
    if (catch heap_fault = check_heap_convention(
        reflect_module,
        selected_entry_point,
        state.acceleration_structures_enabled,
    )) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   heap_fault,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      "selected-entry descriptor bindings must match the gpu heap convention",
        )~;
    }
    bool allow_alternate_root_abi = false;
    $if env::TESTING:
        allow_alternate_root_abi =
            create_ops.allow_alternate_root_abi;
    $endif
    RootAbiMismatch root_mismatch = root_push_abi_mismatch(
        reflect_module:  reflect_module,
        entry_point:     selected_entry_point,
        role:            code.role,
        allow_alternate: allow_alternate_root_abi,
        block_size_out:  &shader.push_block_size,
        inline_offset_out: &shader.inline_root_offset,
    );
    if (root_mismatch != RootAbiMismatch.NONE) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      root_abi_mismatch_invariant(root_mismatch),
        )~;
    }

    if (code.spirv_words == null) {
        return report_shader_contract_failure(
            state:          state,
            operation:      operation,
            public_fault:   gpu::SHADER_INVALID,
            debug_name:     code.debug_name,
            rejected_field: rejected_field,
            invariant:      "SPIR-V storage must be retained and word-aligned",
        )~;
    }

    uint[] words = code.spirv_words[:code.spirv.len / uint::size];
    if (code.reflection != null) {
        ZString mismatch = entry_reflection_mismatch(
            reflection:      code.reflection,
            role:            code.role,
            reflect_module:  reflect_module,
            entry_point:     selected_entry_point,
            push_block_size: shader.push_block_size,
            words:           words,
        );
        if (mismatch != null) {
            return report_shader_contract_failure(
                state:          state,
                operation:      operation,
                public_fault:   gpu::SHADER_INVALID,
                debug_name:     code.debug_name,
                rejected_field: rejected_field,
                invariant:      mismatch,
            )~;
        }
        shader.pointer_alignment.add(code.reflection);
    }
    check_optional_capabilities(
        state:          state,
        operation:      operation,
        debug_name:     code.debug_name,
        rejected_field: rejected_field,
        role:           code.role,
        words:          words,
    )!;

    vk::ShaderModuleCreateInfo info = vk::shader_module_create_info()
        .set_code_size(code.spirv.len)
        .set_code(code.spirv_words);
    check_shader_create_device_result(
        state: state,
        result: create_ops.create(
            user_data:     create_ops.user_data,
            device:        state.device,
            create_info:   &info,
            shader_module: &shader.shader_module,
        ),
    )!;
    set_object_name(
        state:         state,
        object_type:   vk::ObjectType.SHADER_MODULE,
        object_handle: (ulong)shader.shader_module,
        name:          code.debug_name,
    );
    return shader;
}

fn PipelineShaderModule? create_pipeline_shader_module(
    VkDeviceState* state,
    ShaderIdentityInput* code,
    ZString operation,
    ZString rejected_field,
) {
    ShaderModuleCreateOps create_ops = shader_module_create_ops_real();
    return create_pipeline_shader_module_with_ops(
        state:          state,
        code:           code,
        operation:      operation,
        rejected_field: rejected_field,
        create_ops:      &create_ops,
    );
}

fn void destroy_pipeline_shader_module(
    VkDeviceState* state,
    PipelineShaderModule* shader,
) {
    if (shader == null || shader.shader_module == null) return;
    vk::destroy_shader_module(state.device, shader.shader_module, null);
    shader.shader_module = (vk::ShaderModule)null;
}

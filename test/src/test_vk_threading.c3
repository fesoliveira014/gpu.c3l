module gpu_test;

import gpu::internal @public;
import gpu @public;
import test_shader;
import gpu::internal::vk @public;
import vk;
import std::thread;
import std::io;
import std::atomic;
import std::core::mem;
import std::core::mem::allocators;

// Headless (lavapipe): the tiered threading model. Storm tests maximize
// detection surface (handle uniqueness, allocation release, cache convergence);
// parallel recording runs one allocator per thread into disjoint targets.

const char[*] THR_COMP_SPIRV = root_pointer::COMP_SPIRV;

const uint THR_THREADS = 4;
const uint THR_ITERS = 32;
const uint THR_ELEMENTS = 64;
// Longest wait of a racer for the others before it calls the creations serialized.
const uint THR_MEET_LIMIT_MS = 5000;
const gpu::Format[*] THR_PIPELINE_FORMATS = { R8_UNORM, RG8_UNORM, RGBA8_UNORM, BGRA8_UNORM };
// Every format without and with a depth target.
const uint THR_PIPELINES = THR_PIPELINE_FORMATS.len * 2;
const usz THR_TRANSFER_BYTES = 256;
const uint ALLOCATOR_WORKER_CHURN_COUNT = vk::MAX_COMMAND_ALLOCATORS + 1;

struct TransferRecordArgs {
    gpu::Device*                device;
    gpu::CommandAllocator*      allocator;
    uint                        worker_index;
    OwnedSpan                   upload;
    OwnedSpan                   intermediate;
    OwnedSpan                   readback;
    gpu::ExecutableCommandList  list;
}

struct ReuseWorkerArgs {
    gpu::CommandAllocator*        allocator;
    gpu::ExecutableCommandList[2] executables;
}

struct AllocatorBeginArgs {
    gpu::CommandAllocator* allocator;
    Atomic{bool}           entered;
    Atomic{bool}           completed;
    fault                  result;
}

struct FreshAllocatorWorkerArgs {
    gpu::Device*                device;
    gpu::CommandAllocatorHandle observed_handle;
    fault                       result;
    bool                        succeeded;
}

struct ExecutableSubmitArgs {
    gpu::Queue                  queue;
    gpu::ExecutableCommandList  executable;
    gpu::CompletionPoint        completion;
    fault                       result;
    bool                        succeeded;
}

struct ScratchWorkerArgs {
    gpu::Device*           device;
    gpu::CommandAllocator* allocator;
    gpu::PipelineHandle    pipeline;
    Atomic{bool}*          start;
    bool                   failed;
}

struct RetrySubmitArgs {
    gpu::CommandAllocator* allocator;
    gpu::Queue             queue;
    uint                   iterations;
    uint                   completed;
    bool                   failed;
}

fn gpu::Device make_thr_device() {
    gpu::RuntimeDesc desc = {
        .enable_vulkan_validation = true,
        .application_name  = "gpu_threading_test",
    };
    return create_test_device(&desc)!!;
}

struct StormArgs {
    gpu::Device* device;
    uint         seed;
    bool         failed;
}

fn int creation_storm_worker(void* arg) {
    StormArgs* args = (StormArgs*)arg;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
    for (uint i = 0; i < THR_ITERS; i++) {
        OwnedSpan buffer = allocate_owned_span(
            device:       args.device,
            size:         (usz)(256 + (args.seed * 64 + i) % 512),
            memory_class: gpu::MemoryClass.GPU_PRIVATE,
            access:       { .graphics, .compute, .transfer },
            debug_name:   "creation_storm_buffer",
        )!!;

        gpu::TextureDesc tex_desc = {
            .access    = { .graphics, .compute, .transfer },
            .width     = 4,
            .height    = 4,
            .format    = gpu::Format.RGBA8_UNORM,
            .usage     = { .sampled, .transfer_dst },
        };
        gpu::TextureHandle texture = gpu::create_texture(args.device, &tex_desc)!!;
        gpu::TextureView view =
            gpu::create_texture_view(args.device, texture, null)!!;

        gpu::SamplerDesc sampler_desc = {
            .min_filter = gpu::Filter.NEAREST,
            .mag_filter = gpu::Filter.NEAREST,
            .address_u  = gpu::AddressMode.CLAMP_TO_EDGE,
            .address_v  = gpu::AddressMode.CLAMP_TO_EDGE,
            .address_w  = gpu::AddressMode.CLAMP_TO_EDGE,
        };
        gpu::SamplerIndex sampler = gpu::intern_sampler(args.device, &sampler_desc)!!;

        if (!buffer.allocation.is_valid() || !texture.is_valid()
            || !view.is_valid() || !view.index.is_valid()
            || !sampler.is_valid()) {
            args.failed = true;
        }
        gpu::destroy_texture_view(args.device, view);
        gpu::destroy_texture(args.device, texture)!!;
        free_owned_span(args.device, &buffer)!!;
    }
    };
    return 0;
}

fn void concurrent_creation_storm() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    StormArgs[THR_THREADS] args;
    Thread[THR_THREADS] threads;
    for (uint i = 0; i < THR_THREADS; i++) {
        args[i] = { .device = &device, .seed = i };
        threads[i].create(&creation_storm_worker, &args[i])!!;
    }
    foreach (&t : threads) t.join()!!;
    foreach (&a : args) assert(!a.failed, "every storm create yielded a valid handle");
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    assert(state.shader_heap.descriptors.texture_free_count
        == state.shader_heap.descriptors.texture_next_new,
        "concurrent texture-view publication and release returns every slot");
    for (uint i = 0; i < state.shader_heap.descriptors.texture_next_new; i++) {
        assert(!state.shader_heap.descriptors.texture_cells[i].used,
            "no texture-view cell remains live after concurrent release");
    }
}

struct TextureViewAllocatorArgs {
    gpu::Device*       device;
    gpu::TextureHandle texture;
    gpu::TextureView   published;
}

fn int texture_view_allocator_worker(void* raw_args) {
    TextureViewAllocatorArgs* args = (TextureViewAllocatorArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        mem::@scoped(&allocators::NULL_ALLOCATOR) {
            gpu::TextureViewDesc view = {
                .mip_count   = 1,
                .base_layer  = 1,
                .layer_count = 1,
            };
            args.published = gpu::create_texture_view(
                args.device,
                args.texture,
                &view,
            )!!;
        };
    };
    return 0;
}

fn void texture_view_cache_uses_device_allocator_across_threads() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::TextureDesc desc = {
        .access       = { .graphics },
        .width        = 8,
        .height       = 8,
        .mip_levels   = 2,
        .array_layers = 2,
        .format       = gpu::Format.RGBA8_UNORM,
        .usage        = { .sampled },
    };
    gpu::TextureHandle texture = gpu::create_texture(&device, &desc)!!;
    defer gpu::destroy_texture(&device, texture)!!;
    TextureViewAllocatorArgs args = {
        .device  = &device,
        .texture = texture,
    };
    Thread worker;
    worker.create(&texture_view_allocator_worker, &args)!!;
    assert(worker.join()!! == 0,
        "worker publishes through a thread-local allocator that rejects allocations");
    assert(args.published.is_valid(),
        "texture-view cache storage comes from the device allocator");
    gpu::destroy_texture_view(&device, args.published);
}

struct RenderViewGateArgs {
    gpu::CommandAllocator*     allocator;
    gpu::CommandList           commands;
    gpu::AttachmentViewHandle  view;
    gpu::ExecutableCommandList executable;
    Atomic{bool}               entered;
    Atomic{bool}               completed;
}

fn int render_view_gate_worker(void* raw_args) {
    RenderViewGateArgs* args = (RenderViewGateArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        args.commands = gpu::begin_commands(args.allocator)!!;
        gpu::ColorTargetDesc[1] colors = { {
            .view     = args.view,
            .load_op  = gpu::LoadOp.DONT_CARE,
            .store_op = gpu::StoreOp.DONT_CARE,
        } };
        gpu::RenderPassDesc pass = {
            .colors = colors[..],
            .width  = 4,
            .height = 4,
        };
        args.entered.store(true, AtomicOrdering.RELEASE);
        gpu::cmd_begin_render_pass(&args.commands, &pass)!!;
        gpu::cmd_end_render_pass(&args.commands)!!;
        args.executable = gpu::end_commands(&args.commands)!!;
        args.completed.store(true, AtomicOrdering.RELEASE);
    };
    return 0;
}

fn void render_view_recording_avoids_texture_view_cache_lock() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::TextureDesc desc = {
        .access     = { .graphics },
        .width      = 8,
        .height     = 8,
        .mip_levels = 2,
        .format     = gpu::Format.RGBA8_UNORM,
        .usage      = { .sampled, .color_attach },
    };
    gpu::TextureHandle texture = gpu::create_texture(&device, &desc)!!;
    defer gpu::destroy_texture(&device, texture)!!;
    gpu::AttachmentViewHandle view = create_test_attachment_view(
        &device,
        texture,
        1,
    )!!;
    defer destroy_test_attachment_view(&device, &view)!!;
    vk::VkDeviceState* state = gpu::internal::device_slots[device.index].data.state;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocator allocator = gpu::create_command_allocator(&device, queue)!!;
    defer gpu::destroy_command_allocator(&allocator)!!;
    RenderViewGateArgs args = {
        .allocator = &allocator,
        .view      = view,
    };
    state.texture_view_cache_mutex.lock()!!;
    Thread worker;
    worker.create(&render_view_gate_worker, &args)!!;
    while (!args.entered.load(AtomicOrdering.ACQUIRE)) thread::yield();
    thread::sleep_ms(25)!!;
    assert(args.completed.load(AtomicOrdering.ACQUIRE),
        "precreated attachment recording avoids the texture-view cache lock");
    state.texture_view_cache_mutex.unlock();
    assert(worker.join()!! == 0,
        "render recording completes independently of texture-view publication");
    assert(args.completed.load(AtomicOrdering.ACQUIRE),
        "render recording publishes the executable without cache resolution");
    discard_test_executable(&args.executable)!!;
}

struct SamplerRaceArgs {
    gpu::Device*      device;
    gpu::SamplerDesc* desc;
    Atomic{uint}*     ready;
    Atomic{bool}*     release;
    gpu::SamplerIndex index;
}

fn int sampler_race_worker(void* raw_args) {
    SamplerRaceArgs* args = (SamplerRaceArgs*)raw_args;
    (void)args.ready.add(1, AtomicOrdering.RELEASE);
    while (!args.release.load(AtomicOrdering.ACQUIRE)) {
        thread::yield();
    }
    args.index = gpu::intern_sampler(args.device, args.desc)!!;
    return 0;
}

fn void concurrent_sampler_interning_converges() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::SamplerDesc desc = {
        .min_filter = gpu::Filter.NEAREST,
        .mag_filter = gpu::Filter.LINEAR,
        .address_u  = gpu::AddressMode.CLAMP_TO_EDGE,
        .address_v  = gpu::AddressMode.CLAMP_TO_EDGE,
        .address_w  = gpu::AddressMode.CLAMP_TO_EDGE,
    };
    Atomic{uint} ready;
    Atomic{bool} release;
    SamplerRaceArgs[THR_THREADS] args;
    Thread[THR_THREADS] threads;
    for (uint i = 0; i < THR_THREADS; i++) {
        args[i] = {
            .device  = &device,
            .desc    = &desc,
            .ready   = &ready,
            .release = &release,
        };
        threads[i].create(&sampler_race_worker, &args[i])!!;
    }
    while (ready.load(AtomicOrdering.ACQUIRE) < THR_THREADS) {
        thread::yield();
    }
    release.store(true, AtomicOrdering.RELEASE);
    foreach (&worker : threads) assert(worker.join()!! == 0);
    for (uint i = 1; i < THR_THREADS; i++) {
        assert(args[i].index == args[0].index,
            "concurrent interning returns one stable index");
    }
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    assert(state.samplers.count == 1,
        "concurrent interning creates one native sampler cell");
    assert(state.shader_heap.descriptors.sampler_next_new == 1,
        "concurrent interning writes one shader heap entry");
    assert(state.samplers.slots[0].native != null
            && state.samplers.bucket_heads[vk::sampler_bucket(
                state.samplers.slots[0].hash,
                (uint)state.samplers.bucket_heads.len,
            )] == 1
            && vk::sampler_table_index_consistent(&state.samplers),
        "concurrent interning publishes one linked native sampler cell");
}

struct PipelineRaceArgs {
    gpu::Device*        device;
    gpu::ShaderDesc     shader;
    Atomic{uint}        creating;
    Atomic{bool}        serialized;
    Atomic{uint}        created;
    Atomic{uint}        refused;
    gpu::PipelineHandle[THR_THREADS] handles;
}

<* Holds each native creation until every racer is inside one. *>
fn vk::Result meet_in_compute_pipeline_create(
    void* user_data,
    vk::Device device,
    vk::PipelineCache pipeline_cache,
    vk::ComputePipelineCreateInfo* create_info,
    vk::Pipeline* pipeline,
) {
    PipelineRaceArgs* race = (PipelineRaceArgs*)user_data;
    (void)race.creating.add(1, AtomicOrdering.ACQUIRE_RELEASE);
    for (uint waited_ms = 0; race.creating.load(AtomicOrdering.ACQUIRE) < THR_THREADS; waited_ms++) {
        if (waited_ms == THR_MEET_LIMIT_MS) {
            race.serialized.store(true, AtomicOrdering.RELEASE);
            break;
        }
        thread::sleep_ms(1)!!;
    }
    return vk::create_compute_pipelines(
        device:            device,
        pipeline_cache:    pipeline_cache,
        create_info_count: 1,
        p_create_infos:    create_info,
        p_allocator:       null,
        p_pipelines:       pipeline,
    );
}

fn int pipeline_race_worker(void* arg) {
    PipelineRaceArgs* race = (PipelineRaceArgs*)arg;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(race.device);
        defer gpu::internal::end_device_operation(&operation);
        vk::ComputePipelineCreateOps create_ops = vk::compute_pipeline_create_ops_real();
        create_ops.user_data = race;
        create_ops.create = &meet_in_compute_pipeline_create;
        gpu::ComputePipelineDesc desc = { .shader = race.shader };
        gpu::PipelineHandle? handle = vk::vk_create_compute_pipeline_with_ops(
            state:      operation.state,
            desc:       &desc,
            create_ops: &create_ops,
        );
        if (catch refusal = handle) {
            if (refusal == gpu::SLOT_TABLE_FULL) (void)race.refused.add(1, AtomicOrdering.RELEASE);
            return 0;
        }
        gpu::internal::retain_device_children(&operation);
        race.handles[race.created.add(1, AtomicOrdering.ACQUIRE_RELEASE)] = handle;
    };
    return 0;
}

fn void same_descriptor_pipeline_race() @test {
    // The second row leaves fewer slots than racers that passed the capacity check.
    foreach (capacity : (uint[2]){ THR_THREADS, THR_THREADS / 2 }) {
        gpu::RuntimeDesc runtime = {
            .enable_vulkan_validation = true,
            .pipeline_capacity = capacity,
            .application_name  = "gpu_pipeline_race_test",
        };
        gpu::Device device = create_test_device(&runtime)!!;
        defer destroy_test_device(&device)!!;

        PipelineRaceArgs race = {
            .device = &device,
            .shader = { .spirv = THR_COMP_SPIRV[..], .entry_point = root_pointer::COMP },
        };
        Thread[THR_THREADS] threads;
        foreach (&t : threads) t.create(&pipeline_race_worker, &race)!!;
        foreach (&t : threads) t.join()!!;

        uint created = race.created.load(AtomicOrdering.ACQUIRE);
        assert(!race.serialized.load(AtomicOrdering.ACQUIRE), "native creations of several threads overlap");
        assert(created == capacity && race.refused.load(AtomicOrdering.ACQUIRE) == THR_THREADS - capacity,
            "%d of %d racers got a handle", created, THR_THREADS);
        vk::VkDeviceState* state = gpu::internal::device_slots[device.index].data.state;
        assert(vk::pipeline_cache_entry_count(state) == 1, "same-key race converges to one entry");
        uint entry = state.pipelines.slots[race.handles[0].index].value.entry;
        assert(state.pipeline_cache.entries[entry].refcount == capacity,
            "refcount equals the number of handles");
        foreach (handle : race.handles[:created]) gpu::destroy_pipeline(&device, handle)!!;
        assert(vk::pipeline_cache_entry_count(state) == 0, "all aliases released the entry");
        assert(vk::shader_store_live_count(state) == 0 && vk::shader_store_index_consistent(state),
            "every racer released its shader");
    }
}

struct PipelineStormArgs {
    gpu::Device* device;
    uint         first;
    gpu::PipelineHandle[THR_PIPELINES] handles;
}

fn int pipeline_storm_worker(void* arg) {
    PipelineStormArgs* args = (PipelineStormArgs*)arg;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        CacheShaders shaders = make_cache_shaders();
        for (uint i = 0; i < THR_PIPELINES; i++) {
            uint variant = (args.first + i) % THR_PIPELINES;
            gpu::Format[1] colors = { THR_PIPELINE_FORMATS[variant % THR_PIPELINE_FORMATS.len] };
            gpu::GraphicsPipelineDesc desc = base_graphics_desc(&shaders, colors[..]);
            if (variant >= THR_PIPELINE_FORMATS.len) desc.depth_format = gpu::Format.D32_FLOAT;
            args.handles[variant] = gpu::create_graphics_pipeline(args.device, &desc)!!;
            // Growth and reuse of the tables beside the other threads' creations.
            gpu::destroy_pipeline(args.device, args.handles[variant])!!;
            args.handles[variant] = gpu::create_graphics_pipeline(args.device, &desc)!!;
        }
    };
    return 0;
}

fn void equal_and_different_pipelines_from_several_threads() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    PipelineStormArgs[THR_THREADS * 2] args;
    Thread[args.len] threads;
    foreach (i, &t : threads) {
        // Pairs of threads ask for the same pipelines in the same order.
        args[i] = { .device = &device, .first = (uint)i / 2 };
        t.create(&pipeline_storm_worker, &args[i])!!;
    }
    foreach (&t : threads) t.join()!!;

    vk::VkDeviceState* state = gpu::internal::device_slots[device.index].data.state;
    assert(vk::pipeline_cache_entry_count(state) == THR_PIPELINES, "one entry per different pipeline");
    assert(vk::pipeline_cache_index_consistent(state) && vk::shader_store_index_consistent(state), "the tables stay consistent");
    assert(vk::shader_store_live_count(state) == 2, "every pipeline shares the two shaders");
    for (uint variant = 0; variant < THR_PIPELINES; variant++) {
        uint entry = state.pipelines.slots[args[0].handles[variant].index].value.entry;
        assert(state.pipeline_cache.entries[entry].refcount == args.len, "variant %d has one handle per thread", variant);
        foreach (&storm : args) {
            assert(state.pipelines.slots[storm.handles[variant].index].value.entry == entry, "equal pipelines share an entry");
        }
    }
    foreach (&storm : args) {
        foreach (handle : storm.handles) gpu::destroy_pipeline(&device, handle)!!;
    }
    assert(vk::pipeline_cache_entry_count(state) == 0 && vk::shader_store_live_count(state) == 0, "every handle was released");
}

fn int generated_scratch_worker(void* raw_args) {
    ScratchWorkerArgs* args = (ScratchWorkerArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        while (!args.start.load(AtomicOrdering.ACQUIRE)) thread::yield();
        gpu::GeneratedWorkReservationDesc reservation = {
            .pipeline              = args.pipeline,
            .kind                  = gpu::GeneratedWorkKind.DISPATCH,
            .max_commands_per_list = 1,
            .concurrent_lists      = 1,
        };
        if (catch reserve_fault = gpu::reserve_generated_work(
            args.allocator,
            &reservation,
        )) {
            (void)reserve_fault;
            args.failed = true;
            return 1;
        }
        gpu::CommandList commands = gpu::begin_commands(args.allocator)!!;
        vk::VkDeviceState* state =
            gpu::internal::device_slots[args.device.index].data.state;
        vk::CommandRecord* record = vk::resolve_command(&commands);
        if (catch acquire_fault = vk::acquire_generated_preprocess_buffer(
            state:        state,
            record:       record,
            pipeline:     args.pipeline,
            kind:         gpu::GeneratedWorkKind.DISPATCH,
            max_count:    1,
        )) {
            (void)acquire_fault;
            args.failed = true;
        }
        gpu::discard_commands(&commands)!!;
        gpu::release_generated_work(
            args.allocator,
            args.pipeline,
            gpu::GeneratedWorkKind.DISPATCH,
        )!!;
    };
    return args.failed ? 1 : 0;
}

fn int reuse_recording_pool_worker(void* raw_args) {
    ReuseWorkerArgs* args = (ReuseWorkerArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        for (uint i = 0; i < 2; i++) {
            gpu::CommandList commands = gpu::begin_commands(args.allocator)!!;
            args.executables[i] = gpu::end_commands(&commands)!!;
        }
    };
    return 0;
}

fn void? run_retry_submits(RetrySubmitArgs* args) {
    for (uint i = 0; i < args.iterations; i++) {
        gpu::CommandList commands;
        while (true) {
            gpu::CommandList? begun = gpu::begin_commands(args.allocator);
            if (catch err = begun) {
                if (err != gpu::DEVICE_BUSY) return err~;
                continue;
            }
            commands = begun;
            break;
        }
        gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)! };
        gpu::SubmitDesc submit = { .command_lists = lists[..] };
        gpu::submit(args.queue, &submit)!;
        args.completed++;
    }
}

fn int retry_submit_worker(void* raw_args) {
    RetrySubmitArgs* args = (RetrySubmitArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        if (catch err = run_retry_submits(args)) {
            args.failed = true;
            io::eprintfn("retry submit worker failed: %s", err);
        }
    };
    return args.failed ? 1 : 0;
}

fn int allocator_begin_worker(void* raw_args) {
    AllocatorBeginArgs* args = (AllocatorBeginArgs*)raw_args;
    args.entered.store(true, AtomicOrdering.RELEASE);
    gpu::CommandList? commands_result = gpu::begin_commands(args.allocator);
    if (catch begin_fault = commands_result) {
        args.result = begin_fault;
        args.completed.store(true, AtomicOrdering.RELEASE);
        return 1;
    }
    gpu::CommandList commands = commands_result;
    gpu::discard_commands(&commands)!!;
    args.completed.store(true, AtomicOrdering.RELEASE);
    return 0;
}

fn void? record_worker_barrier(gpu::CommandList* commands) {
    gpu::Barrier barrier = {
        .before = { .host = true },
        .after  = { .transfer = true },
    };
    gpu::cmd_barrier(commands, &barrier)!;
}

fn void? run_fresh_allocator_worker(FreshAllocatorWorkerArgs* args) {
    gpu::Queue queue = gpu::get_queue(
        args.device,
        gpu::QueueKind.GRAPHICS,
    );
    gpu::CommandAllocatorDesc desc = {
        .command_buffer_capacity = 1,
    };
    gpu::CommandAllocator allocator = gpu::create_command_allocator(
        args.device,
        queue,
        &desc,
    )!;
    defer catch (void)gpu::destroy_command_allocator(&allocator);
    args.observed_handle = allocator.handle;

    gpu::CommandList commands = gpu::begin_commands(&allocator)!;
    defer catch (void)gpu::discard_commands(&commands);
    record_worker_barrier(&commands)!;
    gpu::ExecutableCommandList executable = gpu::end_commands(&commands)!;
    defer catch (void)discard_test_executable(&executable);
    gpu::ExecutableCommandList[1] lists = { executable };
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::CompletionPoint completion = gpu::submit(queue, &submit)!;
    executable = {};
    gpu::wait_completion(completion)!;
    gpu::destroy_command_allocator(&allocator)!;
}

fn int fresh_allocator_worker(void* raw_args) {
    FreshAllocatorWorkerArgs* args = (FreshAllocatorWorkerArgs*)raw_args;
    if (catch worker_fault = run_fresh_allocator_worker(args)) {
        args.result = worker_fault;
        return 1;
    }
    args.succeeded = true;
    return 0;
}

fn int executable_submit_worker(void* raw_args) {
    ExecutableSubmitArgs* args = (ExecutableSubmitArgs*)raw_args;
    gpu::SubmitDesc submit = {
        .command_lists = (&args.executable)[:1],
    };
    gpu::CompletionPoint? completion_result = gpu::submit(
        args.queue,
        &submit,
    );
    if (catch submit_fault = completion_result) {
        args.result = submit_fault;
        return 1;
    }
    args.completion = completion_result;
    if (catch wait_fault = gpu::wait_completion(args.completion)) {
        args.result = wait_fault;
        return 1;
    }
    args.succeeded = true;
    return 0;
}

fn void worker_thread_reuses_explicit_allocator_buffers() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocator allocator = gpu::create_command_allocator(&device, queue)!!;
    ReuseWorkerArgs args = { .allocator = &allocator };
    Thread worker;
    worker.create(&reuse_recording_pool_worker, &args)!!;
    assert(worker.join()!! == 0, "worker records both lists");

    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::CommandAllocatorSlot* allocator_slot =
        state.command_allocators.get(allocator.handle);
    assert(state.command_allocators.next_new == 1
        && allocator_slot.available_count
            == gpu::DEFAULT_COMMAND_ALLOCATOR_CAPACITY - 2,
        "the worker leases two buffers from one explicit allocator");

    gpu::ExecutableCommandList[2] lists = args.executables;
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::CompletionPoint completion = submit_test_queue(
        &device,
        gpu::QueueKind.GRAPHICS,
        &submit,
    )!!;
    gpu::wait_completion(completion)!!;
    assert(allocator_slot.available_count
            == gpu::DEFAULT_COMMAND_ALLOCATOR_CAPACITY,
        "completion returns both buffers to the exact allocator");
    gpu::destroy_command_allocator(&allocator)!!;
}

fn void begin_retry_survives_concurrent_submits_on_one_queue() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocatorDesc desc = { .command_buffer_capacity = 1 };
    gpu::CommandAllocator worker_allocator = gpu::create_command_allocator(&device, queue, &desc)!!;
    gpu::CommandAllocator main_allocator = gpu::create_command_allocator(&device, queue, &desc)!!;

    RetrySubmitArgs worker_args = {
        .allocator  = &worker_allocator,
        .queue      = queue,
        .iterations = 64,
    };
    RetrySubmitArgs main_args = {
        .allocator  = &main_allocator,
        .queue      = queue,
        .iterations = 64,
    };
    Thread worker;
    worker.create(&retry_submit_worker, &worker_args)!!;
    run_retry_submits(&main_args)!!;
    assert(worker.join()!! == 0 && !worker_args.failed, "the worker completes every retried submission");
    assert(worker_args.completed == 64 && main_args.completed == 64,
        "both threads submitted through a capacity-one allocator with begin retries");
    wait_test_queue(&device, gpu::QueueKind.GRAPHICS)!!;
    gpu::destroy_command_allocator(&worker_allocator)!!;
    gpu::destroy_command_allocator(&main_allocator)!!;
}

fn void contended_allocator_does_not_hold_the_device_resource_lock() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocator blocked = gpu::create_command_allocator(
        &device,
        queue,
    )!!;
    defer gpu::destroy_command_allocator(&blocked)!!;
    gpu::CommandAllocator independent = gpu::create_command_allocator(
        &device,
        queue,
    )!!;
    defer gpu::destroy_command_allocator(&independent)!!;
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::CommandAllocatorSlot* blocked_slot = state.command_allocators.get(
        blocked.handle,
    );

    blocked_slot.mutex.lock()!!;
    AllocatorBeginArgs blocked_args = { .allocator = &blocked };
    Thread blocked_worker;
    blocked_worker.create(&allocator_begin_worker, &blocked_args)!!;
    while (blocked_slot.operation_pins.load(AtomicOrdering.ACQUIRE) == 0) {
        thread::yield();
    }

    AllocatorBeginArgs independent_args = { .allocator = &independent };
    Thread independent_worker;
    independent_worker.create(
        &allocator_begin_worker,
        &independent_args,
    )!!;
    while (!independent_args.entered.load(AtomicOrdering.ACQUIRE)) {
        thread::yield();
    }
    thread::sleep_ms(25)!!;
    bool independent_completed = independent_args.completed.load(
        AtomicOrdering.ACQUIRE,
    );

    blocked_slot.mutex.unlock();
    assert(independent_worker.join()!! == 0
        && blocked_worker.join()!! == 0,
        "both allocator workers complete after contention is released");
    assert(independent_completed,
        "an allocator waiter does not retain the device resource lock");
}

fn void shared_allocator_rejects_concurrent_recording() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocator allocator = gpu::create_command_allocator(
        &device,
        queue,
    )!!;
    defer gpu::destroy_command_allocator(&allocator)!!;
    gpu::CommandList commands = gpu::begin_commands(&allocator)!!;
    defer discard_test_commands(&commands)!!;
    AllocatorBeginArgs args = { .allocator = &allocator };
    Thread worker;
    worker.create(&allocator_begin_worker, &args)!!;
    int result = worker.join()!!;
    assert(result == 1 && args.result == gpu::RESOURCE_IN_USE,
        "One allocator rejects a second recording thread");
}

fn void allocator_migrates_after_last_end_and_discard() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocatorDesc desc = {
        .command_buffer_capacity = 2,
    };
    gpu::CommandAllocator allocator = gpu::create_command_allocator(
        &device,
        queue,
        &desc,
    )!!;
    defer gpu::destroy_command_allocator(&allocator)!!;

    gpu::CommandList ended_commands = gpu::begin_commands(&allocator)!!;
    gpu::ExecutableCommandList executable = gpu::end_commands(
        &ended_commands,
    )!!;
    defer discard_test_executable(&executable)!!;
    AllocatorBeginArgs after_end = { .allocator = &allocator };
    Thread end_worker;
    end_worker.create(&allocator_begin_worker, &after_end)!!;
    assert(end_worker.join()!! == 0,
        "the allocator migrates after its last recording ends");
    discard_test_executable(&executable)!!;

    gpu::CommandList discarded_commands = gpu::begin_commands(&allocator)!!;
    gpu::discard_commands(&discarded_commands)!!;
    AllocatorBeginArgs after_discard = { .allocator = &allocator };
    Thread discard_worker;
    discard_worker.create(&allocator_begin_worker, &after_discard)!!;
    assert(discard_worker.join()!! == 0,
        "the allocator migrates after its last recording is discarded");

    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::CommandAllocatorSlot* slot = state.command_allocators.get(
        allocator.handle,
    );
    assert(slot.live_recordings == 0 && !slot.recording_thread_set,
        "quiescence clears the allocator's recording-thread owner");
}

fn void executable_handoff_to_submit_thread_retires_to_allocator() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocatorDesc desc = {
        .command_buffer_capacity = 1,
    };
    gpu::CommandAllocator allocator = gpu::create_command_allocator(
        &device,
        queue,
        &desc,
    )!!;
    defer gpu::destroy_command_allocator(&allocator)!!;
    gpu::CommandList commands = gpu::begin_commands(&allocator)!!;
    record_worker_barrier(&commands)!!;
    ExecutableSubmitArgs args = {
        .queue      = queue,
        .executable = gpu::end_commands(&commands)!!,
    };
    defer discard_test_executable(&args.executable)!!;

    Thread worker;
    worker.create(&executable_submit_worker, &args)!!;
    assert(worker.join()!! == 0 && args.succeeded,
        "a synchronized submit thread consumes and waits for the executable");
    assert(!args.executable.is_valid() && args.completion.is_valid(),
        "successful handoff consumes the executable and publishes completion");

    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::CommandAllocatorSlot* slot = state.command_allocators.get(
        allocator.handle,
    );
    assert(slot.available_count == 1 && slot.in_flight_buffers == 0,
        "submit-thread retirement returns the buffer to its originating allocator");
}

fn void fresh_worker_runs_core_commands_without_pool_initialization() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    FreshAllocatorWorkerArgs args = { .device = &device };
    Thread worker;
    worker.create(&fresh_allocator_worker, &args)!!;
    assert(worker.join()!! == 0 && args.succeeded,
        "a fresh worker completes allocator create, record, submit, wait, and destroy");
    assert(args.observed_handle.is_valid(),
        "the fresh worker published one explicit allocator identity");

    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    assert(state.command_allocators.next_new == 1
            && !state.command_allocators
                .slots[args.observed_handle.index].used,
        "the no-pool worker leaves no live allocator table cell");
}

fn void sequential_worker_churn_reuses_allocator_table_capacity() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    uint reused_index;
    uint previous_generation;

    for (uint i = 0; i < ALLOCATOR_WORKER_CHURN_COUNT; i++) {
        FreshAllocatorWorkerArgs args = { .device = &device };
        Thread worker;
        worker.create(&fresh_allocator_worker, &args)!!;
        assert(worker.join()!! == 0 && args.succeeded,
            "every sequential fresh worker completes its command lifecycle");
        if (i == 0) {
            reused_index = args.observed_handle.index;
        } else {
            assert(args.observed_handle.index == reused_index
                    && args.observed_handle.generation != previous_generation,
                "worker churn reuses one slot with a fresh generation");
        }
        previous_generation = args.observed_handle.generation;
    }

    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    assert(state.command_allocators.next_new == 1
            && !state.command_allocators.slots[reused_index].used,
        "historical workers consume no permanent allocator-table capacity");
}

fn void generated_scratch_reservations_are_allocator_local() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;
    if (!gpu::get_device_caps(&device).generated_work) return;
    gpu::ShaderDesc shader_desc = {
        .spirv       = THR_COMP_SPIRV[..],
        .entry_point = root_pointer::COMP,
    };
    gpu::ShaderDesc shader = shader_desc;
    gpu::ComputePipelineDesc pipeline_desc = {
        .shader = shader,
    };
    gpu::PipelineHandle pipeline = gpu::create_compute_pipeline(
        &device,
        &pipeline_desc,
    )!!;
    defer gpu::destroy_pipeline(&device, pipeline)!!;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.COMPUTE);
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    gpu::CommandAllocatorDesc allocator_desc = {
        .command_buffer_capacity = 1,
    };
    gpu::CommandAllocator[2] allocators;
    for (uint i = 0; i < allocators.len; i++) {
        allocators[i] = gpu::create_command_allocator(
            &device,
            queue,
            &allocator_desc,
        )!!;
    }

    Atomic{bool} start;
    ScratchWorkerArgs[2] args;
    Thread[2] workers;
    for (uint i = 0; i < 2; i++) {
        args[i] = {
            .device    = &device,
            .allocator = &allocators[i],
            .pipeline  = pipeline,
            .start     = &start,
        };
        workers[i].create(&generated_scratch_worker, &args[i])!!;
    }
    start.store(true, AtomicOrdering.RELEASE);
    foreach (i, &worker : workers) {
        assert(worker.join()!! == 0 && !args[i].failed,
            "each worker reserves and consumes its own generated scratch");
    }

    assert(state.command_allocators.next_new == 2
        && allocators[0].handle != allocators[1].handle,
        "two worker threads own two independent explicit allocators");
    foreach (&allocator : allocators) {
        gpu::destroy_command_allocator(allocator)!!;
    }
}

fn char transfer_pattern(uint worker_index, usz byte_index) {
    return (char)((byte_index * 17 + (usz)(worker_index + 1) * 31) % 251);
}

fn int explicit_transfer_worker(void* raw_args) {
    TransferRecordArgs* args = (TransferRecordArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        char[] upload_mapping = test_span_mapping(
            args.device,
            args.upload.span,
        );
        for (usz i = 0; i < upload_mapping.len; i++) {
            upload_mapping[i] = transfer_pattern(args.worker_index, i);
        }
        gpu::flush_mapped_span(args.device, args.upload.span)!!;

        gpu::CommandList commands = gpu::begin_commands(args.allocator)!!;
        defer (void)discard_test_commands(&commands);
        gpu::BufferCopyDesc upload_copy = {
            .src = args.upload.span,
            .dst = args.intermediate.span,
        };
        gpu::cmd_copy_buffer(&commands, &upload_copy)!!;
        gpu::Barrier before_readback = {
            .before = { .transfer = true },
            .after = { .transfer = true },
        };
        gpu::cmd_barrier(&commands, &before_readback)!!;
        gpu::BufferCopyDesc readback_copy = {
            .src = args.intermediate.span,
            .dst = args.readback.span,
        };
        gpu::cmd_copy_buffer(&commands, &readback_copy)!!;
        gpu::Barrier host_read = {
            .before = { .transfer = true },
            .after = { .host = true },
        };
        gpu::cmd_barrier(&commands, &host_read)!!;
        args.list = gpu::end_commands(&commands)!!;
    };
    return 0;
}

fn void concurrent_caller_owned_explicit_transfers_preserve_bytes() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    TransferRecordArgs[THR_THREADS] args = {};
    gpu::CommandAllocator[THR_THREADS] allocators;
    gpu::Queue transfer_queue = gpu::get_queue(
        &device,
        gpu::QueueKind.TRANSFER,
    );
    defer {
        foreach (&worker_args : args) {
            (void)free_owned_span(&device, &worker_args.readback);
            (void)free_owned_span(&device, &worker_args.intermediate);
            (void)free_owned_span(&device, &worker_args.upload);
        }
    }
    for (uint i = 0; i < THR_THREADS; i++) {
        allocators[i] = gpu::create_command_allocator(
            &device,
            transfer_queue,
        )!!;
        args[i].device = &device;
        args[i].allocator = &allocators[i];
        args[i].worker_index = i;
        args[i].upload = allocate_owned_span(
            device:       &device,
            size:         THR_TRANSFER_BYTES,
            memory_class: gpu::MemoryClass.CPU_WRITE,
            access:       { .transfer },
            debug_name:   "concurrent_transfer_upload",
        )!!;
        args[i].intermediate = allocate_owned_span(
            device:       &device,
            size:         THR_TRANSFER_BYTES,
            memory_class: gpu::MemoryClass.GPU_PRIVATE,
            access:       { .transfer },
            debug_name:   "concurrent_transfer_intermediate",
        )!!;
        args[i].readback = allocate_owned_span(
            device:       &device,
            size:         THR_TRANSFER_BYTES,
            memory_class: gpu::MemoryClass.CPU_READ,
            access:       { .transfer },
            debug_name:   "concurrent_transfer_readback",
        )!!;
    }

    Thread[THR_THREADS] threads;
    for (uint i = 0; i < THR_THREADS; i++) {
        threads[i].create(&explicit_transfer_worker, &args[i])!!;
    }
    foreach (&worker : threads) {
        assert(worker.join()!! == 0, "every worker records its explicit transfer chain");
    }

    gpu::ExecutableCommandList[THR_THREADS] lists;
    for (uint i = 0; i < THR_THREADS; i++) lists[i] = args[i].list;
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::CompletionPoint completion = submit_test_queue(
        &device,
        gpu::QueueKind.TRANSFER,
        &submit,
    )!!;
    gpu::wait_completion(completion)!!;

    for (uint i = 0; i < THR_THREADS; i++) {
        gpu::invalidate_mapped_span(&device, args[i].readback.span)!!;
        char[] readback_mapping = test_span_mapping(
            &device,
            args[i].readback.span,
        );
        for (usz byte_index = 0; byte_index < readback_mapping.len; byte_index++) {
            assert(readback_mapping[byte_index] == transfer_pattern(i, byte_index),
                "each worker's complete readback matches its distinct upload pattern");
        }
    }

    foreach (&allocator : allocators) {
        gpu::destroy_command_allocator(allocator)!!;
    }

    foreach (&worker_args : args) {
        free_owned_span(&device, &worker_args.readback)!!;
        free_owned_span(&device, &worker_args.intermediate)!!;
        free_owned_span(&device, &worker_args.upload)!!;
    }
}

struct RecordArgs {
    gpu::Device*                device;
    gpu::CommandAllocator*      allocator;
    gpu::PipelineHandle         pipeline;
    gpu::GpuSpan                io_span;
    gpu::GpuSpan                root_span;
    gpu::ExecutableCommandList  list;
}

fn int record_worker(void* arg) {
    RecordArgs* args = (RecordArgs*)arg;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {

        ComputeRoot* root = (ComputeRoot*)test_span_mapping(args.device, args.root_span).ptr;
        root.input_gpu = test_span_address(args.device, args.io_span);
        root.output_gpu = (gpu::GpuAddress)(
            (ulong)test_span_address(args.device, args.io_span) + THR_ELEMENTS * 4
        );
        root.count = THR_ELEMENTS;
        gpu::flush_mapped_span(args.device, args.root_span)!!;

        gpu::CommandList commands = gpu::begin_commands(args.allocator)!!;
        bind_test_compute_pipeline(&commands, args.pipeline);
        gpu::cmd_dispatch(
            commands: &commands,
            root:     test_span_address(args.device, args.root_span),
            groups:   {
                (THR_ELEMENTS + 63) / 64,
                1,
                1,
            },
        )!!;
        gpu::Barrier host_read = {
            .before = { .compute = true },
            .after = { .host = true },
        };
        gpu::cmd_barrier(&commands, &host_read)!!;
        args.list = gpu::end_commands(&commands)!!;
    };
    return 0;
}

fn void parallel_recording_across_workers() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc comp_sd = { .spirv = THR_COMP_SPIRV[..], .entry_point = root_pointer::COMP };
    gpu::ShaderDesc shader = comp_sd;
    gpu::ComputePipelineDesc pipe_desc = { .shader = shader };
    gpu::PipelineHandle pipeline = gpu::create_compute_pipeline(&device, &pipe_desc)!!;
    defer gpu::destroy_pipeline(&device, pipeline)!!;

    RecordArgs[THR_THREADS] args;
    gpu::CommandAllocator[THR_THREADS] allocators;
    gpu::Queue graphics_queue = gpu::get_queue(
        &device,
        gpu::QueueKind.GRAPHICS,
    );
    OwnedSpan[THR_THREADS] io_owned;
    OwnedSpan[THR_THREADS] root_owned;
    defer for (uint i = 0; i < THR_THREADS; i++) {
        free_owned_span(&device, &root_owned[i])!!;
        free_owned_span(&device, &io_owned[i])!!;
    }
    for (uint i = 0; i < THR_THREADS; i++) {
        allocators[i] = gpu::create_command_allocator(
            &device,
            graphics_queue,
        )!!;
        args[i].device = &device;
        args[i].allocator = &allocators[i];
        args[i].pipeline = pipeline;
        io_owned[i] = allocate_owned_span(
            device:       &device,
            size:         THR_ELEMENTS * 4 * 2,
            memory_class: gpu::MemoryClass.CPU_WRITE,
            access:       { .graphics },
            debug_name:   "thread_io",
        )!!;
        root_owned[i] = allocate_owned_span(
            device:       &device,
            size:         ComputeRoot::size,
            memory_class: gpu::MemoryClass.CPU_WRITE,
            access:       { .graphics },
            debug_name:   "thread_root",
        )!!;
        args[i].io_span = io_owned[i].span;
        args[i].root_span = root_owned[i].span;
        float* values = (float*)test_span_mapping(&device, args[i].io_span).ptr;
        for (uint e = 0; e < THR_ELEMENTS; e++) values[e] = (float)(i * 1000 + e);
        gpu::flush_mapped_span(&device, args[i].io_span)!!;
    }

    Thread[THR_THREADS] threads;
    for (uint i = 0; i < THR_THREADS; i++) {
        threads[i].create(&record_worker, &args[i])!!;
    }
    foreach (&t : threads) t.join()!!;

    gpu::ExecutableCommandList[THR_THREADS] lists;
    for (uint i = 0; i < THR_THREADS; i++) lists[i] = args[i].list;
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::CompletionPoint completion = submit_test_queue(
        &device,
        gpu::QueueKind.GRAPHICS,
        &submit,
    )!!;
    gpu::wait_completion(completion)!!;
    foreach (&allocator : allocators) {
        gpu::destroy_command_allocator(allocator)!!;
    }

    for (uint i = 0; i < THR_THREADS; i++) {
        gpu::invalidate_mapped_span(&device, args[i].io_span)!!;
        float* values = (float*)test_span_mapping(&device, args[i].io_span).ptr;
        float* doubled = &values[THR_ELEMENTS];
        for (uint e = 0; e < THR_ELEMENTS; e++) {
            assert(doubled[e] == (float)(i * 1000 + e) * 2.0f,
                "each thread's recorded dispatch produced its own results");
        }
    }
}

struct TransitionRecordArgs {
    gpu::Device*               device;
    gpu::CommandAllocator*     allocator;
    gpu::TextureHandle         texture;
    gpu::ExecutableCommandList list;
}

fn int transition_record_worker(void* arg) {
    TransitionRecordArgs* args = (TransitionRecordArgs*)arg;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        gpu::CommandList commands = gpu::begin_commands(args.allocator)!!;
        gpu::TextureBarrier to_dst = {
            .texture = args.texture,
            .before  = { .layout = gpu::TextureLayout.UNDEFINED },
            .after   = {
                .layout = gpu::TextureLayout.TRANSFER_DESTINATION,
                .stages = { .transfer },
                .access = { .write },
            },
        };
        gpu::cmd_texture_barrier(&commands, &to_dst)!!;
        args.list = gpu::end_commands(&commands)!!;
    };
    return 0;
}

fn void parallel_recording_disjoint_texture_transitions() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    gpu::TextureHandle[THR_THREADS] textures;
    for (uint i = 0; i < THR_THREADS; i++) {
        gpu::TextureDesc tex_desc = {
            .access    = { .graphics, .compute, .transfer },
            .width     = 4,
            .height    = 4,
            .format    = gpu::Format.RGBA8_UNORM,
            .usage     = { .sampled, .transfer_src, .transfer_dst },
        };
        textures[i] = gpu::create_texture(&device, &tex_desc)!!;
    }
    defer {
        foreach (t : textures) (void)gpu::destroy_texture(&device, t);
    }

    TransitionRecordArgs[THR_THREADS] args;
    gpu::CommandAllocator[THR_THREADS] allocators;
    gpu::Queue graphics_queue = gpu::get_queue(
        &device,
        gpu::QueueKind.GRAPHICS,
    );
    for (uint i = 0; i < THR_THREADS; i++) {
        allocators[i] = gpu::create_command_allocator(
            &device,
            graphics_queue,
        )!!;
        args[i] = {
            .device    = &device,
            .allocator = &allocators[i],
            .texture   = textures[i],
        };
    }

    Thread[THR_THREADS] threads;
    for (uint i = 0; i < THR_THREADS; i++) threads[i].create(&transition_record_worker, &args[i])!!;
    foreach (&t : threads) t.join()!!;

    gpu::ExecutableCommandList[THR_THREADS] lists;
    for (uint i = 0; i < THR_THREADS; i++) lists[i] = args[i].list;
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::CompletionPoint completion = submit_test_queue(
        &device,
        gpu::QueueKind.GRAPHICS,
        &submit,
    )!!;
    gpu::wait_completion(completion)!!;
    foreach (&allocator : allocators) {
        gpu::destroy_command_allocator(allocator)!!;
    }
}

const uint RELEASE_THREADS = 4;
const uint RELEASES_PER_THREAD = 24;

struct ReleaseArgs {
    gpu::Device* device;
    OwnedSpan[RELEASES_PER_THREAD] buffers;
}

fn int release_worker(void* arg) {
    ReleaseArgs* args = (ReleaseArgs*)arg;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        foreach (&buffer : args.buffers) {
            free_owned_span(args.device, buffer)!!;
        }
    };
    return 0;
}

<* Release independent allocations concurrently. *>
fn void concurrent_allocation_release_from_worker_threads() @test {
    gpu::Device device = make_thr_device();
    defer destroy_test_device(&device)!!;

    ReleaseArgs[RELEASE_THREADS] args;
    for (uint thread_index = 0; thread_index < RELEASE_THREADS; thread_index++) {
        args[thread_index].device = &device;
        for (uint i = 0; i < RELEASES_PER_THREAD; i++) {
            args[thread_index].buffers[i] = allocate_owned_span(
                device:       &device,
                size:         256,
                memory_class: gpu::MemoryClass.GPU_PRIVATE,
                access:       { .graphics, .compute, .transfer },
                debug_name:   "worker_release_buffer",
            )!!;
        }
    }

    Thread[RELEASE_THREADS] threads;
    for (uint i = 0; i < RELEASE_THREADS; i++) {
        threads[i].create(&release_worker, &args[i])!!;
    }
    foreach (&worker : threads) worker.join()!!;

    foreach (&thread_args : args) {
        foreach (&buffer : thread_args.buffers) {
            assert(!buffer.allocation.is_valid() && buffer.span.owner == 0,
                "worker release clears every owned allocation and span");
        }
    }
    vk::VkDeviceState* state = gpu::internal::device_slots[device.index].data.state;
    assert(vk::report_resource_leaks(state) == 0,
        "concurrent allocation release leaves no live resource slots");
}

struct AccelerationStructureChurnArgs {
    gpu::Device*                     device;
    gpu::AccelerationStructureDesc*  desc;
    uint                             iterations;
    bool                             failed;
}

fn int acceleration_structure_churn_worker(void* raw_args) {
    AccelerationStructureChurnArgs* args =
        (AccelerationStructureChurnArgs*)raw_args;
    @pool_init(&allocators::LIBC_ALLOCATOR, 64 * 1024) {
        for (uint i = 0; i < args.iterations; i++) {
            gpu::AccelerationStructureHandle? created =
                gpu::create_acceleration_structure(args.device, args.desc);
            if (catch created) {
                args.failed = true;
                return 1;
            }
            if (catch gpu::destroy_acceleration_structure(
                args.device,
                created,
            )) {
                args.failed = true;
                return 1;
            }
        }
    };
    return 0;
}

fn void acceleration_structure_lifecycle_churn_is_thread_safe() @test {
    gpu::Runtime runtime;
    gpu::Device device = create_ray_query_test_device(&runtime)!!;
    defer {
        destroy_test_device(&device)!!;
        runtime = {};
    }
    gpu::AccelerationStructureDesc desc = {
        .kind = gpu::AccelerationStructureKind.TOP_LEVEL,
        .max_instance_count = 1,
    };
    AccelerationStructureChurnArgs[THR_THREADS] args;
    Thread[THR_THREADS] workers;
    for (uint i = 0; i < THR_THREADS; i++) {
        args[i] = {
            .device = &device,
            .desc = &desc,
            .iterations = 8,
        };
        workers[i].create(&acceleration_structure_churn_worker, &args[i])!!;
    }
    foreach (i, &worker : workers) {
        assert(worker.join()!! == 0 && !args[i].failed,
            "distinct acceleration-structure lifecycle operations complete concurrently");
    }
}

struct AccelerationStructureAllocationRaceArgs {
    gpu::Device*       device;
    gpu::GpuAllocation allocation;
    Atomic{bool}*      start;
    fault              result;
    bool               succeeded;
}

fn int acceleration_structure_allocation_race_worker(void* raw_args) {
    AccelerationStructureAllocationRaceArgs* args =
        (AccelerationStructureAllocationRaceArgs*)raw_args;
    while (!args.start.load(AtomicOrdering.ACQUIRE)) thread::yield();
    if (catch free_fault = gpu::free_allocation(
        args.device,
        &args.allocation,
    )) {
        args.result = free_fault;
        return 0;
    }
    args.succeeded = true;
    return 0;
}

fn void placed_acceleration_structure_serializes_with_allocation_free() @test {
    gpu::Runtime runtime;
    gpu::Device device = create_ray_query_test_device(&runtime)!!;
    defer {
        destroy_test_device(&device)!!;
        runtime = {};
    }
    gpu::AccelerationStructureDesc desc = {
        .kind = gpu::AccelerationStructureKind.TOP_LEVEL,
        .max_instance_count = 1,
    };
    gpu::AccelerationStructureRequirements requirements =
        gpu::get_acceleration_structure_requirements(&device, &desc)!!;
    gpu::AllocationDesc allocation_desc = {
        .size = requirements.storage_size,
        .alignment = requirements.storage_alignment,
        .memory_class = gpu::MemoryClass.GPU_PRIVATE,
        .access = { .compute },
    };
    gpu::GpuAllocation allocation =
        gpu::allocate_memory(&device, &allocation_desc)!!;
    gpu::AccelerationStructureHandle placed =
        gpu::create_placed_acceleration_structure(
            &device,
            &desc,
            allocation,
            0,
        )!!;
    Atomic{bool} start;
    AccelerationStructureAllocationRaceArgs args = {
        .device = &device,
        .allocation = allocation,
        .start = &start,
    };
    Thread worker;
    worker.create(&acceleration_structure_allocation_race_worker, &args)!!;
    start.store(true, AtomicOrdering.RELEASE);
    gpu::destroy_acceleration_structure(&device, placed)!!;
    worker.join()!!;

    if (args.succeeded) {
        assert(!args.allocation.is_valid(),
            "allocation free observes placement release atomically");
    } else {
        assert(args.result == gpu::RESOURCE_IN_USE,
            "allocation free observes the live placement atomically");
        gpu::free_allocation(&device, &allocation)!!;
    }
}

module c3sl_histogram;

import gpu;
import std::io;
import c3sl, c3sl_test::histogram, c3sl_test::histogram_pass;

faultdef LOST_DEVICE, WRONG_RESULT;

<* Not a multiple of GROUP_SIZE, so the last workgroup is partly idle. *>
const uint COUNT = 10_000;

fn int main() {
    if (catch err = run()) {
        io::printfn("c3sl_histogram: FAIL (%s)", err);
        return 1;
    }
    io::printfn("c3sl_histogram: %d values in %d bins match the CPU", COUNT, histogram::BIN_COUNT);
    return 0;
}

fn uint value_at(uint index) => index * 2654435761u ^ (index >> 3);

fn void? run() {
    gpu::RuntimeDesc runtime_desc = { .enable_vulkan_validation = true };
    runtime_desc.application_name = "c3sl_histogram";
    gpu::Runtime runtime = gpu::create_runtime(&runtime_desc)!;
    defer (void)gpu::destroy_runtime(&runtime);
    gpu::AdapterList adapters = gpu::enumerate_adapters(&runtime);
    if (adapters.count == 0) return gpu::UNSUPPORTED_FEATURE~;
    gpu::Adapter adapter = adapters.get(0);
    gpu::Device device = gpu::create_device(&adapter)!;
    defer (void)gpu::destroy_device(&device);

    gpu::AllocationDesc values_desc = {
        .size         = COUNT * uint::size,
        .alignment    = 16,
        .memory_class = gpu::MemoryClass.CPU_WRITE,
        .access       = { .compute },
        .debug_name   = "values",
    };
    gpu::MappedGpuSpan values = gpu::allocate_mapped_memory(&device, &values_desc)!;
    gpu::GpuAllocation values_allocation = values.span.allocation();
    defer (void)gpu::free_allocation(&device, &values_allocation);

    gpu::AllocationDesc bins_desc = values_desc;
    bins_desc.size = histogram::BIN_COUNT * uint::size;
    bins_desc.memory_class = gpu::MemoryClass.CPU_READ;
    bins_desc.debug_name = "bins";
    gpu::MappedGpuSpan bins = gpu::allocate_mapped_memory(&device, &bins_desc)!;
    gpu::GpuAllocation bins_allocation = bins.span.allocation();
    defer (void)gpu::free_allocation(&device, &bins_allocation);

    uint[histogram::BIN_COUNT] expected;
    uint* value_data = (uint*)values.bytes.ptr;
    for (uint i = 0; i < COUNT; i++) {
        value_data[i] = value_at(i);
        expected[value_at(i) % histogram::BIN_COUNT]++;
    }
    gpu::flush_mapped_span(&device, values.span)!;
    uint* bin_data = (uint*)bins.bytes.ptr;
    for (uint i = 0; i < histogram::BIN_COUNT; i++) bin_data[i] = 0;
    gpu::flush_mapped_span(&device, bins.span)!;

    gpu::ShaderDesc shader_desc = {
        .spirv       = histogram_pass::COMPUTE_SPIRV[..],
        .entry_point = histogram_pass::COMPUTE,
    };
    gpu::ComputePipelineDesc pipe_desc = { .shader = shader_desc };
    gpu::PipelineHandle pipeline = gpu::create_compute_pipeline(&device, &pipe_desc)!;
    defer (void)gpu::destroy_pipeline(&device, pipeline);

    gpu::AllocationDesc root_desc = {
        .size         = HistogramRoot::size,
        .alignment    = HistogramRoot::alignment,
        .memory_class = gpu::MemoryClass.CPU_WRITE_GPU_LOCAL,
        .access       = { .compute },
        .debug_name   = "histogram_root",
    };
    gpu::MappedGpuSpan root = gpu::allocate_mapped_memory(&device, &root_desc)!;
    gpu::GpuAllocation root_allocation = root.span.allocation();
    defer (void)gpu::free_allocation(&device, &root_allocation);
    HistogramRoot* record = (HistogramRoot*)root.bytes.ptr;
    record.values = { (c3sl::GpuAddress)gpu::get_span_address(&device, values.span) };
    record.bins   = { (c3sl::GpuAddress)gpu::get_span_address(&device, bins.span) };
    record.count  = COUNT;
    gpu::flush_mapped_span(&device, root.span)!;

    dispatch(&device, pipeline, root)!;
    if (gpu::is_device_lost(&device)) return LOST_DEVICE~;
    gpu::invalidate_mapped_span(&device, bins.span)!;
    for (uint i = 0; i < histogram::BIN_COUNT; i++) {
        if (bin_data[i] != expected[i]) {
            io::printfn("bin %d: the GPU counted %d, the CPU %d", i, bin_data[i], expected[i]);
            return WRONG_RESULT~;
        }
    }
}

fn void? dispatch(gpu::Device* device, gpu::PipelineHandle pipeline, gpu::MappedGpuSpan root) {
    gpu::Queue queue = gpu::get_queue(device, gpu::QueueKind.COMPUTE);
    gpu::CommandAllocator allocator = gpu::create_command_allocator(device, queue)!;
    defer (void)gpu::destroy_command_allocator(&allocator);
    gpu::CommandList commands = gpu::begin_commands(&allocator)!;
    defer (void)gpu::discard_commands(&commands);
    gpu::cmd_bind_pipeline(&commands, pipeline)!;
    gpu::cmd_dispatch(
        commands: &commands,
        root:     root.address,
        groups:   { (COUNT + histogram::GROUP_SIZE - 1) / histogram::GROUP_SIZE, 1, 1 },
    )!;
    gpu::Barrier to_host = {
        .before = { .compute = true },
        .after  = { .host = true },
    };
    gpu::cmd_barrier(&commands, &to_host)!;
    gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)! };
    defer (void)gpu::discard_executable_commands(&lists[0]);
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::CompletionPoint completion = gpu::submit(queue, &submit)!;
    gpu::wait_completion(completion)!;
}

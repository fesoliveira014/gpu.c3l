module hello_gpu;

import gpu;
import std::io;
import c3sl, hello_gpu::doubler, hello_gpu::doubler_pass;

faultdef LOST_DEVICE, WRONG_RESULT;

const uint COUNT = 256;

fn int main() {
    if (catch err = run()) {
        io::printfn("hello_gpu: FAIL (%s)", err);
        return 1;
    }
    io::printn("hello_gpu: all 256 values doubled on the GPU");
    return 0;
}

fn void? run() {
    gpu::RuntimeDesc runtime_desc = { .enable_vulkan_validation = true };
    runtime_desc.application_name = "hello_gpu";
    gpu::Runtime runtime = gpu::create_runtime(&runtime_desc)!;
    defer (void)gpu::destroy_runtime(&runtime);
    gpu::AdapterList adapters = gpu::enumerate_adapters(&runtime);
    if (adapters.count == 0) return gpu::UNSUPPORTED_FEATURE~;
    gpu::Adapter adapter = adapters.get(0);
    gpu::Device device = gpu::create_device(&adapter)!;
    defer (void)gpu::destroy_device(&device);

    gpu::AllocationDesc input_desc = {
        .size         = COUNT * float::size,
        .alignment    = 16,
        .memory_class = gpu::MemoryClass.CPU_WRITE,
        .access       = { .compute },
        .debug_name   = "input",
    };
    gpu::AllocationDesc output_desc = input_desc;
    output_desc.memory_class = gpu::MemoryClass.CPU_READ;
    output_desc.debug_name = "output";

    gpu::MappedGpuSpan input =
        gpu::allocate_mapped_memory(&device, &input_desc)!;
    gpu::GpuAllocation input_allocation = input.span.allocation();
    defer (void)gpu::free_allocation(&device, &input_allocation);
    gpu::MappedGpuSpan output =
        gpu::allocate_mapped_memory(&device, &output_desc)!;
    gpu::GpuAllocation output_allocation = output.span.allocation();
    defer (void)gpu::free_allocation(&device, &output_allocation);

    float* in_data = (float*)input.bytes.ptr;
    for (uint i = 0; i < COUNT; i++) in_data[i] = (float)i;
    gpu::flush_mapped_span(&device, input.span)!;

    gpu::ShaderDesc shader_desc = {
        .spirv       = doubler_pass::COMPUTE_SPIRV[..],
        .entry_point = doubler_pass::COMPUTE,
        .reflection  = &doubler_pass::COMPUTE_REFLECTION,
    };

    gpu::ComputePipelineDesc pipe_desc = { .shader = shader_desc };
    gpu::PipelineHandle pipeline =
        gpu::create_compute_pipeline(&device, &pipe_desc)!;
    defer (void)gpu::destroy_pipeline(&device, pipeline);

    gpu::AllocationDesc root_desc = {
        .size         = DoublerRoot::size,
        .alignment    = DoublerRoot::alignment,
        .memory_class = gpu::MemoryClass.CPU_WRITE_GPU_LOCAL,
        .access       = { .compute },
        .debug_name   = "doubler_root",
    };
    gpu::MappedGpuSpan root =
        gpu::allocate_mapped_memory(&device, &root_desc)!;
    gpu::GpuAllocation root_allocation = root.span.allocation();
    defer (void)gpu::free_allocation(&device, &root_allocation);

    run_compute(
        device:      &device,
        pipeline:    pipeline,
        input_span:  input.span,
        output_span: output.span,
        root:        root,
    )!;
    if (gpu::is_device_lost(&device)) return LOST_DEVICE~;
    gpu::invalidate_mapped_span(&device, output.span)!;
    float* out_data = (float*)output.bytes.ptr;
    for (uint i = 0; i < COUNT; i++) {
        if (out_data[i] != (float)i * 2.0f) return WRONG_RESULT~;
    }
}

fn void? run_compute(
    gpu::Device* device,
    gpu::PipelineHandle pipeline,
    gpu::GpuSpan input_span,
    gpu::GpuSpan output_span,
    gpu::MappedGpuSpan root,
) {
    DoublerRoot* record = (DoublerRoot*)root.bytes.ptr;
    record.input  = { (c3sl::GpuAddress)gpu::get_span_address(device, input_span) };
    record.output = { (c3sl::GpuAddress)gpu::get_span_address(device, output_span) };
    record.count  = COUNT;
    gpu::flush_mapped_span(device, root.span)!;

    gpu::Queue queue = gpu::get_queue(device, gpu::QueueKind.COMPUTE);
    gpu::CommandAllocator allocator =
        gpu::create_command_allocator(device, queue)!;
    defer (void)gpu::destroy_command_allocator(&allocator);
    gpu::CommandList commands = gpu::begin_commands(&allocator)!;
    defer (void)gpu::discard_commands(&commands);
    gpu::cmd_bind_pipeline(&commands, pipeline)!;
    gpu::cmd_dispatch(
        commands: &commands,
        root:     root.address,
        groups:   { (COUNT + doubler::GROUP_SIZE - 1) / doubler::GROUP_SIZE, 1, 1 },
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

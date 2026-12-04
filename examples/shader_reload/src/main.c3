module shader_reload;

import gpu;
import gpu::util;
import c3sl, c3slc;
import std::io, std::io::file, std::thread, std::time, std::time::clock;
import shader_reload::scale, shader_reload::scale_pass;

const uint COUNT = 8;
const long POLL_MS = 100;

faultdef INVALID_ARGUMENTS;

<* The command line. The paths are relative to the working directory. *>
struct Options {
    String shader;
    String[3] search_dirs;
    double seconds;
    uint reload_limit;
}

<* The work of one program run: the device, the memory, and the live pipeline. *>
struct Scaler {
    gpu::util::DeviceContext context;
    gpu::MappedGpuSpan input;
    gpu::MappedGpuSpan output;
    gpu::MappedGpuSpan root;
    gpu::PipelineHandle pipeline;
}

fn int main(String[] args) {
    Options options = {
        .shader      = "shaders/scale.c3sl",
        .search_dirs = { "shaders", "../../gpu", "../../lib/c3sl/lib/c3sl.c3l" },
        .seconds     = 60,
    };
    if (catch parse_arguments(args[1..], &options)) {
        io::eprintn("usage: shader_reload [--seconds <n>] [--reloads <n>] [--c3sl <dir>]");
        return 2;
    }
    if (catch err = run(&options)) {
        io::eprintfn("shader_reload: %s", err);
        return 1;
    }
    return 0;
}

fn void? parse_arguments(String[] args, Options* options) {
    for (usz i = 0; i < args.len; i++) {
        if (i + 1 >= args.len) return INVALID_ARGUMENTS~;
        String value = args[++i];
        switch (args[i - 1]) {
            case "--seconds": options.seconds = value.to_double()!;
            case "--reloads": options.reload_limit = value.to_uint()!;
            case "--c3sl": options.search_dirs[2] = value;
            default: return INVALID_ARGUMENTS~;
        }
    }
}

<* Run the shader of the binding, then watch the shader file. Each time the
   file changes, compile it, make a new pipeline, and run it again. *>
fn void? run(Options* options) {
    Scaler scaler = create_scaler()!;
    defer destroy_scaler(&scaler);
    gpu::ShaderDesc built = {
        .spirv       = scale_pass::COMPUTE_SPIRV[..],
        .entry_point = scale_pass::COMPUTE,
        .debug_name  = "scale",
        .reflection  = &scale_pass::COMPUTE_REFLECTION,
    };
    gpu::ComputePipelineDesc pipeline_desc = { .shader = built };
    scaler.pipeline = gpu::create_compute_pipeline(&scaler.context.device, &pipeline_desc)!;
    run_and_print(&scaler, "built shader")!;
    io::printfn("watching %s for %.0f seconds", options.shader, options.seconds);

    Time stamp = file::last_modified(options.shader)!;
    Clock start = clock::now();
    uint reloads = 0;
    while (start.to_now().to_sec() < options.seconds) {
        if (options.reload_limit != 0 && reloads >= options.reload_limit) break;
        thread::sleep_ms(POLL_MS)!;
        Time? changed = file::last_modified(options.shader);
        if (catch changed) continue;
        if (changed == stamp) continue;
        stamp = changed;
        reloads++;
        if (catch err = reload(&scaler, options)) io::printfn("reload %d failed: %s", reloads, err);
    }
}

<* Compile the shader file and replace the pipeline. On any failure the old
   pipeline stays. *>
fn void? reload(Scaler* scaler, Options* options) {
    DString messages;
    messages.tinit();
    gpu::util::ShaderSource source = { .path = options.shader, .search_dirs = options.search_dirs[..] };
    c3slc::CompiledShaders? shaders = gpu::util::compile_shader_file(mem, &source, &messages);
    if (catch err = shaders) {
        io::eprint(messages.str_view());
        return err~;
    }
    defer c3slc::destroy_compiled_shaders(&shaders);
    gpu::ShaderDesc shader = gpu::util::reload_shader_desc(
        shaders:     &shaders,
        entry_point: scale_pass::COMPUTE,
        built:       &scale_pass::COMPUTE_REFLECTION,
        debug_name:  "scale",
    )!;
    gpu::ComputePipelineDesc pipeline_desc = { .shader = shader };
    gpu::PipelineHandle next = gpu::create_compute_pipeline(&scaler.context.device, &pipeline_desc)!;
    (void)gpu::destroy_pipeline(&scaler.context.device, scaler.pipeline);
    scaler.pipeline = next;
    run_and_print(scaler, "reloaded shader")!;
}

fn Scaler? create_scaler() {
    gpu::util::DeviceContextDesc desc = gpu::util::default_device_context_desc();
    desc.runtime.application_name = "shader_reload";
    desc.device.queues.required = { .compute };
    desc.command_queue = gpu::QueueKind.COMPUTE;
    Scaler scaler = { .context = gpu::util::create_device_context(&desc)! };
    gpu::Device* device = &scaler.context.device;
    gpu::AllocationDesc data_desc = {
        .size         = COUNT * float::size,
        .alignment    = 16,
        .memory_class = gpu::MemoryClass.CPU_WRITE,
        .access       = { .compute },
        .debug_name   = "input",
    };
    scaler.input = gpu::allocate_mapped_memory(device, &data_desc)!;
    data_desc.memory_class = gpu::MemoryClass.CPU_READ;
    data_desc.debug_name = "output";
    scaler.output = gpu::allocate_mapped_memory(device, &data_desc)!;
    gpu::AllocationDesc root_desc = {
        .size         = ScaleRoot::size,
        .alignment    = ScaleRoot::alignment,
        .memory_class = gpu::MemoryClass.CPU_WRITE_GPU_LOCAL,
        .access       = { .compute },
        .debug_name   = "scale_root",
    };
    scaler.root = gpu::allocate_mapped_memory(device, &root_desc)!;

    float* input = (float*)scaler.input.bytes.ptr;
    for (uint i = 0; i < COUNT; i++) input[i] = (float)i;
    gpu::flush_mapped_span(device, scaler.input.span)!;
    ScaleRoot* record = (ScaleRoot*)scaler.root.bytes.ptr;
    record.input  = { (c3sl::GpuAddress)gpu::get_span_address(device, scaler.input.span) };
    record.output = { (c3sl::GpuAddress)gpu::get_span_address(device, scaler.output.span) };
    record.count  = COUNT;
    gpu::flush_mapped_span(device, scaler.root.span)!;
    return scaler;
}

fn void destroy_scaler(Scaler* scaler) {
    gpu::Device* device = &scaler.context.device;
    if (scaler.pipeline.is_valid()) (void)gpu::destroy_pipeline(device, scaler.pipeline);
    gpu::MappedGpuSpan[3] spans = { scaler.root, scaler.output, scaler.input };
    foreach (span : spans) {
        gpu::GpuAllocation allocation = span.span.allocation();
        (void)gpu::free_allocation(device, &allocation);
    }
    (void)gpu::util::destroy_device_context(&scaler.context);
}

<* Run the live pipeline once and print the output values. *>
fn void? run_and_print(Scaler* scaler, String label) {
    gpu::CommandList commands = gpu::begin_commands(&scaler.context.command_allocator)!;
    defer (void)gpu::discard_commands(&commands);
    gpu::cmd_bind_pipeline(&commands, scaler.pipeline)!;
    gpu::cmd_dispatch(
        commands: &commands,
        root:     scaler.root.address,
        groups:   { (COUNT + scale::GROUP_SIZE - 1) / scale::GROUP_SIZE, 1, 1 },
    )!;
    gpu::Barrier to_host = { .before = { .compute = true }, .after = { .host = true } };
    gpu::cmd_barrier(&commands, &to_host)!;
    gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)! };
    defer (void)gpu::discard_executable_commands(&lists[0]);
    gpu::SubmitDesc submit = { .command_lists = lists[..] };
    gpu::wait_completion(gpu::submit(scaler.context.queue, &submit)!)!;

    gpu::invalidate_mapped_span(&scaler.context.device, scaler.output.span)!;
    float* output = (float*)scaler.output.bytes.ptr;
    io::printf("%s:", label);
    for (uint i = 0; i < COUNT; i++) io::printf(" %g", output[i]);
    io::printn();
}

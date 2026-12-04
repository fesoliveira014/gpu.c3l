module gpu_test;

import gpu;
import gpu::util;
import c3sl, c3slc;
import test_shader;

// The run-time compile of gpu::util (feature GPU_RUNTIME_COMPILE). It reads
// the c3sl shaders of test/shaders and the c3sl support library from disk.

const String RUNTIME_C3SL_LIBRARY = "../lib/c3sl/lib/c3sl.c3l";

fn c3slc::CompiledShaders compile_test_shader(String path, DString* messages) {
    String[3] dirs = { RUNTIME_C3SL_LIBRARY, "../gpu", "shaders" };
    gpu::util::ShaderSource source = { .path = path, .search_dirs = dirs[..] };
    return gpu::util::compile_shader_file(mem, &source, messages)!!;
}

fn void runtime_compile_gives_the_built_shader() @test {
    DString messages;
    messages.tinit();
    c3slc::CompiledShaders shaders = compile_test_shader("shaders/write_indices.c3sl", &messages);
    defer c3slc::destroy_compiled_shaders(&shaders);
    assert(messages.len() == 0, "%s", messages.str_view());
    gpu::ShaderDesc desc = gpu::util::reload_shader_desc(
        shaders:     &shaders,
        entry_point: write_indices::COMP,
        built:       &write_indices::COMP_REFLECTION,
    )!!;
    assert(desc.spirv == write_indices::COMP_SPIRV[..], "the run-time compile writes the SPIR-V of c3slc");
    assert(desc.entry_point.str_view() == write_indices::COMP.str_view());
    assert(desc.reflection.layout_hash == write_indices::COMP_REFLECTION.layout_hash);

    gpu::RuntimeDesc runtime_desc = {
        .enable_vulkan_validation = true,
        .application_name         = "gpu_runtime_compile_test",
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::ComputePipelineDesc pipeline_desc = { .shader = desc };
    gpu::PipelineHandle pipeline = gpu::create_compute_pipeline(&device, &pipeline_desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;
}

fn void runtime_compile_refuses_a_changed_layout_and_a_missing_entry_point() @test {
    DString messages;
    messages.tinit();
    c3slc::CompiledShaders shaders = compile_test_shader("shaders/write_indices.c3sl", &messages);
    defer c3slc::destroy_compiled_shaders(&shaders);
    c3sl::EntryReflection built = write_indices::COMP_REFLECTION;
    built.layout_hash ^= 1;
    assert(@catch(gpu::util::reload_shader_desc(&shaders, write_indices::COMP, &built))
        == gpu::util::LAYOUT_CHANGED, "a different layout hash faults LAYOUT_CHANGED");
    assert(@catch(gpu::util::reload_shader_desc(&shaders, "missing", null))
        == gpu::util::ENTRY_POINT_NOT_FOUND, "an unknown entry point faults ENTRY_POINT_NOT_FOUND");
    (void)gpu::util::reload_shader_desc(&shaders, write_indices::COMP, null)!!;
}

fn void runtime_compile_reports_the_compiler_messages() @test {
    DString messages;
    messages.tinit();
    String[1] dirs = { RUNTIME_C3SL_LIBRARY };
    gpu::util::ShaderSource source = { .path = "shaders/no_such_shader.c3sl", .search_dirs = dirs[..] };
    assert(@catch(gpu::util::compile_shader_file(mem, &source, &messages)) == c3slc::SOURCE_NOT_FOUND);
    assert(messages.str_view().contains("no file 'shaders/no_such_shader.c3sl'"), "%s", messages.str_view());
}

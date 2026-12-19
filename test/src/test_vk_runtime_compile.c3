module gpu_test;

import gpu;
import gpu::util;
import c3sl, c3slc;
import std::io::file, std::io::path;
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

<* Every field of `usage` as text, to compare a run-time compile with a binding. *>
fn String usage_line(c3sl::ResourceUsage usage) {
    return string::tformat(
        "%s %d.%d +%d %s|%s|%s @%d %s %d.%d a=%x %s %s ms=%s '%s' %s r=%x n=%d", usage.origin, usage.origin_set,
        usage.origin_binding, usage.push_offset, usage.pointer_path, usage.struct_name, usage.member_path,
        usage.offset, usage.kind, usage.set, usage.binding, (uint)usage.access, usage.dimension, usage.texel_kind,
        usage.multisampled, usage.format, usage.resolution, (char)usage.reach, usage.array_count);
}

fn c3sl::ResourceUsage* find_usage(c3sl::EntryReflection* reflection, String member_path, c3sl::UsageKind kind) {
    foreach (&usage : reflection.resources) {
        if (usage.member_path == member_path && usage.kind == kind) return usage;
    }
    return null;
}

<* A copy of shaders/heap_sample.c3sl with `from` replaced by `to`, in build/runtime_variants. The copy
   is the module `test_shader::<name>`, because the search directory `shaders` holds the original. *>
fn String write_heap_sample_variant(String name, String from, String to) {
    String text = (String)file::load(tmem, "shaders/heap_sample.c3sl")!!;
    assert(text.contains(from), "shaders/heap_sample.c3sl has no '%s'", from);
    text = text.treplace("module test_shader::heap_sample;", string::tformat("module test_shader::%s;", name));
    String dir = "build/runtime_variants";
    Path dir_path = path::tnew(dir)!!;
    if (!path::exists(dir_path)) path::mkdir(dir_path, recursive: true)!!;
    String variant = string::tformat("%s/%s.c3sl", dir, name);
    file::save(variant, text.treplace(from, to))!!;
    return variant;
}

fn void runtime_compile_gives_the_resources_of_the_binding() @test {
    DString messages;
    messages.tinit();
    c3slc::CompiledShaders sample = compile_test_shader("shaders/heap_sample.c3sl", &messages);
    defer c3slc::destroy_compiled_shaders(&sample);
    c3slc::CompiledShaders write = compile_test_shader("shaders/heap_write.c3sl", &messages);
    defer c3slc::destroy_compiled_shaders(&write);
    c3sl::EntryReflection*[2] built = { &heap_sample::COMP_REFLECTION, &heap_write::COMP_REFLECTION };
    c3sl::EntryReflection*[2] compiled = {
        &sample.entry(heap_sample::COMP.str_view()).reflection,
        &write.entry(heap_write::COMP.str_view()).reflection,
    };
    foreach (index, reflection : compiled) {
        assert(reflection.access_hash == built[index].access_hash, "the access hash differs from the binding");
        assert(reflection.layout_hash == built[index].layout_hash);
        assert(reflection.resources.len == built[index].resources.len);
        foreach (row, usage : reflection.resources) {
            String expected = usage_line(built[index].resources[row]);
            assert(usage_line(usage) == expected, "'%s' is not '%s'", usage_line(usage), expected);
        }
    }

    c3sl::ResourceUsage* texture = find_usage(compiled[0], "texture_index", TEXTURE);
    assert(texture != null && texture.access.sampled && texture.resolution == EXACT, "shader::sample_2d");
    assert(texture.origin == GPU_POINTER && texture.pointer_path == "root");
    assert(texture.struct_name == "gpu_test::SampleRoot" && texture.set == 0 && texture.binding == 0);
    c3sl::ResourceUsage* sampler = find_usage(compiled[0], "sampler_index", SAMPLER);
    assert(sampler != null && sampler.access.sampled && sampler.binding == 2, "the sampler of shader::sample_2d");
    c3sl::ResourceUsage* image = find_usage(compiled[1], "texture_index", STORAGE_IMAGE);
    assert(image != null && image.access.write && !image.access.read && image.binding == 1, "shader::store_storage");
}

fn void runtime_compile_reload_keeps_the_layout_and_gives_the_new_access() @test {
    String variant = write_heap_sample_variant(
        name: "heap_sample_load",
        from: "shader::sample_2d(root.texture_index, root.sampler_index, uv)",
        to:   "shader::load_storage(root.texture_index, (int[<2>])p)",
    );
    DString messages;
    messages.tinit();
    c3slc::CompiledShaders shaders = compile_test_shader(variant, &messages);
    defer c3slc::destroy_compiled_shaders(&shaders);
    gpu::ShaderDesc desc = gpu::util::reload_shader_desc(
        shaders:     &shaders,
        entry_point: heap_sample::COMP,
        built:       &heap_sample::COMP_REFLECTION,
    )!!;
    assert(desc.reflection.layout_hash == heap_sample::COMP_REFLECTION.layout_hash, "the layout is the same");
    assert(desc.reflection.access_hash != heap_sample::COMP_REFLECTION.access_hash, "the access changed");
    c3sl::ResourceUsage* image = find_usage(desc.reflection, "texture_index", STORAGE_IMAGE);
    assert(image != null && image.access.read && image.binding == 1, "the reload gives the new access");
    assert(find_usage(desc.reflection, "sampler_index", SAMPLER) == null, "the reload drops the old sampler");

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

fn void runtime_compile_with_strict_access_reports_the_diagnostics() @test {
    String variant = write_heap_sample_variant(
        name: "heap_sample_varying",
        from: "shader::sample_2d(root.texture_index,",
        to:   "shader::sample_2d((TextureIndex)(id.x + 1),",
    );
    String[3] dirs = { RUNTIME_C3SL_LIBRARY, "../gpu", "shaders" };
    gpu::util::ShaderSource source = { .path = variant, .search_dirs = dirs[..] };
    DString messages;
    messages.tinit();
    c3slc::CompiledShaders shaders = gpu::util::compile_shader_file(mem, &source, &messages)!!;
    c3slc::destroy_compiled_shaders(&shaders);
    assert(messages.len() == 0, "%s", messages.str_view());

    source.strict_access = true;
    assert(@catch(gpu::util::compile_shader_file(mem, &source, &messages)) == c3slc::SOURCE_ERRORS);
    String text = messages.str_view();
    assert(text.contains(variant) && text.contains("error:"), "%s", text);
    assert(text.contains("('--strict-access')") && text.contains("texture_heap"), "%s", text);
    assert(text.contains("@IndirectAccess"), "the note names the attribute: %s", text);
}

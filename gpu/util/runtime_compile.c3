module gpu::util @if($feat(GPU_RUNTIME_COMPILE));

import gpu;
import c3sl;
import c3slc;

faultdef ENTRY_POINT_NOT_FOUND, LAYOUT_CHANGED;

<* A c3sl shader file to compile while the program runs. Borrowed for the call.
   `search_dirs` must name the folders of every module that the file imports,
   directly or not: the c3sl support library (`c3sl.c3l`), the folder `gpu` of
   this library for `gpu::shader`, and the shared files of the program.
   `features` are the feature flags for `$feat`, as `c3slc -D` takes them. *>
struct ShaderSource {
    String path;
    String[] search_dirs;
    String[] features;
    bool debug_lines;
}

<* Compile a c3sl shader file in memory with the c3sl compiler. The result has
   one entry for each entry point, with its SPIR-V and its reflection data.
   Destroy it with c3slc::destroy_compiled_shaders.
   @param allocator : "Allocator for the result and for the work of the compiler."
   @param [&in] source : "The file, the search directories, and the feature flags."
   @param [&inout] messages : "Receives the compiler diagnostics, as c3slc writes them."
   @return "The entry points, or the fault of c3slc::compile_shaders." *>
fn c3slc::CompiledShaders? compile_shader_file(Allocator allocator, ShaderSource* source, DString* messages) {
    String[1] inputs = { source.path };
    c3slc::CompileOptions options = {
        .inputs      = inputs[..],
        .search_dirs = source.search_dirs,
        .features    = source.features,
        .debug_lines = source.debug_lines,
    };
    return c3slc::compile_shaders(allocator, &options, messages);
}

<* The shader description of the entry point `entry_point` of a run-time
   compile, for a new pipeline. The description borrows `shaders`: keep them
   until the pipeline is created. When `built` is not null, it is the
   <ENTRY>_REFLECTION constant of the binding that the program was built with,
   and the layout hash of the new entry point must be the same: a different
   hash means that a shared struct changed, so the program must be built again.
   @param [&in] shaders : "A result of compile_shader_file."
   @param entry_point : "The name of the entry point."
   @param built : "The reflection data that the program was built with, or null to skip the layout check."
   @param debug_name : "The debug name of the shader, or null."
   @return "The description; ENTRY_POINT_NOT_FOUND or LAYOUT_CHANGED." *>
fn gpu::ShaderDesc? reload_shader_desc(
    c3slc::CompiledShaders* shaders,
    ZString entry_point,
    c3sl::EntryReflection* built,
    ZString debug_name = null,
) {
    c3slc::CompiledEntry* entry = shaders.entry(entry_point.str_view());
    if (entry == null) return ENTRY_POINT_NOT_FOUND~;
    if (built != null && entry.reflection.layout_hash != built.layout_hash) return LAYOUT_CHANGED~;
    return {
        .spirv       = entry.spirv,
        .entry_point = entry.name,
        .debug_name  = debug_name,
        .reflection  = &entry.reflection,
    };
}

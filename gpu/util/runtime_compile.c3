module gpu::util @feat(GPU_RUNTIME_COMPILE);

import gpu;
import c3sl;
import c3slc;

faultdef ENTRY_POINT_NOT_FOUND, LAYOUT_CHANGED;

<* Borrowed for the call. `search_dirs` must reach every imported module: `c3sl.c3l`, the `gpu`
   folder of this library, and the program's shared files. `features` are `c3slc -D` flags.
   `debug_lines` is `c3slc -g`. `strict_access` is `c3slc --strict-access`: the compile fails when
   run-time data selects a resource that no `@IndirectAccess` accounts for. *>
struct ShaderSource {
    String path;
    String[] search_dirs;
    String[] features;
    bool debug_lines;
    bool strict_access;
}

<* Compile a c3sl shader file in memory. Destroy the result with c3slc::destroy_compiled_shaders.
   @param allocator : "Allocator for the result and for the work of the compiler."
   @param [&in] source : "The file, the search directories, and the feature flags."
   @param [&inout] messages : "Receives the compiler diagnostics, as c3slc writes them."
   @return "The entry points, or the fault of c3slc::compile_shaders." *>
fn c3slc::CompiledShaders? compile_shader_file(Allocator allocator, ShaderSource* source, DString* messages) {
    String[1] inputs = { source.path };
    c3slc::CompileOptions options = {
        .inputs        = inputs[..],
        .search_dirs   = source.search_dirs,
        .features      = source.features,
        .debug_lines   = source.debug_lines,
        .strict_access = source.strict_access,
    };
    return c3slc::compile_shaders(allocator, &options, messages);
}

<* The shader description of one entry point of a run-time compile. Its `spirv` and `reflection`
   borrow `shaders`: pipeline creation needs them only during the call, but a consumer that keeps the
   reflection data, such as `resources`, must copy it before it destroys `shaders`. A layout hash that
   differs from `built` means that a shared struct changed and the program must be built again. A
   reload that keeps the layout can still change `access_hash` and the reflected offsets.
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

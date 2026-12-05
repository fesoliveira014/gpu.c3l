module gpu_shaders;

import std::collections::list;
import std::io;
import std::io::path;
import std::sort;

alias StringList = List{String};

struct Options {
    String     shader_dir;
    String     spv_out;
    StringList includes;
}

fn void Options.init(&self) {
    self.includes.init(mem);
}

fn void Options.free(&self) {
    self.includes.free();
}

fn int run(String[] args, String argv0) {
    if (catch err = run_checked(args, argv0)) {
        if (err == USAGE_ERROR) print_usage();
        return 1;
    }
    return 0;
}

fn void? run_checked(String[] args, String argv0) => @pool() {
    Options options = parse_args(args)!;
    defer options.free();
    compile_shaders(&options, argv0)!;
}

<* Names of the files in `dir` matching `mask`, sorted by byte order. *>
fn StringList? list_files(Allocator allocator, String dir, String mask) {
    PathList? entries = path::ls(allocator, path::tnew(dir)!, no_dirs: true, mask: mask);
    if (catch err = entries) {
        io::eprintfn("error: cannot list '%s' (%s)", dir, err);
        return IO_ERROR~;
    }
    StringList names;
    names.init(allocator);
    foreach (entry : entries) names.push(((String)entry).copy(allocator));
    quicksort(&names, &compare_names);
    if (names.len() == 0) {
        io::eprintfn("error: no '%s' files in '%s'", mask, dir);
        return IO_ERROR~;
    }
    return names;
}

fn int compare_names(String a, String b) => a.compare_to(b);

fn Options? parse_args(String[] args) {
    Options options;
    options.init();
    defer catch options.free();
    usz i = 0;
    while (i < args.len) {
        String arg = args[i];
        switch (arg) {
            case "--shader-dir":
                options.shader_dir = flag_value(args, &i)!;
            case "--spv-out":
                options.spv_out = flag_value(args, &i)!;
            case "--include":
                options.includes.push(flag_value(args, &i)!);
            default:
                io::eprintfn("error: unknown argument '%s'", arg);
                return USAGE_ERROR~;
        }
        i++;
    }
    if (options.shader_dir.len == 0) {
        io::eprintn("error: --shader-dir is required");
        return USAGE_ERROR~;
    }
    return options;
}

fn String? flag_value(String[] args, usz* i) {
    if (*i + 1 >= args.len) {
        io::eprintfn("error: option '%s' expects a value", args[*i]);
        return USAGE_ERROR~;
    }
    (*i)++;
    return args[*i];
}

fn void print_usage() {
    io::eprintn("usage: gpu_shaders --shader-dir <dir> [--spv-out <dir>] [--include <dir>]...");
    io::eprintn("  --shader-dir every *.glsl in <dir> compiles to <spv-out>/<stem>.spv (default: next to the source)");
    io::eprintn("  --include    extra glslc include directory; the library include/shaders is found from the tool path");
}

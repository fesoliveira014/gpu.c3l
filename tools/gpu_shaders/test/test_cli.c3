module gpu_shaders;

import std::io::file;
import std::io::path;

const String TOOL_ARGV0 = "build/gpu_shaders";

macro void @expect_cli_fault(String[] args, fault expected) {
    fault err = @catch(run_checked(args, TOOL_ARGV0));
    assert(err == expected, "expected %s, got %s", expected, err);
}

fn void unknown_flag_usage_error() @test {
    @expect_cli_fault({ "--bogus", "x" }, USAGE_ERROR);
}

fn void positional_argument_usage_error() @test {
    @expect_cli_fault({ "--shader-dir", "shaders", "core.abi" }, USAGE_ERROR);
}

fn void flag_without_value_usage_error() @test {
    @expect_cli_fault({ "--shader-dir" }, USAGE_ERROR);
}

fn void no_input_usage_error() @test {
    @expect_cli_fault({}, USAGE_ERROR);
}

fn void spv_out_without_shader_dir_usage_error() @test {
    @expect_cli_fault({ "--spv-out", "build/tmp" }, USAGE_ERROR);
}

fn void compile_arguments_parse() @test {
    Options options = parse_args({ "--shader-dir", "shaders", "--include", "a", "--include", "b" })!!;
    defer options.free();
    assert(options.shader_dir == "shaders");
    assert(options.includes.len() == 2);
    assert(options.includes[1] == "b");
}

fn void list_files_is_sorted_and_filtered() @test {
    String dir = "build/tmp/list/shaders";
    path::mkdir(dir, recursive: true)!!;
    file::save(dir.tconcat("/beta.comp.glsl"), "x")!!;
    file::save(dir.tconcat("/alpha.comp.glsl"), "x")!!;
    file::save(dir.tconcat("/notes.txt"), "x")!!;
    StringList names = list_files(tmem, dir, "*.glsl")!!;
    assert(names.len() == 2, "expected 2 entries, got %d", names.len());
    assert(names[0] == "alpha.comp.glsl");
    assert(names[1] == "beta.comp.glsl");
}

fn void list_files_empty_directory_io_error() @test {
    path::mkdir("build/tmp/empty", recursive: true)!!;
    fault err = @catch(list_files(tmem, "build/tmp/empty", "*.glsl"));
    assert(err == IO_ERROR, "expected IO_ERROR, got %s", err);
}

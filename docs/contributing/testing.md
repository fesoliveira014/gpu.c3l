# Testing

[Documentation](../index.md) › Contributing › Testing

Tests are ordinary C3 programs and `@test` targets. Nothing parses source
text, generated docs, CI configuration, or benchmark output as a policy.

Layers:

1. compile real consumers of the public bundle and surface modules;
2. CPU tests for public contracts and shader ABI layout;
3. regenerate and check shipped ABI artifacts;
4. compile every GLSL and SPIR-V assembly fixture;
5. Vulkan tests with validation layers on.

## Toolchain

```sh
c3c --version                         # 0.8.6
git submodule update --init --recursive
python3 scripts/fetch_vma_libs.py     # VMA static libraries
python3 scripts/fetch_spvreflect_lib.py  # Windows only: spvreflect import library
```

Vulkan targets need a Vulkan 1.3 loader at run time (nothing links it), the VMA static library, SPIRV-Reflect,
and a driver meeting the [required profile](../features_and_limitations.md#required-device-profile).
Shader fixtures need `glslc` and `spirv-as`.

Headless Linux: select lavapipe and keep the Khronos validation layer
installed.

```sh
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
```

## Consumer and CPU checks

The getting-started program under `examples/getting_started` is the canonical
consumer. It imports only `gpu` and resolves the shipped bundle plus its
declared dependencies. Build `c3slc` and its shader, then build and run it
from a checkout named `gpu.c3l`:

```sh
c3c build c3slc --path lib/c3sl
python3 scripts/build_shaders.py
c3c build hello_gpu --path examples/getting_started
./examples/getting_started/build/hello_gpu
```

Release artifact shape (one packed, platform-neutral `gpu-v<version>.c3l`
with `manifest.json` at the zip root and no nested backend or native library),
and relative links in the packed consumer docs (a link to a file outside the
artifact, such as `examples/`, fails; use a GitHub URL instead):

```sh
python3 -B -m unittest scripts.test_package_release -v
python3 scripts/package_release.py --version 0.0.0-dev --output-dir dist
```

CI packs the artifact, unzips it into a throwaway consumer as `lib/gpu.c3l`
beside copies of the `vk`, `vma`, `spvreflect`, and `c3sl` submodules,
builds `gpu_shaders` from the unzipped tool and `c3slc` from the copy of
c3sl, compiles the getting-started shader with `c3slc`, and builds and runs
the program from `project.release.json` without touching the repository
checkout. Pull requests and manual runs upload the
artifact without publishing; a `v*` tag publishes it with `SHA256SUMS`.

CPU targets under `test/cpu` compile the public module against a stub backend
with no native libraries:

```sh
c3c test consumer_compile --path test/cpu
c3c test unit --path test/cpu
c3c test shader_abi --path test/cpu
```

`consumer_compile` imports `gpu` and every `gpu::surface::*` module from
consumer modules and compiles one file per operation set.

A call that terminates on a programming error is not exercised by the test
suites. Test the identity checks through the non-terminating lookups instead,
for example `assert(table.find(stale) == null)`. A test that aborts by
mistake can leave locks and device pins held, so read the first failure of a
run, not the ones that follow.

Argument rules are `@require` contracts and state rules are asserts, so a
violation panics instead of returning a fault. Test a rule through its
predicate (for example a `*_valid` function) rather than the public call, and
test the faults that remain through inputs that still return them. The
contract probe builds a consumer that violates one rule per case, at the
default level and at `-O1`, and checks that the process panics with the
contract message:

```sh
python3 -B -m unittest scripts.test_contract_probe -v
```

Compiler visibility and type checking define the public surface; there is no
symbol inventory.

## Shader ABI and shaders

```sh
c3c test unit --path tools/gpu_shaders
python3 -B -m unittest scripts.test_shader_headers
c3c build c3slc --path lib/c3sl
python3 scripts/build_shaders.py
```

`build_shaders.py` compiles the c3sl test and getting-started shaders with
`c3slc` and assembles the SPIR-V fixtures. `.spv` outputs and the bindings
that `c3slc` writes are git-ignored. The shader-visible records of
`gpu/gpu.c3i` and their GLSL twins in
`include/shaders/generated/shader_abi.glsl` are hand-written;
`scripts.test_shader_headers` checks that the two sides have the same
members. `tools/gpu_shaders` only compiles GLSL shaders with `glslc`.

## Link proof

The whitebox project under `test` compiles the library and backend directly
so tests can reach private seams:

```sh
c3c build smoke --path test
./test/build/smoke
```

No program links the Vulkan loader. CI checks that the smoke import table
names no `vulkan-1.dll` (Windows) or `libvulkan` (Linux), and runs
`loader_missing`, which makes the loader unfindable through
`vk::set_loader_library` and expects `BACKEND_LOADER_MISSING` from
`create_runtime` (exit 3 with `--missing-only`), then retries with the system
loader:

```sh
c3c build loader_missing --path test
./test/build/loader_missing --missing-only   # exit 3
./test/build/loader_missing                  # exit 0; needs an ICD
```

## Vulkan tests

Every `test` target in `test/project.json` runs in CI; the list here, the
project file, and the workflow change together.

```sh
c3c test vk_core --path test --test-show-output
c3c test vk_unified_layouts --path test --test-show-output
c3c test vk_wsi --path test --test-show-output
c3c test vk_optional_generated_work --path test --test-show-output
c3c test vk_runtime_compile --path test --test-show-output
c3c test vk_ray_tracing --path test --test-show-output
c3c test vk_sparse_texture --path test --test-show-output
c3c test vk_sparse_bind --path test --test-show-output
```

| Target | Covers |
|---|---|
| `vk_unified_layouts` | the `vk_core` sources built with `UNIFIED_LAYOUTS`: one image layout per texture, barriers and render passes through the unified path; texture initialization on a compatible queue with cross-queue waits, capability-gated on distinct graphics, compute and transfer families |
| `vk_sparse_texture` | sparse descriptor validation, flags, requirement translation, transaction rollback, cached queries, capability-gated image lifecycle |
| `vk_sparse_bind` | tile and tail geometry, unbind, allocation compatibility and overlap, allocation-failure rollback, timeline chaining, result mapping, retention and retirement, cross-thread lock boundaries, capability-gated bind/use/unbind with readback |
| `vk_core` | device selection, allocations, spans, textures, views, samplers, reflection and root ABI, pipelines and cache, command lifecycle, graphics/compute/transfer output, depth, threading, queues, submission and completion, timestamps, diagnostics, rollback |
| `vk_wsi` | swapchain configuration, simulated acquire/present/resize, ownership, result mapping and diagnostics; captures presentation lowering and executes valid ordinary-image transitions with real queue retirement, without a native window |
| `vk_optional_generated_work` | indirect and generated dispatch and draw, reservation and exhaustion, caller-owned spans, output when the driver supports it |
| `vk_runtime_compile` | the run-time compile of `gpu::util` with `GPU_RUNTIME_COMPILE` and the c3sl compiler library: the same SPIR-V, resource usages, and hashes as the binding, resource inference through the `gpu::shader` heap helpers, the layout check, a reload that keeps the layout and changes the access, pipeline creation, strict access, and the compiler messages |
| `vk_ray_tracing` | on a capable device: BLAS and TLAS builds, clone, SBT packing, direct and indirect trace, dynamic stack size, indirect build ranges. On an adapter without ray-tracing pipelines it fails with `UNSUPPORTED_FEATURE`; that is not a skip. |

Capability-gated tests query support in C3 and report an unavailable feature
explicitly. Some tests use private seams to observe transactional behavior;
those seams are not public interfaces.

Timestamp tests keep two contracts distinct: `cmd_resolve_timestamps` records
a device-side availability wait; `read_timestamps` requests no wait and
returns `DEVICE_BUSY` with unspecified output when values are not ready.
The library does not track per-slot reset or write history, so tests do not
assert diagnostics for it.

## Benchmarks

CI may build benchmark executables to catch compiler drift; it does not run
them. See [benchmarking](benchmarking.md).

## CI

`.github/workflows/ci.yml` runs Linux and Windows jobs with platform-specific
setup and then the same steps:

```text
consumer and surface compilation
CPU unit and shader ABI tests
c3slc build and shader tool tests
shader build
benchmark builds
smoke link and run, import-table check
missing Vulkan loader
vk_core, vk_wsi, vk_optional_generated_work, vk_runtime_compile, vk_ray_tracing
```

Linux also uploads `c3c docgen` output from the whitebox project as an
informational artifact.

## Full local sweep

```sh
c3c test consumer_compile --path test/cpu
c3c build command_wrapper_bench --path test/cpu -O1
c3c test unit --path test/cpu
c3c test shader_abi --path test/cpu
c3c test unit --path tools/gpu_shaders
python3 -B -m unittest scripts.test_contract_probe
python3 -B -m unittest scripts.test_shader_headers
c3c build c3slc --path lib/c3sl
python3 scripts/build_shaders.py
c3c build hello_gpu --path examples/getting_started
./examples/getting_started/build/hello_gpu
for target in resource_create_bench upload_throughput_bench command_path_baseline_bench lifecycle_bench pipeline_cache_bench async_overlap_bench; do
    c3c build "$target" --path test -O1
done
c3c build smoke --path test
./test/build/smoke
c3c build loader_missing --path test
./test/build/loader_missing
c3c test vk_core --path test --test-show-output
c3c test vk_unified_layouts --path test --test-show-output
c3c test vk_wsi --path test --test-show-output
c3c test vk_optional_generated_work --path test --test-show-output
c3c test vk_runtime_compile --path test --test-show-output
c3c test vk_ray_tracing --path test --test-show-output
c3c test vk_sparse_texture --path test --test-show-output
c3c test vk_sparse_bind --path test --test-show-output
git diff --check
```

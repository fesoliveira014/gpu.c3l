# Examples

Small headless programs that consume the library the way an application does.
Windowed programs live in the
[samples repository](https://github.com/fesoliveira014/gpu.c3l-samples).

| Directory | Target | Shows |
|---|---|---|
| `getting_started/` | `hello_gpu` | Manual runtime, device, memory, pipeline, root data, dispatch, readback. The program [getting started](../docs/getting_started.md) walks through. |
| `device_context/` | `device_context` | The same work through `gpu::util::DeviceContext`: one call for runtime, device, queue, and command allocator. |
| `shader_reload/` | `shader_reload` | The run-time compile: it watches `shaders/scale.c3sl`, and when the file changes it compiles it and replaces the pipeline with no restart. It needs the c3sl compiler library and the feature flag `GPU_RUNTIME_COMPILE` ([shaders and pipelines](../docs/api/shaders_and_pipelines.md#run-time-compile)). |

## Build from this checkout

Each example's `project.json` resolves `gpu` from the repository root and the
bindings and c3sl from `lib/`. Install the VMA static libraries, build
`c3slc`, and compile the shaders once, then build and run:

```sh
python3 scripts/fetch_vma_libs.py
c3c build c3slc --path lib/c3sl
python3 scripts/build_shaders.py
c3c run hello_gpu --path examples/getting_started
c3c run device_context --path examples/device_context
c3c build shader_reload --path examples/shader_reload
```

On a headless Linux machine set `VK_DRIVER_FILES` to the lavapipe ICD first.

Run `shader_reload` from its folder, so that it finds `shaders/scale.c3sl`,
the `gpu` folder, and the c3sl support library at `../../lib/c3sl/lib/c3sl.c3l`
(`--c3sl <dir>` names another folder). While it runs, change `* 2.0f` in the
shader file: it prints the new values. It stops after 60 seconds
(`--seconds <n>`).

## Build as a consumer

`getting_started/project.release.json` is the `project.json` an application
uses when `gpu`, `vk`, `vma` and `spvreflect` sit in `lib/` (submodules,
release artifacts, or the `gpu` artifact unzipped to `lib/gpu.c3l`) and a
clone of c3sl sits at `lib/c3sl`. Copy `src/`, `shaders/doubler.c3i`, and
`shaders/doubler.c3sl` next to it, build `c3slc` from `lib/c3sl`, compile the
shader into `shaders/generated`, then `c3c run hello_gpu`.
[Getting started](../docs/getting_started.md#install) lists the exact
commands.

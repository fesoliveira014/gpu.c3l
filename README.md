# gpu.c3l

[![ci](https://github.com/fesoliveira014/gpu.c3l/actions/workflows/ci.yml/badge.svg)](https://github.com/fesoliveira014/gpu.c3l/actions/workflows/ci.yml)

`gpu.c3l` is a GPU programming library for [C3](https://c3-lang.org/). It
provides a GPU-shaped public API over a private Vulkan 1.3 backend: strongly
typed handles, explicit memory and synchronization, root-pointer shader data,
and bindless texture and sampler heaps.

The library aims to make modern, explicit GPU programming practical without
exposing Vulkan objects or descriptor-set management. It does not provide a
render graph, resource streaming, hidden state transitions, implicit lifetime
management, or a compatibility descriptor path.

## Highlights

- one `gpu` module plus one surface module per window system;
- root pointers (`GpuAddress`) and bindless texture and sampler indices
  instead of descriptor sets;
- explicit memory classes, checked spans, mapping, and visibility;
- compute, graphics, mesh, and opt-in ray-tracing pipelines; indirect and
  generated work; sparse textures; timestamp queries; swapchains;
- caller-owned command allocators and completion points; no hidden waits;
- optional `gpu::util` device context and structured diagnostics, including
  Vulkan validation-layer messages; and
- `gpu::shader`, the conventions for c3sl shaders, which read the C3
  declarations of the program; and `gpu_shaders`, a tool that compiles GLSL
  shaders.

`TextureIndex`, `SamplerIndex`, `AccelerationStructureIndex`, and `GpuAddress`
are raw shader values, not ownership tokens. Applications must keep their
backing resources alive and explicitly order all reuse, transitions, and
destruction.

## Requirements and status

The current release targets **C3 0.8.6** and a Vulkan 1.3 implementation with
the required modern synchronization, dynamic-rendering, descriptor-indexing,
buffer-device-address, and dynamic-state features. Supported library targets
are `linux-x64` and `windows-x64`. SDL3 is used by the samples, not by the
library itself. Nothing links the Vulkan loader: a program built on the library
starts on a machine without Vulkan, and `create_runtime` reports
`BACKEND_LOADER_MISSING` so the program can say so.

This project is pre-1.0. See
[features and limitations](docs/features_and_limitations.md) before adopting
it for a platform or workload.

## Start here

- [Concepts](docs/concepts.md) — explicit GPU programming as this library
  exposes it, for readers who have not used Vulkan or D3D12.
- [Getting started](docs/getting_started.md) — run a minimal compute program,
  then build an SDL3 triangle.
- [Documentation](docs/index.md) — concepts, recipes, and API reference.
- [Public API](docs/api/index.md) — domain-oriented symbol reference.
- [Device context](docs/util/device_context.md) — headless or windowed setup
  with explicit application-controlled work and shutdown.
- [Sample applications](https://github.com/fesoliveira014/gpu.c3l-samples) —
  maintained end-to-end examples.

## Install

Download `gpu-v<version>.c3l` and the release artifacts of the three binding
packages (`vk`, `vma`, `spvreflect`) from their releases into `lib/`, taking
the `linux-x64` or `windows-x64` build of each binding that has natives. The
`gpu` artifact is platform-neutral and holds no native library. `SHA256SUMS` in
each release checksums its files. Clone
[c3sl](https://github.com/fesoliveira014/c3sl) into `lib/c3sl` at the commit
that `BUNDLE.json` in the `gpu` artifact records: its support library,
`c3sl.c3l`, is a dependency of `gpu`, and its compiler, `c3slc`, compiles the
shaders.

To build from a checkout instead, add the repository as a submodule at
`lib/gpu.c3l`, pinned to a release tag. The checkout brings its three binding
packages and c3sl. Git does not carry the VMA static libraries;
`fetch_vma_libs.py` downloads the `linux-x64` and `windows-x64` builds that
match the pinned `vma` binding:

```sh
git submodule add https://github.com/fesoliveira014/gpu.c3l lib/gpu.c3l
git -C lib/gpu.c3l checkout v0.6.1
git submodule update --init --recursive lib/gpu.c3l
git config -f .gitmodules submodule.lib/gpu.c3l.shallow true
python3 lib/gpu.c3l/scripts/fetch_vma_libs.py
```

The `gpu` artifact holds the library, the `gpu_shaders` tool, shader include
files, licenses, and consumer documentation. VMA is linked into every program
built on the library; ship `LICENSE.vulkan-memory-allocator.mit` with it.

[Getting started](docs/getting_started.md#install) shows the `project.json`
that resolves the five packages, the build of `c3slc`, and the shader build.

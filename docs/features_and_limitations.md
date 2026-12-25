# Features and limitations

[Documentation](index.md) › Features and limitations

What the library does, what it deliberately does not do, and the fixed
limits an application must design around.

## Features

- Vulkan 1.3 backend behind backend-neutral `gpu` types.
- Runtime and adapter discovery, semantic queue selection, and surfaces for
  Wayland, X11, and Win32.
- VMA-backed allocations, checked subspans, stable GPU addresses, host
  mapping with explicit flush and invalidate, and memory statistics.
- 2D and 3D textures, multisample attachments, sparse color textures,
  bindless 2D, 3D, and sampled cube views, interned samplers, and
  block-compressed BC1, BC3, BC4, BC5, BC6H, and BC7 sampled textures.
- Compute and graphics pipelines from SPIR-V, with deduplication and
  driver pipeline-cache import and export.
- Command allocators with fixed reusable units; transfer, compute, dynamic
  rendering, direct, indirect, and generated work; barriers, timestamps,
  and debug labels.
- Timeline-based completion points, cross-queue waits, swapchain acquire
  and present, and explicit resize recovery.
- HDR10 and scRGB presentation where the surface offers it, with HDR metadata.
- Optional Vulkan validation, structured diagnostics, object naming,
  and leak reporting.
- c3sl shaders that read the C3 declarations of the program, and GLSL
  twins of the library records for GLSL shaders.
- Opt-in ray queries: triangle and AABB BLAS, TLAS instances, in-place
  updates, device clones, compaction, GPU-written build ranges, and a bindless
  TLAS heap.
- Opt-in ray-tracing pipelines: all six shader roles, triangle and
  procedural hit groups, caller-owned SBTs, direct and indirect traces, and
  per-group stack queries with optional dynamic stack sizing.

## Not provided

- Public Vulkan types or handles.
- Descriptor sets, push descriptors, or binding layouts.
- A render graph, frame allocator, upload ring, readback queue, residency
  manager, or streamer.
- Hidden texture-state tracking, barriers, queue ownership transfers, waits,
  deferred destruction, or memory relocation.
- Render-pass or framebuffer objects; rendering is dynamic.
- A compatibility path for Vulkan versions below 1.3.
- Package-registry distribution; consumers vendor the library.
- Ray-tracing pipeline libraries, capture replay, deferred creation,
  automatic stack sizing, or batched dispatch.
- Acceleration-structure serialization, host builds, or updates into a
  different destination.

## Required device profile

Vulkan 1.3 with synchronization2, dynamic rendering, timeline semaphores,
buffer device address, descriptor indexing, extended dynamic state, zero
initialization of workgroup memory (`shaderZeroInitializeWorkgroupMemory`, which
Vulkan 1.3 requires of every device), 64-bit shader integers, and the dynamic
raster and color state used by `GraphicsState`
(`VK_EXT_extended_dynamic_state3`). An adapter that
lacks any of these fails `create_device` with `UNSUPPORTED_FEATURE`, and
`DeviceSupport.unmet_requirement` names what is missing.

Presentation needs `VK_KHR_swapchain`. `VK_EXT_swapchain_maintenance1`, or its
KHR name, is used where the driver has it.

Optional capabilities are reported in `DeviceCaps`: asynchronous compute,
indirect-count draws, generated work, line and point topology, line polygon
mode, clip distance, sparse textures, anisotropy, timestamps, and workload
limits. Which storage formats a shader may read is reported per format by
`get_texture_format_support`. Ray queries and
ray-tracing pipelines are requested in `DeviceDesc` and also need a nonzero
`RuntimeDesc.acceleration_structure_heap_capacity`. Mesh shaders are
requested with `DeviceDesc.enable_mesh_shaders` and reported in
`DeviceCaps.mesh_shaders`. A request the adapter cannot satisfy fails
atomically.
`RuntimeDesc.acceleration_structure_heap_capacity`. A request the adapter
cannot satisfy fails atomically. `DeviceDesc.unified_layouts` keeps every
texture in one layout and is satisfiable everywhere;
`DeviceCaps.unified_layouts_optimal` says whether the driver makes that
layout free.

Indirect acceleration-structure builds are reported separately by
`AccelerationStructureCaps.indirect_build`. The recording path is covered
by CPU tests but has not run on hardware that reports the capability.

## Ownership and ordering rules

- `GpuAddress`, `TextureIndex`, `SamplerIndex`, and
  `AccelerationStructureIndex` are raw shader values with no owner. Keep the
  allocation, view, or device alive until every use completes.
- A `TextureView` or `AccelerationStructureView` owns a heap slot. Destroying
  it recycles the slot immediately. Sampler indices last until the device
  is destroyed.
- Allocations are never moved. An address is valid until `free_allocation`.
- A `CompletionPoint` orders work. It does not keep anything alive.
- Commands do not retain application resources.
  Keep resources alive and unmodified as required through their last GPU use.
- Creation is transactional; destruction never waits and may return
  `RESOURCE_IN_USE`, or `DEVICE_BUSY` for a device whose submitted work is
  still running.
- A zero, stale, foreign, or consumed handle terminates the process; it is a
  programming error, not a fault.
- A lost device keeps accepting calls without GPU effect; `is_device_lost`
  reports the loss.
- Texture layout history is application state. Each transition names the
  exact prior state.
- Timestamp slot reset, write, and read history is application state.
  Values from different native queues are not calibrated.
- A recording `CommandList` and its aliases are confined to the recording
  thread. Submit, present, and sparse-bind operations on the same native queue
  require application synchronization, including when queue roles alias.
  Completion polling and waiting are thread-safe. See
  [Threading](architecture.md#threading) for the complete contract.

## Resource limits

- Textures are 2D or 3D. A cube view covers six layers of a
  cube-compatible 2D texture and is sampled only. No 1D, array, or
  cube-array views, and no format reinterpretation.
- Multisample textures are 2D attachments with one mip. They may also be
  sampled, one sample at a time, with `texelFetch` through the multisample
  heap aliases; they are not storage images and are not copied. Colour
  attachments resolve into single-sample targets, and depth attachments
  resolve with `SAMPLE_ZERO`, plus `MIN` and `MAX` where
  `DeviceCaps.depth_resolve_modes` reports them. Sampled support is per
  adapter and can be narrower than attachment support: ask
  `supports_texture_desc`.
- Depth-stencil formats are `D32_FLOAT`, `D24_UNORM_S8_UINT`,
  `D32_FLOAT_S8_UINT`, and `S8_UINT` where the device reports them. The two
  aspects of a combined texture share one layout and transition together;
  a copy or sampled view of a combined texture selects one aspect.
- Block-compressed textures are sampled-only, single-sampled 2D images.
  They are not storage images, attachments, or sparse textures, and the
  library never encodes, decodes, or generates mips.
- Sparse textures are single-layer, single-sample color 2D or 3D images.
- A texture is either sampled or storage within one layout interval, except
  under `DeviceDesc.unified_layouts`.
- `GraphicsState` has no default. Set a complete state before drawing.
- The only shared matrix type is `Mat4f` (`mat4`); arrays are fixed-length.
- One BLAS holds only triangles or only AABBs.

## Capacities

| Resource | Default | Maximum |
|---|---:|---:|
| texture heap | 4,096 | 65,536 |
| sampler heap | 256 | 65,536 |
| acceleration-structure heap | 0 (opt-in) | device descriptor limit |
| live textures | 1,024 | 65,536 |
| live allocations | 4,096 | 65,536 |
| live acceleration structures | — | 4,096 |
| live pipelines | 256 | configurable |
| swapchains | — | 8 |
| color attachments | — | min(8, device limit) |
| command allocators per device | — | 256 |
| command units per allocator | 32 | 4,096 |
| generated-work reservations per allocator | — | 64 × command units |

Exhaustion returns `DESCRIPTOR_HEAP_FULL`, `SLOT_TABLE_FULL`, or
`COMMAND_ALLOCATOR_CAPACITY_EXCEEDED`. Nothing is silently clamped.
`get_memory_stats` reports the texture, allocation and acceleration-structure
capacities.

## Validation and callbacks

The library protects handle identity, host translation, and its own lifecycle.
Applications own GPU usage, ordering, resource lifetimes, and sparse residency.
Enable Vulkan validation explicitly for development diagnostics; neither the
library nor the layer proves the validity of data reached through a `GpuAddress`.

Debug callbacks are synchronous, may run on any thread, and must not call
back into the library. Message pointers are valid only during the call.

## Known environment behavior

| Symptom | Cause | Action |
|---|---|---|
| `create_runtime` returns `BACKEND_LOADER_MISSING` | No Vulkan loader installed (a PC without a GPU driver, a VM, Windows Sandbox) | Install a Vulkan 1.3 driver; tell the user so. |
| `create_runtime` returns `UNSUPPORTED_FEATURE` with Vulkan validation on | Khronos validation layers not installed | Install them or set `enable_vulkan_validation = false`. |
| No Vulkan driver in an elevated Windows shell | Elevated processes ignore loader environment variables | Register the ICD in the system registry. |
| Color clears show as `vkCmdClearAttachments` with two rectangles | Mesa's Intel driver sometimes loses its fast clear, so the library clears each half there | Expected. It costs about 1 % of a frame. |
| Pipeline cache blob is a few bytes on lavapipe | The software driver does not persist shaders | Expected. Measure on the production driver. |
| Multithreaded recording does not scale with Vulkan validation on | The validation layer serializes commands | Benchmark with the layer off. |
| FIFO does not throttle under Xvfb | No real vblank | Do not use Xvfb for pacing measurements. |
| Generated GLSL field fails to compile | The name is a GLSL keyword | Rename the schema field. |
| `SHADER_INVALID` from a root push block | The block does not start with the header, or exceeds 128 bytes | Declare the address fields first; payload members from `layout(offset = 16)`. |

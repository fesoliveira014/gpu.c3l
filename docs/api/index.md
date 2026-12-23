# Public API

[Documentation](../index.md) › Public API

The public module is `gpu`. Surface creation is in `gpu::surface::wayland`,
`gpu::surface::x11`, and `gpu::surface::win32`. Optional setup helpers are in
[`gpu::util`](../util/index.md). Everything under
`gpu::internal` is private.

Each domain page walks through setup and use of its objects, then lists
contracts. The [symbol map](#symbol-map) at the bottom of this page assigns
every exported name to one domain.

## Conventions

**Handles.** Strongly typed values carrying a device identity and a
generation. Zero is the invalid sentinel (`*_INVALID` constants).
`is_valid` checks shape only; it does not prove the owner is live.
Equality compares identity.

**Optionals.** Every fallible call returns `T?` or `void?` with a fault
from the set below. Use `!` to propagate, `if (catch err = ...)` to handle.

```c3
gpu::Device device = gpu::create_device(&adapter)!;

gpu::AcquiredImage? image = gpu::acquire_next_image(&device, swapchain);
if (catch err = image) {
    if (err == gpu::WAIT_TIMEOUT) return;
    return err~;
}
```

**Descriptors.** Passed by pointer and borrowed for the call. Zero fields
select documented defaults. Some calls accept `null` for an all-default
descriptor.

**Failure.** Creation publishes nothing on failure. Destruction leaves the
handle valid on `RESOURCE_IN_USE` or `DEVICE_BUSY`. Destroying, freeing,
discarding or releasing the zero handle is a no-op. One-shot tokens
(`CommandList`, `ExecutableCommandList`, `SwapchainReadiness`,
`AcquiredImage`) are consumed only by the documented successful call.

**Programming errors terminate.** The process terminates when a call
receives a handle or token that is zero (where zero does not mean "none"),
stale, malformed, from another device or runtime, or already consumed; a null
object pointer; or two handles that do not belong together. The panic message
names the handle type, for example `gpu: stale TextureHandle`, and the
backtrace that follows shows the call. These checks are not compiled out;
builds that turn panic messages off terminate without printing them.

**Contracts.** The rules for an argument value are `@require` lines in the
function's docstring, and rules about object state are documented beside the
call. A violation is a programming error, not a fault: it never returns an
optional. Contracts are checked in builds at `-O0`, `-O1` or `--safe=yes`; the
panic message names the rule and points at the application's call. They are not
checked at `-O2` and above, `-Os`, `-Oz` or `--safe=no`, where a violation is
undefined behaviour. Develop with safety on. Contracts reference the public
limit constants and `get_device_caps` fields, so an application can test a
value before the call. Handle and token checks above are separate and always
terminate.

**Device loss.** Calls on a lost device keep succeeding without GPU effect:
submissions complete immediately, waits return, and presentation consumes
images. Results the GPU would have produced are undefined. Check
`is_device_lost` once per frame and before trusting a readback, then tear the
device down in the normal order. See
[device loss](runtime_and_devices.md#device-loss).

The optional [device context utility](../util/device_context.md#shutdown)
groups these lifecycle calls with best-effort cleanup: teardown reports faults
and clears the context, so it cannot be retried.

**Concurrency.** The [threading table](../architecture.md#threading) defines
external synchronization, thread-safe operations, and recording confinement.
Submit, present, and sparse bind share a host synchronization boundary on the
same native queue, including aliased roles. Completion polling and waiting are
thread-safe.

**GPU validity.** Applications own valid GPU usage, ordering, and resource
lifetimes. Enable Vulkan validation explicitly for development diagnostics.

## Faults

| Fault | Meaning | Retry |
|---|---|---|
| `UNSUPPORTED_BACKEND` | No Vulkan 1.3 driver or backend creation failed | no |
| `BACKEND_LOADER_MISSING` | `create_runtime` found no Vulkan loader on the machine | no; tell the user to install a Vulkan 1.3 driver |
| `UNSUPPORTED_FEATURE` | Capability, layer, format, or capacity unavailable | no |
| `INVALID_RESOURCE_STATE` | Incompatible state, invalid color clear or misaligned resolved buffer offset in a texture copy | Check ordering, the clear queue, texture, color and range, and the copy offset against both four bytes and the texel block size |
| `OUT_OF_HOST_MEMORY`, `OUT_OF_DEVICE_MEMORY` | Allocation failed | release memory |
| `DEVICE_BUSY` | GPU work the call depends on has not finished | wait on an older completion point, retry |
| `RESOURCE_IN_USE` | A live child or backend operation blocks destruction | release child or establish completion, retry |
| `SLOT_TABLE_FULL` | Fixed public table full | destroy something |
| `DESCRIPTOR_HEAP_FULL` | No free heap slot | destroy a view |
| `COMMAND_ALLOCATOR_CAPACITY_EXCEEDED` | Fixed per-allocator bookkeeping exhausted, or every command unit is held by unsubmitted lists | submit or discard a held list, or use a larger allocator |
| `GENERATED_SCRATCH_EXHAUSTED` | Reservation too small for the generated call | larger reservation |
| `PIPELINE_CREATE_FAILED` | Driver rejected the pipeline | no |
| `SHADER_INVALID` | SPIR-V or ABI mismatch | fix shader |
| `SURFACE_LOST` | Native surface gone | recreate surface |
| `SWAPCHAIN_OUT_OF_DATE` | Surface changed | resize |
| `COMMAND_RECORDING_ERROR` | Token phase or command misuse | fix order |
| `WAIT_TIMEOUT` | Bounded wait elapsed; nothing consumed | retry |
| `BACKEND_ERROR` | Unclassified backend failure | no |

Host safety, command phase, and lifecycle are checked and reported as
faults; handle identity is checked and terminates. Recording also reports actual capacity, capability,
and native failures; it does not diagnose all GPU misuse. Acceleration-structure
construction history and update compatibility are application preconditions;
see [AS ordering](synchronization_and_submission.md#global-barriers).

## Symbol map

### [Device context utilities](../util/device_context.md)

Module: `gpu::util`.

Types: `SurfaceFactory`, `AdapterSelector`, `DeviceContextDesc`, `DeviceContext`.

Functions: `default_device_context_desc`, `create_device_context`,
`destroy_device_context`.

### [Runtime and devices](runtime_and_devices.md)

Types: `Vec2f`, `Vec4f`, `Vec4u`, `Device`, `Runtime`, `RuntimeDesc`,
`Adapter`, `AdapterList`, `AdapterClass`,
`AdapterMemoryInfo`, `AdapterQueueInfo`, `AdapterLimits`, `AdapterInfo`,
`BackendVersion`, `AdapterDiagnostics`, `Surface`, `QueueKind`, `QueueRoles`,
`Queue`, `QueueInfo`, `QueueRequest`, `DeviceDesc`, `DeviceSupport`,
`DeviceCaps`, `DepthResolveSupport`, `TimestampCaps`, `SparseTextureCaps`,
`MeshShaderCaps`,
`AccelerationStructureCaps`, `RayQueryCaps`, `RayTracingPipelineCaps`.

[`AdapterLimits.max_buffer_size` and `DeviceCaps.max_buffer_size`](runtime_and_devices.md)
give the maximum byte count for one buffer.

Constants: `DEVICE_INVALID`, `RUNTIME_INVALID`, `ADAPTER_INVALID`,
`SURFACE_INVALID`, `QUEUE_INVALID`.

Methods: `Device.is_valid`, `Runtime.is_valid`, `Adapter.is_valid`,
`Surface.is_valid`, `Queue.is_valid`, `Queue.equals`, `AdapterList.get`.

Functions: `create_runtime`,
`destroy_runtime`, `enumerate_adapters`, `get_adapter_info`,
`get_adapter_diagnostics`, `supports_presentation`, `supports_device_desc`,
`create_device`, `destroy_device`, `is_device_lost`, `get_device_caps`,
`get_queue`, `get_queue_info`.

### [Memory and resources](memory_and_resources.md)

Types: `GpuAllocation`, `GpuSpan`, `MappedGpuSpan`, `GpuAddress`,
`MemoryClass`, `AllocationDesc`, `AllocationInfo`, `MemoryHeapBudget`,
`MemoryStats`, `TextureCompatibility`, `Format`, `TextureAspect`, `SampleCount`, `Filter`,
`AddressMode`, `TextureUsage`, `TextureFormatFeatures`,
`TextureSampleCountSupport`, `TextureFormatSupport`, `TextureRequirements`,
`SparseTextureAspect`, `SparseTextureAspectRequirements`,
`SparseTextureRequirements`, `SparseTextureTileBind`,
`SparseTextureOpaqueBind`, `SparseTextureBindDesc`, `DedicatedTexture`,
`TextureHandle`, `TextureDesc`, `TextureViewDesc`, `TextureView`,
`TextureViewCreateDesc`, `TextureIndexRange`, `TextureIndex`, `SamplerIndex`,
`SamplerDesc`,
`AccelerationStructureHandle`, `AccelerationStructureView`,
`AccelerationStructureIndex`, `AccelerationStructureKind`,
`AccelerationStructureGeometryKind`, `AccelerationStructureIndexType`,
`AccelerationStructureBuildFlags`, `AccelerationStructureGeometryFlags`,
`AccelerationStructureInstanceFlags`,
`AccelerationStructureTriangleGeometryDesc`,
`AccelerationStructureAabbGeometryDesc`, `AccelerationStructureGeometryDesc`,
`AccelerationStructureDesc`, `AccelerationStructureRequirements`,
`AccelerationStructureInstance`, `AccelerationStructureInstanceDesc`,
`DedicatedAccelerationStructure`.

Constants: `GPU_ALLOCATION_INVALID`, `TEXTURE_HANDLE_INVALID`,
`TEXTURE_VIEW_INVALID`, `TEXTURE_INDEX_INVALID`, `SAMPLER_INDEX_INVALID`,
`ACCELERATION_STRUCTURE_HANDLE_INVALID`,
`ACCELERATION_STRUCTURE_VIEW_INVALID`,
`ACCELERATION_STRUCTURE_INDEX_INVALID`, `MAX_MEMORY_HEAPS`,
`DEFAULT_TEXTURE_CAPACITY`, `MAX_SPARSE_TEXTURE_ASPECTS`,
`MAX_SPARSE_TILE_BINDS`, `MAX_SPARSE_OPAQUE_BINDS`, `MAX_SPARSE_BIND_WAITS`,
`DEFAULT_TEXTURE_HEAP_CAPACITY`, `DEFAULT_SAMPLER_HEAP_CAPACITY`,
`MAX_SHADER_HEAP_CAPACITY`.

Methods: `GpuAllocation.is_valid`, `GpuAllocation.equals`,
`TextureHandle.is_valid`, `TextureHandle.equals`, `TextureView.is_valid`,
`TextureView.equals`, `TextureIndex.is_valid`, `SamplerIndex.is_valid`,
`AccelerationStructureHandle.is_valid`,
`AccelerationStructureHandle.equals`, `AccelerationStructureView.is_valid`,
`AccelerationStructureView.equals`, `AccelerationStructureIndex.is_valid`,
`GpuSpan.unchecked_subspan`, `GpuSpan.subspan`, `GpuSpan.allocation`,
`MappedGpuSpan.subspan`, `TextureCompatibility.is_valid`.

Functions: `allocate_memory`, `allocate_mapped_memory`, `free_allocation`,
`get_allocation_info`, `get_allocation_span`, `get_span_mapping`,
`get_span_address`, `flush_mapped_span`, `invalidate_mapped_span`,
`mapped_gpu_span`,
`get_memory_stats`, `build_memory_report`, `texture_mip_dimension`,
`texture_mip_bytes`, `texture_mip_aspect_bytes`, `get_texture_format_support`,
`supports_texture_desc`, `get_texture_requirements`, `create_texture`,
`create_placed_texture`, `create_dedicated_texture`, `create_sparse_texture`,
`get_sparse_texture_requirements`, `bind_sparse_texture_memory`,
`destroy_texture`, `create_texture_view`, `create_texture_views`,
`create_texture_view_at`, `update_texture_view`, `destroy_texture_view`,
`reserve_texture_indices`, `release_texture_indices`, `intern_sampler`,
`get_acceleration_structure_requirements`, `create_acceleration_structure`,
`create_placed_acceleration_structure`,
`create_dedicated_acceleration_structure`, `destroy_acceleration_structure`,
`get_acceleration_structure_address`, `make_acceleration_structure_instance`,
`create_acceleration_structure_view`, `destroy_acceleration_structure_view`.

### [Shaders and pipelines](shaders_and_pipelines.md)

Types: `RootPush`, `GraphicsRootPush`, `ComputePush`, `GraphicsPush`,
`GeneratedDrawRecord`, `GeneratedDrawIndexedRecord`, `GeneratedDispatchRecord`,
`PipelineHandle`,
`PrimitiveTopology`, `CompareOp`, `StencilOp`, `StencilFaceState`,
`StencilState`, `CullMode`, `FrontFace`, `PolygonMode`,
`BlendFactor`, `BlendOp`, `ColorWriteMask`, `ShaderDesc`, `DepthState`,
`BlendState`, `ColorTargetState`, `ColorState`, `DynamicRasterState`,
`ComputePipelineDesc`, `GraphicsPipelineDesc`, `MeshPipelineDesc`,
`DrawMeshTasksIndirectCommand`, `RayTracingHitGroupKind`,
`RayTracingGroupShader`, `RayTracingHitGroupDesc`, `RayTracingPipelineDesc`,
`RayTracingShaderGroupRange`, `RayTracingPipelineInfo`,
`RayTracingShaderBindingTableRegion`, `RayTracingShaderBindingTable`.

Constants: `PIPELINE_HANDLE_INVALID`, `COLOR_WRITE_ALL`, `STENCIL_MASK_ALL`, `MAX_PIPELINES`,
`MAX_COLOR_ATTACHMENTS`, `MAX_SHADER_ENTRY_POINT_BYTES`.

Methods: `PipelineHandle.is_valid`, `PipelineHandle.equals`.

Functions: `color_blend_disabled`, `alpha_blend`,
`premultiplied_alpha_blend`, `additive_blend`, `uniform_color_state`,
`create_compute_pipeline`, `create_graphics_pipeline`,
`create_ray_tracing_pipeline`, `get_ray_tracing_pipeline_info`,
`get_ray_tracing_shader_group_handles`,
`get_ray_tracing_shader_group_stack_size`, `destroy_pipeline`,
`get_pipeline_cache_size`, `get_pipeline_cache_data`.

Run-time compile, module `gpu::util` with the feature `GPU_RUNTIME_COMPILE`:
type `ShaderSource`; faults `ENTRY_POINT_NOT_FOUND`, `LAYOUT_CHANGED`;
functions `compile_shader_file`, `reload_shader_desc`.

### [Commands and rendering](commands_and_rendering.md)

Types: `CommandAllocatorHandle`, `CommandAllocator`, `CommandAllocatorDesc`,
`CommandList`, `ExecutableCommandList`, `GeneratedWorkKind`,
`GeneratedWorkReservationDesc`, `Vec3u`, `Viewport`, `ScissorRect`,
`GraphicsState`, `DrawIndirectCommand`, `DrawIndexedIndirectCommand`,
`DispatchIndirectCommand`, `TraceRaysIndirectCommand`,
`TraceRaysIndirectCommand2`, `AccelerationStructureIndirectBuildRange`,
`BufferCopyDesc`, `BufferTextureCopyDesc`, `TextureBufferCopyDesc`,
`TextureCopyDesc`,
`AccelerationStructureTriangleBuildDesc`,
`AccelerationStructureAabbBuildDesc`,
`AccelerationStructureGeometryBuildDesc`, `AccelerationStructureBuildDesc`,
`IndexType`, `AttachmentViewHandle`, `AttachmentViewDesc`, `LoadOp`,
`StoreOp`, `ClearColor`, `ColorTextureClear`, `ClearDepth`, `DepthResolveMode`, `ColorTargetDesc`,
`DepthTargetDesc`, `RenderPassDesc`.

Constants: `COMMAND_ALLOCATOR_HANDLE_INVALID`,
`ATTACHMENT_VIEW_HANDLE_INVALID`, `DEFAULT_COMMAND_ALLOCATOR_CAPACITY`,
`MAX_COMMAND_ALLOCATOR_CAPACITY`, `DEFAULT_ATTACHMENT_VIEW_CAPACITY`,
`ROOT_PUSH_CAPACITY`, `INLINE_ROOT_OFFSET_COMPUTE`,
`INLINE_ROOT_OFFSET_GRAPHICS`, `INLINE_ROOT_CAPACITY`.

Macros: `@inline_root`.

Methods: `CommandAllocatorHandle.is_valid`, `CommandAllocatorHandle.equals`,
`CommandList.is_valid`, `ExecutableCommandList.is_valid`,
`AttachmentViewHandle.is_valid`, `AttachmentViewHandle.equals`.

Functions: `create_command_allocator`, `destroy_command_allocator`,
`reserve_generated_work`, `release_generated_work`, `begin_commands`,
`end_commands`, `discard_commands`, `discard_executable_commands`,
`cmd_begin_label`, `cmd_end_label`, `cmd_copy_buffer`, `cmd_fill_buffer`,
`cmd_copy_buffer_to_texture`, `cmd_copy_texture_to_buffer`, `cmd_clear_color_texture`,
`cmd_copy_texture`,
`cmd_build_acceleration_structure`, `cmd_update_acceleration_structure`,
`cmd_build_acceleration_structure_indirect`,
`cmd_update_acceleration_structure_indirect`,
`cmd_clone_acceleration_structure`, `cmd_write_compacted_size`,
`cmd_compact_acceleration_structure`, `cmd_bind_pipeline`, `cmd_dispatch`,
`cmd_dispatch_indirect`, `cmd_dispatch_generated`, `cmd_trace_rays`,
`cmd_trace_rays_indirect`, `cmd_trace_rays_indirect2`,
`cmd_set_ray_tracing_pipeline_stack_size`, `cmd_set_viewport`,
`cmd_set_scissor`, `cmd_draw`, `cmd_draw_indexed`, `cmd_draw_indirect`,
`cmd_draw_indexed_indirect`, `cmd_draw_indexed_indirect_count`,
`cmd_draw_mesh_tasks`, `cmd_draw_mesh_tasks_indirect`,
`cmd_draw_mesh_tasks_indirect_count`, `create_mesh_pipeline`,
`cmd_draw_generated`, `cmd_draw_indexed_generated`,
`create_attachment_view`, `destroy_attachment_view`,
`render_geometry_state`, `stencil_face`, `cmd_begin_render_pass`, `cmd_set_graphics_state`,
`cmd_end_render_pass`.

`cmd_begin_label`, `cmd_end_label`, `cmd_set_viewport`, and `cmd_set_scissor`
return `void`; see their [recording preconditions](commands_and_rendering.md#command-lists).

### [Synchronization and submission](synchronization_and_submission.md)

Types: `StageMask`, `TextureLayout`, `TextureAccess`, `TextureState`,
`Barrier`, `TextureBarrier`, `CompletionPoint`, `CompletionWait`,
`SubmitDesc`, `TimestampPoolHandle`, `TimestampPoolDesc`.

Constants: `COMPLETION_POINT_INVALID`, `TIMEOUT_INFINITE`,
`TIMESTAMP_POOL_HANDLE_INVALID`, `MAX_SUBMIT_COMMAND_LISTS`,
`MAX_SUBMIT_COMPLETION_WAITS`.

Methods: `CompletionPoint.is_valid`, `CompletionPoint.equals`,
`TimestampPoolHandle.is_valid`, `TimestampPoolHandle.equals`.

Functions: `sampled_at`, `storage_at`, `texture_view_transition`,
`texture_transition`, `cmd_barrier`, `cmd_texture_barrier`, `submit`,
`poll_completion`, `wait_completion`, `create_timestamp_pool`,
`destroy_timestamp_pool`, `cmd_reset_timestamps`, `cmd_write_timestamp`,
`cmd_resolve_timestamps`, `read_timestamps`, `timestamp_delta_ns`.

### [Presentation and diagnostics](presentation_and_diagnostics.md)

Types: `SwapchainHandle`, `SwapchainDesc`, `SwapchainInfo`,
`SwapchainReadiness`, `AcquiredImage`, `PresentMode`, `PresentModeSupport`,
`ColorSpace`, `SurfaceFormat`, `Chromaticity`, `HdrMetadata`,
`DebugMessageCallback`, `DebugMessageSeverity`, `DebugResourceKind`,
`DebugMessageCategory`, `DebugResourceRef`, `DebugMessage`.

Surface-module types: `gpu::surface::wayland::{DisplayHandle,
SurfaceHandle}`, `gpu::surface::x11::{DisplayHandle, WindowHandle}`,
`gpu::surface::win32::{InstanceHandle, WindowHandle}`.

Constants: `SWAPCHAIN_HANDLE_INVALID`, `SWAPCHAIN_READINESS_INVALID`,
`MAX_SWAPCHAINS`, `MAX_PREFERRED_SURFACE_FORMATS`, `MAX_SURFACE_FORMATS`.

Methods: `SwapchainHandle.is_valid`, `SwapchainHandle.equals`,
`SwapchainReadiness.is_valid`, `SwapchainReadiness.equals`.

Functions: each platform `create_surface`, `destroy_surface`,
`create_swapchain`, `wait_swapchain_presentations`, `destroy_swapchain`,
`resize_swapchain`, `get_swapchain_info`, `get_present_mode_support`,
`get_surface_formats`, `set_hdr_metadata`, `acquire_next_image`, `present`.

`RESOURCE_OWNER_KIND_COUNT` and `MAX_DEVICE_RESOURCE_OWNER` appear in the
interface for handle encoding and are not configuration.

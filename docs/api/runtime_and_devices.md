# Runtime and devices

[Documentation](../index.md) › [Public API](index.md) › Runtime and devices

Everything an application does starts with a `Runtime`, picks an `Adapter`,
creates a `Device`, and fetches `Queue` values from it.

For grouped setup, [`gpu::util::DeviceContext`](../util/device_context.md)
owns these objects, a command allocator, and optional presentation objects.
Its fields work with every ordinary API below. The utility selects a supported
adapter by class or an application callback; manual selection remains available.

```mermaid
flowchart LR
    RD[RuntimeDesc] -->|create_runtime| R[Runtime]
    R -->|enumerate_adapters| AL[AdapterList]
    AL -->|get i| A[Adapter]
    A -->|supports_device_desc| S[DeviceSupport]
    A -->|create_device| D[Device]
    D -->|get_queue| Q[Queue]
    D -->|get_device_caps| C[DeviceCaps]
```

## Runtime

```c3
gpu::RuntimeDesc desc = { .enable_vulkan_validation = true };
desc.application_name = "my_app";
gpu::Runtime runtime = gpu::create_runtime(&desc)!;
defer (void)gpu::destroy_runtime(&runtime);
```

`RuntimeDesc` fields:

| Field | Zero means | Purpose |
|---|---|---|
| `enable_vulkan_validation` | off | Loads the Khronos validation layer |
| `enable_debug_names` | off | Passes `debug_name` strings to the driver |
| `texture_heap_capacity` | 4,096 | Bindless texture slots |
| `sampler_heap_capacity` | 256 | Bindless sampler slots |
| `texture_capacity` | 1,024 | Live texture table |
| `pipeline_capacity` | 256 | Live pipeline table |
| `allocation_capacity` | 4,096 | Live `GpuAllocation` table |
| `acceleration_structure_heap_capacity` | 0 | Required nonzero for ray features |
| `pipeline_cache_data` | none | Opaque driver blob, copied at creation |
| `application_name` | none | Reported to the driver |
| `debug_callback`, `debug_user_data` | none | Structured diagnostics |

Set `enable_vulkan_validation` explicitly during development. The
descriptor is borrowed for the call; `debug_user_data` must stay valid until
the runtime is destroyed.

`create_runtime` rules: `desc` is not null, every capacity is at most
`MAX_SHADER_HEAP_CAPACITY`, and a nonempty `pipeline_cache_data` has a
pointer. A call that breaks a rule panics in a safe build (`-O0`, `-O1`, or
`--safe=yes`); other builds do not check it.

The library links no Vulkan library: the first successful `create_runtime`
opens the system Vulkan loader (`vulkan-1.dll` on Windows, `libvulkan.so.1` on
Linux) and keeps it open until the process exits. On a machine without one, the
program still starts and `create_runtime` returns `BACKEND_LOADER_MISSING`, so
it can say that it needs a Vulkan 1.3 driver. A loader too old to export the
Vulkan 1.3 core commands, or one without a driver, gives `UNSUPPORTED_BACKEND`.
A failed call can be repeated; the first load is thread-safe.

```c3
gpu::Runtime? runtime = gpu::create_runtime(&desc);
if (catch err = runtime) {
    if (err == gpu::BACKEND_LOADER_MISSING || err == gpu::UNSUPPORTED_BACKEND) {
        io::printn("This program needs a graphics driver with Vulkan 1.3.");
    }
    return err~;
}
```

`destroy_runtime` fails with `RESOURCE_IN_USE` while a device or surface is
live. Runtime and surface creation and destruction are externally
synchronized process-wide.

## Adapters

```c3
gpu::AdapterList adapters = gpu::enumerate_adapters(&runtime);
for (uint i = 0; i < adapters.count; i++) {
    gpu::Adapter adapter = adapters.get(i);
    gpu::AdapterInfo info = gpu::get_adapter_info(&adapter);
    gpu::AdapterDiagnostics diag = gpu::get_adapter_diagnostics(&adapter);
    io::printfn("%s (%s) driver %s", info.name, info.device_class, diag.driver_name);
}
```

`AdapterList` and `Adapter` are borrowed from the runtime and cost nothing
to copy. `get` takes an index below `count`; a runtime can have no adapters.
Strings in `AdapterInfo` and `AdapterDiagnostics` are valid until the
runtime is destroyed. `AdapterInfo` reports class, memory totals
(including `device_local_host_visible_bytes`, the size of the heaps that
back `CPU_WRITE_GPU_LOCAL` placement), available queue roles, and limits.
`AdapterDiagnostics` reports backend and driver identity for logs.

Preflight a description before creating:

```c3
gpu::DeviceSupport support = gpu::supports_device_desc(&adapter, &desc)!;
if (!support.supported) io::printn(support.unmet_requirement);
bool can_present = gpu::supports_presentation(&adapter, &surface)!;
```

`unmet_requirement` is a static label. For the requests of the description it
says which one, such as `mesh shaders` or `presentation`. For the
[device profile](../features_and_limitations.md#required-device-profile) it is
the Vulkan name of what the driver lacks, such as `shaderInt64` or
`VK_EXT_extended_dynamic_state3`, so a program can tell its user.

`supports_device_desc` with `null` tests the default description.
`create_device` is still authoritative; system state can change between the
two calls.

## Device

```c3
gpu::DeviceDesc desc = {
    .surface = surface,                 // optional; enables presentation
    .queues = {
        .required       = { .graphics, .compute, .transfer },
        .distinct_roles = { .compute },  // demand a separate compute queue
    },
    .enable_sparse_textures       = false,
    .enable_ray_queries           = false,
    .enable_ray_tracing_pipelines = false,
    .enable_mesh_shaders          = false,
    .unified_layouts              = false,   // one image layout, no app transitions
};
gpu::Device device = gpu::create_device(&adapter, &desc)!;
defer (void)gpu::destroy_device(&device);
```

A `null` or zero descriptor selects the default queue set, no surface, and
no optional features. Heap and table capacities come from the runtime.

Queue request rules:

- `required` names the roles the device must provide. Empty selects the
  defaults.
- `distinct_roles` names required roles that must not alias another
  required role.
- `single_queue = true` demands one native queue for every required role
  and for presentation. `distinct_roles` must be empty and `required` must
  be nonempty.
- A nonzero request names only the three roles, and includes graphics when
  `surface` is set.

These rules apply to both `supports_device_desc` and `create_device`;
breaking one panics in a safe build. A valid request with no matching
topology reports `supported = false`, and `create_device` returns
`UNSUPPORTED_FEATURE`.

Ray queries and ray-tracing pipelines are separate opt-ins. Either enables
acceleration structures; neither enables the other's shader model. Either
requires a runtime created with a nonzero
`acceleration_structure_heap_capacity`.

Creation is transactional and externally synchronized per runtime. Faults:
`UNSUPPORTED_FEATURE`, `OUT_OF_HOST_MEMORY`, `OUT_OF_DEVICE_MEMORY`,
`SLOT_TABLE_FULL`, `BACKEND_ERROR`.

`destroy_device` never waits. It returns `RESOURCE_IN_USE` while any child
is live and `DEVICE_BUSY` while submitted work is running. Destroy children
first, wait on the last completion point, then retry. No other call on the
device may run while `destroy_device` runs; overlapping it with another call
terminates. Destroying the zero device is a no-op.

## Capabilities

```c3
gpu::DeviceCaps caps = gpu::get_device_caps(&device);
if (caps.async_compute) { /* compute is its own queue */ }
if (caps.draw_indirect_count) { /* cmd_draw_indexed_indirect_count works */ }
uint max_targets = caps.max_color_attachments;
```

`DeviceCaps` reports:

- selected queue roles, `async_compute`, and `presentation_enabled`;
- `draw_indirect_count`, `generated_work`, `line_polygon_mode`,
  `clip_distance`, `sample_rate_shading`;
- `line_and_point_topology`: draws may use `LINES` and `POINTS`. AMD cards on
  Linux and most Intel graphics lack it and draw `TRIANGLES` only;
- `scalar_block_layout`, `int64_buffer_atomics`, `int64_shared_atomics`, and
  `subgroups` (`SubgroupCaps`: the subgroup `size`, the supported operation
  groups, and the stages with subgroup operations). The device enables each
  feature when the adapter has it; no device needs them;
- `depth_resolve_modes` (`DepthResolveSupport`: `sample_zero` is always set;
  `min` and `max` where the device resolves depth that way);
- `texture_heap_capacity`, `sampler_heap_capacity`, `max_color_attachments`,
  `max_push_constant_size`, `max_compute_work_group_count`,
  `max_draw_indirect_count`, `max_generated_work_count`;
- limits shared with `AdapterLimits` for checking a compute shader's local dimensions
  (`max_compute_work_group_size`), their product (`max_compute_work_group_invocations`)
  and its workgroup storage in bytes (`max_compute_shared_memory_size`). Dispatch
  counts use the separate `max_compute_work_group_count` limit;
- `max_buffer_size` in bytes for one [buffer allocation](memory_and_resources.md).
  This 64-bit value is also available through `AdapterLimits` before device creation.
  Adapters below the required API version report zero. Check the memory budget
  separately when sizing a group of buffers.
- `non_coherent_atom_size` in bytes, also in `AdapterLimits`. Align independently
  accessed mapped-memory slices to separate atoms when using non-coherent memory;
- `max_sampler_lod_bias`, `max_sampler_anisotropy` (0 means unsupported);
- `timestamps` (`TimestampCaps`), `sparse_textures` (`SparseTextureCaps`);
- `acceleration_structures`, `ray_queries`, `ray_tracing_pipelines`,
  `mesh_shaders` (`MeshShaderCaps`: `enabled`, `task_shaders`, task and mesh
  per-axis and total work-group count limits, mesh output limits). Each is
  all-zero when its feature was not enabled;
- `unified_layouts` (the mode is active) and `unified_layouts_optimal`
  (`VK_KHR_unified_image_layouts` is enabled, so the one layout is free).
  The mode is satisfiable on every device; the optimal flag depends on the
  driver.

`AccelerationStructureCaps` carries `indirect_build`, heap capacity, and
maximum geometry, primitive, and instance counts.
`RayTracingPipelineCaps` carries `indirect_dispatch`, `indirect2_dispatch`,
recursion depth, dispatch limits, and SBT alignment and stride
requirements. Query these rather than hardcoding values. Applications must
keep GPU operations within the reported limits.

## Queues

```c3
gpu::Queue graphics = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
gpu::Queue compute  = gpu::get_queue(&device, gpu::QueueKind.COMPUTE);
if (graphics == compute) { /* roles alias one native queue */ }
gpu::QueueInfo info = gpu::get_queue_info(&device, compute);
```

`QueueInfo.roles` lists the semantic roles assigned to the native queue.
`QueueInfo.supports_compute` reports the queue family's ability to dispatch.
Check it before borrowing the graphics queue for compute work. A separate
compute queue can be selected even when both families support dispatch.

`Queue` is a borrowed value: copy it freely, compare it with `==`. `kind`
must be a role listed in `DeviceCaps.queues`. Compute may alias graphics;
transfer may alias either.

Submission, presentation, and sparse binding are externally synchronized on
the native queue. Two aliased roles share that boundary.

## Device loss

When the driver reports that a device is lost, the library marks that device
lost; other devices are unaffected. `is_device_lost` reports it. The query is
thread-safe, never calls the driver, and stays true until the device is
destroyed.

No call returns a fault because its device is lost. After loss:

| Operation | Behavior |
|---|---|
| `submit`, `bind_sparse_texture_memory` | consume their inputs and return a completion point that is already complete |
| `poll_completion`, `wait_completion` | report completion; waits return immediately |
| `begin_commands` | submitted command units are free again; units held by unsubmitted lists still count against capacity |
| `acquire_next_image`, `present` | return an image and consume it without presenting; a dormant swapchain still returns `SWAPCHAIN_OUT_OF_DATE` |
| `wait_swapchain_presentations` | returns; pending presentations count as complete |
| `resize_swapchain` | leaves the swapchain dormant and succeeds |
| `read_timestamps` | succeeds with unspecified values |
| recording, mapped-memory access, destruction | behave as on a live device |
| object creation | proceeds; a driver refusal is an ordinary creation fault such as `BACKEND_ERROR` |

Contents the GPU would have produced after loss are unspecified, including
buffers written by GPU work. Check once per frame and before trusting a
readback:

```c3
if (gpu::is_device_lost(&device)) {
    // Stop issuing frames, tear the device down, and create a new one.
    return;
}
```

Teardown follows the normal order: wait on the last completion point, wait
for swapchain presentations, destroy the children, then destroy the device.
`destroy_device` still returns `RESOURCE_IN_USE` while a child is live.

## Surfaces

A `Surface` is created by a platform module and owned by the runtime. Pass
it in `DeviceDesc.surface`; the device then accepts only that surface for
swapchain creation. See
[presentation](presentation_and_diagnostics.md#surfaces).

## Summary

| Operation | Concurrency | Notes |
|---|---|---|
| `create_runtime`, `destroy_runtime` | externally synchronized, process-wide | destroy after all devices and surfaces |
| adapter enumeration and queries | thread-safe | borrows the runtime |
| `supports_device_desc`, `supports_presentation` | externally synchronized when a surface is involved | |
| `create_device` | externally synchronized per runtime | descriptor borrowed for the call |
| `is_device_lost`, `get_device_caps`, `get_queue`, `get_queue_info` | thread-safe | |
| `destroy_device` | externally synchronized with every call on the device | never waits; retry on busy |

Device loss marks only that device; see [device loss](#device-loss).

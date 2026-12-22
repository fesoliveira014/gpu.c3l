# Architecture

[Documentation](index.md) › Architecture

`gpu.c3l` is a thin, explicit GPU API for C3. The public model has six kinds
of thing: devices, queues, memory, resources, commands, and completion. The
backend is Vulkan 1.3 and is private.

The library does not track application texture state, insert barriers, defer
application-resource destruction, relocate memory, or schedule frames. The
application controls those operations explicitly.

Normal command recording uses preallocated scratch and inserts no implicit
GPU work or waits. Validation and completion retirement perform bookkeeping
whose cost depends on the commands and submissions processed. Recycling
completed command storage does not transfer ownership of application resources.

## Modules

| Module | Purpose |
|---|---|
| `gpu` | The complete public API. |
| `gpu::util` | Optional setup and ownership helpers over `gpu`. |
| `gpu::surface::wayland`, `gpu::surface::x11`, `gpu::surface::win32` | One `create_surface` per platform. |
| `gpu::internal`, `gpu::internal::vk` | Private. No `vk::` or `vma::` type appears in a public signature. |

Importing a module creates nothing. The first runtime object is the one
returned by `create_runtime`.

SDL3 is not a dependency. Applications that use it pass its native window
properties to a surface module. See
[getting started](getting_started.md#step-2-a-triangle-in-an-sdl3-window).

## Object model

```mermaid
flowchart TD
    Runtime --> Adapter
    Runtime --> Surface
    Adapter --> Device
    Device --> Queue
    Device --> GpuAllocation
    Device --> TextureHandle
    TextureHandle --> TextureView
    TextureHandle --> AttachmentViewHandle
    Device --> SamplerIndex
    Device --> PipelineHandle
    Device --> AccelerationStructureHandle
    AccelerationStructureHandle --> AccelerationStructureView
    Device --> TimestampPoolHandle
    Device --> CommandAllocator
    CommandAllocator --> CommandList
    CommandList --> ExecutableCommandList
    ExecutableCommandList --> CompletionPoint
    Device --> SwapchainHandle
    Surface --> SwapchainHandle
```

An arrow means "owns or must outlive". A parent refuses to be destroyed while
a child is live.

Handles are strongly typed values that carry a device identity and a
generation. They are copyable identifiers, not pointers. A stale handle is
rejected when validation can observe it. Every handle type has a zero
`*_INVALID` constant and an `is_valid` method that checks shape only.

Three values are not handles: `GpuAddress`, `TextureIndex`, and
`SamplerIndex` (plus `AccelerationStructureIndex`). They are raw numbers that
shaders read. They carry no owner or generation. The application keeps the
owning allocation, view, or device alive for as long as a shader can read the
value.

## Lifetime rules

Individual GPU objects follow these rules. The grouped
[device context lifecycle](util/device_context.md#shutdown) adds best-effort
cleanup with its own failure contract.

- **Creation is transactional.** A create call returns a complete object or a
  fault with nothing left behind.
- **Destruction never waits.** The application establishes completion before
  destroying resources. Actual child ownership and backend operations can
  return `RESOURCE_IN_USE` or `DEVICE_BUSY`, preserving the handle for retry.
  Destroying the zero handle is a no-op.
- **Handle misuse terminates.** A zero, stale, malformed, foreign, or consumed
  handle, or a null object pointer, terminates the process with a message
  naming the handle type and a backtrace to the call. Applications do not
  handle it as a fault.
- **Completion is the only fence.** `submit` returns a `CompletionPoint`.
  Reusing memory, reusing a command allocator, destroying a resource, and
  freeing an allocation all wait on the point that covers the last use.
- **Application resources remain application-owned.** Recording, ending, or
  submitting commands does not retain application resources. Keep them alive
  and unmodified as required until their last GPU use completes. Destroy and
  update calls do not infer shader use or wait for completion.
- **GPU validity is application-owned.** Recording translates operations and
  protects library handles, host structures, and backend lifetimes. Explicit
  Vulkan validation helps diagnose native misuse. The library does not infer
  shader use through a `GpuAddress` or descriptor index.

## Runtime, adapters, devices

[`DeviceContext`](util/device_context.md) groups a runtime, device, command
allocator, and optional surface and swapchain in one owning struct. Adapter and
queue fields borrow their owners. Copies do not create independent ownership.
The utility is part of the same bundle and creates objects only when called.

Its lifecycle uses best-effort cleanup: creation returns the original fault
after rollback attempts; destruction reports every release failure, continues,
and clears the context. It has no recovery state. Before teardown, the application
must discard unsubmitted commands, wait for GPU work and presentations, and
release extra resources. Existing threading and queue synchronization rules apply;
teardown excludes every concurrent use of the context's fields.

```mermaid
sequenceDiagram
    participant App
    participant Runtime
    participant Adapter
    participant Device
    App->>Runtime: create_runtime(&desc)
    App->>Runtime: enumerate_adapters
    Runtime-->>App: AdapterList (borrowed)
    App->>Adapter: supports_device_desc(&adapter, &desc)
    Adapter-->>App: DeviceSupport
    App->>Device: create_device(&adapter, &desc)
    App->>Device: get_queue(QueueKind)
    Device-->>App: Queue (borrowed value)
```

A `Runtime` owns adapter discovery, the optional Vulkan validation layer, the
debug callback, and table capacities. `RuntimeDesc` also sizes the texture,
sampler, and acceleration-structure heaps.

A `DeviceDesc` requests queue roles, an optional presentation surface, and
optional features (sparse textures, ray queries, ray-tracing pipelines).
`supports_device_desc` is a preflight. `create_device` is authoritative.

Queues are semantic: `GRAPHICS`, `COMPUTE`, `TRANSFER`. Two roles may alias
one native queue. `DeviceCaps.async_compute` says whether compute is separate.
`QueueRequest.distinct_roles` demands separation; `single_queue` demands that
every role share one native queue.

## Memory

```mermaid
flowchart LR
    A[GpuAllocation<br/>owner] --> S[GpuSpan<br/>non-owning byte range]
    S --> M["char[] mapping<br/>(CPU_WRITE / CPU_READ)"]
    S --> G[GpuAddress<br/>raw shader value]
```

`allocate_memory` returns a `GpuAllocation`. `get_allocation_span` returns a
`GpuSpan` covering it. `subspan` carves ranges. A span is non-owning.

| Memory class | Mapped | Use |
|---|---|---|
| `CPU_WRITE` | yes | upload staging read once by a copy |
| `CPU_WRITE_GPU_LOCAL` | yes | root records, per-frame constants, CPU-written indirect arguments |
| `CPU_READ` | yes | readback |
| `GPU_PRIVATE` | no | device-local buffers |
| `TEXTURE` | no | backing for placed and sparse textures |

Allocations are not relocated, so a `GpuAddress` is stable until the
allocation is freed. Host writes need `flush_mapped_span` before submission;
host reads need `invalidate_mapped_span` after completion. Both are required
unless `AllocationInfo.coherent` is true, in which case they are no-ops.

## Textures and shader indices

A `TextureHandle` owns an image. Shaders do not see the handle. They see a
`TextureIndex` published by `create_texture_view` into the device-wide
bindless heap, and a `SamplerIndex` returned by `intern_sampler`.

```mermaid
flowchart LR
    T[TextureHandle] -->|create_texture_view| V[TextureView<br/>owns a heap slot]
    V -->|.index| I[TextureIndex<br/>stored in root data]
    D[SamplerDesc] -->|intern_sampler| SI[SamplerIndex<br/>stable for device lifetime]
    T -->|create_attachment_view| AV[AttachmentViewHandle<br/>render-pass target]
```

Destroying a `TextureView` frees its slot immediately. A sampler index is
never freed before the device.

Texture layout is application state. Every transition names the exact
`before` state and the `after` state. The library does not remember the last
one.

## Shaders and pipelines

Pipelines take SPIR-V and an entry point. Creation validates the root push
block, the heap bindings, formats, and device limits, then deduplicates
against equal pipelines on the same device.

All generic shader data travels through root pointers:

```mermaid
flowchart LR
    C[cmd_dispatch / cmd_draw] -->|push constant| R["GpuAddress root"]
    R --> RS["Root struct (std430)"]
    RS --> A1["GpuAddress → buffer"]
    RS --> A2["TextureIndex → heap[set 0]"]
    RS --> A3["SamplerIndex → heap[set 0]"]
```

Compute pushes one address. Graphics pushes a vertex address and a fragment
address. Ray tracing pushes one address to all stages. There is no
descriptor-set API. See [Shader ABI](shader_abi.md).

## Commands

```mermaid
stateDiagram-v2
    [*] --> Recording: begin_commands(&allocator)
    Recording --> Executable: end_commands
    Recording --> [*]: discard_commands
    Executable --> Submitted: submit(queue, &desc)
    Executable --> [*]: discard_executable_commands
    Submitted --> Retired: CompletionPoint completes
    Retired --> [*]: unit returns to allocator
```

A `CommandAllocator` is bound to one queue and owns a fixed number of
command units. `begin_commands` takes a unit and returns a one-shot
`CommandList`. `end_commands` consumes it and returns an
`ExecutableCommandList`. `submit` consumes accepted lists and returns one
`CompletionPoint`. A rejected submit leaves the lists executable.

The unit returns to the allocator when its completion point retires. An
allocator with `DEFAULT_COMMAND_ALLOCATOR_CAPACITY` (32) units can therefore
have 32 lists in flight. When no unit is free, `begin_commands` retires the
queue's completed work once before reporting `DEVICE_BUSY`, so an
application that never polls still reuses units after their work completes.
When every unit is held by an unsubmitted recording or executable list,
nothing can retire, and `begin_commands` returns
`COMMAND_ALLOCATOR_CAPACITY_EXCEEDED` instead.
Native command buffers are allocated on a unit's first use.

Direct, indirect, and generated work share this lifecycle. Generated work
(GPU-written roots plus arguments) is capability-gated and needs a
reservation on the allocator before recording.

## Synchronization

Two barrier kinds exist:

- `Barrier` orders execution and memory between two `StageMask` sets. It has
  no resource identity.
- `TextureBarrier` changes a texture subresource from one `TextureState` to
  another. This is the only way to change a layout.

Within one queue, order comes from command order plus barriers. Across
queues, a `SubmitDesc.completion_waits` entry names a prior `CompletionPoint`
and the stages that must wait for it.

`DeviceDesc.unified_layouts` selects a second mode. Every texture lives in
one layout; a `TextureBarrier` keeps its resource scope and its stage and
access masks, and its layouts lower to that one layout (`UNDEFINED` keeps
its discard meaning). The library initializes a new texture at the next
submit on a queue whose roles overlap the texture's `access`, and later
batches on other queues that share the texture wait for that
initialization. It transitions swapchain images inside the readiness submit.
`DeviceCaps.unified_layouts_optimal` reports that the driver guarantees the
one layout costs nothing.

```mermaid
sequenceDiagram
    participant C as Compute queue
    participant G as Graphics queue
    C->>C: submit(compute work)
    C-->>G: CompletionPoint p
    G->>G: submit(draw work, completion_waits = [{p, .vertex_shader}])
```

Host mapping operations do not imply GPU completion. Flush before submit,
wait before invalidate.

## Presentation

```mermaid
sequenceDiagram
    participant App
    participant SC as Swapchain
    participant Q as Graphics queue
    App->>SC: acquire_next_image(timeout)
    SC-->>App: AcquiredImage {texture, prior_state, readiness}
    App->>App: record: prior_state → COLOR_ATTACHMENT, draw, → PRESENT
    App->>Q: submit(lists, readiness)
    Q-->>App: CompletionPoint p
    App->>SC: present(&image, p)
```

In unified mode `prior_state.layout` is `GENERAL`, the application records
no layout transitions, and the readiness submit carries the acquire and
present transitions around the application's lists.

Acquisition is nonblocking by default and returns `WAIT_TIMEOUT` when no
image is ready. `SWAPCHAIN_OUT_OF_DATE` from acquire or present means resize.
Before `resize_swapchain` or `destroy_swapchain`: wait the last completion
point, then `wait_swapchain_presentations`. Neither lifecycle call waits on
its own.

## Threading

| Category | Operations |
|---|---|
| Externally synchronized | runtime and surface registry mutation; one swapchain; submit, present, and sparse bind on one native queue; `destroy_device` against every other call on that device |
| Thread-safe | adapter queries; `is_device_lost` and other device queries; allocation, texture, view, sampler, pipeline, and acceleration-structure operations; completion poll and wait; operations on distinct objects |
| Thread-confined | a `CommandList` and all copies of it; the allocator while a recording is live |

Distinct allocators record in parallel, and so do pipeline creations: no lock
is held while the driver compiles. Moving an `ExecutableCommandList` to
a submit thread needs an application happens-before edge. Submit, present,
and sparse-bind host calls on the same native queue share one application
synchronization boundary, including when semantic queue roles alias. Separate
role names do not establish separate native queues.

Host serialization does not replace GPU barriers or completion dependencies.
Completion polling and waiting remain thread-safe and do not transfer resource
ownership.

### Backend lock order

Not an API contract. Listed so contributors can reason about contention.

```text
device operation pin
  texture init submit (unified layouts)
    device / resource
      texture-view cache  |  queue submission
                              queue retirement
                                allocator
                                  command record
```

No path reacquires the device domain while holding a queue, retirement,
allocator, or command-record lock. No path holds two retirement locks. Only a
unified-mode submit takes the texture-init-submit lock, before its resource
and queue locks. So: recording through distinct allocators runs in parallel,
and completion polling does not serialize a native submit. Submits to
distinct native queues are independent, except that in unified mode a submit
that takes pending texture initializations holds the device-wide
texture-init-submit lock while it validates its own inputs and submits and
publishes the initializations as their own batch, and a submit on another
queue that may access one of those textures waits for that lock.

## Diagnostics and cost

`RuntimeDesc.enable_vulkan_validation` explicitly enables Vulkan diagnostics.
`RuntimeDesc.debug_callback` receives structured `DebugMessage`
values synchronously, possibly from any thread. The callback must not call
back into the library.

Library scratch for normal recording is preallocated per allocator. Completion
observation can retire completed submissions, recycle command units and generated
work storage, and finish backend-owned texture initialization and sparse binds.
This work depends on the submitted workload.

Non-wait operations insert no implicit GPU wait. Explicit completion waits
still block as requested. In unified mode the library adds queue-side waits:
a batch waits, at all commands, for another queue's not yet retired
initialization of a texture both queues may access. The initialization is a
batch of its own, so that wait covers the initializing queue's earlier work,
not the batch submitted after it. No host wait is added. These guarantees imply neither fixed driver latency
nor allocation-free Vulkan calls. See [benchmarking](https://github.com/fesoliveira014/gpu.c3l/blob/main/docs/contributing/benchmarking.md)
for measurement guidance.

## Platform

Targets are `linux-x64` and `windows-x64` on C3 0.8.6. Nothing links the
Vulkan loader: `create_runtime` opens it at run time, so a program starts
without one and gets `BACKEND_LOADER_MISSING`. Required at runtime: a
Vulkan 1.3 loader and driver with synchronization2, dynamic rendering,
timeline semaphores, buffer device address, descriptor indexing, extended
dynamic state, and zero initialization of workgroup memory. The library requires all of them; it does not emulate missing
features. Unsupported adapters fail `create_device` with
`UNSUPPORTED_FEATURE`.

Vendored dependencies: `vk`, `vma`, and `spvreflect` binding packages plus a
static VMA library per target. VMA is linked into every program; its licence
ships as `LICENSE.vulkan-memory-allocator.mit` beside `LICENSE`. Shader
compilation is an application build step.

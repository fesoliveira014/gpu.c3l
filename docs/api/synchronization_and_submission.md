# Synchronization and submission

[Documentation](../index.md) › [Public API](index.md) › Synchronization and submission

Barriers order work inside one command list. Completion points order work
across submissions, queues, and the host. Timestamps measure it.

```mermaid
flowchart LR
    E[ExecutableCommandList] --> SD[SubmitDesc]
    W[CompletionWait] --> SD
    R[SwapchainReadiness] --> SD
    SD -->|submit queue| CP[CompletionPoint]
    CP -->|poll_completion| B[bool]
    CP -->|wait_completion| H[host]
    CP -->|CompletionWait| SD2[next SubmitDesc]
```

## Stages

`StageMask` bits: `all`, `host`, `transfer`, `compute`, `vertex_shader`,
`fragment_shader`, `color_output`, `depth_output`, `present`, `indirect`,
`acceleration_structure_build`, `ray_tracing`, `index_input`,
`mesh_shader`. `all` and `present` cannot be combined with others.
`index_input` is destination-only: valid in `Barrier.after` and
`CompletionWait.before`. Applications must not use it in `Barrier.before`,
texture states, or `SubmitDesc.readiness_before`. `mesh_shader` needs
`DeviceDesc.enable_mesh_shaders` and covers the mesh stage and the task stage
when task shaders are enabled.

## Global barriers

```c3
gpu::Barrier compute_to_draw = {
    .before = { .compute },
    .after  = { .vertex_shader, .indirect },
};
gpu::cmd_barrier(&commands, &compute_to_draw)!;
```

A `Barrier` orders execution and memory between two stage sets. It names
no resource. Common pairs:

| Before | After | When |
|---|---|---|
| `.transfer` | `.compute` or `.vertex_shader` | after an upload copy |
| `.compute` | `.indirect` | compute wrote indirect arguments |
| `.compute` | `.index_input` | compute wrote an index buffer |
| `.compute` | `.host` | before host readback of compute output |
| `.transfer` | `.host` | before host readback of a copy |
| `.acceleration_structure_build` | `.acceleration_structure_build` | build, update, clone, or scratch reuse before dependent AS work |
| `.acceleration_structure_build` | `.compute`, `.ray_tracing` | before a query or trace |
| `.compute` | `.indirect, .acceleration_structure_build` | GPU-written build ranges |

The AS-build stage covers AS clone and compaction operations too. A build, barrier, and
dependent clone or compatible update can share a list without a host wait.
A second list can also be recorded before producer completion is polled;
submit it with a completion wait at its first dependent stage. A host wait
is needed when the application needs completed results or reclaims storage.

A global barrier cannot change a texture layout.

## Texture barriers

A `TextureState` is a layout, a stage set, and read/write intent:

```c3
gpu::TextureState attachment = {
    .layout = gpu::TextureLayout.COLOR_ATTACHMENT,
    .stages = { .color_output },
    .access = { .read, .write },
};
gpu::TextureState sampled = gpu::sampled_at({ .fragment_shader });
gpu::TextureState storage = gpu::storage_at({ .compute }, { .write });
gpu::TextureState undefined = { .layout = gpu::TextureLayout.UNDEFINED };
gpu::TextureState present   = { .layout = gpu::TextureLayout.PRESENT };
```

Layouts: `UNDEFINED` (source only), `TRANSFER_SOURCE`,
`TRANSFER_DESTINATION`, `SAMPLED`, `STORAGE`, `COLOR_ATTACHMENT`,
`DEPTH_ATTACHMENT`, `PRESENT`, and `GENERAL`. Applications must use `GENERAL`
only in unified mode. Zero access is valid only for `UNDEFINED`
and `PRESENT`.

Under `DeviceDesc.unified_layouts` every layout except `UNDEFINED` lowers
to one image layout. Barriers keep their stage and access meaning and their
subresource scope; the per-layout usage and access rules do not apply, so a
texture may be written as storage and sampled within one interval. The
library initializes a new texture at the first submit, after its creation, on
a queue whose roles overlap the texture's `access`; submits on other queues
leave it pending. Later batches on other queues whose roles overlap that
`access` wait for the initialization at all commands, so a texture created
before a submit call is initialized before that submit's lists run,
whichever queue initialized it. A placed texture is also
initialized at that submit, not at its own first use: the memory it aliases
must be idle by the next submit on a queue that may access it.

Build a transition and record it:

```c3
gpu::TextureBarrier barrier = gpu::texture_transition(texture, undefined, attachment);
gpu::cmd_texture_barrier(&commands, &barrier)!;

gpu::TextureViewDesc mip0 = { .base_mip = 0, .mip_count = 1 };
gpu::TextureBarrier one_mip = gpu::texture_view_transition(texture, mip0, attachment, sampled);
```

`before` must be the state established by the last ordered use. The
library keeps no history and does not repair a wrong `before`. A
`TextureBarrier.view` selects no aspect, so `aspect` stays `AUTO`, and its mip
and layer range lies inside the texture; a violation panics in safe builds. A
`TextureBarrier` value can be built inline as well. The helper functions
return the barrier directly and require both layouts to be defined and
`after.layout` not to be `UNDEFINED`; a violation panics in safe builds.

An `UNDEFINED` `before` honors its `stages` and ignores its `access`. The
stages enter the transition's source scope, so a submit wait that gates them
is ordered before the transition. With empty `stages` the source scope is
empty. For an acquired swapchain image, set `prior_state.stages` to the stage
the submit waits on the acquire readiness at (`SubmitDesc.readiness_before`);
see [Acquire](presentation_and_diagnostics.md#acquire).

On a ray-enabled device, shader stages also cover acceleration-structure
reads, and `.ray_tracing` covers all ray stages.

## Completion points

```c3
gpu::CompletionPoint point = gpu::submit(queue, &desc)!;
bool done = gpu::poll_completion(point)!;
gpu::wait_completion(point)!;                       // TIMEOUT_INFINITE
gpu::wait_completion(point, 1_000_000)!;            // 1 ms, or WAIT_TIMEOUT
```

A point identifies ordered completion on one queue. It is a plain copyable
value that stays valid until the device is destroyed; polling and waiting
never consume it. It is the only fence in the API: memory reuse, allocator
reuse, resource destruction, and presentation all wait on it. It does not
keep anything alive.

Both calls are thread-safe and may retire command units and backend-owned
initialization or sparse-bind operations as a side effect.

## Submission

```c3
gpu::ExecutableCommandList[2] lists = { first, second };
gpu::CompletionWait[1] waits = {{ .point = compute_done, .before = { .vertex_shader } }};
gpu::SubmitDesc desc = {
    .command_lists    = lists[..],
    .completion_waits = waits[..],
    .readiness        = acquired.readiness,        // first submit that writes a swapchain image
    .readiness_before = { .color_output },
};
gpu::CompletionPoint point = gpu::submit(queue, &desc)!;
```

`submit` targets the queue every list's allocator was created for. Lists
in one submit behave like one long list: a barrier in a later list orders
against commands in earlier ones. Each `CompletionWait` names a prior
point and the first stages on this queue that must wait for it. Host and
present are not valid wait destinations, and a transfer-only queue cannot wait
at ray stages.

These are contracts: a violation panics in safe builds. `desc` is not null;
`command_lists` and `completion_waits` hold at most `MAX_SUBMIT_COMMAND_LISTS`
and `MAX_SUBMIT_COMPLETION_WAITS` entries; every wait stage is known and
excludes host and present; and `readiness` needs a graphics queue. A wait
stage the target queue or the enabled features cannot execute also panics.
Without unified layouts, `readiness_before` is a valid wait mask without
`indirect` or `index_input` when `readiness` is set, and empty when it is not.
Under unified layouts `readiness_before` is ignored. A list recorded for a
different queue than the submit queue terminates instead of returning a fault.

On success every list token and the readiness are consumed. On any
failure the lists stay executable and readiness stays unconsumed.
Under `DeviceDesc.unified_layouts`, a submit that initializes textures
submits that initialization as a batch of its own, with its own completion
point, just before its lists and only once its inputs are accepted: a
rejected submit submits nothing, but when the native submission of the lists
fails after it, the initialization stays submitted. The returned point is
the later one.
Submitting commands and holding a completion point do not retain application
resources; keep them alive and unmodified as required until their last GPU use
completes. Destroy and update calls do not infer shader use or wait for completion.
Submission is externally synchronized with other submit, present, and
sparse-bind calls on the same native queue, including aliased semantic roles.
See [Threading](../architecture.md#threading). This host synchronization does
not replace GPU barriers or completion dependencies.

Cross-queue rule: the wait orders execution and visibility but transfers
no ownership. Allocations touched by both queues need both roles in
`AllocationDesc.access`.

## Host visibility

A `Barrier` to `.host` makes GPU writes visible to the CPU after the
completion point completes. `flush_mapped_span` and
`invalidate_mapped_span` handle the cache side; neither waits. The order
is: write, flush, submit; then wait, invalidate, read.

## Timestamps

```c3
gpu::TimestampPoolDesc pool_desc = { .capacity = 64 };
gpu::TimestampPoolHandle pool = gpu::create_timestamp_pool(&device, &pool_desc)!;
defer gpu::destroy_timestamp_pool(&device, pool);

gpu::cmd_reset_timestamps(&commands, pool, 0, 2)!;
gpu::cmd_write_timestamp(&commands, pool, 0, { .all })!;
gpu::cmd_write_timestamp(&commands, pool, 1, { .all })!;

// either resolve on the GPU...
gpu::cmd_resolve_timestamps(&commands, pool, 0, 2, dst_span)!;
// ...or read on the host after completion
ulong[2] raw;
gpu::read_timestamps(&device, pool, 0, 2, raw[..])!;
double ns = gpu::timestamp_delta_ns(&caps.timestamps, gpu::QueueKind.GRAPHICS, raw[0], raw[1])!;
```

`cmd_write_timestamp` takes exactly one stage bit. Slots must be reset
before each write; the library tracks no slot history. `read_timestamps`
never waits and returns `DEVICE_BUSY` with unspecified output when values
are not ready. `timestamp_delta_ns` applies the role's valid-bit width and
tick period from `TimestampCaps`; values from different native queues are
not comparable. `TimestampCaps.queues` lists the roles that support
timestamps; `timestamp_delta_ns` returns `UNSUPPORTED_FEATURE` for another
role.

These are contracts: a violation panics in safe builds. `desc.capacity`
is greater than 0. `count` is greater than 0 for `cmd_reset_timestamps`,
`cmd_resolve_timestamps`, and `read_timestamps`, and `out` holds at least
`count` values. `first + count` (or `index` for `cmd_write_timestamp`) stays
inside the pool capacity. `timestamp_delta_ns` takes a non-null `caps`, a
defined `QueueKind`, and capabilities that report 1 to 64 valid bits for the
role and a positive `period_ns`.

## Faults

| Cause | Fault |
|---|---|
| incompatible library-owned state | `INVALID_RESOURCE_STATE` |
| list already being submitted by another call | `COMMAND_RECORDING_ERROR` |
| wait elapsed | `WAIT_TIMEOUT` |
| timestamp values not ready, or too many points in flight on the queue | `DEVICE_BUSY` |

A zero, stale, foreign, or consumed handle terminates instead of returning a
fault; see [conventions](index.md#conventions).

No call here destroys a resource or idles the device.

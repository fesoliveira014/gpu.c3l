# Commands and rendering

[Documentation](../index.md) › [Public API](index.md) › Commands and rendering

Command allocators, the command-list lifecycle, and every `cmd_*` call.

```mermaid
stateDiagram-v2
    [*] --> Recording: begin_commands
    Recording --> Executable: end_commands
    Recording --> [*]: discard_commands
    Executable --> Submitted: submit
    Executable --> [*]: discard_executable_commands
    Submitted --> [*]: completion point retires the unit
```

## Command allocators

```c3
gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
gpu::CommandAllocatorDesc desc = {
    .command_buffer_capacity          = 8,    // 0 selects 32
    .debug_name                       = "frame_allocator",
    .max_acceleration_structure_geometries_per_build = 0,  // >0 enables AS builds
};
gpu::CommandAllocator allocator = gpu::create_command_allocator(&device, queue, &desc)!;
defer (void)gpu::destroy_command_allocator(&allocator);
```

An allocator is bound to one queue and owns `command_buffer_capacity`
reusable units. Each `begin_commands` takes a unit; the unit returns when
its submission's completion point retires. A `null` descriptor selects the
defaults. `MAX_COMMAND_ALLOCATOR_CAPACITY` limits an allocator to 4,096 units.
`command_buffer_capacity` must not exceed it, and its product with
`max_acceleration_structure_geometries_per_build` must fit `uint`. A nonzero
`max_acceleration_structure_geometries_per_build` must not exceed
`DeviceCaps.acceleration_structures.max_geometry_count`. These are contracts: a
violation panics in safe builds. Asking for geometry capacity on a device
without acceleration structures returns `UNSUPPORTED_FEATURE`.

One allocator has one recording thread while any recording is live.
Different allocators record in parallel. `destroy_command_allocator` never
waits and fails while a unit is recording, executable, or submitted.

## Command lists

```c3
gpu::CommandList commands = gpu::begin_commands(&allocator)!;
defer (void)gpu::discard_commands(&commands);
// cmd_* calls ...
gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)! };
defer (void)gpu::discard_executable_commands(&lists[0]);
gpu::SubmitDesc submit = { .command_lists = lists[..] };
gpu::CompletionPoint done = gpu::submit(queue, &submit)!;
```

When no unit is free, `begin_commands` first retires the queue's completed
work. If units are still in flight and none retired, it returns
`DEVICE_BUSY`: wait on an older completion point and retry. If every unit is
held by an open recording or an unsubmitted executable list, it returns
`COMMAND_ALLOCATOR_CAPACITY_EXCEEDED`: submit or discard one of those lists
and retry, or create the allocator with a larger `command_buffer_capacity`.
`end_commands` consumes the recording token and `submit` consumes the
executable tokens; each zeroes the token storage it was given. The deferred
discards are no-ops after a successful consume and free the unit on an early
fault. Defer the discard on the same storage the submit descriptor references:
`submit` zeroes the entries of `command_lists`, not other copies, and
discarding a copy after submission terminates.

Copies of a token are aliases of one record. All aliases are confined to
the recording thread and die together.

`cmd_set_viewport`, `cmd_set_scissor`, `cmd_begin_label`, and `cmd_end_label`
return `void`. Call them on the recording thread with a live, unconsumed
recording token and readable, non-null state or label pointers. Invalid tokens,
wrong recording phases, and null required pointers are programming errors
that terminate in every build mode. Other recording operations return optionals
for the faults described below.

Recording, ending, or submitting commands does not retain application resources.
Keep them alive and unmodified as required until their last GPU use completes.
Destroy and update calls do not infer shader use or wait for completion.

## Transfers

```c3
gpu::BufferCopyDesc copy = { .src = staging_span, .dst = buffer_span };
gpu::cmd_copy_buffer(&commands, &copy)!;

gpu::cmd_fill_buffer(&commands, buffer_span, 0)!;   // 32-bit pattern, 4-byte aligned span

gpu::BufferTextureCopyDesc upload = {
    .src     = staging_span,
    .texture = texture,
    .mip     = 0,
    // zero width/height/depth = whole mip; zero row_length_texels = tightly packed
};
gpu::cmd_copy_buffer_to_texture(&commands, &upload)!;

gpu::TextureBufferCopyDesc readback = { .texture = texture, .dst = readback_span };
gpu::cmd_copy_texture_to_buffer(&commands, &readback)!;

gpu::TextureCopyDesc level_copy = {
    .src     = source_texture,
    .src_mip = 1,
    .dst     = destination_texture,
    .dst_mip = 0,
    // zero width/height/depth = rest of the source mip; zero layer_count = one
};
gpu::cmd_copy_texture(&commands, &level_copy)!;
```

Applications supply valid usage, alignment, bounds, and queue access. Copies
resolve library handles and protect argument lowering. They do not transition
textures or make results host-visible; record a barrier for each.

The rules for these calls are contracts: a violation panics in safe builds.
A `BufferCopyDesc.src` span must not be larger than its `dst` span. For the
buffer-texture copies, `aspect` is a defined aspect the format has, `mip`
is below the texture's mip count, the region lies within the mip extent and
the texture's array layers, and the buffer span holds the whole region. A 3D
texture uses layer zero and selects depth with `z` and `depth`; a 2D texture
uses `z` zero and depth at most one. `row_length_texels` is zero or at least the
copy width.

Regions are in texels. The buffer side holds tightly packed rows unless
`row_length_texels` sets a longer pitch, then slices (3D depth or array
layers) back to back. For block-compressed formats the same rules apply in
blocks: `x`, `y`, and `row_length_texels` are block multiples; `width` and
`height` are block multiples or reach the mip edge; a row holds
`ceil(row_texels / 4)` blocks and a slice `ceil(height / 4)` rows, so a 1x1
tail mip still occupies one block. The span offset is a multiple of the
texel or block byte size and of four. Misaligned buffer offsets return
`INVALID_RESOURCE_STATE` before either copy direction records commands.

`cmd_clear_color_texture` clears a whole mip of an uncompressed color
texture with transfer-destination usage. Supply a `ColorTextureClear`.
The default range covers every layer of mip zero. A zero layer count
extends to the end from the selected base layer. A volume clears all
depth slices. Set `unsigned_integer` and use `color.uint_rgba` for unsigned
formats. Use `color.rgba` for floating and normalized formats. Record on
a graphics or compute queue outside a pass, with the same destination
layout and synchronization as a buffer upload. The texture must be
single-sampled and allow access by that queue. An incompatible queue,
usage, format, sample count, color type or mip or layer range returns
`INVALID_RESOURCE_STATE` in every build and records nothing.

`cmd_copy_texture` copies one region between two textures of equal format and
sample count. The source needs `transfer_src` usage and the destination
`transfer_dst`; the effective layouts are `TRANSFER_SOURCE` and
`TRANSFER_DESTINATION`. Source and destination mip, base layer and offset are
independent; width, height, depth and layer count are shared. Both
textures must be 3D or both not; a 3D copy uses layer zero. For
block-compressed formats offsets are block multiples, and the extent is a
block multiple or reaches the mip edge on each side, so a 1x1 tail mip copies
whole. A region inside one texture must not overlap itself. These rules, and the
aspect rules of the format, are contracts: a violation panics in safe builds.

## Compute

```c3
gpu::cmd_bind_pipeline(&commands, compute_pipeline)!;
gpu::cmd_dispatch(&commands, root_address, { groups_x, 1, 1 })!;
gpu::cmd_dispatch_indirect(&commands, root_address, args_span)!;   // one DispatchIndirectCommand
gpu::cmd_dispatch_generated(&commands, records_span, count_span, max_count)!;
```

`root_address` is pushed unchanged; zero is allowed. Every direct dispatch,
draw, mesh draw, and trace also takes a trailing `char[] inline_root` (default empty),
pushed after the root header; see
[shader ABI](../shader_abi.md#inline-payload). Group counts must fit
`DeviceCaps.max_compute_work_group_count`. Indirect argument memory is a
caller-owned span made visible with a barrier to `.indirect`.

`inline_root` has a length that is a multiple of four and at most
`INLINE_ROOT_CAPACITY`, and it must fit `ROOT_PUSH_CAPACITY` after the bound
pipeline's header. These are contracts: a violation panics in safe builds.

When the bound pipeline was created with c3sl reflection data
(`ShaderDesc.reflection`), each GPU pointer in the pushed block, in the root
header or in the inline payload, must be a multiple of the alignment that
`EntryReflection.push_pointers` gives for it: the alignment of the type that it
points to. The zero address passes. This is a contract for every direct and
indirect dispatch, draw, mesh draw, and trace: a violation panics in safe
builds, and the message names the offset, the alignment, and the address.
Generated work is not checked, because the GPU writes its push blocks. See
[shader ABI](../shader_abi.md#root-records).

## Render passes

```c3
gpu::AttachmentViewDesc view_desc = { .texture = target, .mip_level = 0, .array_layer = 0 };
gpu::AttachmentViewHandle view = gpu::create_attachment_view(&device, &view_desc)!;
defer (void)gpu::destroy_attachment_view(&device, view);

gpu::ColorTargetDesc[1] colors = {{
    .view     = view,
    .load_op  = gpu::LoadOp.CLEAR,
    .store_op = gpu::StoreOp.STORE,
    .clear    = { .rgba = { 0, 0, 0, 1 } },
}};
gpu::DepthTargetDesc depth = {          // stencil ops default to LOAD / STORE
    .view     = depth_view,
    .load_op  = gpu::LoadOp.CLEAR,
    .store_op = gpu::StoreOp.DONT_CARE,
    .clear    = { .depth = 1.0f },
};
gpu::RenderPassDesc pass = {
    .colors = colors[..],
    .depth  = &depth,          // null for no depth
};

gpu::cmd_begin_render_pass(&commands, &pass)!;
gpu::cmd_bind_pipeline(&commands, pipeline)!;
gpu::cmd_set_graphics_state(&commands, &state)!;
// draws ...
gpu::cmd_end_render_pass(&commands)!;
```

A zero `width` and `height` select the first color attachment's extent, or
the depth attachment's when there is no color target. Explicit values must
fit every attachment. `render_geometry_state` still takes explicit
dimensions.

`desc.colors` holds at most `MAX_COLOR_ATTACHMENTS` entries. `width` and
`height` are both zero or both nonzero, and a zero extent needs at least one
attachment. These are contracts: a violation panics in safe builds.

The required order inside a pass: bind a compatible pipeline, set a
complete `GraphicsState`, draw. Pass begin does not bind, set, or
transition anything. Attachments must already be in `COLOR_ATTACHMENT` or
`DEPTH_ATTACHMENT` layout. Pipeline compatibility is the ordered color
formats, depth format, and sample count. `ColorTargetDesc.resolve_view`
names a single-sample target for a multisample attachment.

### Resolving multisample attachments

A colour resolve averages float and normalized formats and takes sample 0 of
`R8_UINT`, `R16_UINT` and `R32_UINT`. A depth resolve writes one value per
pixel, selected by `DepthTargetDesc.resolve_mode`:

```c3
gpu::DepthTargetDesc depth = {
    .view         = multisample_depth_view,
    .load_op      = gpu::LoadOp.CLEAR,
    .store_op     = gpu::StoreOp.STORE,
    .clear        = { .depth = 1.0f },
    .resolve_view = depth_view,                          // single-sample, same format
    .resolve_mode = gpu::DepthResolveMode.SAMPLE_ZERO,
};
```

`SAMPLE_ZERO` is available on every device; `MIN` and `MAX` need the matching
bit of `DeviceCaps.depth_resolve_modes`, otherwise `cmd_begin_render_pass`
returns `UNSUPPORTED_FEATURE`. `resolve_mode` is a defined
`DepthResolveMode`. A depth resolve view must not be used with a format that
has a stencil aspect, because stencil is not resolved; a violation panics in
safe builds. The resolve view must be single-sample, of the attachment's
format and at least as large as the render area.

The resolve runs at the end of the pass in the colour-attachment-output
stage, reading the multisample source with colour-attachment read access and
writing the target with colour-attachment write access, for depth as for
colour. A depth image that takes part in a resolve, as source or as target,
is therefore moved through a `DEPTH_ATTACHMENT` state whose stages name
`color_output` as well as `depth_output`:

```c3
gpu::TextureState resolve_state = {
    .layout = gpu::TextureLayout.DEPTH_ATTACHMENT,
    .stages = { .depth_output, .color_output },
    .access = { .read, .write },
};
```

Use that state for every barrier into and out of the image around the passes
that resolve, including the first transition from `UNDEFINED` and the barrier
between a pass that resolved the source and a later pass that loads and
writes it. The library adds the colour-attachment access flags to a
`DEPTH_ATTACHMENT` state that names `color_output`. A state with `depth_output`
alone does not cover the resolve and leaves a write-after-write hazard on the
target under synchronization validation.

`ClearColor` is a union: `rgba` for float and normalized formats,
`uint_rgba` for integer formats.

Swapchain images come with an `AttachmentViewHandle` in `AcquiredImage`.
`create_attachment_view` is for application textures. Destroy attachment
views after their last submitted use retires.

## Graphics state

```c3
gpu::GraphicsState state = gpu::render_geometry_state(width, height);
state.color.targets = targets[..];
state.stencil = {
    .test_enable = true,
    .front = gpu::stencil_face(gpu::CompareOp.EQUAL, gpu::StencilOp.KEEP, 1),
    .back  = gpu::stencil_face(gpu::CompareOp.EQUAL, gpu::StencilOp.KEEP, 1),
};
gpu::cmd_set_graphics_state(&commands, &state)!;

gpu::Viewport half = { .width = width / 2.0f, .height = (float)height, .max_depth = 1.0f };
gpu::cmd_set_viewport(&commands, &half);
gpu::ScissorRect clip = { .x = 10, .y = 10, .width = 100, .height = 100 };
gpu::cmd_set_scissor(&commands, &clip);
```

`cmd_set_graphics_state` applies the whole packet. `cmd_set_viewport` and
`cmd_set_scissor` override one field each after a complete state exists. An
enabled stencil test requires valid `CompareOp` and `StencilOp` values and
a compatible stencil attachment. The application must ensure that a stencil
`LOAD` reads defined contents; a `DONT_CARE` store leaves them undefined.
The library does not track stencil content history.
Binding a pipeline or beginning a pass does not reset state. Fields are
described in [shaders and pipelines](shaders_and_pipelines.md#graphics-pipelines).

`render_geometry_state` takes `width` and `height` in `[1, int::max]` and
returns the state directly. `state.color.targets` holds at most
`MAX_COLOR_ATTACHMENTS` entries. These are contracts: a violation panics in
safe builds.

## Draws

All draws take a vertex root and a fragment root, pushed unchanged, and an
optional trailing `inline_root` payload. Zero roots are allowed.

```c3
gpu::cmd_draw(
    commands:       &commands,
    vertex_root:    vroot,
    fragment_root:  froot,
    vertex_count:   36,
    instance_count: 1,
)!;

gpu::cmd_draw_indexed(
    commands:       &commands,
    vertex_root:    vroot,
    fragment_root:  froot,
    index_span:     index_span,
    index_count:    36,
    instance_count: 1,
    index_type:     gpu::IndexType.U16,   // default U32
)!;

gpu::cmd_draw_indirect(
    commands:      &commands,
    vertex_root:   vroot,
    fragment_root: froot,
    args:          args_span,      // DrawIndirectCommand[draw_count]
    draw_count:    draw_count,
)!;

gpu::cmd_draw_indexed_indirect_count(
    commands:       &commands,
    vertex_root:    vroot,
    fragment_root:  froot,
    args:           args_span,
    count_span:     count_span,    // one uint written by the GPU
    max_draw_count: max_draws,
    index_span:     index_span,
)!;
```

`cmd_draw_indexed_indirect` is the counted form without the count span.
Indirect draw counts must fit `DeviceCaps.max_draw_indirect_count`;
`cmd_draw_indexed_indirect_count` needs `DeviceCaps.draw_indirect_count`.

## Mesh draws

```c3
gpu::cmd_bind_pipeline(&commands, mesh_pipeline)!;
gpu::cmd_set_graphics_state(&commands, &state)!;
gpu::cmd_draw_mesh_tasks(
    commands:      &commands,
    mesh_root:     meshlet_root,
    fragment_root: material_root,
    groups:        { meshlet_count, 1, 1 },
)!;
gpu::cmd_draw_mesh_tasks_indirect(
    commands:      &commands,
    mesh_root:     meshlet_root,
    fragment_root: material_root,
    args:          mesh_args_span,      // DrawMeshTasksIndirectCommand records
    draw_count:    1,
)!;
gpu::cmd_draw_mesh_tasks_indirect_count(
    commands:       &commands,
    mesh_root:      meshlet_root,
    fragment_root:  material_root,
    args:           mesh_args_span,
    count_span:     count_span,
    max_draw_count: 2,
)!;
```

Mesh draws need a bound mesh pipeline, a render pass, and a complete
graphics state. `groups` are task work groups when the pipeline has a task
shader, else mesh work groups; each axis and the product must fit the
`DeviceCaps.mesh_shaders` limits.
Indirect records are 12-byte `DrawMeshTasksIndirectCommand` values made
visible with a barrier to `.indirect`; the count form needs
`DeviceCaps.draw_indirect_count`.

## Generated work

Generated records carry roots and arguments together
(`GeneratedDrawRecord`, `GeneratedDrawIndexedRecord`,
`GeneratedDispatchRecord`). They need `DeviceCaps.generated_work` and a
reservation on the allocator, made while it is idle:

```c3
gpu::GeneratedWorkReservationDesc reservation = {
    .pipeline              = pipeline,
    .kind                  = gpu::GeneratedWorkKind.DRAW_INDEXED,
    .max_commands_per_list = 4096,   // records one call may read
    .concurrent_lists      = 3,      // generated calls in flight at once
};
gpu::reserve_generated_work(&allocator, &reservation)!;
...
gpu::cmd_draw_indexed_generated(
    commands:       &commands,
    records:        records_span,
    count_span:     count_span,
    max_draw_count: 4096,
    index_span:     index_span,
)!;
...
gpu::release_generated_work(&allocator, pipeline, gpu::GeneratedWorkKind.DRAW_INDEXED)!;
```

`reserve_generated_work` needs a defined `kind`, nonzero `max_commands_per_list`
and `concurrent_lists`, a pipeline of the matching kind (graphics for draws,
compute for dispatches), and a `max_commands_per_list` within
`DeviceCaps.max_generated_work_count`. `release_generated_work` needs a defined
`kind`. These are contracts: a violation panics in safe builds.

The backend derives and owns the private storage. Each generated call in
flight holds one unit of `concurrent_lists` until its command unit
retires, so two calls in one list use two units. Reserving the same key
again replaces the reservation. The reservation table holds 64 units per
command buffer; exceeding it returns `COMMAND_ALLOCATOR_CAPACITY_EXCEEDED`.
If a single preprocessing buffer exceeds `DeviceCaps.max_buffer_size`,
`reserve_generated_work` returns `UNSUPPORTED_FEATURE` and keeps any previous
reservation for that key.
A generated call that exceeds its reservation returns
`GENERATED_SCRATCH_EXHAUSTED` and records nothing.

## Acceleration-structure commands

Valid outside a render pass on graphics or compute queues. The allocator
must have `max_acceleration_structure_geometries_per_build` at least the
geometry count (one for a TLAS).

```c3
gpu::cmd_build_acceleration_structure(&commands, &build_desc)!;
gpu::cmd_update_acceleration_structure(&commands, &build_desc)!;               // in place; allow_update
gpu::cmd_build_acceleration_structure_indirect(&commands, &build_desc, ranges_span)!;
gpu::cmd_update_acceleration_structure_indirect(&commands, &build_desc, ranges_span)!;
gpu::cmd_clone_acceleration_structure(&commands, source, destination)!;
gpu::cmd_write_compacted_size(&commands, source, size_span)!;                  // one ulong; allow_compaction
gpu::cmd_compact_acceleration_structure(&commands, source, compacted)!;        // compacted: created with that compacted_size
```

`AccelerationStructureBuildDesc` names the destination, ordered geometry
build inputs (or an instance span and count for a TLAS), and caller scratch.
Direct builds carry actual counts; indirect builds carry CPU maxima and
read one `AccelerationStructureIndirectBuildRange` per geometry from
`ranges_span`. Clone uses no scratch.

The rules for these calls are contracts: a violation panics in safe builds.
Every geometry in `AccelerationStructureBuildDesc` names a defined kind with
nonzero primitive counts. A triangle geometry has a nonzero `vertex_count`
and a `vertex_stride` of at least 12; an AABB geometry has a `stride` of at
least 24; and `(count - 1) * stride` plus the element size fits `usz`. The
build matches the destination: a TLAS takes no geometries and between one
and its `max_instance_count` instances; a BLAS takes exactly its geometries,
each of its kind, within its maxima, with a transform exactly when the
destination has one, no indices and at least three vertices per primitive for
non-indexed triangles, and no instances. An update destination was created
with `allow_update`. A clone's source and destination are distinct and the
destination storage is at least as large as the source's. The source of a
compaction was created with `allow_compaction` and is no compacted copy; its
destination was created with a nonzero `compacted_size`. A compacted copy is
never a build or update destination.

`cmd_write_compacted_size` writes through a transfer: order the source's build
before it with an `.acceleration_structure_build` barrier, and read the value
behind a `.transfer` barrier to `.host`. Compaction itself, like a clone, belongs
to the `.acceleration_structure_build` stage.

None of these insert barriers. Order them with
`.acceleration_structure_build` on both sides of a `Barrier`. Keep the destination
and every named span valid through their last GPU use, including scratch reuse.
Dependent clone and compatible update commands may be recorded before the
producer's completion is polled. Source construction must precede their GPU
execution; the application supplies compatible updates. Details: [memory and resources](memory_and_resources.md#acceleration-structures).

## Ray tracing commands

Valid outside a render pass on a graphics or compute queue whose native
family supports compute. A ray-tracing pipeline must be bound.

```c3
gpu::cmd_bind_pipeline(&commands, ray_pipeline)!;
gpu::cmd_set_ray_tracing_pipeline_stack_size(&commands, stack_bytes)!;   // dynamic_stack_size pipelines only; stack_bytes fits uint
gpu::cmd_trace_rays(
    commands:             &commands,
    root:                 root_address,
    shader_binding_table: &sbt,
    dimensions:           { width, height, 1 },
)!;
gpu::cmd_trace_rays_indirect(
    commands:             &commands,
    root:                 root_address,
    shader_binding_table: &sbt,
    args:                 dims_span,      // TraceRaysIndirectCommand
)!;
gpu::cmd_trace_rays_indirect2(&commands, root_address, packet_span);   // TraceRaysIndirectCommand2
```

`cmd_trace_rays` pushes the root to all six stages. Dimensions must fit
`RayTracingPipelineCaps.max_ray_dispatch_dimensions` and their product
`max_ray_dispatch_invocation_count`. The indirect forms need
`indirect_dispatch` and `indirect2_dispatch` respectively; the argument
span is four-byte aligned and made visible with a barrier to `.indirect`.
The library never reads the packet back.

`shader_binding_table` is not null, and each of its regions is either the
zero value with stride 0 or a span with a nonzero size. The value passed to
`cmd_set_ray_tracing_pipeline_stack_size` fits `uint`. These are contracts: a
violation panics in safe builds.

The stack-size value persists across binds of other dynamic-stack ray
pipelines and is invalidated by binding a static-stack ray pipeline.

## Labels

```c3
gpu::cmd_begin_label(&commands, "shadow pass", { 1, 0.5f, 0, 1 });
...
gpu::cmd_end_label(&commands);
```

No-ops without debug-utils support. Nesting must balance before ending the
command list; label text is borrowed only for the begin call.

## Faults

| Cause | Fault |
|---|---|
| wrong token phase or unbalanced pass | `COMMAND_RECORDING_ERROR` |
| unusable pipeline snapshot, incompatible implementation state, misaligned buffer offset in a texture copy or incompatible color clear | `INVALID_RESOURCE_STATE` |
| unavailable capability or native procedure | `UNSUPPORTED_FEATURE` |
| every unit held by unsubmitted lists, or geometry capacity exceeded | `COMMAND_ALLOCATOR_CAPACITY_EXCEEDED` |
| generated reservation exceeded | `GENERATED_SCRATCH_EXHAUSTED` |
| every free unit still in flight | `DEVICE_BUSY` |

A zero, stale, foreign, or consumed handle terminates instead of returning a
fault; see [conventions](index.md#conventions).

A fallible `cmd_*` call that returns a fault records nothing.

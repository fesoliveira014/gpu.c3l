# Shader ABI

[Documentation](index.md) › Shader ABI

The shader ABI is the byte contract between C3 code, SPIR-V, and the
backend. It has three parts:

1. A **root pointer** pushed to every dispatch, draw, or trace.
2. **std430 records** reached through that pointer.
3. **Heap indices** for textures, samplers, and acceleration structures.

There are no descriptor sets to build. The backend binds one global heap;
shaders index into it with values stored in root data.

## Root push

Every pipeline layout has one push-constant range of `ROOT_PUSH_CAPACITY`
(128) bytes. The root-address header occupies the start; the inline payload
bytes follow it directly, from `INLINE_ROOT_OFFSET_COMPUTE` (8) for compute
and ray tracing and `INLINE_ROOT_OFFSET_GRAPHICS` (16) for graphics. Shaders
that read push constants declare the header for their pipeline kind first,
exactly, and any payload members at or after the header end. The capacity is
128 minus the header: `INLINE_ROOT_CAPACITY` (120) for compute and ray
tracing, 112 for graphics.
Mesh and task shaders use the graphics header; `vertex_root_gpu` carries
the root passed as `mesh_root`.

Compute and ray tracing header, 8 bytes:

```glsl
layout(push_constant) uniform Push {
    uint64_t root_gpu;
} pc;
```

Graphics header, 16 bytes:

```glsl
layout(push_constant) uniform Push {
    uint64_t vertex_root_gpu;
    uint64_t fragment_root_gpu;
} pc;
```

The C3 side passes the addresses directly:

```c3
gpu::cmd_dispatch(&commands, root_address, { 64, 1, 1 })!;
gpu::cmd_draw(
    commands:       &commands,
    vertex_root:    vertex_root,
    fragment_root:  fragment_root,
    vertex_count:   3,
    instance_count: 1,
)!;
```

A c3sl shader takes `ComputePush{Root}` or
`GraphicsPush{VertexRoot, FragmentRoot}` from `gpu` as its push parameter.
They have the layout of `RootPush` and `GraphicsRootPush`, with a typed
pointer to each root.

Zero is a valid root. The library never dereferences it. A shader that
receives zero must branch before reading through it.

### Inline payload

A direct command may carry a payload in the same push. `cmd_dispatch`,
`cmd_dispatch_indirect`, every `cmd_draw*`, and every `cmd_trace_rays*` take
a trailing `char[] inline_root` (default empty). `@inline_root(&value)`
borrows a value as bytes for the call; the command copies them immediately.
The length must be a multiple of 4, at most `INLINE_ROOT_CAPACITY`, and fit
`ROOT_PUSH_CAPACITY` after the bound pipeline's header. These are
contracts: a violation panics in safe builds. The application must also fit
the payload within the bound pipeline's reflected push block. Payload byte `n` is block byte `header + n`; a member that
needs 16-byte alignment in a compute block therefore sits after 8 bytes of
payload padding.

```glsl
layout(push_constant) uniform Push {
    uint64_t root_gpu;
    layout(offset = 16) vec4 tint;
    uint material;
} pc;
```

```c3
struct TintRoot @packed {
    uint  _pad0;
    uint  _pad1;
    Vec4f tint;
    uint  material;
}

TintRoot tint = { .tint = { 1.0f, 0.5f, 0.5f, 1.0f }, .material = 3 };
gpu::cmd_dispatch(
    commands:    &commands,
    root:        root_address,
    groups:      { 64, 1, 1 },
    inline_root: gpu::@inline_root(&tint),
)!;
```

Payload offsets in the block are the header size plus the packed C3 struct
offsets, so the payload struct mirrors the block bytes from the header end.
Generated work updates the header only; payload bytes are unspecified after
`cmd_dispatch_generated` or `cmd_draw_generated`, and every direct command
pushes its own payload again.

A c3sl shader declares its push block as the header, then the payload:

```c3
struct TintPush {
    ComputePush{float[<4>]} header;    // the root pointer: here, the output colors
    TintRoot                payload;   // the bytes of gpu::@inline_root, from offset 8
}

fn void comp(TintPush push @Push, uint[<3>] id @GlobalInvocationId) @Compute @LocalSize(64, 1, 1) {
    TintRoot tint = push.payload;
    push.header.root[tint.material] = tint.tint;
}
```

The payload starts at the end of the header: offset 8 after `ComputePush`,
offset 16 after `GraphicsPush`, when the payload alignment is at most 8. A
C3 vector such as `Vec4f` has the alignment of its element, so the payload
members keep the offsets of the host struct: `tint` at 16 and `material` at
32, as in the GLSL block above.

## Root records

A root is a std430 struct at a `GpuAddress`. The shader casts the pushed
address to a buffer-reference block:

```glsl
layout(buffer_reference, std430, buffer_reference_align = 8) buffer ComputeRoot {
    uint64_t input_gpu;
    uint64_t output_gpu;
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

void main() {
    ComputeRoot root = ComputeRoot(pc.root_gpu);
    ...
}
```

The matching C3 struct must have identical offsets:

```c3
struct ComputeRoot {
    gpu::GpuAddress input_gpu;   // offset 0
    gpu::GpuAddress output_gpu;  // offset 8
    uint            count;       // offset 16
    uint            _pad0;
    uint            _pad1;
    uint            _pad2;       // size 32
}
```

Layout rules:

| Type | Size | Alignment |
|---|---:|---:|
| `uint`, `int`, `float`, `TextureIndex`, `SamplerIndex` | 4 | 4 |
| `u64`, `GpuAddress` | 8 | 8 |
| `vec2` | 8 | 8 |
| `vec4` | 16 | 16 |
| `mat4` | 64 | 16 |
| `T[N]` | N × stride | alignment of `T` |

Avoid `vec3`; `mat4` is the only matrix type and is column-major (`Mat4f`
is `std::math::Matrix4f`, which stores `m00`, `m10`, `m20`, `m30` first).
An array's stride is the element size rounded up to the element alignment.
Pad explicitly where C3 packing and std430 differ. A c3sl shader reads the
C3 declaration itself, so only a GLSL shader repeats it; see
[shared declarations](#shared-declarations).

A root address must be a multiple of the alignment that the shader loads the
root with: `Root::alignment` for a c3sl shader, and `buffer_reference_align`
for a GLSL block. A whole allocation is 16-aligned. When several roots share
one allocation, round the offset of each root up to its alignment:

```c3
const usz SAMPLE_ROOT_OFFSET =
    (WriteRoot::size + SampleRoot::alignment - 1) / SampleRoot::alignment * SampleRoot::alignment;
gpu::GpuSpan sample_root = roots.subspan(SAMPLE_ROOT_OFFSET, SampleRoot::size);
```

A c3sl root has no std430 padding, so it can be smaller than its GLSL form,
and roots that were aligned back to back can lose their alignment. With a
misaligned root, the shader can read wrong values.

When a pipeline has c3sl reflection data (`ShaderDesc.reflection`), safe
builds check the address of each pointer in the push block against
`EntryReflection.push_pointers` and panic on a misaligned one (see
[compute commands](api/commands_and_rendering.md#compute)). A shader without
reflection data, such as a GLSL shader, is not checked. Neither is a record
that a shader reaches through a pointer stored in GPU memory: place it at a
multiple of `Type::alignment` yourself.

## Data behind the root

A root usually holds addresses of larger arrays. Declare those blocks in the
shader. `include/shaders/buffer_reference.glsl` supplies four macros, each
expanding to one std430 block with a single member (`value` for a record,
`values[]` for an array):

```glsl
#include "buffer_reference.glsl"

GPU_DECLARE_READONLY_REF(CameraRef, Camera);          // { Camera value; }
GPU_DECLARE_READONLY_ARRAY_REF(MaterialTable, Material); // { Material values[]; }
GPU_DECLARE_WRITEONLY_ARRAY_REF(OutputTable, vec4);

Camera camera     = CameraRef(root.camera_gpu).value;
Material material = MaterialTable(root.materials_gpu).values[index];
OutputTable(root.output_gpu).values[index] = shaded;
```

A reference is an address and nothing more. It has no length, no bounds
check, no ownership. Pass counts as ordinary root fields and test them in
the shader:

```text
root MaterialRoot {
    GpuAddress materials_gpu;
    uint       material_count;
    uint       _pad0;
}
```

```c3
gpu::MappedGpuSpan mapped = gpu::mapped_gpu_span(&device, material_span)!;
root.materials_gpu  = mapped.address;
root.material_count = material_count;
gpu::flush_mapped_span(&device, root_span)!;
```

Alignment: the macros use the extension default of 16-byte reference
alignment. A whole allocation is 16-aligned, but a `subspan` is not.
For a single record at a smaller offset, declare the block yourself with
`buffer_reference_align`. Array accesses use the element's own alignment and
are unaffected.

## Textures and samplers

`include/shaders/descriptor_heap.glsl` declares the global heap and helper
functions. Multisample textures have their own include,
[below](#multisample-textures):

| Binding (set 0) | Contents |
|---:|---|
| 0 | sampled 2D textures |
| 1 | storage 2D images |
| 2 | samplers (also viewed as shadow samplers) |
| 3 | sampled 3D textures |
| 4 | storage 3D images |
| 5 | acceleration structures (opt-in) |
| 6 | sampled cube textures |

Store a `TextureIndex` and `SamplerIndex` in root data and sample with the
helpers:

```glsl
#include "descriptor_heap.glsl"

// fragment stage: implicit LOD
vec4 color = sample_texture_2d_implicit(root.albedo, root.sampler, uv);

// compute stage: explicit LOD 0
vec4 color = sample_texture_2d(root.albedo, root.sampler, uv);

// storage image
vec4 v = load_storage_texture(root.image, coord);
store_storage_texture(root.image, coord, v * 2.0);

// depth compare; sampler must have compare_enable
float lit = sample_shadow_2d(root.shadow_map, root.shadow_sampler, vec3(uv, depth));

// integer fetch: a stencil-aspect view or an integer color format
uint id = gpu_fetch_uint(root.stencil_mask, ivec2(coord), 0);
```

Reading a storage image needs
`TextureFormatFeatures.storage_read_without_format` for its format; ask
`get_texture_format_support`.

`gpu_fetch_uint` reads binding 0 through a `utexture2D` alias, the same
aliasing the shadow sampler uses on binding 2, so integer-format textures
published with `create_texture_view` are readable without a sampler.

3D variants are `sample_texture_3d`, `sample_texture_3d_implicit`,
`load_storage_texture_3d`, and `store_storage_texture_3d`. Cube views are
sampled by direction with `sample_texture_cube` (LOD 0),
`sample_texture_cube_lod` (explicit LOD), and `sample_texture_cube_implicit`;
the hardware selects the face and filters across face edges. To index the
heap arrays directly use `GPU_HEAP_SLOT(index)`: a live index is the slot
plus one, and zero is invalid.

On the C3 side:

```c3
gpu::TextureView view = gpu::create_texture_view(&device, texture, null)!;
root.albedo  = view.index;                              // TextureIndex
root.sampler = gpu::intern_sampler(&device, &sampler_desc)!; // SamplerIndex
```

The indices carry no ownership. Keep the `TextureView` alive while any
shader can read its index; a destroyed view's slot is reused at once. A
sampler index lives until the device is destroyed.

### c3sl shaders

A c3sl shader imports `gpu::shader`
(`gpu/shader/heap.c3sl`). The module shares the GLSL header's heap bindings.
The C3 names include `sample_2d`, `sample_2d_implicit`, `sample_3d`,
`sample_cube`, `sample_shadow_2d`, `fetch_uint`, `load_storage`,
`store_storage` and the 3D storage helpers. The c3sl module alone provides
`fetch_3d`, `size_2d`, `size_3d`, `storage_size_2d` and `storage_size_3d`.
These helpers take a `TextureIndex`. Sampling also takes a `SamplerIndex`.

```c3
fn float[<4>] frag(GraphicsPush{float[<4>], FragRoot} push @Push, float[<2>] uv @Location(0)) @Fragment {
    FragRoot root = push.fragment_root.load();
    return shader::sample_2d(root.texture_index, root.sampler_index, uv);
}
```

`GpuAddress` comes from the c3sl support library, so a `GpuPtr` in a shared
struct and a `GpuAddress` from the host are the same type.

### Multisample textures

A sampled multisample texture (`TextureUsage` with `color_attach` or
`depth_attach` and `sampled`) is published at binding 0 like any sampled
view. Its image type in SPIR-V is multisampled, so shaders access it through
`include/shaders/multisample_heap.glsl` instead of the 2D helpers. The file
includes `descriptor_heap.glsl` and adds two aliases of binding 0 and two
fetch helpers:

```glsl
#include "multisample_heap.glsl"

// float, normalized and depth formats; depth returns its value in .x
vec4 sample_color = gpu_fetch_ms(root.color_ms, ivec2(gl_FragCoord.xy), sample_index);

// unsigned-integer color formats
uint layer_mask = gpu_fetch_ms_uint(root.layers_ms, ivec2(gl_FragCoord.xy), sample_index);
```

`gpu_texture_ms_heap` and `gpu_utexture_ms_heap` are the arrays behind them.
A multisample texture has no sampler, no filtering and one mip, so `texelFetch`
by sample index is the only access. The aliases live in a separate include
because declaring them adds an unused variable to every module that includes
them; a stage that includes only `descriptor_heap.glsl` compiles to the same
SPIR-V as before. The sample index must be below the texture's sample count.
Texture state follows the usual rule: a sampled-only multisample texture is
read in the sampled layout.

A c3sl shader calls `shader::fetch_ms` and `shader::fetch_ms_uint`, with the
same arguments: a `TextureIndex`, the texel, and the sample index.
`gpu::shader` declares the two multisample views of binding 0.

## Acceleration structures

Ray-query shaders include `ray_query.glsl`; ray-tracing pipeline shaders
include `ray_tracing.glsl`. Both declare binding 5 and the helpers below.
Ordinary shaders do not enable the extensions.

```glsl
#include "ray_query.glsl"

rayQueryEXT query;
GPU_RAY_QUERY_INITIALIZE(
    query, root.tlas_index, gl_RayFlagsNoneEXT, 0xffu,
    origin, 0.0, direction, 1000.0);
while (rayQueryProceedEXT(query)) {
    if (GPU_RAY_QUERY_CANDIDATE_IS_AABB(query)) {
        float t;
        if (intersect_procedural(origin, direction, t)) {
            GPU_RAY_QUERY_CONFIRM_AABB(query, t);
        }
    }
}
```

`GPU_ACCELERATION_STRUCTURE(index)` yields the `accelerationStructureEXT`
for `traceRayEXT`. An `AccelerationStructureIndex` comes from
`AccelerationStructureView.index`; zero is invalid.

`AccelerationStructureInstance` is the 64-byte TLAS instance record: three
row-major `vec4` transform rows, packed custom index and mask, packed record
offset and flags, and a BLAS `GpuAddress`. CPU code packs it with
`make_acceleration_structure_instance`; shaders use
`gpu_make_acceleration_structure_instance`.

A c3sl shader calls `shader::init_ray_query`, which starts a ray query on the
acceleration structure of an `AccelerationStructureIndex`, and
`shader::make_acceleration_structure_instance`. `c3slc` leaves out what an
entry point does not reach, so a shader that never uses a ray query does not
declare binding 5.

## Indirect records

`gpu.c3i` declares every GPU-written argument record, and
`include/shaders/generated/shader_abi.glsl` has its GLSL twin:

| Record | Bytes | Consumed by |
|---|---:|---|
| `DrawIndirectCommand` | 16 | `cmd_draw_indirect` |
| `DrawIndexedIndirectCommand` | 20 | `cmd_draw_indexed_indirect`, `..._count` |
| `DispatchIndirectCommand` | 12 | `cmd_dispatch_indirect` |
| `TraceRaysIndirectCommand` | 12 | `cmd_trace_rays_indirect` |
| `TraceRaysIndirectCommand2` | 104 | `cmd_trace_rays_indirect2` |
| `AccelerationStructureIndirectBuildRange` | 16 | `cmd_build_acceleration_structure_indirect` |
| `GeneratedDrawRecord` | 32 | `cmd_draw_generated` |
| `GeneratedDrawIndexedRecord` | 40 | `cmd_draw_indexed_generated` |
| `GeneratedDispatchRecord` | 24 | `cmd_dispatch_generated` |

Shared-root indirect draws pass one vertex and fragment root to every draw;
index per-draw data with `gl_DrawID`. Generated records carry their own
roots.

## Shared declarations

A c3sl shader and the C3 program read the same declarations. Put them in a
`.c3i` file: `c3c` reads it for the program, and `c3slc` reads it for the
shader. Nothing is generated, so each declaration exists one time. `c3slc`
checks the layout of each type that an entry point uses, with the
validation profile (`scalar` by default, `std430` as an option). The binding
that it writes repeats the C3 offsets as `$assert` checks.

```c3
module my_app;
import c3sl, gpu;

const uint TILE = 64;

typedef MaterialIndex = uint;

struct Material {
    float[<4>]   base_color;
    TextureIndex albedo;
    SamplerIndex sampler;
    uint         _pad0;
    uint         _pad1;
}

struct TileRoot {
    GpuPtr{Material} materials;
    GpuPtr{float}    output;
    uint             count;
    MaterialIndex    material;
}
```

The shader imports the shared module:

```c3
module my_app::tile;
import c3sl, gpu, my_app;

fn void comp(ComputePush{TileRoot} push @Push, uint[<3>] id @GlobalInvocationId)
    @Compute @LocalSize(my_app::TILE, 1, 1) {
    TileRoot root = push.root.load();
    if (id.x >= root.count) return;
    Material material = root.materials[(uint)root.material];
    root.output[id.x] = material.base_color.x;
}
```

`c3slc` writes `tile.comp.spv` and the binding `tile.c3`. The program takes
the SPIR-V, the entry point name, and the layout need from the binding:

```c3
gpu::ShaderDesc shader = {
    .spirv                     = tile::COMP_SPIRV[..],
    .entry_point               = tile::COMP,
    .needs_scalar_block_layout = tile::COMP_NEEDS_SCALAR_BLOCK_LAYOUT,
};
```

These examples pass `c3slc` and `spirv-val --target-env vulkan1.3`, and the
shared file, the binding, and the program compile with `c3c` 0.8.6.

The field types are `uint`, `int`, `float`, `ulong`, `float[<2>]`
(`vec2`), `float[<4>]` (`vec4`), `Matrix4f` (`mat4`), `GpuAddress` or
`GpuPtr{Type}`, `TextureIndex`, `SamplerIndex`,
`AccelerationStructureIndex`, a struct, and a fixed array of these. A file
that imports both `c3sl` and `gpu` names `GpuAddress`, `Vec4f`, and `Mat4f`
with a module prefix, such as `gpu::GpuAddress`, because both libraries
declare these names.

### GLSL shaders

GLSL shaders keep working: pipeline creation takes any valid SPIR-V that
follows this contract. A GLSL shader includes the library records and
declares its own types by hand, to match the C3 side:

```glsl
#include "generated/shader_abi.glsl"
```

The `gpu_shaders` tool compiles them:

```sh
c3c build gpu_shaders --path lib/gpu.c3l/tools/gpu_shaders
lib/gpu.c3l/tools/gpu_shaders/build/gpu_shaders --shader-dir shaders
```

`--shader-dir` compiles every `<stem>.<stage>.glsl` in the directory to
`<stem>.spv` beside it (`--spv-out` selects another directory); the stage is
the inner suffix (`.comp`, `.vert`, `.frag`, `.mesh`, `.task`, `.rgen`,
`.rmiss`, `.rchit`, `.rahit`, `.rint`, `.rcall`). The library's
`include/shaders` directory is located from the tool's own path; pass
`--include <dir>` for additional include directories, or when the tool runs
from somewhere other than its build directory. `GLSLC` selects the compiler
binary.

## Pipeline validation

Pipeline creation reflects the selected entry point and rejects with
`SHADER_INVALID` when:

- the push block is present but does not start with the exact compute or
  graphics header (offsets, 64-bit unsigned scalars), has a member inside
  the header, or is larger than `ROOT_PUSH_CAPACITY`;
- a descriptor set other than set 0 is declared, or set 0 does not match the
  heap convention;
- the entry point or execution model is missing.

Binding 5 on a device without ray features returns `UNSUPPORTED_FEATURE`.

Header members must be flat unsigned 64-bit addresses. Payload members after
the header are not shape-checked; the application owns their layout.

# Getting started

[Documentation](index.md) › Getting started

Two programs. The first doubles an array on the GPU with no window. The
second draws a triangle in an SDL3 window. Each is walked through in
sections; the complete sources are linked. Terms link to
[concepts](concepts.md) at their first use.

Targets: C3 0.8.6, `linux-x64` or `windows-x64`, Vulkan 1.3.

## Prerequisites

- `c3c --version` reports 0.8.6.
- A Vulkan 1.3 loader and driver at run time (nothing links the loader; see
  [runtime](api/runtime_and_devices.md#runtime)). On a headless Linux box,
  lavapipe works.
- [c3sl](https://github.com/fesoliveira014/c3sl), the shading language of
  the examples. Its compiler, `c3slc`, compiles the shaders. Its support
  library, `c3sl.c3l`, holds the types that the shaders and the program share.
  The install steps below get both.
- Git with submodule support and Python 3.
- `glslc` (Vulkan SDK or shaderc), only for shaders in GLSL (see
  [GLSL shaders](#glsl-shaders)).

## Install

Lay the application out like this:

```text
hello_gpu/
├── lib/
│   ├── gpu.c3l/          git submodule, or gpu-v<version>.c3l (file or unzipped directory)
│   ├── vk.c3l/           release artifact or submodule
│   ├── vma.c3l/          release artifact or submodule
│   ├── spvreflect.c3l/   release artifact or submodule
│   └── c3sl/             clone of the c3sl repository
├── shaders/
│   ├── doubler.c3i       declarations that the program and the shader share
│   ├── doubler.c3sl      the shader
│   └── generated/        written by c3slc
├── src/
│   └── main.c3
└── project.json
```

Download `gpu-v<version>.c3l` from the
[latest release](https://github.com/fesoliveira014/gpu.c3l/releases/latest)
and the `vk`, `vma` and `spvreflect` artifacts from their releases (the
`linux-x64` or `windows-x64` build of each), and put them in `lib/`. To use
the `gpu_shaders` tool for GLSL, unzip the `gpu` artifact into `lib/gpu.c3l/`.

c3sl has no release artifact. Its releases are git tags, such as `v0.1.0`.
Clone it at the commit that the `c3sl` component of `BUNDLE.json` in the
`gpu` artifact records, then build `c3slc`:

```sh
git clone https://github.com/fesoliveira014/c3sl lib/c3sl
git -C lib/c3sl checkout <commit>
c3c build c3slc --path lib/c3sl
```

To work from git instead, add the library as a submodule pinned to a release
tag, then download the native libraries git does not carry: the VMA static
libraries, and on Windows the spvreflect library:

```sh
git submodule add https://github.com/fesoliveira014/gpu.c3l lib/gpu.c3l
git -C lib/gpu.c3l checkout <tag>
git submodule update --init --recursive lib/gpu.c3l
git config -f .gitmodules submodule.lib/gpu.c3l.shallow true
python3 lib/gpu.c3l/scripts/fetch_vma_libs.py
python3 lib/gpu.c3l/scripts/fetch_spvreflect_lib.py   # Windows only
c3c build c3slc --path lib/gpu.c3l/lib/c3sl
```

In the git form the binding packages and c3sl sit at `lib/gpu.c3l/lib/`.
Add `"lib/gpu.c3l/lib"` to `dependency-search-paths` beside `"lib"`, and
use `lib/gpu.c3l/lib/c3sl` wherever this guide says `lib/c3sl`.

Both forms provide `gpu`, its three binding packages, c3sl, and the
`gpu_shaders` tool. `project.json` resolves the five packages and lists the
shared declarations and the generated binding as sources:

```json
{
  "langrev": "1",
  "dependency-search-paths": [ "lib", "lib/c3sl/lib" ],
  "dependencies": [ "gpu", "vk", "vma", "spvreflect", "c3sl" ],
  "output": "build",
  "wincrt": "static",
  "targets": {
    "hello_gpu": {
      "type": "executable",
      "sources": [ "src/main.c3", "shaders/doubler.c3i", "shaders/generated/doubler_pass.c3" ]
    }
  }
}
```

Keep `"wincrt": "static"` on Windows. The vendored VMA library is built against
the static CRT, and an MSVC archive links only into an executable built against
the same one — a mismatch surfaces as
`lld-link: error: /failifmismatch: mismatch detected for 'RuntimeLibrary'`, not as
a runtime bug.

## Step 1: double an array on the GPU

The examples below show manual setup. For a shorter bootstrap, use the bundled
[`DeviceContext`](util/device_context.md#headless-use) helper: it supplies a
runtime, supported device, queue, and command allocator for the same resource
and command calls. A [surface factory](util/device_context.md#presentation-use)
adds windowed presentation. Work submission and shutdown remain explicit.

Complete source:
[`examples/getting_started/src/main.c3`](https://github.com/fesoliveira014/gpu.c3l/blob/main/examples/getting_started/src/main.c3).
Shared declarations:
[`examples/getting_started/shaders/doubler.c3i`](https://github.com/fesoliveira014/gpu.c3l/blob/main/examples/getting_started/shaders/doubler.c3i).
Shader:
[`examples/getting_started/shaders/doubler.c3sl`](https://github.com/fesoliveira014/gpu.c3l/blob/main/examples/getting_started/shaders/doubler.c3sl).

### The shared declarations

The program and the shader use one declaration of each shared type. `c3c`
reads `shaders/doubler.c3i` for the program, and `c3slc` reads the same file
for the shader:

```c3
module hello_gpu::doubler;
import c3sl;

const uint GROUP_SIZE = 64;

<* The root record. The host writes it, and the shader reads it through the push block. *>
struct DoublerRoot {
    GpuPtr{float} input;
    GpuPtr{float} output;
    uint count;
}

struct DoublerPush {
    GpuPtr{DoublerRoot} root;
}
```

A `GpuPtr{T}` is a 64-bit [GPU address](concepts.md#gpu-addresses-and-root-pointers)
with the type of its target. The push block holds one address: the address
of the root record.

### The shader

```c3
module hello_gpu::doubler_pass;
import c3sl, hello_gpu::doubler;

fn void compute(DoublerPush push @Push, uint[<3>] id @GlobalInvocationId)
    @Compute @LocalSize(doubler::GROUP_SIZE, 1, 1) {
    DoublerRoot root = push.root.load();
    if (id.x < root.count) {
        root.output[id.x] = root.input[id.x] * 2.0f;
    }
}
```

A `.c3sl` file is valid C3. The attributes mark the entry point (`@Compute`),
its workgroup size, the push block, and the built-in values. `load` reads
the root record through its address, and an index reads or writes an element
of an array through its address.

### Compile the shader

```sh
mkdir -p shaders/generated
lib/c3sl/build/c3slc -o shaders/generated -I lib/c3sl/lib/c3sl.c3l -I shaders shaders/doubler.c3sl
```

`c3slc` writes one SPIR-V file for each entry point,
`doubler_pass.compute.spv`, and one C3 binding for the shader module,
`doubler_pass.c3`. The binding embeds the SPIR-V and declares the entry point
name and its reflection data. It also checks with `$assert` that `c3c` lays
out `DoublerRoot` and `DoublerPush` as the shader reads them. It declares no
copy of the shared types. A shader that imports `gpu::shader`, for the
texture heap, also needs `-I lib/gpu.c3l/gpu`. See
[c3sl shaders](shader_abi.md#c3sl-shaders).

### Runtime and device

```c3
gpu::RuntimeDesc runtime_desc = { .enable_vulkan_validation = true };
runtime_desc.application_name = "hello_gpu";
gpu::Runtime runtime = gpu::create_runtime(&runtime_desc)!;
defer (void)gpu::destroy_runtime(&runtime);

gpu::AdapterList adapters = gpu::enumerate_adapters(&runtime);
if (adapters.count == 0) return gpu::UNSUPPORTED_FEATURE~;
gpu::Adapter adapter = adapters.get(0);
gpu::Device device = gpu::create_device(&adapter)!;
defer (void)gpu::destroy_device(&device);
```

`enable_vulkan_validation` requests the Vulkan validation layer. Use it
during development; a zero `RuntimeDesc` leaves it off. Applications remain
responsible for valid GPU usage and resource lifetimes.

`create_device` with no descriptor selects default
[queues](concepts.md#queues) and no presentation. The `defer` lines destroy
in reverse order, which is the required order for
[handles](concepts.md#handles-and-ownership): children before parents.

### Memory

Three [allocations](concepts.md#memory-spans-and-mapping): input the CPU
writes, output the CPU reads, and the root record. The memory class of each
says who reads and writes it.

```c3
gpu::AllocationDesc input_desc = {
    .size         = COUNT * float::size,
    .alignment    = 16,
    .memory_class = gpu::MemoryClass.CPU_WRITE,
    .access       = { .compute },
    .debug_name   = "input",
};
gpu::AllocationDesc output_desc = input_desc;
output_desc.memory_class = gpu::MemoryClass.CPU_READ;
output_desc.debug_name = "output";

gpu::MappedGpuSpan input = gpu::allocate_mapped_memory(&device, &input_desc)!;
gpu::GpuAllocation input_allocation = input.span.allocation();
defer (void)gpu::free_allocation(&device, &input_allocation);
gpu::MappedGpuSpan output = gpu::allocate_mapped_memory(&device, &output_desc)!;
gpu::GpuAllocation output_allocation = output.span.allocation();
defer (void)gpu::free_allocation(&device, &output_allocation);
```

`access` names the queue roles that will touch the memory.
`allocate_mapped_memory` returns the span, its host mapping, and its
[GPU address](concepts.md#gpu-addresses-and-root-pointers) in one value;
`span.allocation()` names the token to free. Write the input through its
mapping and flush so the GPU sees it:

```c3
float* in_data = (float*)input.bytes.ptr;
for (uint i = 0; i < COUNT; i++) in_data[i] = (float)i;
gpu::flush_mapped_span(&device, input.span)!;
```

### Pipeline

The program imports the binding, `hello_gpu::doubler_pass`. The SPIR-V is
embedded at compile time and borrowed only for the create call:

```c3
gpu::ShaderDesc shader_desc = {
    .spirv       = doubler_pass::COMPUTE_SPIRV[..],
    .entry_point = doubler_pass::COMPUTE,
    .reflection  = &doubler_pass::COMPUTE_REFLECTION,
};
gpu::ComputePipelineDesc pipe_desc = { .shader = shader_desc };
gpu::PipelineHandle pipeline = gpu::create_compute_pipeline(&device, &pipe_desc)!;
defer (void)gpu::destroy_pipeline(&device, pipeline);
```

The reflection data is optional. With it, pipeline creation checks that the
stage, the workgroup size, the push block, and the bindings of the SPIR-V
match the binding (see [shaders and pipelines](api/shaders_and_pipelines.md)).

### Root data

Allocate the root record in mapped memory, fill it with the two array
addresses, and flush:

```c3
gpu::AllocationDesc root_desc = {
    .size         = DoublerRoot::size,
    .alignment    = DoublerRoot::alignment,
    .memory_class = gpu::MemoryClass.CPU_WRITE_GPU_LOCAL,
    .access       = { .compute },
    .debug_name   = "doubler_root",
};
gpu::MappedGpuSpan root = gpu::allocate_mapped_memory(&device, &root_desc)!;
gpu::GpuAllocation root_allocation = root.span.allocation();
defer (void)gpu::free_allocation(&device, &root_allocation);

DoublerRoot* record = (DoublerRoot*)root.bytes.ptr;
record.input  = { (c3sl::GpuAddress)gpu::get_span_address(&device, input.span) };
record.output = { (c3sl::GpuAddress)gpu::get_span_address(&device, output.span) };
record.count  = COUNT;
gpu::flush_mapped_span(&device, root.span)!;
```

A `GpuPtr{float}` holds a `c3sl::GpuAddress`, so the address of each span
goes into one.

### Record, submit, wait

A [command list](concepts.md#commands) records the dispatch and a
[barrier](concepts.md#barriers-and-texture-state); `submit` hands it to the
queue and returns the [completion point](concepts.md#completion-points) to
wait on.

```c3
gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.COMPUTE);
gpu::CommandAllocator allocator = gpu::create_command_allocator(&device, queue)!;
defer (void)gpu::destroy_command_allocator(&allocator);

gpu::CommandList commands = gpu::begin_commands(&allocator)!;
defer (void)gpu::discard_commands(&commands);
gpu::cmd_bind_pipeline(&commands, pipeline)!;
gpu::cmd_dispatch(
    commands: &commands,
    root:     root.address,
    groups:   { (COUNT + doubler::GROUP_SIZE - 1) / doubler::GROUP_SIZE, 1, 1 },
)!;
gpu::Barrier to_host = {
    .before = { .compute },
    .after  = { .host },
};
gpu::cmd_barrier(&commands, &to_host)!;
gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)! };
defer (void)gpu::discard_executable_commands(&lists[0]);

gpu::SubmitDesc submit = { .command_lists = lists[..] };
gpu::CompletionPoint completion = gpu::submit(queue, &submit)!;
gpu::wait_completion(completion)!;
```

The group count comes from `GROUP_SIZE`, the constant that also sets the
workgroup size of the shader. The compute-to-host barrier makes the output
visible to the CPU. `submit`
consumes the executable list and returns the point that every later reuse
waits on. `end_commands` and `submit` zero the tokens they consume, so the
deferred discards are no-ops after a successful end and submit; they only run
on an early fault. Defer the discard on the array entry that the submit
descriptor references: `submit` zeroes that entry, not other copies.

### Read back

```c3
if (gpu::is_device_lost(&device)) return LOST_DEVICE~;
gpu::invalidate_mapped_span(&device, output.span)!;
float* out_data = (float*)output.bytes.ptr;
for (uint i = 0; i < COUNT; i++) {
    if (out_data[i] != (float)i * 2.0f) return WRONG_RESULT~;
}
```

If the device was lost, the wait still returned but the output is undefined,
so the program checks `is_device_lost` before trusting it. `LOST_DEVICE` and
`WRONG_RESULT` are the program's own faults, declared with
`faultdef LOST_DEVICE, WRONG_RESULT;`.

### Run

```sh
c3c run hello_gpu --path .
```

```text
hello_gpu: all 256 values doubled on the GPU
```

## GLSL shaders

The library also takes SPIR-V from GLSL. The same compute shader in GLSL
receives the root address by push constant and follows the addresses with
buffer references:

```glsl
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "buffer_reference.glsl"

layout(local_size_x = 64) in;

layout(buffer_reference, std430) buffer DoublerRoot {
    uint64_t input_gpu;
    uint64_t output_gpu;
    uint count;
};
GPU_DECLARE_READONLY_ARRAY_REF(InBuf, float);
GPU_DECLARE_WRITEONLY_ARRAY_REF(OutBuf, float);

layout(push_constant) uniform Push {
    uint64_t root_gpu;
};

void main() {
    DoublerRoot root = DoublerRoot(root_gpu);
    uint i = gl_GlobalInvocationID.x;
    if (i < root.count) {
        OutBuf(root.output_gpu).values[i] = InBuf(root.input_gpu).values[i] * 2.0;
    }
}
```

Name the file `<name>.<stage>.glsl`, such as `shaders/doubler.comp.glsl`.
The library's shader tool compiles every such file in a folder with
`glslc --target-env=vulkan1.3`, adds the library include directory, and
writes `shaders/doubler.comp.spv`:

```sh
c3c build gpu_shaders --path lib/gpu.c3l/tools/gpu_shaders
lib/gpu.c3l/tools/gpu_shaders/build/gpu_shaders --shader-dir shaders
```

With GLSL, the program declares the root struct a second time, and nothing
checks that the two declarations agree:

```c3
struct DoublerRoot {
    gpu::GpuAddress input_gpu;
    gpu::GpuAddress output_gpu;
    uint            count;
}

const char[*] DOUBLER_SPIRV = $embed("../shaders/doubler.comp.spv");

gpu::ComputePipelineDesc pipe_desc = {
    .shader = { .spirv = DOUBLER_SPIRV[..], .entry_point = "main" },
};
```

[Shader ABI](shader_abi.md) describes the root structs, the buffer
references, and the heap indices for both languages.

## Step 2: a triangle in an SDL3 window

The complete program lives in the samples repository:
[`hello_triangle_sdl`](https://github.com/fesoliveira014/gpu.c3l-samples/tree/main/samples/02_hello_triangle_sdl).
Its window and surface helpers are in
[`shared/sample_window_sdl.c3`](https://github.com/fesoliveira014/gpu.c3l-samples/blob/main/shared/sample_window_sdl.c3).
The sample also uploads a texture and captures screenshots; the sections
below cover the presentation path only.

### Project

Add [`sdl3.c3l`](https://github.com/fesoliveira014/sdl3.c3l) beside the GPU
library and list it as a target dependency:

```sh
git clone https://github.com/fesoliveira014/sdl3.c3l.git lib/sdl3.c3l
```

```json
"targets": {
  "hello_triangle": {
    "type": "executable",
    "dependencies": [ "sdl3" ],
    "sources": [ "src/main.c3" ]
  }
}
```

### Shaders

The vertex shader generates positions from `gl_VertexIndex`, so neither
stage reads root data:

```glsl
#version 460
const vec2 POSITIONS[3] = vec2[](vec2(-0.8, -0.7), vec2(0.8, -0.7), vec2(0.0, 0.8));
void main() {
    gl_Position = vec4(POSITIONS[gl_VertexIndex], 0.0, 1.0);
}
```

```glsl
#version 460
layout(location = 0) out vec4 out_color;
void main() {
    out_color = vec4(0.95, 0.35, 0.15, 1.0);
}
```

The sample writes them in GLSL. Compile them with the shader tool, as in
[GLSL shaders](#glsl-shaders).

### Window and surface

Ask SDL3 for the native handles of the active video driver and pass them to
the matching surface module:

```c3
import gpu::surface::wayland;
import gpu::surface::win32;
import gpu::surface::x11;

fn gpu::Surface? create_sdl_surface(gpu::Runtime* runtime, sdl::Window* window) {
    sdl::PropertiesID props = sdl::get_window_properties(window);
    ZString driver = (ZString)sdl::get_current_video_driver();

    if (driver.str_view() == "x11") {
        return gpu::surface::x11::create_surface(
            runtime,
            (gpu::surface::x11::DisplayHandle)sdl::get_pointer_property(
                props, (char*)sdl::WindowProperties.X11_DISPLAY_POINTER, null),
            (gpu::surface::x11::WindowHandle)sdl::get_number_property(
                props, (char*)sdl::WindowProperties.X11_WINDOW_NUMBER, 0),
        );
    }
    // wayland and windows branches are the same shape; see the sample.
    return UNSUPPORTED_VIDEO_DRIVER~;
}
```

The surface borrows the window. Keep the window alive until
`destroy_surface`.

### Presentation device

A device that presents is created with the surface in its descriptor. Pick
the first adapter that supports it:

```c3
fn gpu::Device? create_presentation_device(gpu::Runtime* runtime, gpu::Surface* surface) {
    gpu::DeviceDesc desc = { .surface = *surface };
    gpu::AdapterList adapters = gpu::enumerate_adapters(runtime);
    for (uint i = 0; i < adapters.count; i++) {
        gpu::Adapter adapter = adapters.get(i);
        if (!gpu::supports_device_desc(&adapter, &desc)!.supported) continue;
        return gpu::create_device(&adapter, &desc);
    }
    return gpu::UNSUPPORTED_FEATURE~;
}
```

### Swapchain

```c3
gpu::SwapchainDesc swapchain_desc = {
    .width            = width,
    .height           = height,
    .preferred_format = gpu::Format.BGRA8_UNORM,
    .present_mode     = gpu::PresentMode.FIFO,
    .debug_name       = "hello_triangle_swapchain",
};
gpu::SwapchainHandle swapchain =
    gpu::create_swapchain(&device, &surface, &swapchain_desc)!;
gpu::SwapchainInfo swapchain_info = gpu::get_swapchain_info(&device, swapchain);
```

`width` and `height` come from `sdl::get_window_size_in_pixels`. The backend
may pick a different format; read the actual one from `swapchain_info` and
build the pipeline against it.

### Pipeline

```c3
gpu::Format[1] color_formats = { swapchain_info.format };
gpu::GraphicsPipelineDesc pipeline_desc = {
    .vertex_shader   = { .spirv = VERTEX_SPIRV[..], .entry_point = "main" },
    .fragment_shader = { .spirv = FRAGMENT_SPIRV[..], .entry_point = "main" },
    .color_formats   = color_formats[..],
    .debug_name      = "hello_triangle",
};
gpu::PipelineHandle pipeline = gpu::create_graphics_pipeline(&device, &pipeline_desc)!;
```

Only formats, sample count, and polygon mode are pipeline state. Topology,
culling, depth, and blending are set per pass with `GraphicsState`.

### Frame: acquire

```c3
if (gpu::is_device_lost(&device)) break;
gpu::AcquiredImage? acquired = gpu::acquire_next_image(
    device:     &device,
    swapchain:  swapchain,
    timeout_ns: ACQUIRE_TIMEOUT_NS,
);
if (catch err = acquired) {
    if (err == gpu::WAIT_TIMEOUT) continue;
    if (err == gpu::SWAPCHAIN_OUT_OF_DATE) {
        swapchain_info = recover_swapchain(&device, swapchain, window, last_graphics)!;
        continue;
    }
    return err~;
}
```

`WAIT_TIMEOUT` means no image was free within the budget. Skip the frame and
pump events. `SWAPCHAIN_OUT_OF_DATE` means the window changed. A lost device
keeps accepting calls without drawing anything, so the loop checks
`is_device_lost` and leaves for [teardown](#resize-and-teardown); see
[device loss](api/runtime_and_devices.md#device-loss).

### Frame: record

Transition the image from whatever [state](concepts.md#barriers-and-texture-state)
it was in to color attachment, render, then transition it to present. The
submit below waits on the acquire at `color_output`; set that stage on
`prior_state` so the first transition is ordered after the wait:

```c3
gpu::CommandList commands = gpu::begin_commands(&allocator)!;
defer (void)gpu::discard_commands(&commands);

acquired.prior_state.stages = { .color_output };
gpu::TextureBarrier to_attachment = gpu::texture_transition(
    texture: acquired.texture,
    before:  acquired.prior_state,
    after:   {
        .layout = gpu::TextureLayout.COLOR_ATTACHMENT,
        .stages = { .color_output },
        .access = { .read, .write },
    },
);
gpu::cmd_texture_barrier(&commands, &to_attachment)!;

gpu::ColorTargetDesc[1] colors = {{
    .view     = acquired.attachment_view,
    .load_op  = gpu::LoadOp.CLEAR,
    .store_op = gpu::StoreOp.STORE,
    .clear    = { .rgba = { 0.04f, 0.05f, 0.10f, 1.0f } },
}};
gpu::RenderPassDesc pass = { .colors = colors[..] };
gpu::GraphicsState state =
    gpu::render_geometry_state(swapchain_info.width, swapchain_info.height);
gpu::ColorTargetState[1] color_state = { gpu::color_blend_disabled() };
state.color.targets = color_state[..];

gpu::cmd_begin_render_pass(&commands, &pass)!;
gpu::cmd_bind_pipeline(&commands, pipeline)!;
gpu::cmd_set_graphics_state(&commands, &state)!;
gpu::cmd_draw(
    commands:       &commands,
    vertex_root:    (gpu::GpuAddress)0,
    fragment_root:  (gpu::GpuAddress)0,
    vertex_count:   3,
    instance_count: 1,
)!;
gpu::cmd_end_render_pass(&commands)!;

gpu::TextureBarrier to_present = gpu::texture_transition(
    texture: acquired.texture,
    before:  to_attachment.after,
    after:   { .layout = gpu::TextureLayout.PRESENT },
);
gpu::cmd_texture_barrier(&commands, &to_present)!;
```

[`render_geometry_state`](concepts.md#render-passes-and-graphics-state)
gives a full-area viewport and scissor with no culling and no depth. The color packet must match the pipeline's color
formats, one entry each. A zero root address is legal; these shaders never
dereference it.

### Frame: submit and present

The acquired image's `readiness` goes into the first submit that writes the
image. `present` takes the completion point of that submit.

```c3
gpu::ExecutableCommandList[1] executable = { gpu::end_commands(&commands)! };
defer (void)gpu::discard_executable_commands(&executable[0]);
gpu::SubmitDesc submit_desc = {
    .command_lists    = executable[..],
    .readiness        = acquired.readiness,
    .readiness_before = { .color_output },
};
last_graphics = gpu::submit(graphics_queue, &submit_desc)!;

if (catch err = gpu::present(&device, &acquired, last_graphics)) {
    if (err == gpu::SWAPCHAIN_OUT_OF_DATE) {
        swapchain_info = recover_swapchain(&device, swapchain, window, last_graphics)!;
    } else if (err != gpu::WAIT_TIMEOUT) {
        return err~;
    }
}
```

`WAIT_TIMEOUT` from `present` leaves the acquired image intact. Pump events
and call `present` again with the same image and point.

### Resize and teardown

Both follow one order: wait for the last completion point, wait for pending
presentations, then resize or destroy. Neither `resize_swapchain` nor
`destroy_swapchain` waits by itself.

```c3
fn gpu::SwapchainInfo? recover_swapchain(
    gpu::Device* device,
    gpu::SwapchainHandle swapchain,
    sdl::Window* window,
    gpu::CompletionPoint last_graphics,
) {
    if (last_graphics.is_valid()) {
        gpu::wait_completion(last_graphics, gpu::TIMEOUT_INFINITE)!;
    }
    while (catch err = gpu::wait_swapchain_presentations(device, swapchain, RETIRE_TIMEOUT_NS)) {
        if (err != gpu::WAIT_TIMEOUT) return err~;
        sdl::pump_events();
    }
    uint width;
    uint height;
    get_pixel_size(window, &width, &height);
    gpu::resize_swapchain(device, swapchain, width, height)!;
    return gpu::get_swapchain_info(device, swapchain);
}
```

`WAIT_TIMEOUT` from `wait_swapchain_presentations` leaves everything intact,
so the loop just pumps events and retries. A dormant swapchain (minimized
window) reports `swapchain_info.dormant`; sleep and skip frames until it
comes back.

## Next

- [Concepts](concepts.md): every term above, explained for readers new to
  explicit GPU APIs.
- [Architecture](architecture.md): the ownership, memory, and sync model.
- [Shader ABI](shader_abi.md): root structs, buffer references, heap
  indices, and shared declarations.
- [c3sl](https://github.com/fesoliveira014/c3sl): the shading language, its
  definition, and its compiler.
- [Cookbook](cookbook.md): uploads, readback, textures, indirect draws,
  multiple queues, resize.
- [API reference](api/index.md): every public symbol by domain.

module gpu_test;

import gpu::internal @public;
import gpu;
import gpu::internal::vk @public;
import std::core::mem;
import std::io;
import vma;
import vk;

const uint PRESENT_WAIT_CAPTURE_CAPACITY =
    gpu::internal::vk::MAX_SWAPCHAIN_IMAGES;

const ulong ACQUIRE_FINITE_TIMEOUT_NS = 2_000_000;
const ulong PRESENT_FENCE_WAIT_NS = 1_000_000_000;
const ulong ACQUIRE_FIXTURE_OWNER = 101;

uint unified_submit_buffer_count;
vk::PipelineStageFlags2 unified_submit_wait_stage;
vk::CommandBuffer unified_acquire_buffer;
vk::CommandBuffer unified_application_buffer;
vk::CommandBuffer unified_present_buffer;

struct AcquisitionStateSnapshot {
    bool                                              acquire_pending;
    bool                                              readiness_consumed;
    uint                                              acquisition;
    uint                                              next_acquire_semaphore;
    uint                                              pending_acquire_semaphore_index;
    uint                                              pending_image;
    vk::Semaphore                                     pending_acquire_semaphore;
    gpu::CompletionPoint                              render_completion;
    gpu::CompletionPoint[gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT] retirements;
}

struct AcquisitionFixture {
    // First so heap fixtures follow VkDeviceState's production ownership.
    gpu::internal::vk::VkDeviceState                                       state;
    gpu::Device                                                   device;
    gpu::internal::vk::SwapchainCell[1]                                    swapchain_cells;
    gpu::internal::vk::TextureCell[1]                                      texture_cells;
    vk::Semaphore[gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT]         semaphores;
    gpu::CompletionPoint[gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT]  retirements;
    gpu::SwapchainHandle                                         handle;
}

uint captured_present_calls;
uint captured_fence_status_calls;
uint captured_fence_reset_calls;
uint captured_acquire_calls;
uint captured_acquire_image_index;
ulong captured_acquire_timeout;
vk::Result captured_acquire_result;
vk::Semaphore captured_acquire_semaphore;
vk::Image borrowed_view_backing_image;
bool borrowed_view_offers_hdr;
vk::SwapchainCreateInfoKHR borrowed_view_create_info;
uint borrowed_view_metadata_calls;
vk::SwapchainKHR borrowed_view_metadata_swapchain;
vk::HdrMetadataEXT borrowed_view_metadata;
uint borrowed_view_swapchain_creates;
uint borrowed_view_swapchain_destroys;
uint borrowed_view_acquires;

vk::Fence captured_present_fence;
uint captured_fence_wait_calls;
uint captured_fence_wait_count;
vk::Fence[PRESENT_WAIT_CAPTURE_CAPACITY] captured_fence_wait_fences;
vk::Bool32 captured_fence_wait_all;
ulong captured_fence_wait_timeout;
vk::Result captured_fence_wait_result;
uint captured_batch_reset_calls;
uint captured_batch_reset_count;
vk::Fence[PRESENT_WAIT_CAPTURE_CAPACITY] captured_batch_reset_fences;
vk::Result captured_batch_reset_result;
gpu::internal::vk::SwapchainSlot* captured_reset_slot;
bool[PRESENT_WAIT_CAPTURE_CAPACITY] captured_reset_pending_bits;
uint captured_lifecycle_query_calls;
vk::Result captured_lifecycle_query_result;

fn vk::Result capture_acquire(
    vk::Device device,
    vk::SwapchainKHR swapchain,
    ulong timeout,
    vk::Semaphore semaphore,
    vk::Fence fence,
    uint* image_index,
) {
    (void)device;
    (void)swapchain;
    (void)fence;
    captured_acquire_calls++;
    captured_acquire_timeout = timeout;
    captured_acquire_semaphore = semaphore;
    *image_index = captured_acquire_image_index;
    return captured_acquire_result;
}

fn void reset_acquire_capture(vk::Result result, uint image_index = 0) {
    captured_acquire_calls = 0;
    captured_acquire_timeout = 0;
    captured_acquire_semaphore = (vk::Semaphore)null;
    captured_acquire_result = result;
    captured_acquire_image_index = image_index;
}

fn void initialize_acquisition_fixture(AcquisitionFixture* fixture) {
    if (!fixture.device.is_valid()) {
        fixture.device = { .index = 1, .generation = 1 };
    }
    fixture.state.owner = fixture.device;
    fixture.state.device = (vk::Device)1;
    fixture.state.textures = {
        .slots = fixture.texture_cells[..],
        .owner = ACQUIRE_FIXTURE_OWNER,
    };
    gpu::TextureHandle texture = fixture.state.textures.alloc({})!!;
    fixture.state.presentation.swapchains = {
        .slots = fixture.swapchain_cells[..],
        .owner = ACQUIRE_FIXTURE_OWNER + 1,
    };
    fixture.semaphores[0] = (vk::Semaphore)11;
    fixture.semaphores[1] = (vk::Semaphore)13;
    fixture.retirements[0] = {
        .device  = fixture.device,
        .payload = 3ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };
    fixture.retirements[1] = {};
    gpu::internal::vk::SwapchainSlot slot = {
        .swapchain          = (vk::SwapchainKHR)17,
        .image_count        = 1,
        .acquire_semaphores = fixture.semaphores[..],
        .acquire_retirements = fixture.retirements[..],
    };
    slot.textures[0] = texture;
    slot.attachment_views[0] = {
        .owner      = ACQUIRE_FIXTURE_OWNER + 2,
        .generation = 1,
    };
    fixture.handle = fixture.state.presentation.swapchains.alloc(slot)!!;
}

fn void reset_acquisition_state(AcquisitionFixture* fixture) {
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    slot.acquire_pending = false;
    slot.readiness_consumed = true;
    slot.acquisition = 11;
    slot.next_acquire_semaphore = 1;
    slot.pending_acquire_semaphore_index = 0;
    slot.pending_image = 7;
    slot.pending_acquire_semaphore = (vk::Semaphore)19;
    slot.render_completion = {
        .device  = fixture.device,
        .payload = 5ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };
    fixture.retirements[0] = {
        .device  = fixture.device,
        .payload = 3ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };
    fixture.retirements[1] = {};
}

fn AcquisitionStateSnapshot snapshot_acquisition_state(
    gpu::internal::vk::SwapchainSlot* slot,
) {
    AcquisitionStateSnapshot snapshot = {
        .acquire_pending                 = slot.acquire_pending,
        .readiness_consumed              = slot.readiness_consumed,
        .acquisition                     = slot.acquisition,
        .next_acquire_semaphore          = slot.next_acquire_semaphore,
        .pending_acquire_semaphore_index = slot.pending_acquire_semaphore_index,
        .pending_image                   = slot.pending_image,
        .pending_acquire_semaphore       = slot.pending_acquire_semaphore,
        .render_completion               = slot.render_completion,
    };
    foreach (index, retirement : slot.acquire_retirements) {
        snapshot.retirements[index] = retirement;
    }
    return snapshot;
}

fn void assert_acquisition_state_unchanged(
    gpu::internal::vk::SwapchainSlot* slot,
    AcquisitionStateSnapshot expected,
) {
    assert(slot.acquire_pending == expected.acquire_pending,
        "failed acquire preserves acquire_pending");
    assert(slot.readiness_consumed == expected.readiness_consumed,
        "failed acquire preserves readiness_consumed");
    assert(slot.acquisition == expected.acquisition,
        "failed acquire preserves the acquisition identity");
    assert(slot.next_acquire_semaphore == expected.next_acquire_semaphore,
        "failed acquire preserves the acquire ring cursor");
    assert(slot.pending_acquire_semaphore_index
        == expected.pending_acquire_semaphore_index,
        "failed acquire preserves the pending semaphore index");
    assert(slot.pending_image == expected.pending_image,
        "failed acquire preserves the pending image");
    assert(slot.pending_acquire_semaphore
        == expected.pending_acquire_semaphore,
        "failed acquire preserves the pending semaphore");
    assert(slot.render_completion == expected.render_completion,
        "failed acquire preserves render completion");
    foreach (index, retirement : slot.acquire_retirements) {
        assert(retirement == expected.retirements[index],
            "failed acquire preserves every retirement entry");
    }
}

fn gpu::AcquiredImage? run_captured_acquire(
    AcquisitionFixture* fixture,
    ulong timeout_ns,
) {
    return gpu::internal::vk::vk_acquire_next_image_with(
        state:      &fixture.state,
        handle:     fixture.handle,
        timeout_ns: timeout_ns,
        poll_fn:    &poll_no_retirement,
        acquire_fn: &capture_acquire,
    );
}

fn void assert_mapped_acquire_failure_preserves_state(
    AcquisitionFixture* fixture,
    vk::Result result,
    fault expected_fault,
) {
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    AcquisitionStateSnapshot before = snapshot_acquisition_state(slot);
    reset_acquire_capture(result);
    fault actual_fault = @catch(run_captured_acquire(fixture, 0));
    assert(actual_fault == expected_fault,
        "native acquire result maps to the expected public fault");
    assert(captured_acquire_calls == 1,
        "mapped native acquire failure calls the native seam once");
    assert_acquisition_state_unchanged(slot, before);
}

fn vk::Result borrowed_view_surface_capabilities(
    vk::PhysicalDevice physical_device,
    vk::SurfaceKHR surface,
    vk::SurfaceCapabilitiesKHR* capabilities,
) {
    (void)physical_device;
    (void)surface;
    *capabilities = {
        .min_image_count       = 1,
        .max_image_count       = 1,
        .current_extent        = { .width = uint::max, .height = uint::max },
        .min_image_extent      = { .width = 1, .height = 1 },
        .max_image_extent      = { .width = 64, .height = 64 },
        .current_transform     = vk::SurfaceTransformFlagBitsKHR.IDENTITY_BIT_KHR,
        .supported_usage_flags = vk::ImageUsageFlagBits.COLOR_ATTACHMENT_BIT,
    };
    return vk::Result.SUCCESS;
}

fn vk::Result borrowed_view_surface_formats(
    vk::PhysicalDevice physical_device,
    vk::SurfaceKHR surface,
    uint* count,
    vk::SurfaceFormatKHR* formats,
) {
    (void)physical_device;
    (void)surface;
    *count = borrowed_view_offers_hdr ? 2 : 1;
    if (formats != null) {
        formats[0] = {
            .format      = vk::Format.B8G8R8A8_UNORM,
            .color_space = vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR,
        };
        if (borrowed_view_offers_hdr) formats[1] = {
            .format      = vk::Format.A2B10G10R10_UNORM_PACK32,
            .color_space = vk::ColorSpaceKHR.HDR10_ST2084_EXT,
        };
    }
    return vk::Result.SUCCESS;
}

fn void borrowed_view_set_hdr_metadata(
    vk::Device device,
    uint count,
    vk::SwapchainKHR* swapchains,
    vk::HdrMetadataEXT* metadata,
) {
    (void)device;
    assert(count == 1, "metadata goes to one swapchain");
    borrowed_view_metadata_calls++;
    borrowed_view_metadata_swapchain = swapchains[0];
    borrowed_view_metadata = metadata[0];
}

fn vk::Result borrowed_view_present_modes(
    vk::PhysicalDevice physical_device,
    vk::SurfaceKHR surface,
    uint* count,
    vk::PresentModeKHR* modes,
) {
    (void)physical_device;
    (void)surface;
    *count = 1;
    if (modes != null) modes[0] = vk::PresentModeKHR.FIFO_KHR;
    return vk::Result.SUCCESS;
}

fn vk::Result borrowed_view_create_swapchain(
    vk::Device device,
    vk::SwapchainCreateInfoKHR* create_info,
    vk::AllocationCallbacks* allocator,
    vk::SwapchainKHR* swapchain,
) {
    (void)device;
    (void)allocator;
    borrowed_view_create_info = *create_info;
    borrowed_view_swapchain_creates++;
    *swapchain = (vk::SwapchainKHR)(uptr)borrowed_view_swapchain_creates;
    return vk::Result.SUCCESS;
}

fn void borrowed_view_destroy_swapchain(
    vk::Device device,
    vk::SwapchainKHR swapchain,
    vk::AllocationCallbacks* allocator,
) {
    (void)device;
    (void)swapchain;
    (void)allocator;
    borrowed_view_swapchain_destroys++;
}

fn vk::Result borrowed_view_get_swapchain_images(
    vk::Device device,
    vk::SwapchainKHR swapchain,
    uint* count,
    vk::Image* images,
) {
    (void)device;
    (void)swapchain;
    *count = 1;
    if (images != null) images[0] = borrowed_view_backing_image;
    return vk::Result.SUCCESS;
}

fn vk::Result borrowed_view_acquire(
    vk::Device device,
    vk::SwapchainKHR swapchain,
    ulong timeout,
    vk::Semaphore semaphore,
    vk::Fence fence,
    uint* image_index,
) {
    (void)device;
    (void)swapchain;
    (void)timeout;
    (void)semaphore;
    (void)fence;
    borrowed_view_acquires++;
    *image_index = 0;
    return vk::Result.SUCCESS;
}

fn vk::Result capture_present(
    vk::Queue queue,
    vk::PresentInfoKHR* info,
) {
    (void)queue;
    assert(info.swapchain_count == 1, "present seam receives one swapchain");
    assert(info.wait_semaphore_count == 1,
        "present seam receives one render wait");
    captured_present_fence = (vk::Fence)null;
    if (info.p_next != null) {
        vk::SwapchainPresentFenceInfoEXT* fence_info =
            (vk::SwapchainPresentFenceInfoEXT*)info.p_next;
        assert(fence_info.swapchain_count == 1
            && fence_info.p_fences[0] != null,
            "present completion covers the submitted swapchain");
        captured_present_fence = fence_info.p_fences[0];
    }
    captured_present_calls++;
    return vk::Result.SUCCESS;
}

fn vk::Result capture_fence_ready(vk::Device device, vk::Fence fence) {
    (void)device;
    (void)fence;
    captured_fence_status_calls++;
    return vk::Result.SUCCESS;
}

fn vk::Result capture_fence_pending(vk::Device device, vk::Fence fence) {
    (void)device;
    (void)fence;
    captured_fence_status_calls++;
    return vk::Result.NOT_READY;
}

fn vk::Result capture_lifecycle_counter_query(
    vk::Device device,
    vk::Semaphore semaphore,
    ulong* value,
) {
    (void)device;
    (void)semaphore;
    captured_lifecycle_query_calls++;
    *value = 0;
    return captured_lifecycle_query_result;
}

fn vk::Result capture_fence_reset(
    vk::Device device,
    uint fence_count,
    vk::Fence* fences,
) {
    (void)device;
    assert(fence_count == 1 && fences[0] != null,
        "present resets exactly one valid fence");
    captured_fence_reset_calls++;
    return vk::Result.SUCCESS;
}

fn void reset_present_wait_capture(
    vk::Result wait_result = vk::Result.SUCCESS,
    vk::Result reset_result = vk::Result.SUCCESS,
) {
    captured_fence_wait_calls = 0;
    captured_fence_wait_count = 0;
    captured_fence_wait_fences = {};
    captured_fence_wait_all = (vk::Bool32)0;
    captured_fence_wait_timeout = 0;
    captured_fence_wait_result = wait_result;
    captured_batch_reset_calls = 0;
    captured_batch_reset_count = 0;
    captured_batch_reset_fences = {};
    captured_batch_reset_result = reset_result;
    captured_reset_slot = null;
    captured_reset_pending_bits = {};
}

fn vk::Result capture_fence_wait(
    vk::Device device,
    uint fence_count,
    vk::Fence* fences,
    vk::Bool32 wait_all,
    ulong timeout_ns,
) {
    (void)device;
    assert(fence_count <= PRESENT_WAIT_CAPTURE_CAPACITY,
        "the wait seam receives a bounded fence set");
    captured_fence_wait_calls++;
    captured_fence_wait_count = fence_count;
    captured_fence_wait_all = wait_all;
    captured_fence_wait_timeout = timeout_ns;
    for (uint i = 0; i < fence_count; i++) {
        captured_fence_wait_fences[i] = fences[i];
    }
    return captured_fence_wait_result;
}

fn vk::Result capture_fence_reset_all(
    vk::Device device,
    uint fence_count,
    vk::Fence* fences,
) {
    (void)device;
    assert(fence_count <= PRESENT_WAIT_CAPTURE_CAPACITY,
        "the reset seam receives a bounded fence set");
    captured_batch_reset_calls++;
    captured_batch_reset_count = fence_count;
    for (uint i = 0; i < fence_count; i++) {
        captured_batch_reset_fences[i] = fences[i];
    }
    if (captured_reset_slot != null) {
        for (uint i = 0; i < PRESENT_WAIT_CAPTURE_CAPACITY; i++) {
            captured_reset_pending_bits[i] =
                captured_reset_slot.present_fence_pending[i];
        }
    }
    return captured_batch_reset_result;
}

// Pure swapchain selection logic over synthetic capability lists, plus the
// headless presentation gate. Windowed behavior is covered by the
// hello_triangle_sdl smoke run.

fn void surface_format_selection() @test {
    vk::SurfaceFormatKHR[2] bgra_only = {
        { .format = vk::Format.B8G8R8A8_UNORM, .color_space = vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR },
        { .format = vk::Format.B8G8R8A8_SRGB, .color_space = vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR },
    };

    gpu::Format preferred = gpu::internal::vk::select_surface_format(bgra_only[..], gpu::Format.BGRA8_SRGB, srgb: true)!!;
    assert(preferred == gpu::Format.BGRA8_SRGB, "preferred format wins when available");

    gpu::Format fallback = gpu::internal::vk::select_surface_format(bgra_only[..], gpu::Format.RGBA8_UNORM, srgb: false)!!;
    assert(fallback == gpu::Format.BGRA8_UNORM, "unavailable preferred falls back to BGRA unorm");

    gpu::Format srgb_pick = gpu::internal::vk::select_surface_format(bgra_only[..], gpu::Format.UNDEFINED, srgb: true)!!;
    assert(srgb_pick == gpu::Format.BGRA8_SRGB, "srgb flag selects the srgb flavor");

    vk::SurfaceFormatKHR[1] alien = {
        { .format = vk::Format.R16G16B16A16_SFLOAT, .color_space = vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR },
    };
    fault none = @catch(gpu::internal::vk::select_surface_format(alien[..], gpu::Format.UNDEFINED, srgb: false));
    assert(none == gpu::UNSUPPORTED_FEATURE, "no swapchain-usable format faults UNSUPPORTED_FEATURE");

    vk::SurfaceFormatKHR[4] hdr_display = {
        { .format = vk::Format.B8G8R8A8_UNORM, .color_space = vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR },
        { .format = vk::Format.A2B10G10R10_UNORM_PACK32, .color_space = vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR },
        { .format = vk::Format.R16G16B16A16_SFLOAT, .color_space = vk::ColorSpaceKHR.EXTENDED_SRGB_LINEAR_EXT },
        { .format = vk::Format.B8G8R8A8_UNORM, .color_space = vk::ColorSpaceKHR.DISPLAY_P3_NONLINEAR_EXT },
    };
    gpu::SurfaceFormat hdr10 = { .format = gpu::Format.RGB10A2_UNORM, .color_space = gpu::ColorSpace.HDR10_ST2084 };
    gpu::SurfaceFormat scrgb = { .format = gpu::Format.RGBA16_FLOAT, .color_space = gpu::ColorSpace.EXTENDED_SRGB_LINEAR };
    gpu::SurfaceFormat[2] wanted = { hdr10, scrgb };
    gpu::SurfaceFormat pair = gpu::internal::vk::select_surface_pair(
        available: hdr_display[..],
        preferred: wanted[..],
        format:    gpu::Format.BGRA8_UNORM,
        srgb:      false,
    )!!;
    assert(pair.format == scrgb.format && pair.color_space == scrgb.color_space,
        "the first pair on offer wins; a known format in another color space is no match");
    pair = gpu::internal::vk::select_surface_pair(
        available: bgra_only[..],
        preferred: wanted[..],
        format:    gpu::Format.BGRA8_UNORM,
        srgb:      false,
    )!!;
    assert(pair.format == gpu::Format.BGRA8_UNORM && pair.color_space == gpu::ColorSpace.SRGB_NONLINEAR,
        "a surface without the wanted pairs presents in sRGB");
    gpu::SurfaceFormat[gpu::MAX_SURFACE_FORMATS] storage;
    gpu::SurfaceFormat[] listed = gpu::internal::vk::collect_surface_formats(hdr_display[..], storage[..]);
    assert(listed.len == 3 && listed[2].color_space == gpu::ColorSpace.EXTENDED_SRGB_LINEAR,
        "the list leaves out color spaces the API has no name for");
    assert(gpu::internal::vk::collect_surface_formats(hdr_display[..], storage[:1]).len == 1,
        "small storage drops the rest");
}

fn void present_mode_selection() @test {
    vk::PresentModeKHR[2] fifo_mailbox = { vk::PresentModeKHR.FIFO_KHR, vk::PresentModeKHR.MAILBOX_KHR };
    assert(gpu::internal::vk::select_present_mode(fifo_mailbox[..], gpu::PresentMode.MAILBOX) == vk::PresentModeKHR.MAILBOX_KHR,
        "supported mailbox is honored");

    vk::PresentModeKHR[1] fifo_only = { vk::PresentModeKHR.FIFO_KHR };
    assert(gpu::internal::vk::select_present_mode(fifo_only[..], gpu::PresentMode.MAILBOX) == vk::PresentModeKHR.FIFO_KHR,
        "unsupported mailbox falls back to FIFO");
    assert(gpu::internal::vk::select_present_mode(fifo_only[..], gpu::PresentMode.IMMEDIATE) == vk::PresentModeKHR.FIFO_KHR,
        "unsupported immediate falls back to FIFO");
    assert(gpu::internal::vk::select_present_mode(fifo_mailbox[..], gpu::PresentMode.FIFO) == vk::PresentModeKHR.FIFO_KHR,
        "FIFO requested is FIFO");
}

fn void common_surface_lost_result_mapping() @test {
    fault surface_lost = @catch(gpu::internal::vk::check(vk::Result.ERROR_SURFACE_LOST_KHR));
    assert(surface_lost == gpu::SURFACE_LOST, "common mapper preserves surface loss");
}

fn void acquire_result_mapping() @test {
    gpu::internal::vk::check_acquire_result(vk::Result.SUCCESS)!!;
    gpu::internal::vk::check_acquire_result(vk::Result.SUBOPTIMAL_KHR)!!;

    fault timeout = @catch(gpu::internal::vk::check_acquire_result(vk::Result.TIMEOUT));
    fault not_ready = @catch(gpu::internal::vk::check_acquire_result(vk::Result.NOT_READY));
    fault out_of_date = @catch(gpu::internal::vk::check_acquire_result(vk::Result.ERROR_OUT_OF_DATE_KHR));
    fault surface_lost = @catch(gpu::internal::vk::check_acquire_result(vk::Result.ERROR_SURFACE_LOST_KHR));
    fault device_lost = @catch(gpu::internal::vk::check_acquire_result(vk::Result.ERROR_DEVICE_LOST));

    assert(timeout == gpu::WAIT_TIMEOUT, "acquire timeout is retryable");
    assert(not_ready == gpu::WAIT_TIMEOUT, "acquire not-ready is retryable");
    assert(out_of_date == gpu::SWAPCHAIN_OUT_OF_DATE, "out-of-date requires swapchain resize");
    assert(surface_lost == gpu::SURFACE_LOST, "surface loss remains distinct");
    assert(device_lost == gpu::BACKEND_ERROR, "unrelated results delegate to the common mapper");
}

fn void present_result_mapping() @test {
    gpu::internal::vk::check_present_result(vk::Result.SUCCESS)!!;
    gpu::internal::vk::check_present_result(vk::Result.SUBOPTIMAL_KHR)!!;

    fault out_of_date = @catch(gpu::internal::vk::check_present_result(vk::Result.ERROR_OUT_OF_DATE_KHR));
    fault surface_lost = @catch(gpu::internal::vk::check_present_result(vk::Result.ERROR_SURFACE_LOST_KHR));
    fault device_lost = @catch(gpu::internal::vk::check_present_result(vk::Result.ERROR_DEVICE_LOST));

    assert(out_of_date == gpu::SWAPCHAIN_OUT_OF_DATE, "out-of-date requires swapchain resize");
    assert(surface_lost == gpu::SURFACE_LOST, "surface loss requires surface recreation");
    assert(device_lost == gpu::BACKEND_ERROR, "unrelated results delegate to the common mapper");
}

fn void image_count_clamp() @test {
    assert(gpu::internal::vk::clamp_image_count(0, 2, 8) == 3, "zero requests min + 1");
    assert(gpu::internal::vk::clamp_image_count(1, 2, 8) == 2, "below min clamps up");
    assert(gpu::internal::vk::clamp_image_count(16, 2, 8) == 8, "above max clamps down");
    assert(gpu::internal::vk::clamp_image_count(16, 2, 0) == 16, "max 0 means unbounded");
}

fn void extent_clamp_rules() @test {
    vk::SurfaceCapabilitiesKHR fixed = {
        .current_extent   = { .width = 640, .height = 480 },
        .min_image_extent = { .width = 1, .height = 1 },
        .max_image_extent = { .width = 4096, .height = 4096 },
    };
    vk::Extent2D from_fixed = gpu::internal::vk::clamp_extent(&fixed, 1024, 768);
    assert(from_fixed.width == 640 && from_fixed.height == 480, "fixed currentExtent wins over the request");

    vk::SurfaceCapabilitiesKHR app_decides = {
        .current_extent   = { .width = uint::max, .height = uint::max },
        .min_image_extent = { .width = 64, .height = 64 },
        .max_image_extent = { .width = 2048, .height = 2048 },
    };
    vk::Extent2D clamped = gpu::internal::vk::clamp_extent(&app_decides, 4096, 32);
    assert(clamped.width == 2048 && clamped.height == 64, "request clamps to min/max when the app decides");
}

fn void swapchain_requires_a_presentation_request() @test {
    gpu::RuntimeDesc desc = {
        .enable_vulkan_validation = true,
        .application_name  = "gpu_swapchain_gate_test",
    };
    gpu::Device device = create_test_device(&desc)!!;
    defer destroy_test_device(&device)!!;

    gpu::Surface surface;
    gpu::SwapchainDesc sc_desc = { .width = 640, .height = 480 };
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    fault gate_fault = @catch(gpu::internal::vk::vk_create_swapchain(
        state,
        &surface,
        &sc_desc,
    ));
    assert(gate_fault == gpu::UNSUPPORTED_FEATURE,
        "swapchain without a presentation descriptor faults");
}

fn void swapchain_submit_guard_lifecycle() @test {
    fault not_acquired = @catch(gpu::internal::vk::swapchain_submit_guard(
        acquire_pending:      false,
        readiness_consumed:   false,
        expected_acquisition: 0,
        provided_acquisition: 1,
    ));
    assert(not_acquired == gpu::INVALID_RESOURCE_STATE, "submit with no pending acquire faults INVALID_RESOURCE_STATE");

    gpu::internal::vk::swapchain_submit_guard(
        acquire_pending:      true,
        readiness_consumed:   false,
        expected_acquisition: 7,
        provided_acquisition: 7,
    )!!;

    fault double_submit = @catch(gpu::internal::vk::swapchain_submit_guard(
        acquire_pending:      true,
        readiness_consumed:   true,
        expected_acquisition: 7,
        provided_acquisition: 7,
    ));
    assert(double_submit == gpu::INVALID_RESOURCE_STATE, "second readiness submit faults INVALID_RESOURCE_STATE");

    fault stale_readiness = @catch(gpu::internal::vk::swapchain_submit_guard(
        acquire_pending:      true,
        readiness_consumed:   false,
        expected_acquisition: 7,
        provided_acquisition: 6,
    ));
    assert(stale_readiness == gpu::INVALID_RESOURCE_STATE, "stale readiness faults INVALID_RESOURCE_STATE");

    fault future_readiness = @catch(gpu::internal::vk::swapchain_submit_guard(
        acquire_pending:      true,
        readiness_consumed:   false,
        expected_acquisition: 7,
        provided_acquisition: 8,
    ));
    assert(future_readiness == gpu::INVALID_RESOURCE_STATE,
        "future readiness faults INVALID_RESOURCE_STATE");
}

fn void swapchain_present_guard_lifecycle() @test {
    gpu::Device device = { .generation = 1 };
    gpu::CompletionPoint expected = { .device = device, .payload = 17 };
    gpu::CompletionPoint other = { .device = device, .payload = 18 };
    fault not_acquired = @catch(gpu::internal::vk::swapchain_present_guard(
        acquire_pending:      false,
        readiness_consumed:   false,
        expected_acquisition: 0,
        provided_acquisition: 1,
        expected_completion:  expected,
        provided_completion:  expected,
    ));
    assert(not_acquired == gpu::INVALID_RESOURCE_STATE, "present with no pending acquire faults INVALID_RESOURCE_STATE");

    fault not_consumed = @catch(gpu::internal::vk::swapchain_present_guard(
        acquire_pending:      true,
        readiness_consumed:   false,
        expected_acquisition: 7,
        provided_acquisition: 7,
        expected_completion:  expected,
        provided_completion:  expected,
    ));
    assert(not_consumed == gpu::INVALID_RESOURCE_STATE, "present without a readiness submit faults INVALID_RESOURCE_STATE");

    gpu::internal::vk::swapchain_present_guard(
        acquire_pending:      true,
        readiness_consumed:   true,
        expected_acquisition: 7,
        provided_acquisition: 7,
        expected_completion:  expected,
        provided_completion:  expected,
    )!!;

    fault stale_image = @catch(gpu::internal::vk::swapchain_present_guard(
        acquire_pending:      true,
        readiness_consumed:   true,
        expected_acquisition: 7,
        provided_acquisition: 6,
        expected_completion:  expected,
        provided_completion:  expected,
    ));
    assert(stale_image == gpu::INVALID_RESOURCE_STATE, "stale acquired image faults INVALID_RESOURCE_STATE");

    fault future_image = @catch(gpu::internal::vk::swapchain_present_guard(
        acquire_pending:      true,
        readiness_consumed:   true,
        expected_acquisition: 7,
        provided_acquisition: 8,
        expected_completion:  expected,
        provided_completion:  expected,
    ));
    assert(future_image == gpu::INVALID_RESOURCE_STATE,
        "future acquired image faults INVALID_RESOURCE_STATE");
}

fn void present_path_guards_precede_native_mutation() @test {
    WsiDiagnosticCapture capture;
    gpu::RuntimeDesc desc = {
        .enable_vulkan_validation = true,
        .application_name  = "gpu_present_guard_test",
        .debug_callback    = &capture_wsi_diagnostic,
        .debug_user_data   = &capture,
    };
    gpu::Device device = create_test_device(&desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    state.presentation.queue_mutex.init()!!;
    state.presentation.maintenance_extension =
        gpu::internal::vk::SWAPCHAIN_MAINTENANCE_EXTENSION;

    gpu::internal::vk::SwapchainCell[gpu::MAX_SWAPCHAINS] cells;
    state.presentation.swapchains.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.SWAPCHAIN,
    );
    state.presentation.swapchains.slots = cells[..];
    defer state.presentation.swapchains.slots = {};

    gpu::internal::vk::TextureSlot texture;
    gpu::internal::vk::mark_texture_presented(&texture);
    gpu::TextureHandle texture_handle = state.textures.alloc(texture)!!;
    defer state.textures.free(texture_handle)!!;

    gpu::CompletionPoint expected = {
        .device  = device,
        .payload = 1ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };
    gpu::internal::vk::SwapchainSlot pending = {
        .swapchain          = (vk::SwapchainKHR)1,
        .image_count        = 1,
        .acquire_pending    = true,
        .readiness_consumed = true,
        .acquisition        = 7,
        .pending_image      = 0,
        .render_completion  = expected,
    };
    pending.textures[0] = texture_handle;
    pending.present_semaphores[0] = (vk::Semaphore)2;
    pending.present_fences[0] = (vk::Fence)3;
    gpu::SwapchainHandle handle =
        state.presentation.swapchains.alloc(pending)!!;
    gpu::SwapchainReadiness readiness = gpu::internal::vk::make_swapchain_readiness(
        device,
        handle,
        7,
    );
    gpu::AcquiredImage image = {
        .texture   = texture_handle,
        .readiness = readiness,
        .index     = 0,
    };
    gpu::AcquiredImage replay = image;
    captured_present_calls = 0;
    capture = {};

    capture = {};
    gpu::internal::vk::vk_present_with(
        state:             state,
        image:             &image,
        render_completion: expected,
        present_fn:        &capture_present,
    )!!;
    assert(captured_present_calls == 1,
        "valid present reaches the native seam exactly once");
    assert(state.presentation.swapchains.get(handle).present_fence_pending[0],
        "an enqueued present tracks its private completion fence");
    assert(capture.calls == 0, "valid present emits no diagnostic");

    fault replay_fault = @catch(gpu::internal::vk::vk_present_with(
        state:             state,
        image:             &replay,
        render_completion: expected,
        present_fn:        &capture_present,
    ));
    assert(replay_fault == gpu::INVALID_RESOURCE_STATE,
        "present replay faults INVALID_RESOURCE_STATE");
    assert(captured_present_calls == 1,
        "present replay reaches no second native mutation");
    assert(capture.calls == 1 && capture.last.category.public_contract,
        "present replay emits one contract diagnostic");
}

fn vk::Result refuse_present(vk::Queue queue, vk::PresentInfoKHR* info) {
    return vk::Result.ERROR_OUT_OF_HOST_MEMORY;
}

<* With swapchain maintenance the present carries the fence; without it the
   queue signals the fence behind the present. *>
fn void present_fence_signals_with_and_without_swapchain_maintenance() @test {
    uint validation_errors;
    defer assert(validation_errors == 0, "the fence submission is valid");
    gpu::RuntimeDesc runtime_desc = {
        .enable_vulkan_validation = true,
        .application_name = "gpu_present_fence_test",
        .debug_callback   = &report_simulated_swapchain_validation,
        .debug_user_data  = &validation_errors,
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    state.presentation.queue_mutex.init()!!;
    state.presentation.queue = state.graphics_queue;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(state, &fixture);
    defer restore_borrowed_swapchain(&fixture);
    gpu::internal::vk::SwapchainSlot* slot = fixture.live_slot;
    vk::Fence fence = slot.present_fences[0];
    gpu::CompletionPoint rendered = {
        .device  = device,
        .payload = 1ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };

    ZString[*] extensions = {
        gpu::internal::vk::SWAPCHAIN_MAINTENANCE_EXTENSION,
        gpu::internal::vk::SWAPCHAIN_MAINTENANCE_KHR_EXTENSION,
        null,
    };
    foreach (extension : extensions) {
        state.presentation.maintenance_extension = extension;
        gpu::AcquiredImage image = gpu::acquire_next_image(&device, fixture.swapchain)!!;
        gpu::internal::vk::commit_swapchain_submit(slot, rendered);

        state.device_dispatch.presentation.queue_present = &refuse_present;
        assert(@catch(gpu::present(&device, &image, rendered)) == gpu::OUT_OF_HOST_MEMORY);
        assert(!slot.present_fence_pending[0] && image.readiness.is_valid(),
            "a refused present owes no fence");

        state.device_dispatch.presentation.queue_present = &capture_present;
        gpu::present(&device, &image, rendered)!!;
        assert(slot.present_fence_pending[0], "a present owes its fence");
        assert(captured_present_fence == (extension != null ? fence : (vk::Fence)null));
        // The fixture has no completed render for these semaphores; free both for the next acquire.
        slot.acquire_retirements[0] = {};
        slot.acquire_retirements[1] = {};
        if (extension != null) {
            assert(@catch(gpu::wait_swapchain_presentations(&device, fixture.swapchain, 0)) == gpu::WAIT_TIMEOUT,
                "only the native presentation signals this fence");
            slot.present_fence_pending[0] = false;
            continue;
        }
        gpu::wait_swapchain_presentations(&device, fixture.swapchain, PRESENT_FENCE_WAIT_NS)!!;
        assert(!slot.present_fence_pending[0], "the queue signals the fence without the extension");
    }
    gpu::internal::vk::vk_destroy_swapchain(state, fixture.swapchain)!!;
}

fn void present_oom_preserves_the_acquisition_for_retry() @test {
    gpu::internal::vk::SwapchainSlot slot = {
        .acquire_pending    = true,
        .readiness_consumed = true,
        .acquisition        = 9,
        .pending_image      = 2,
    };
    gpu::AcquiredImage image = {
        .texture   = { .index = 2, .generation = 1 },
        .readiness = {
            .device  = { .generation = 1 },
            .payload = 9,
        },
        .index = 2,
    };

    gpu::internal::vk::commit_present_result(
        &slot,
        &image,
        vk::Result.ERROR_OUT_OF_HOST_MEMORY,
    );
    assert(slot.acquire_pending && slot.readiness_consumed,
        "host OOM preserves the pending acquisition");
    assert(image.readiness.is_valid(), "host OOM preserves the acquired image");

    gpu::internal::vk::commit_present_result(
        &slot,
        &image,
        vk::Result.ERROR_OUT_OF_DEVICE_MEMORY,
    );
    assert(slot.acquire_pending && image.readiness.is_valid(),
        "device OOM preserves the acquired image");

    gpu::internal::vk::commit_present_result(
        &slot,
        &image,
        vk::Result.ERROR_OUT_OF_DATE_KHR,
    );
    assert(!slot.acquire_pending && !slot.readiness_consumed,
        "an enqueued out-of-date present consumes the acquisition");
    assert(!image.readiness.is_valid(), "an enqueued present consumes the image");
}

fn bool? poll_only_second_retirement(
    gpu::internal::vk::VkDeviceState* state,
    gpu::CompletionPoint point,
) {
    (void)state;
    return gpu::internal::completion_point_sequence(point) == 2;
}

fn bool? poll_no_retirement(
    gpu::internal::vk::VkDeviceState* state,
    gpu::CompletionPoint point,
) {
    (void)state;
    (void)point;
    return false;
}

fn void acquire_timeout_values_reach_native_unchanged() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    AcquisitionStateSnapshot before = snapshot_acquisition_state(slot);
    ulong[3] timeouts = {
        0,
        ACQUIRE_FINITE_TIMEOUT_NS,
        gpu::TIMEOUT_INFINITE,
    };

    foreach (timeout_ns : timeouts) {
        reset_acquire_capture(vk::Result.TIMEOUT);
        fault timeout = @catch(run_captured_acquire(&fixture, timeout_ns));
        assert(timeout == gpu::WAIT_TIMEOUT,
            "explicit acquire timeout remains retryable");
        assert(captured_acquire_calls == 1,
            "each timeout value reaches the native seam once");
        assert(captured_acquire_timeout == timeout_ns,
            "zero, finite, and infinite timeouts reach Vulkan unchanged");
        assert_acquisition_state_unchanged(slot, before);
    }
}

fn void public_acquire_default_reaches_backend_as_zero() @test {
    AcquisitionFixture* fixture = mem::new(AcquisitionFixture);
    gpu::Device device = gpu::internal::register_device(
        state:  &fixture.state,
        caps:   {},
        owner:  &fixture.state.owner,
    )!!;
    fixture.device = device;
    initialize_acquisition_fixture(fixture);
    reset_acquisition_state(fixture);
    fixture.state.device_dispatch.presentation.acquire_next_image =
        &capture_acquire;
    defer {
        gpu::internal::mark_device_lost(&device);
        fixture.state.device = (vk::Device)null;
        gpu::destroy_device(&device)!!;
    }

    reset_acquire_capture(vk::Result.TIMEOUT);
    fault default_timeout = @catch(gpu::acquire_next_image(
        &device,
        fixture.handle,
    ));
    assert(default_timeout == gpu::WAIT_TIMEOUT,
        "public acquire preserves the backend timeout fault");
    assert(captured_acquire_timeout == 0,
        "omitting timeout_ns reaches the backend as zero");

    reset_acquire_capture(vk::Result.TIMEOUT);
    fault finite_timeout = @catch(gpu::acquire_next_image(
        &device,
        fixture.handle,
        ACQUIRE_FINITE_TIMEOUT_NS,
    ));
    assert(finite_timeout == gpu::WAIT_TIMEOUT,
        "explicit finite acquire preserves the backend timeout fault");
    assert(captured_acquire_timeout == ACQUIRE_FINITE_TIMEOUT_NS,
        "the public wrapper forwards an explicit timeout unchanged");
}

fn void retryable_acquire_failures_preserve_candidate_for_success() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    AcquisitionStateSnapshot before = snapshot_acquisition_state(slot);

    reset_acquire_capture(vk::Result.NOT_READY);
    fault not_ready = @catch(run_captured_acquire(&fixture, 0));
    vk::Semaphore first_semaphore = captured_acquire_semaphore;
    assert(not_ready == gpu::WAIT_TIMEOUT,
        "native not-ready remains retryable");
    assert_acquisition_state_unchanged(slot, before);

    reset_acquire_capture(vk::Result.TIMEOUT);
    fault timeout = @catch(run_captured_acquire(
        &fixture,
        ACQUIRE_FINITE_TIMEOUT_NS,
    ));
    assert(timeout == gpu::WAIT_TIMEOUT,
        "native timeout remains retryable");
    assert(captured_acquire_semaphore == first_semaphore,
        "timeout retries the same uncommitted semaphore candidate");
    assert_acquisition_state_unchanged(slot, before);

    reset_acquire_capture(vk::Result.SUCCESS);
    gpu::AcquiredImage image = run_captured_acquire(
        &fixture,
        ACQUIRE_FINITE_TIMEOUT_NS,
    )!!;
    assert(captured_acquire_semaphore == first_semaphore,
        "success commits the same candidate used by prior retries");
    assert(slot.acquire_pending && !slot.readiness_consumed,
        "successful acquire publishes one pending readiness");
    assert(slot.acquisition == before.acquisition + 1,
        "successful acquire advances the identity exactly once");
    assert(slot.next_acquire_semaphore == 0
        && slot.pending_acquire_semaphore_index == 1,
        "successful acquire advances the ring cursor exactly once");
    assert(slot.pending_acquire_semaphore == first_semaphore
        && slot.pending_image == 0,
        "successful acquire publishes the native image and semaphore");
    assert(!slot.render_completion.is_valid(),
        "successful acquire clears the prior render completion");
    assert(image.readiness.is_valid() && !image.suboptimal,
        "successful acquire returns the committed readiness");

    reset_acquire_capture(vk::Result.SUCCESS);
    fault duplicate = @catch(run_captured_acquire(&fixture, 0));
    assert(duplicate == gpu::INVALID_RESOURCE_STATE,
        "a committed acquisition blocks a second acquire");
    assert(captured_acquire_calls == 0,
        "the lifecycle guard blocks native mutation after one commit");
}

fn void suboptimal_acquire_commits_once() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    uint prior_acquisition = slot.acquisition;

    reset_acquire_capture(vk::Result.SUBOPTIMAL_KHR);
    gpu::AcquiredImage image = run_captured_acquire(&fixture, 0)!!;
    assert(captured_acquire_calls == 1,
        "suboptimal acquire calls the native seam once");
    assert(image.suboptimal && slot.acquire_pending,
        "suboptimal acquire commits a usable acquired image");
    assert(slot.acquisition == prior_acquisition + 1,
        "suboptimal acquire advances the identity exactly once");
}

fn void mapped_acquire_errors_preserve_transaction_state() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);

    assert_mapped_acquire_failure_preserves_state(
        &fixture,
        vk::Result.ERROR_OUT_OF_DATE_KHR,
        gpu::SWAPCHAIN_OUT_OF_DATE,
    );
    assert_mapped_acquire_failure_preserves_state(
        &fixture,
        vk::Result.ERROR_SURFACE_LOST_KHR,
        gpu::SURFACE_LOST,
    );
    assert_mapped_acquire_failure_preserves_state(
        &fixture,
        vk::Result.ERROR_OUT_OF_HOST_MEMORY,
        gpu::OUT_OF_HOST_MEMORY,
    );
    assert_mapped_acquire_failure_preserves_state(
        &fixture,
        vk::Result.ERROR_OUT_OF_DEVICE_MEMORY,
        gpu::OUT_OF_DEVICE_MEMORY,
    );
}

fn void exhausted_acquisition_identity_precedes_native_acquire() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    slot.acquisition = uint::max;
    AcquisitionStateSnapshot before = snapshot_acquisition_state(slot);

    reset_acquire_capture(vk::Result.SUCCESS);
    fault exhausted = @catch(run_captured_acquire(&fixture, 0));
    assert(exhausted == gpu::SLOT_TABLE_FULL,
        "maximum acquisition identity faults before wrapping");
    assert(captured_acquire_calls == 0,
        "identity exhaustion precedes the native acquire");
    assert_acquisition_state_unchanged(slot, before);
}

fn void busy_acquire_ring_precedes_native_acquire() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    fixture.retirements[1] = {
        .device  = fixture.device,
        .payload = 7ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };
    AcquisitionStateSnapshot before = snapshot_acquisition_state(slot);

    reset_acquire_capture(vk::Result.SUCCESS);
    fault busy = @catch(run_captured_acquire(&fixture, 0));
    assert(busy == gpu::WAIT_TIMEOUT,
        "an all-busy acquire ring remains retryable");
    assert(captured_acquire_calls == 0,
        "an all-busy acquire ring makes no native call");
    assert_acquisition_state_unchanged(slot, before);
}

fn void invalid_native_acquire_index_preserves_transaction_state() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    AcquisitionStateSnapshot before = snapshot_acquisition_state(slot);

    reset_acquire_capture(vk::Result.SUCCESS, uint::max);
    fault invalid_index = @catch(run_captured_acquire(&fixture, 0));
    assert(invalid_index == gpu::BACKEND_ERROR,
        "an invalid native image index becomes a backend error");
    assert(captured_acquire_calls == 1,
        "the invalid index comes from exactly one native acquire");
    assert_acquisition_state_unchanged(slot, before);
}

fn void acquire_semaphores_retire_before_reuse() @test {
    gpu::Device device = { .generation = 1 };
    assert(gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT == 2,
        "the production acquire ring remains fixed at two slots");
    gpu::CompletionPoint[gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT] retirements = {
        { .device = device, .payload = 1ull << gpu::internal::COMPLETION_QUEUE_BITS },
        { .device = device, .payload = 2ull << gpu::internal::COMPLETION_QUEUE_BITS },
    };
    gpu::internal::vk::SwapchainSlot slot = {
        .acquire_retirements   = retirements[..],
        .next_acquire_semaphore = 0,
    };

    uint selected = gpu::internal::vk::select_acquire_semaphore_with(
        null,
        &slot,
        &poll_only_second_retirement,
    )!!;
    assert(selected == 1,
        "selection skips pending waits and finds a retired semaphore");

    retirements[0] = {};
    selected = gpu::internal::vk::select_acquire_semaphore_with(
        null,
        &slot,
        &poll_no_retirement,
    )!!;
    assert(selected == 0, "a never-used semaphore is immediately available");

    slot.pending_acquire_semaphore_index = 0;
    gpu::CompletionPoint submitted = { .device = device, .payload = 3ull << gpu::internal::COMPLETION_QUEUE_BITS };
    gpu::internal::vk::commit_swapchain_submit(&slot, submitted);
    assert(slot.readiness_consumed && slot.render_completion == submitted,
        "successful submission commits readiness and render completion");
    assert(retirements[0] == submitted,
        "successful submission retires the exact acquire semaphore");

    fault busy = @catch(gpu::internal::vk::select_acquire_semaphore_with(
        null,
        &slot,
        &poll_no_retirement,
    ));
    assert(busy == gpu::WAIT_TIMEOUT,
        "acquire stays retryable while every semaphore wait is pending");
}

fn void swapchain_release_is_immediate_and_retryable() @test {
    WsiDiagnosticCapture capture;
    gpu::internal::vk::VkDeviceState state = {
                .debug_callback     = &capture_wsi_diagnostic,
        .debug_user_data    = &capture,
    };
    state.resource_mutex.init()!!;
    defer (void)state.resource_mutex.destroy();
    gpu::internal::vk::TextureCell[1] textures;
    gpu::internal::vk::AttachmentViewCell[1] attachment_views;
    state.textures.owner = 79;
    state.textures.slots = textures[..];
    state.attachment_views.owner = 83;
    state.attachment_views.slots = attachment_views[..];
    gpu::TextureHandle texture = state.textures.alloc({})!!;
    gpu::AttachmentViewHandle attachment_view = state.attachment_views.alloc({
        .texture         = texture,
        .swapchain_owned = true,
    })!!;
    state.textures.get(texture).internal_references.add(
        1,
        AtomicOrdering.RELAXED,
    );
    gpu::internal::vk::WsiDiagnosticContext context = {
        .state     = &state,
        .operation = "resize_swapchain",
    };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 1 };
    slot.textures[0] = texture;
    slot.attachment_views[0] = attachment_view;
    slot.present_fences[0] = (vk::Fence)1;
    slot.present_fence_pending[0] = true;
    captured_fence_status_calls = 0;

    fault presenting = @catch(
        gpu::internal::vk::release_swapchain_images_for_lifecycle_with(
            state:     &state,
            context:   &context,
            slot:      &slot,
            status_fn: &capture_fence_pending,
            query_fn:  &capture_lifecycle_counter_query,
        )
    );
    assert(presenting == gpu::RESOURCE_IN_USE,
        "release rejects unfinished presentation without waiting");
    assert(captured_fence_status_calls == 1,
        "release polls the pending presentation exactly once");
    assert(slot.present_fence_pending[0],
        "retryable release preserves pending presentation state");
    assert(capture.calls == 1
            && capture.last.rejected_field.str_view()
                == "presentation resource retirement",
        "pending presentation retirement retains lifecycle diagnostic precedence");

    gpu::internal::vk::QueueCompletionState[1] completions = {{
        .timeline = (vk::Semaphore)2,
        .bound    = true,
    }};
    completions[0].retirement_mutex.init()!!;
    defer (void)completions[0].retirement_mutex.destroy();
    completions[0].published_sequence.store(1, AtomicOrdering.RELEASE);
    state.queue_completions = completions[..];
    state.textures.get(texture).internal_references.sub(
        1,
        AtomicOrdering.RELAXED,
    );
    capture = {};
    captured_lifecycle_query_calls = 0;
    captured_lifecycle_query_result = vk::Result.SUCCESS;

    fault pending_only = @catch(
        gpu::internal::vk::release_swapchain_images_for_lifecycle_with(
            state:     &state,
            context:   &context,
            slot:      &slot,
            status_fn: &capture_fence_pending,
            query_fn:  &capture_lifecycle_counter_query,
        )
    );
    assert(pending_only == gpu::RESOURCE_IN_USE
            && captured_lifecycle_query_calls == 1,
        "successful drain reaches pending-presentation rejection");
    assert(slot.present_fence_pending[0],
        "pending-only lifecycle release neither waits nor resets presentation state");
    assert(capture.calls == 1
            && capture.last.rejected_field.str_view()
                == "presentation resource retirement",
        "pending-only release reports presentation resource retirement");

    captured_lifecycle_query_calls = 0;
    captured_lifecycle_query_result = vk::Result.ERROR_OUT_OF_HOST_MEMORY;

    fault drain_failure = @catch(
        gpu::internal::vk::release_swapchain_images_for_lifecycle_with(
            state:     &state,
            context:   &context,
            slot:      &slot,
            status_fn: &capture_fence_pending,
            query_fn:  &capture_lifecycle_counter_query,
        )
    );
    assert(drain_failure == gpu::OUT_OF_HOST_MEMORY
            && captured_lifecycle_query_calls == 1,
        "submission-drain faults precede pending-presentation rejection");
    assert(slot.present_fence_pending[0],
        "a drain fault preserves pending presentation state");
    captured_lifecycle_query_result = vk::Result.SUCCESS;
}

fn void swapchain_release_detects_shared_resource_references() @test {
    gpu::internal::vk::VkDeviceState state = {};
    state.resource_mutex.init()!!;
    defer (void)state.resource_mutex.destroy();
    gpu::internal::vk::TextureCell[1] textures;
    gpu::internal::vk::AttachmentViewCell[1] attachment_views;
    state.textures.owner = 41;
    state.textures.slots = textures[..];
    state.attachment_views.owner = 43;
    state.attachment_views.slots = attachment_views[..];

    gpu::TextureHandle texture = state.textures.alloc({})!!;
    gpu::AttachmentViewHandle attachment_view = state.attachment_views.alloc({
        .texture         = texture,
        .swapchain_owned = true,
    })!!;
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 1 };
    slot.textures[0] = texture;
    slot.attachment_views[0] = attachment_view;
    assert(!gpu::internal::vk::swapchain_images_referenced_locked(
        &state,
        &slot,
    ), "an unused wrapped texture is releasable");

    state.textures.get(texture).internal_references.add(
        1,
        AtomicOrdering.RELAXED,
    );
    assert(gpu::internal::vk::swapchain_images_referenced_locked(
        &state,
        &slot,
    ), "internal texture operations block release");
    state.textures.get(texture).internal_references.sub(
        1,
        AtomicOrdering.RELAXED,
    );

    uint[3] high_water_marks = { 16, 4_096, 65_536 };
    foreach (high_water : high_water_marks) {
        state.shader_heap.descriptors.texture_next_new = high_water;
        assert(!gpu::internal::vk::swapchain_images_referenced_locked(
            &state,
            &slot,
        ), "descriptor high-water alone does not block release");
    }

    state.textures.get(texture).live_descriptor_views = 1;
    assert(gpu::internal::vk::swapchain_images_referenced_locked(
        &state,
        &slot,
    ), "a shared texture descriptor blocks release");
    state.textures.get(texture).live_descriptor_views = 0;
    state.attachment_views.free(attachment_view)!!;
    assert(!gpu::internal::vk::swapchain_images_referenced_locked(
        &state,
        &slot,
    ), "a missing internal attachment-view slot is ignored defensively");
}

fn void swapchain_release_detects_live_views_across_images() @test {
    gpu::internal::vk::VkDeviceState state = {};
    state.resource_mutex.init()!!;
    defer (void)state.resource_mutex.destroy();
    gpu::internal::vk::TextureCell[3] textures;
    gpu::internal::vk::AttachmentViewCell[3] attachment_views;
    state.textures.owner = 47;
    state.textures.slots = textures[..];
    state.attachment_views.owner = 53;
    state.attachment_views.slots = attachment_views[..];
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 3 };

    for (uint i = 0; i < slot.image_count; i++) {
        slot.textures[i] = state.textures.alloc({})!!;
        slot.attachment_views[i] = state.attachment_views.alloc({
            .texture         = slot.textures[i],
            .swapchain_owned = true,
        })!!;
    }

    state.textures.get(slot.textures[2]).live_descriptor_views = 1;
    assert(gpu::internal::vk::swapchain_images_referenced_locked(
        &state,
        &slot,
    ), "a live view on the final wrapped image blocks release");

    state.textures.get(slot.textures[2]).live_descriptor_views = 0;
    state.textures.get(slot.textures[0]).live_descriptor_views = 1;
    assert(gpu::internal::vk::swapchain_images_referenced_locked(
        &state,
        &slot,
    ), "a live view on the first wrapped image blocks release");
}

struct BorrowedSwapchainFixture {
    gpu::internal::vk::VkDeviceState*                state;
    gpu::internal::vk::VkInstanceSurfaceDispatch     original_surface_dispatch;
    gpu::internal::vk::VkDevicePresentationDispatch  original_presentation_dispatch;
    gpu::internal::vk::SwapchainTable                original_swapchains;
    gpu::internal::vk::SwapchainCell[1]              swapchain_cells;
    vma::ImageAllocation                             backing;
    gpu::SwapchainHandle                             swapchain;
    gpu::internal::vk::SwapchainSlot*                live_slot;
    uint                                            acquire_barriers;
    uint                                            present_barriers;
}

<* Check presentation lowering, then keep the ordinary backing image in GENERAL. *>
fn void emit_simulated_swapchain_barrier(
    void* user_data,
    vk::CommandBuffer commands,
    vk::DependencyInfo* dependency,
) {
    BorrowedSwapchainFixture* fixture = (BorrowedSwapchainFixture*)user_data;
    assert(dependency.image_memory_barrier_count == 1
        && dependency.memory_barrier_count == 0
        && dependency.buffer_memory_barrier_count == 0);
    vk::ImageMemoryBarrier2 barrier = dependency.p_image_memory_barriers[0];
    assert(barrier.image == fixture.backing.image
        && barrier.src_queue_family_index == vk::QUEUE_FAMILY_IGNORED
        && barrier.dst_queue_family_index == vk::QUEUE_FAMILY_IGNORED);
    assert(barrier.subresource_range.aspect_mask == (vk::ImageAspectFlags)vk::ImageAspectFlagBits.COLOR_BIT
        && barrier.subresource_range.base_mip_level == 0
        && barrier.subresource_range.base_array_layer == 0);
    if (fixture.state.unified_layouts) {
        assert(barrier.subresource_range.level_count == vk::REMAINING_MIP_LEVELS
            && barrier.subresource_range.layer_count == vk::REMAINING_ARRAY_LAYERS);
    } else {
        assert(barrier.subresource_range.level_count == 1
            && barrier.subresource_range.layer_count == 1);
    }
    if (barrier.new_layout == vk::ImageLayout.GENERAL) {
        assert(fixture.state.unified_layouts && barrier.old_layout == vk::ImageLayout.UNDEFINED);
        assert(barrier.src_stage_mask == (vk::PipelineStageFlags2)0
            && barrier.src_access_mask == (vk::AccessFlags2)0
            && barrier.dst_stage_mask == (vk::PipelineStageFlags2)vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT
            && barrier.dst_access_mask == ((vk::AccessFlags2)vk::AccessFlagBits2.ACCESS_2_MEMORY_READ_BIT
                | (vk::AccessFlags2)vk::AccessFlagBits2.ACCESS_2_MEMORY_WRITE_BIT));
        fixture.acquire_barriers++;
        unified_acquire_buffer = commands;
    } else {
        assert(barrier.new_layout == vk::ImageLayout.PRESENT_SRC_KHR
            && barrier.dst_stage_mask == (vk::PipelineStageFlags2)0
            && barrier.dst_access_mask == (vk::AccessFlags2)0);
        if (fixture.state.unified_layouts) {
            assert(barrier.old_layout == vk::ImageLayout.GENERAL
                && barrier.src_stage_mask == (vk::PipelineStageFlags2)vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT
                && barrier.src_access_mask == (vk::AccessFlags2)vk::AccessFlagBits2.ACCESS_2_MEMORY_WRITE_BIT);
            unified_present_buffer = commands;
        } else {
            assert(barrier.old_layout == vk::ImageLayout.COLOR_ATTACHMENT_OPTIMAL
                && barrier.src_stage_mask == (vk::PipelineStageFlags2)vk::PipelineStageFlagBits2.STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                && barrier.src_access_mask == ((vk::AccessFlags2)vk::AccessFlagBits2.ACCESS_2_COLOR_ATTACHMENT_READ_BIT
                    | (vk::AccessFlags2)vk::AccessFlagBits2.ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));
        }
        fixture.present_barriers++;
        barrier.new_layout = vk::ImageLayout.GENERAL;
    }
    vk::DependencyInfo native = *dependency;
    native.p_image_memory_barriers = &barrier;
    vk::cmd_pipeline_barrier2(commands, &native);
}

fn void consume_simulated_present(
    BorrowedSwapchainFixture* fixture,
    gpu::Queue queue,
    gpu::AcquiredImage* acquired,
) {
    gpu::internal::vk::QueueCompletionState* completion =
        &fixture.state.queue_completions[queue.id];
    completion.submission_mutex.lock()!!;
    defer completion.submission_mutex.unlock();
    vk::SemaphoreSubmitInfo wait = vk::semaphore_submit_info()
        .set_semaphore(fixture.live_slot.present_semaphores[acquired.index])
        .set_stage_mask(vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT);
    vk::SubmitInfo2 submit = vk::submit_info2().set_wait_semaphore_infos((&wait)[:1]);
    assert(vk::queue_submit2(completion.queue, 1, &submit, (vk::Fence)null) == vk::Result.SUCCESS);
    assert(vk::queue_wait_idle(completion.queue) == vk::Result.SUCCESS);
    gpu::internal::vk::commit_present_result(fixture.live_slot, acquired, vk::Result.SUCCESS);
}

<* An application image a simulated swapchain hands out as its own. *>
fn vma::ImageAllocation create_borrowed_backing(gpu::internal::vk::VkDeviceState* state, gpu::Format format) {
    gpu::TextureDesc backing_desc = {
        .access    = { .graphics },
        .width     = 4,
        .height    = 4,
        .format    = format,
        .usage     = { .color_attach },
    };
    uint[1] queue_families = { state.graphics_family };
    vk::ImageCreateInfo image_info = gpu::internal::vk::make_texture_create_info(
        desc:           &backing_desc,
        queue_families: queue_families[..],
    );
    vma::AllocationCreateInfo allocation_info = {
        .usage = vma::MemoryUsage.AUTO_PREFER_DEVICE,
    };
    return state.allocator.try_create_image(
        &image_info,
        &allocation_info,
    )!!;
}

<* Install a one-image swapchain over an application image through injected
   WSI ops; `restore_borrowed_swapchain` undoes it. *>
fn void install_borrowed_swapchain(
    gpu::internal::vk::VkDeviceState* state,
    BorrowedSwapchainFixture* fixture,
    gpu::SurfaceFormat preferred = {},
) {

    fixture.state = state;
    fixture.original_surface_dispatch = state.instance_dispatch.surface;
    fixture.original_presentation_dispatch = state.device_dispatch.presentation;
    fixture.original_swapchains = state.presentation.swapchains;

    fixture.backing = create_borrowed_backing(state, gpu::Format.BGRA8_UNORM);
    borrowed_view_backing_image = fixture.backing.image;
    borrowed_view_offers_hdr = false;
    borrowed_view_metadata_calls = 0;
    borrowed_view_swapchain_creates = 0;
    borrowed_view_swapchain_destroys = 0;
    borrowed_view_acquires = 0;

    state.instance_dispatch.surface.get_surface_capabilities =
        &borrowed_view_surface_capabilities;
    state.instance_dispatch.surface.get_surface_formats =
        &borrowed_view_surface_formats;
    state.instance_dispatch.surface.get_surface_present_modes =
        &borrowed_view_present_modes;
    state.device_dispatch.presentation = {
        .create_swapchain     = &borrowed_view_create_swapchain,
        .destroy_swapchain    = &borrowed_view_destroy_swapchain,
        .get_swapchain_images = &borrowed_view_get_swapchain_images,
        .acquire_next_image   = &borrowed_view_acquire,
        .set_hdr_metadata     = &borrowed_view_set_hdr_metadata,
    };

    state.presentation.swapchains = {
        .slots = fixture.swapchain_cells[..],
        .owner = gpu::internal::resource_owner_tag(
            state.resource_owner,
            gpu::internal::ResourceOwnerKind.SWAPCHAIN,
        ),
    };
    gpu::internal::vk::SwapchainSlot slot = {
        .surface   = (vk::SurfaceKHR)1,
        .requested = {
            .width            = 4,
            .height           = 4,
            .preferred_format = gpu::Format.BGRA8_UNORM,
            .present_mode     = gpu::PresentMode.FIFO,
            .image_count      = 1,
        },
    };
    if (preferred.format != gpu::Format.UNDEFINED) {
        slot.preferred_formats[0] = preferred;
        slot.preferred_format_count = 1;
    }
    slot.acquire_semaphores = mem::new_array(
        vk::Semaphore,
        gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT,
    );
    slot.acquire_retirements = mem::new_array(
        gpu::CompletionPoint,
        gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT,
    );
    for (uint i = 0; i < gpu::internal::vk::SWAPCHAIN_ACQUIRE_SLOT_COUNT; i++) {
        vk::SemaphoreCreateInfo semaphore_info = vk::semaphore_create_info();
        assert(vk::create_semaphore(
            device:        state.device,
            p_create_info: &semaphore_info,
            p_allocator:   null,
            p_semaphore:   &slot.acquire_semaphores[i],
        ) == vk::Result.SUCCESS, "the acquire semaphore fixture is valid");
    }
    gpu::internal::vk::WsiDiagnosticContext context = {
        .state     = state,
        .operation = "borrowed_view_lifecycle_test",
    };
    gpu::internal::vk::build_swapchain(
        state:   state,
        slot:    &slot,
        width:   4,
        height:  4,
        old:     (vk::SwapchainKHR)null,
        context: &context,
    )!!;
    fixture.swapchain = state.presentation.swapchains.alloc(slot)!!;
    fixture.live_slot = state.presentation.swapchains.get(fixture.swapchain);
}

fn void restore_borrowed_swapchain(BorrowedSwapchainFixture* fixture) {
    gpu::internal::vk::VkDeviceState* state = fixture.state;
    state.instance_dispatch.surface = fixture.original_surface_dispatch;
    state.device_dispatch.presentation = fixture.original_presentation_dispatch;
    state.presentation.swapchains = fixture.original_swapchains;
    state.allocator.destroy_image(fixture.backing.image, fixture.backing.allocation);
}

fn void report_simulated_swapchain_validation(gpu::DebugMessage* message, void* user_data) {
    if (!message.category.validation) return;
    io::eprintfn("vk: %s", message.backend_text);
    if (message.severity == gpu::DebugMessageSeverity.ERROR) {
        uint* errors = (uint*)user_data;
        (*errors)++;
    }
}

fn void borrowed_swapchain_view_lifecycle_reaches_resize_invalidation() @test {
    uint validation_errors;
    defer assert(validation_errors == 0, "simulated WSI must issue valid native commands");
    gpu::RuntimeDesc runtime_desc = {
        .enable_vulkan_validation = true,
        .application_name  = "borrowed_swapchain_view_lifecycle_test",
        .debug_callback = &report_simulated_swapchain_validation,
        .debug_user_data = &validation_errors,
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(state, &fixture);
    defer restore_borrowed_swapchain(&fixture);
    gpu::SwapchainHandle swapchain = fixture.swapchain;
    gpu::internal::vk::SwapchainSlot* live_slot = fixture.live_slot;

    gpu::AcquiredImage acquired = gpu::internal::vk::vk_acquire_next_image(
        state,
        swapchain,
        0,
    )!!;
    gpu::TextureHandle old_texture = acquired.texture;
    gpu::AttachmentViewHandle old_view = acquired.attachment_view;
    gpu::internal::vk::TextureSlot* texture = state.textures.get(old_texture);
    gpu::internal::vk::AttachmentViewSlot* view =
        state.attachment_views.get(old_view);
    assert(borrowed_view_swapchain_creates == 1
        && borrowed_view_acquires == 1
        && live_slot.image_count == 1,
        "production build and acquire publish one wrapped image");
    assert(texture.swapchain_owned && view.swapchain_owned
        && view.texture == old_texture
        && view.native == texture.default_view,
        "acquire returns the jointly owned texture and borrowed native view");
    assert(@catch(gpu::destroy_attachment_view(&device, old_view))
        == gpu::INVALID_RESOURCE_STATE,
        "the acquired borrowed view rejects caller destruction");

    gpu::Queue queue = gpu::get_queue(
        &device,
        gpu::QueueKind.GRAPHICS,
    );
    gpu::CommandAllocator allocator = gpu::create_command_allocator(
        &device,
        queue,
    )!!;
    defer gpu::destroy_command_allocator(&allocator)!!;
    gpu::CommandList commands = gpu::begin_commands(&allocator)!!;
    gpu::TextureBarrier to_color = {
        .texture = old_texture,
        .before  = acquired.prior_state,
        .after   = {
            .layout = gpu::TextureLayout.COLOR_ATTACHMENT,
            .stages = { .color_output },
            .access = { .read, .write },
        },
    };
    gpu::cmd_texture_barrier(&commands, &to_color)!!;
    gpu::ColorTargetDesc[1] colors = {{ .view = old_view }};
    gpu::RenderPassDesc pass = {
        .colors = colors[..],
        .width  = 4,
        .height = 4,
    };
    gpu::cmd_begin_render_pass(&commands, &pass)!!;
    gpu::cmd_end_render_pass(&commands)!!;
    gpu::TextureBarrier to_present = {
        .texture = old_texture,
        .before = {
            .layout = gpu::TextureLayout.COLOR_ATTACHMENT,
            .stages = { .color_output },
            .access = { .read, .write },
        },
        .after = { .layout = gpu::TextureLayout.PRESENT },
    };
    gpu::internal::vk::BarrierEmitOps barrier_ops = {
        .user_data = &fixture,
        .emit = &emit_simulated_swapchain_barrier,
    };
    gpu::internal::vk::vk_cmd_texture_barrier_with_ops(
        gpu::internal::recording_command(&commands),
        &to_present,
        &barrier_ops,
    )!!;
    assert(fixture.present_barriers == 1 && fixture.acquire_barriers == 0);

    gpu::internal::vk::commit_present_result(live_slot, &acquired, vk::Result.SUCCESS);

    gpu::discard_commands(&commands)!!;

    gpu::internal::vk::vk_resize_swapchain(
        state:  state,
        handle: swapchain,
        width:  8,
        height: 8,
    )!!;
    assert(state.textures.find(old_texture) == null
        && state.attachment_views.find(old_view) == null,
        "successful resize invalidates both handles from the old acquisition");
    assert(borrowed_view_swapchain_creates == 2
        && borrowed_view_swapchain_destroys == 1,
        "resize rebuilds once and destroys the retired native swapchain once");

    gpu::internal::vk::vk_destroy_swapchain(state, swapchain)!!;
    assert(state.presentation.swapchains.find(swapchain) == null,
        "destroy invalidates the rebuilt swapchain handle");
    assert(borrowed_view_swapchain_destroys == 2,
        "each fake native swapchain is destroyed exactly once");
}

<* The user switches the display's HDR mode on, then off, under a swapchain that
   asked for HDR10. *>
fn void resize_follows_the_color_space_of_the_surface() @test {
    uint validation_errors;
    defer assert(validation_errors == 0, "simulated WSI must issue valid native commands");
    gpu::RuntimeDesc runtime_desc = {
        .enable_vulkan_validation = true,
        .application_name = "resize_follows_the_color_space_of_the_surface",
        .debug_callback   = &report_simulated_swapchain_validation,
        .debug_user_data  = &validation_errors,
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(
        state:     state,
        fixture:   &fixture,
        preferred: { .format = gpu::Format.RGB10A2_UNORM, .color_space = gpu::ColorSpace.HDR10_ST2084 },
    );
    defer restore_borrowed_swapchain(&fixture);
    vma::ImageAllocation hdr_backing = create_borrowed_backing(state, gpu::Format.RGB10A2_UNORM);
    defer state.allocator.destroy_image(hdr_backing.image, hdr_backing.allocation);
    gpu::SwapchainHandle swapchain = fixture.swapchain;
    assert(borrowed_view_create_info.image_color_space == vk::ColorSpaceKHR.SRGB_NONLINEAR_KHR,
        "an SDR display gets the default color space");
    assert(gpu::get_swapchain_info(&device, swapchain).color_space == gpu::ColorSpace.SRGB_NONLINEAR);

    gpu::HdrMetadata metadata = {
        .red                     = { 0.708f, 0.292f },
        .green                   = { 0.170f, 0.797f },
        .blue                    = { 0.131f, 0.046f },
        .white                   = { 0.3127f, 0.3290f },
        .max_luminance           = 1000.0f,
        .max_content_light_level = 800.0f,
    };
    gpu::set_hdr_metadata(&device, swapchain, &metadata)!!;
    assert(borrowed_view_metadata_calls == 0, "metadata waits for an HDR color space");

    borrowed_view_offers_hdr = true;
    borrowed_view_backing_image = hdr_backing.image;
    gpu::SurfaceFormat[gpu::MAX_SURFACE_FORMATS] storage;
    assert(gpu::get_surface_formats(&device, swapchain, storage[..])!!.len == 2,
        "the query reads the surface, not the swapchain");
    gpu::resize_swapchain(
        device:    &device,
        swapchain: swapchain,
        width:     4,
        height:    4,
    )!!;
    gpu::SwapchainInfo info = gpu::get_swapchain_info(&device, swapchain);
    assert(info.format == gpu::Format.RGB10A2_UNORM && info.color_space == gpu::ColorSpace.HDR10_ST2084,
        "the rebuilt swapchain presents HDR10");
    assert(borrowed_view_create_info.image_format == vk::Format.A2B10G10R10_UNORM_PACK32
        && borrowed_view_create_info.image_color_space == vk::ColorSpaceKHR.HDR10_ST2084_EXT);
    assert(borrowed_view_metadata_calls == 1 && borrowed_view_metadata_swapchain == fixture.live_slot.swapchain,
        "the rebuilt native swapchain gets the kept metadata");
    assert(borrowed_view_metadata.max_luminance == 1000.0f && borrowed_view_metadata.display_primary_green.y == 0.797f
        && borrowed_view_metadata.max_content_light_level == 800.0f && borrowed_view_metadata.white_point.x == 0.3127f);
    metadata.max_luminance = 600.0f;
    gpu::set_hdr_metadata(&device, swapchain, &metadata)!!;
    assert(borrowed_view_metadata_calls == 2 && borrowed_view_metadata.max_luminance == 600.0f,
        "new metadata reaches a live HDR swapchain at once");

    borrowed_view_offers_hdr = false;
    borrowed_view_backing_image = fixture.backing.image;
    gpu::resize_swapchain(
        device:    &device,
        swapchain: swapchain,
        width:     4,
        height:    4,
    )!!;
    info = gpu::get_swapchain_info(&device, swapchain);
    assert(info.format == gpu::Format.BGRA8_UNORM && info.color_space == gpu::ColorSpace.SRGB_NONLINEAR,
        "the swapchain falls back when the display leaves HDR");
    assert(borrowed_view_metadata_calls == 2, "an SDR swapchain gets no metadata");
    gpu::internal::vk::vk_destroy_swapchain(state, swapchain)!!;
}

fn void present_fences_retire_without_waiting() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot;
    slot.present_fences[0] = (vk::Fence)17;
    slot.present_fence_pending[0] = true;
    slot.image_count = 1;
    captured_fence_status_calls = 0;
    captured_fence_reset_calls = 0;

    bool ready = gpu::internal::vk::poll_present_fences_with(
        &state,
        &slot,
        &capture_fence_pending,
    )!!;
    assert(!ready && slot.present_fence_pending[0],
        "pending presentation stays retryable");
    assert(captured_fence_status_calls == 1,
        "release polls the presentation fence exactly once");

    ready = gpu::internal::vk::poll_present_fences_with(
        &state,
        &slot,
        &capture_fence_ready,
    )!!;
    assert(ready, "signaled presentation fences retire without a wait");

    gpu::internal::vk::prepare_present_fence_with(
        state:       &state,
        slot:        &slot,
        image_index: 0,
        status_fn:   &capture_fence_ready,
        reset_fn:    &capture_fence_reset,
    )!!;
    assert(!slot.present_fence_pending[0] && captured_fence_reset_calls == 1,
        "a present after a refused release resets the signaled fence");
}

fn void present_fence_reuse_is_nonblocking() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot;
    slot.image_count = 1;
    slot.present_fences[0] = (vk::Fence)23;
    slot.present_fence_pending[0] = true;
    captured_fence_status_calls = 0;
    captured_fence_reset_calls = 0;

    fault pending = @catch(gpu::internal::vk::prepare_present_fence_with(
        state:       &state,
        slot:        &slot,
        image_index: 0,
        status_fn:   &capture_fence_pending,
        reset_fn:    &capture_fence_reset,
    ));
    assert(pending == gpu::WAIT_TIMEOUT,
        "present retries when its fence is still in flight");
    assert(captured_fence_reset_calls == 0,
        "an unsignaled fence is never reset");

    gpu::internal::vk::prepare_present_fence_with(
        state:       &state,
        slot:        &slot,
        image_index: 0,
        status_fn:   &capture_fence_ready,
        reset_fn:    &capture_fence_reset,
    )!!;
    assert(!slot.present_fence_pending[0],
        "a signaled fence becomes available for the next present");
    assert(captured_fence_reset_calls == 1,
        "reuse resets the retired fence exactly once");
}

fn void wait_present_fences_waits_for_all_pending_images() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 4 };
    slot.present_fences[0] = (vk::Fence)17;
    slot.present_fences[1] = (vk::Fence)19;
    slot.present_fences[2] = (vk::Fence)23;
    slot.present_fences[3] = (vk::Fence)29;
    slot.present_fence_pending[0] = true;
    slot.present_fence_pending[2] = true;
    reset_present_wait_capture();

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 37_000,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;

    assert(captured_fence_wait_calls == 1
        && captured_fence_wait_count == 2
        && (uint)captured_fence_wait_all != 0
        && captured_fence_wait_timeout == 37_000,
        "one wait-all carries the caller timeout and every pending fence");
    assert(captured_fence_wait_fences[0] == (vk::Fence)17
        && captured_fence_wait_fences[1] == (vk::Fence)23,
        "non-pending images are excluded from the wait");
    assert(captured_batch_reset_calls == 1
        && captured_batch_reset_count == 2
        && captured_batch_reset_fences[0] == (vk::Fence)17
        && captured_batch_reset_fences[1] == (vk::Fence)23,
        "success resets exactly the waited fence set");
    assert(!slot.present_fence_pending[0]
        && !slot.present_fence_pending[2],
        "all waited pending bits clear after reset");
}

fn void wait_present_fences_handles_maximum_pending_set() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = {
        .image_count = gpu::internal::vk::MAX_SWAPCHAIN_IMAGES,
    };
    for (uint i = 0; i < slot.image_count; i++) {
        slot.present_fences[i] = (vk::Fence)(uptr)(i + 1);
        slot.present_fence_pending[i] = true;
    }
    reset_present_wait_capture();

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;

    assert(captured_fence_wait_calls == 1
            && captured_fence_wait_count
                == gpu::internal::vk::MAX_SWAPCHAIN_IMAGES
            && captured_batch_reset_calls == 1
            && captured_batch_reset_count
                == gpu::internal::vk::MAX_SWAPCHAIN_IMAGES,
        "the bounded maximum pending set uses one wait and one reset");
    for (uint i = 0; i < slot.image_count; i++) {
        assert(captured_fence_wait_fences[i] == slot.present_fences[i]
                && captured_batch_reset_fences[i] == slot.present_fences[i]
                && !slot.present_fence_pending[i],
            "the maximum pending set retires every collected fence");
    }
}

fn void wait_present_fences_timeout_preserves_every_pending_image() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 4 };
    slot.present_fences[0] = (vk::Fence)31;
    slot.present_fences[2] = (vk::Fence)37;
    slot.present_fence_pending[0] = true;
    slot.present_fence_pending[2] = true;
    reset_present_wait_capture(vk::Result.TIMEOUT);

    fault timeout = @catch(gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 0,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    ));
    assert(timeout == gpu::WAIT_TIMEOUT, "native timeout maps to WAIT_TIMEOUT");
    assert(captured_fence_wait_calls == 1
        && captured_fence_wait_timeout == 0
        && captured_batch_reset_calls == 0,
        "timeout performs no reset");
    assert(slot.present_fence_pending[0] && slot.present_fence_pending[2],
        "timeout preserves every entry-time pending bit");
}

fn void wait_present_fences_empty_set_is_immediate() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 4 };
    reset_present_wait_capture();

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 99,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(captured_fence_wait_calls == 0 && captured_batch_reset_calls == 0,
        "an empty pending set bypasses both native seams");
}

fn void wait_present_fences_resets_before_clearing_pending_bits() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 3 };
    slot.present_fences[0] = (vk::Fence)41;
    slot.present_fences[2] = (vk::Fence)43;
    slot.present_fence_pending[0] = true;
    slot.present_fence_pending[2] = true;
    reset_present_wait_capture();
    captured_reset_slot = &slot;

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(captured_reset_pending_bits[0] && captured_reset_pending_bits[2],
        "reset observes every pending bit before bookkeeping clears");
    assert(!slot.present_fence_pending[0] && !slot.present_fence_pending[2],
        "pending bits clear after a successful reset");
}

fn void wait_present_fences_reset_failure_preserves_pending_bits() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 3 };
    slot.present_fences[0] = (vk::Fence)47;
    slot.present_fences[1] = (vk::Fence)53;
    slot.present_fence_pending[0] = true;
    slot.present_fence_pending[1] = true;
    reset_present_wait_capture(
        vk::Result.SUCCESS,
        vk::Result.ERROR_OUT_OF_DEVICE_MEMORY,
    );

    fault reset_failure = @catch(gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    ));
    assert(reset_failure == gpu::OUT_OF_DEVICE_MEMORY,
        "reset failure maps through the common mapper");
    assert(slot.present_fence_pending[0] && slot.present_fence_pending[1],
        "reset failure preserves all pending bits");

    reset_present_wait_capture();
    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(!slot.present_fence_pending[0] && !slot.present_fence_pending[1],
        "a retry can reset the preserved pending fences");
}

fn void wait_present_fences_retires_a_reusable_fence() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 1 };
    slot.present_fences[0] = (vk::Fence)59;
    slot.present_fence_pending[0] = true;
    reset_present_wait_capture();
    captured_fence_reset_calls = 0;

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(!slot.present_fence_pending[0] && captured_batch_reset_calls == 1,
        "the wait retires and resets the reusable fence exactly once");
    gpu::internal::vk::prepare_present_fence_with(
        state:       &state,
        slot:        &slot,
        image_index: 0,
        status_fn:   &capture_fence_pending,
        reset_fn:    &capture_fence_reset,
    )!!;
    assert(!slot.present_fence_pending[0] && captured_fence_reset_calls == 0,
        "an already-retired fence needs no additional reset before reuse");
}

fn void wait_present_fences_preserves_outstanding_acquisition_guard() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = {
        .image_count      = 1,
        .acquire_pending  = true,
    };
    slot.present_fences[0] = (vk::Fence)61;
    slot.present_fence_pending[0] = true;
    reset_present_wait_capture();

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(slot.acquire_pending,
        "presentation wait does not consume an outstanding acquisition");
    gpu::internal::vk::WsiDiagnosticContext context = {
        .state     = &state,
        .operation = "destroy_swapchain",
    };
    captured_fence_status_calls = 0;
    assert(
        @catch(
            gpu::internal::vk::release_swapchain_images_for_lifecycle_with(
                state:     &state,
                context:   &context,
                slot:      &slot,
                status_fn: &capture_fence_pending,
                query_fn:  &capture_lifecycle_counter_query,
            )
        ) == gpu::INVALID_RESOURCE_STATE
            && captured_fence_status_calls == 0,
        "the acquisition guard still rejects before presentation polling"
    );
}

fn void wait_present_fences_preserves_image_reference_guards() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    state.resource_mutex.init()!!;
    defer (void)state.resource_mutex.destroy();
    gpu::internal::vk::TextureCell[1] textures;
    gpu::internal::vk::AttachmentViewCell[1] attachment_views;
    state.textures.owner = 67;
    state.textures.slots = textures[..];
    state.attachment_views.owner = 71;
    state.attachment_views.slots = attachment_views[..];
    gpu::TextureHandle texture = state.textures.alloc({})!!;
    gpu::AttachmentViewHandle attachment_view = state.attachment_views.alloc({
        .texture         = texture,
        .swapchain_owned = true,
    })!!;
    gpu::internal::vk::SwapchainSlot slot = { .image_count = 1 };
    slot.textures[0] = texture;
    slot.attachment_views[0] = attachment_view;
    slot.present_fences[0] = (vk::Fence)73;
    slot.present_fence_pending[0] = true;
    state.textures.get(texture).internal_references.add(
        1,
        AtomicOrdering.RELAXED,
    );
    reset_present_wait_capture();

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(
        state.textures.get(texture).internal_references.load(
            AtomicOrdering.RELAXED,
        ) == 1,
        "presentation wait leaves image reference counts unchanged"
    );
    assert(
        gpu::internal::vk::swapchain_images_referenced_locked(&state, &slot),
        "the image-reference guard still rejects after presentation retirement"
    );
    gpu::internal::vk::WsiDiagnosticContext context = {
        .state     = &state,
        .operation = "destroy_swapchain",
    };
    assert(
        @catch(
            gpu::internal::vk::release_swapchain_images_for_lifecycle_with(
                state:     &state,
                context:   &context,
                slot:      &slot,
                status_fn: &capture_fence_ready,
                query_fn:  &capture_lifecycle_counter_query,
            )
        ) == gpu::RESOURCE_IN_USE,
        "release remains blocked by the unchanged image reference"
    );
}

fn void wait_present_fences_preserves_render_completion_point() @test {
    gpu::internal::vk::VkDeviceState state = { .device = (vk::Device)1 };
    gpu::internal::vk::SwapchainSlot slot = {
        .image_count = 1,
        .render_completion = {
            .device  = { .index = 5, .generation = 9 },
            .payload = 7ull << gpu::internal::COMPLETION_QUEUE_BITS,
        },
    };
    slot.present_fences[0] = (vk::Fence)79;
    slot.present_fence_pending[0] = true;
    gpu::CompletionPoint expected = slot.render_completion;
    reset_present_wait_capture();

    gpu::internal::vk::wait_present_fences_with(
        state:      &state,
        slot:       &slot,
        timeout_ns: 1,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(slot.render_completion == expected,
        "presentation wait neither waits nor consumes render completion");
}

fn void swapchain_readiness_identity_round_trips() @test {
    gpu::Device device = { .index = 3, .generation = 11 };
    gpu::SwapchainHandle swapchain = {
        .owner      = 99,
        .index      = 7,
        .generation = 0x00FF_FFFE,
    };
    gpu::SwapchainReadiness readiness = gpu::internal::vk::make_swapchain_readiness(
        device,
        swapchain,
        0xFFFF_FFFE,
    );

    assert(readiness.device == device, "readiness keeps exact device identity");
    assert(gpu::internal::vk::swapchain_readiness_index(readiness) == swapchain.index,
        "readiness keeps swapchain index");
    assert(gpu::internal::vk::swapchain_readiness_generation(readiness) == swapchain.generation,
        "readiness keeps swapchain generation");
    assert(gpu::internal::vk::swapchain_readiness_acquisition(readiness) == 0xFFFF_FFFE,
        "readiness keeps acquisition identity");
}

fn void swapchain_acquisition_sequence_never_wraps() @test {
    assert(gpu::internal::vk::next_swapchain_acquisition(0)!! == 1,
        "first acquisition uses the first non-zero identity");
    fault exhausted = @catch(gpu::internal::vk::next_swapchain_acquisition(uint::max));
    assert(exhausted == gpu::SLOT_TABLE_FULL, "acquisition identity faults before wrapping");
}

fn void swapchain_image_usage_mapping() @test {
    gpu::TextureUsage color_only = gpu::internal::vk::swapchain_image_usage((uint)vk::ImageUsageFlagBits.COLOR_ATTACHMENT_BIT);
    assert(color_only.color_attach && !color_only.transfer_src, "ungranted transfer_src does not carry over");

    uint with_transfer_src = (uint)vk::ImageUsageFlagBits.COLOR_ATTACHMENT_BIT | (uint)vk::ImageUsageFlagBits.TRANSFER_SRC_BIT;
    gpu::TextureUsage granted = gpu::internal::vk::swapchain_image_usage(with_transfer_src);
    assert(granted.color_attach && granted.transfer_src, "granted transfer_src carries over");

    // Bits the swapchain never grants (e.g. STORAGE) must not leak into the
    // wrapped usage even if somehow present in the input mask.
    uint with_unrelated_bit = (uint)vk::ImageUsageFlagBits.COLOR_ATTACHMENT_BIT | (uint)vk::ImageUsageFlagBits.STORAGE_BIT;
    gpu::TextureUsage narrow = gpu::internal::vk::swapchain_image_usage(with_unrelated_bit);
    assert(narrow.color_attach && !narrow.transfer_src && !narrow.storage && !narrow.sampled,
        "mapping only ever sets color_attach and transfer_src");
}

fn void selected_present_mode_mapping() @test {
    assert(gpu::internal::vk::present_mode_from_vk(vk::PresentModeKHR.FIFO_KHR) == gpu::PresentMode.FIFO,
        "selected FIFO maps to public FIFO");
    assert(gpu::internal::vk::present_mode_from_vk(vk::PresentModeKHR.IMMEDIATE_KHR) == gpu::PresentMode.IMMEDIATE,
        "selected immediate maps to public immediate");
    assert(gpu::internal::vk::present_mode_from_vk(vk::PresentModeKHR.MAILBOX_KHR) == gpu::PresentMode.MAILBOX,
        "selected mailbox maps to public mailbox");
}

fn void swapchain_info_snapshots_are_coherent() @test {
    uint color_and_transfer_src = (uint)vk::ImageUsageFlagBits.COLOR_ATTACHMENT_BIT | (uint)vk::ImageUsageFlagBits.TRANSFER_SRC_BIT;
    vk::Extent2D first_extent = { .width = 640, .height = 480 };
    gpu::SwapchainInfo first = gpu::internal::vk::make_swapchain_info(
        format:       gpu::Format.BGRA8_UNORM,
        extent:       first_extent,
        image_count:  3,
        present_mode: vk::PresentModeKHR.FIFO_KHR,
        usage:        gpu::internal::vk::swapchain_image_usage(color_and_transfer_src),
    );
    assert(first.format == gpu::Format.BGRA8_UNORM, "snapshot reports selected format");
    assert(first.width == 640 && first.height == 480, "snapshot reports clamped extent");
    assert(first.image_count == 3, "snapshot reports driver-returned image count");
    assert(first.present_mode == gpu::PresentMode.FIFO && !first.dormant,
        "active snapshot reports selected mode and active state");
    assert(first.usage.color_attach && first.usage.transfer_src,
        "snapshot reports the granted transfer_src");

    gpu::internal::vk::SwapchainSlot slot = {
        .info               = first,
        .acquire_pending    = true,
        .readiness_consumed = true,
        .acquisition        = 9,
    };
    vk::Extent2D resized_extent = { .width = 1280, .height = 720 };
    gpu::SwapchainInfo resized = gpu::internal::vk::make_swapchain_info(
        format:       gpu::Format.RGBA8_SRGB,
        extent:       resized_extent,
        image_count:  4,
        present_mode: vk::PresentModeKHR.MAILBOX_KHR,
        usage:        gpu::internal::vk::swapchain_image_usage((uint)vk::ImageUsageFlagBits.COLOR_ATTACHMENT_BIT),
    );
    gpu::internal::vk::publish_active_swapchain_info(&slot, resized);
    assert(slot.info.format == gpu::Format.RGBA8_SRGB, "replacement snapshot has only the new format");
    assert(slot.info.width == 1280 && slot.info.height == 720 && slot.info.image_count == 4,
        "replacement snapshot has only the new extent and count");
    assert(slot.info.present_mode == gpu::PresentMode.MAILBOX && !slot.info.dormant,
        "replacement snapshot has only the new mode and state");
    assert(slot.info.usage.color_attach && !slot.info.usage.transfer_src,
        "replacement snapshot has only the new usage");
    assert(!slot.acquire_pending && !slot.readiness_consumed,
        "active publication resets the acquire lifecycle");
    assert(slot.acquisition == 9, "resize does not reuse acquisition identities");

    slot.acquire_pending = true;
    slot.readiness_consumed = true;
    gpu::internal::vk::publish_dormant_swapchain_info(&slot);
    assert(slot.info.format == gpu::Format.UNDEFINED, "dormant publication clears the prior format");
    assert(slot.info.width == 0 && slot.info.height == 0 && slot.info.image_count == 0,
        "dormant publication clears the prior extent and image count");
    assert(slot.info.present_mode == gpu::PresentMode.FIFO && slot.info.dormant,
        "dormant publication uses the documented ignored mode sentinel");
    assert(slot.info.usage == (gpu::TextureUsage){},
        "dormant publication clears the prior usage");
    assert(!slot.acquire_pending && !slot.readiness_consumed,
        "dormant publication resets the acquire lifecycle");
    assert(slot.acquisition == 9, "dormancy does not reuse acquisition identities");
}

fn void acquired_image_reports_prior_state() @test {
    gpu::internal::vk::TextureSlot texture;
    gpu::Device device = { .generation = 1 };
    gpu::SwapchainHandle swapchain = { .index = 1, .generation = 1 };
    gpu::SwapchainReadiness readiness = gpu::internal::vk::make_swapchain_readiness(
        device,
        swapchain,
        1,
    );
    gpu::TextureHandle handle = { .index = 2, .generation = 7 };
    gpu::AttachmentViewHandle attachment_view = {
        .index = 3, .generation = 11,
    };

    gpu::AcquiredImage first = gpu::internal::vk::make_acquired_image(
        texture:         &texture,
        handle:          handle,
        attachment_view: attachment_view,
        readiness:       readiness,
        index:           1,
        suboptimal:      false,
    );
    assert(first.prior_state.layout == gpu::TextureLayout.UNDEFINED
        && (uint)first.prior_state.stages == 0
        && (uint)first.prior_state.access == 0,
        "newly wrapped image reports the exact undefined prior state");
    assert(first.texture == handle && first.attachment_view == attachment_view
        && first.index == 1 && !first.suboptimal,
        "acquired-image construction preserves existing fields");
    assert(first.readiness == readiness, "acquired image carries one-shot readiness");

    gpu::internal::vk::mark_texture_presented(&texture);
    gpu::AcquiredImage presented = gpu::internal::vk::make_acquired_image(
        texture:         &texture,
        handle:          handle,
        attachment_view: attachment_view,
        readiness:       readiness,
        index:           1,
        suboptimal:      true,
    );
    assert(presented.prior_state.layout == gpu::TextureLayout.PRESENT
        && (uint)presented.prior_state.stages == 0
        && (uint)presented.prior_state.access == 0,
        "presented image reports the exact presentation state");
    assert(presented.suboptimal, "acquired-image construction preserves suboptimal state");
}

fn vk::Result capture_unified_submit(
    vk::Queue queue,
    uint submit_count,
    vk::SubmitInfo2* submits,
    vk::Fence fence,
) {
    assert(submit_count == 1, "one native submission");
    unified_submit_buffer_count = submits[0].command_buffer_info_count;
    assert(unified_submit_buffer_count == 3
        && submits[0].p_command_buffer_infos[0].command_buffer == unified_acquire_buffer
        && submits[0].p_command_buffer_infos[1].command_buffer == unified_application_buffer
        && submits[0].p_command_buffer_infos[2].command_buffer == unified_present_buffer);
    unified_submit_wait_stage = submits[0].wait_semaphore_info_count > 0
        ? submits[0].p_wait_semaphore_infos[0].stage_mask
        : (vk::PipelineStageFlags2)0;
    if (submits[0].wait_semaphore_info_count > 0) {
        vk::SemaphoreSubmitInfo signal = vk::semaphore_submit_info()
            .set_semaphore(submits[0].p_wait_semaphore_infos[0].semaphore)
            .set_stage_mask(vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT);
        vk::SubmitInfo2 release = vk::submit_info2()
            .set_signal_semaphore_infos((&signal)[:1]);
        vk::Result released = vk::queue_submit2(queue, 1, &release, (vk::Fence)null);
        if (released != vk::Result.SUCCESS) return released;
    }
    return vk::queue_submit2(queue, submit_count, submits, fence);
}

fn void unified_swapchain_submit_wraps_application_lists() @test {
    uint validation_errors;
    defer assert(validation_errors == 0, "simulated WSI must issue valid native commands");
    gpu::RuntimeDesc runtime_desc = {
        .enable_vulkan_validation = true,
        .application_name         = "unified_swapchain_submit_test",
        .debug_callback = &report_simulated_swapchain_validation,
        .debug_user_data = &validation_errors,
    };
    gpu::DeviceDesc device_desc = { .unified_layouts = true };
    gpu::Device device = create_test_device(&runtime_desc, &device_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(state, &fixture);
    defer restore_borrowed_swapchain(&fixture);

    gpu::internal::vk::QueueSubmitOps submit_ops = {
        .submit = &capture_unified_submit,
        .counter_query = &gpu::internal::vk::real_semaphore_counter_query,
        .swapchain_barrier = {
            .user_data = &fixture,
            .emit = &emit_simulated_swapchain_barrier,
        },
    };

    gpu::AcquiredImage acquired = gpu::internal::vk::vk_acquire_next_image(
        state,
        fixture.swapchain,
        gpu::TIMEOUT_INFINITE,
    )!!;
    assert(acquired.prior_state.layout == gpu::TextureLayout.GENERAL,
        "unified mode reports the image in GENERAL");

    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocator allocator = gpu::create_command_allocator(&device, queue)!!;
    defer gpu::destroy_command_allocator(&allocator)!!;
    gpu::CommandList commands = gpu::begin_commands(&allocator)!!;
    gpu::ColorTargetDesc[1] colors = {{ .view = acquired.attachment_view }};
    gpu::RenderPassDesc pass = { .colors = colors[..], .width = 4, .height = 4 };
    gpu::cmd_begin_render_pass(&commands, &pass)!!;
    gpu::cmd_end_render_pass(&commands)!!;
    unified_application_buffer = gpu::internal::recording_command(&commands).command_buffer;
    gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)!! };

    unified_submit_buffer_count = 0;
    gpu::SubmitDesc desc = {
        .command_lists    = lists[..],
        .readiness        = acquired.readiness,
        .readiness_before = { .compute },
    };
    gpu::CompletionPoint point =
        gpu::internal::vk::vk_submit_with_ops(
            state: state,
            queue: queue,
            desc: &desc,
            ops: &submit_ops,
        )!!;
    assert(fixture.acquire_barriers == 1 && fixture.present_barriers == 1);
    assert(unified_submit_buffer_count == 3,
        "the batch holds the acquire list, the application list, and the present list");
    assert(unified_submit_wait_stage
        == (vk::PipelineStageFlags2)vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT,
        "the acquire wait ignores readiness_before");
    gpu::wait_completion(point)!!;
    consume_simulated_present(&fixture, queue, &acquired);
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(&device);
    release_submitted_executables(&operation, lists[..]);
    gpu::internal::end_device_operation(&operation);

    gpu::AcquiredImage second = gpu::internal::vk::vk_acquire_next_image(
        state,
        fixture.swapchain,
        gpu::TIMEOUT_INFINITE,
    )!!;
    gpu::CommandList again = gpu::begin_commands(&allocator)!!;
    gpu::cmd_begin_render_pass(&again, &pass)!!;
    gpu::cmd_end_render_pass(&again)!!;
    unified_application_buffer = gpu::internal::recording_command(&again).command_buffer;
    gpu::ExecutableCommandList[1] again_lists = { gpu::end_commands(&again)!! };
    gpu::SubmitDesc omitted = { .command_lists = again_lists[..], .readiness = second.readiness };
    gpu::CompletionPoint second_point = gpu::internal::vk::vk_submit_with_ops(
        state: state,
        queue: queue,
        desc: &omitted,
        ops: &submit_ops,
    )!!;
    assert(fixture.acquire_barriers == 2 && fixture.present_barriers == 2);
    gpu::wait_completion(second_point)!!;
    consume_simulated_present(&fixture, queue, &second);
    gpu::internal::vk::vk_destroy_swapchain(state, fixture.swapchain)!!;
}

// Presentation after device loss. Borrowed swapchains run on a real device;
// native acquire and present are injected and count their calls.

fn vk::Result lose_present(vk::Queue queue, vk::PresentInfoKHR* info) {
    (void)queue;
    (void)info;
    captured_present_calls++;
    return vk::Result.ERROR_DEVICE_LOST;
}

fn void acquire_present_after_loss() @test {
    gpu::RuntimeDesc runtime_desc = {
        .application_name = "gpu_swapchain_loss_frame_test",
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    state.presentation.queue_mutex.init()!!;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(state, &fixture);
    defer restore_borrowed_swapchain(&fixture);
    state.device_dispatch.presentation.queue_present = &capture_present;
    gpu::Queue queue = gpu::get_queue(&device, gpu::QueueKind.GRAPHICS);
    gpu::CommandAllocator allocator = gpu::create_command_allocator(
        &device,
        queue,
    )!!;
    defer gpu::destroy_command_allocator(&allocator)!!;
    captured_present_calls = 0;
    borrowed_view_acquires = 0;
    gpu::internal::mark_device_lost(&device);

    for (uint frame = 0; frame < 3; frame++) {
        gpu::AcquiredImage image = gpu::acquire_next_image(
            &device,
            fixture.swapchain,
        )!!;
        gpu::CommandList commands = gpu::begin_commands(&allocator)!!;
        gpu::TextureBarrier to_present = {
            .texture = image.texture,
            .before  = image.prior_state,
            .after   = { .layout = gpu::TextureLayout.PRESENT },
        };
        gpu::cmd_texture_barrier(&commands, &to_present)!!;
        gpu::ExecutableCommandList[1] lists = { gpu::end_commands(&commands)!! };
        gpu::SubmitDesc submit = {
            .command_lists    = lists[..],
            .readiness        = image.readiness,
            .readiness_before = { .color_output },
        };
        gpu::CompletionPoint rendered = gpu::submit(queue, &submit)!!;
        gpu::present(&device, &image, rendered)!!;
        assert(!image.readiness.is_valid(), "present after loss consumes the image");
    }
    assert(borrowed_view_acquires == 0, "acquire after loss reaches no native acquire");
    assert(captured_present_calls == 0, "present after loss reaches no native present");

    gpu::wait_swapchain_presentations(&device, fixture.swapchain)!!;
    gpu::internal::vk::vk_destroy_swapchain(state, fixture.swapchain)!!;
}

fn void pending_present_fence_at_loss() @test {
    gpu::RuntimeDesc runtime_desc = {
        .application_name = "gpu_swapchain_loss_fence_test",
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(state, &fixture);
    defer restore_borrowed_swapchain(&fixture);
    // An enqueued presentation whose private fence never signals.
    fixture.live_slot.present_fence_pending[0] = true;
    gpu::internal::mark_device_lost(&device);

    gpu::wait_swapchain_presentations(
        &device,
        fixture.swapchain,
        gpu::TIMEOUT_INFINITE,
    )!!;
    gpu::internal::vk::vk_destroy_swapchain(state, fixture.swapchain)!!;
}

fn void present_fences_count_as_signaled_after_loss() @test {
    AcquisitionFixture* fixture = mem::new(AcquisitionFixture);
    gpu::Device device = gpu::internal::register_device(
        state:  &fixture.state,
        caps:   {},
        owner:  &fixture.state.owner,
    )!!;
    fixture.device = device;
    initialize_acquisition_fixture(fixture);
    defer {
        fixture.state.device = (vk::Device)null;
        gpu::destroy_device(&device)!!;
    }
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    slot.present_fences[0] = (vk::Fence)17;
    gpu::internal::mark_device_lost(&device);
    captured_fence_status_calls = 0;
    captured_fence_reset_calls = 0;
    reset_present_wait_capture(vk::Result.TIMEOUT);

    slot.present_fence_pending[0] = true;
    assert(gpu::internal::vk::poll_present_fences_with(
        &fixture.state,
        slot,
        &capture_fence_pending,
    )!!, "a pending fence polls as signaled after loss");
    assert(!slot.present_fence_pending[0], "polling retires the pending fence");

    slot.present_fence_pending[0] = true;
    gpu::internal::vk::prepare_present_fence_with(
        state:       &fixture.state,
        slot:        slot,
        image_index: 0,
        status_fn:   &capture_fence_pending,
        reset_fn:    &capture_fence_reset,
    )!!;
    assert(!slot.present_fence_pending[0], "fence reuse after loss does not wait");

    slot.present_fence_pending[0] = true;
    gpu::internal::vk::wait_present_fences_with(
        state:      &fixture.state,
        slot:       slot,
        timeout_ns: gpu::TIMEOUT_INFINITE,
        wait_fn:    &capture_fence_wait,
        reset_fn:   &capture_fence_reset_all,
    )!!;
    assert(!slot.present_fence_pending[0], "waiting after loss retires the fence");
    assert(captured_fence_status_calls == 0
            && captured_fence_reset_calls == 0
            && captured_fence_wait_calls == 0
            && captured_batch_reset_calls == 0,
        "presentation fences after loss perform no native work");
}

fn void resize_after_loss_goes_dormant() @test {
    gpu::RuntimeDesc runtime_desc = {
        .application_name = "gpu_swapchain_loss_resize_test",
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    BorrowedSwapchainFixture fixture;
    install_borrowed_swapchain(state, &fixture);
    defer restore_borrowed_swapchain(&fixture);
    uint creates_before = borrowed_view_swapchain_creates;
    gpu::internal::mark_device_lost(&device);

    gpu::resize_swapchain(&device, fixture.swapchain, 8, 8)!!;
    assert(gpu::get_swapchain_info(&device, fixture.swapchain).dormant,
        "resize after loss leaves the swapchain dormant");
    assert(borrowed_view_swapchain_creates == creates_before,
        "resize after loss builds no native swapchain");
    assert(@catch(gpu::acquire_next_image(&device, fixture.swapchain))
            == gpu::SWAPCHAIN_OUT_OF_DATE,
        "a dormant swapchain reports out of date after loss");
    gpu::internal::vk::vk_destroy_swapchain(state, fixture.swapchain)!!;
}

fn void absorbed_present_loss() @test {
    gpu::RuntimeDesc runtime_desc = {
        .application_name = "gpu_swapchain_absorbed_present_test",
    };
    gpu::Device device = create_test_device(&runtime_desc)!!;
    defer destroy_test_device(&device)!!;
    gpu::internal::vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    state.presentation.queue_mutex.init()!!;

    gpu::internal::vk::SwapchainCell[gpu::MAX_SWAPCHAINS] cells;
    state.presentation.swapchains.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.SWAPCHAIN,
    );
    state.presentation.swapchains.slots = cells[..];
    defer state.presentation.swapchains.slots = {};

    gpu::internal::vk::TextureSlot texture;
    gpu::internal::vk::mark_texture_presented(&texture);
    gpu::TextureHandle texture_handle = state.textures.alloc(texture)!!;
    defer state.textures.free(texture_handle)!!;

    gpu::CompletionPoint rendered = {
        .device  = device,
        .payload = 1ull << gpu::internal::COMPLETION_QUEUE_BITS,
    };
    gpu::internal::vk::SwapchainSlot pending = {
        .swapchain          = (vk::SwapchainKHR)1,
        .image_count        = 1,
        .acquire_pending    = true,
        .readiness_consumed = true,
        .acquisition        = 7,
        .pending_image      = 0,
        .render_completion  = rendered,
    };
    pending.textures[0] = texture_handle;
    pending.present_semaphores[0] = (vk::Semaphore)2;
    pending.present_fences[0] = (vk::Fence)3;
    gpu::SwapchainHandle handle =
        state.presentation.swapchains.alloc(pending)!!;
    gpu::AcquiredImage image = {
        .texture   = texture_handle,
        .readiness = gpu::internal::vk::make_swapchain_readiness(
            device,
            handle,
            7,
        ),
        .index     = 0,
    };
    captured_present_calls = 0;

    gpu::internal::vk::vk_present_with(
        state:             state,
        image:             &image,
        render_completion: rendered,
        present_fn:        &lose_present,
    )!!;
    gpu::internal::vk::SwapchainSlot* slot =
        state.presentation.swapchains.get(handle);
    assert(captured_present_calls == 1, "the native present observed the loss");
    assert(!image.readiness.is_valid() && !slot.acquire_pending,
        "an absorbed present loss consumes the acquisition");
    assert(!slot.present_fence_pending[0],
        "an absorbed present loss leaves no fence pending");
    assert(gpu::is_device_lost(&device), "the present marked the device lost");
}

fn void absorbed_acquire_loss_returns_an_image() @test {
    AcquisitionFixture fixture = {};
    initialize_acquisition_fixture(&fixture);
    reset_acquisition_state(&fixture);
    gpu::internal::vk::SwapchainSlot* slot =
        fixture.state.presentation.swapchains.get(fixture.handle);
    uint expected_index = (slot.pending_image + 1) % slot.image_count;

    reset_acquire_capture(vk::Result.ERROR_DEVICE_LOST);
    gpu::AcquiredImage image = run_captured_acquire(&fixture, 0)!!;
    assert(captured_acquire_calls == 1, "the native acquire observed the loss");
    assert(image.readiness.is_valid()
            && !image.suboptimal
            && image.index == expected_index,
        "an absorbed acquire loss returns the next image");
    assert(slot.acquire_pending && slot.pending_image == expected_index,
        "an absorbed acquire loss commits the acquisition");
}

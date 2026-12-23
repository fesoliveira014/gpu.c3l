module gpu::internal::vk @private;

import vk;
import vma;

alias InstanceProcLoader = fn vk::PFN_vkVoidFunction(vk::Instance, char*);
alias DeviceProcLoader = fn vk::PFN_vkVoidFunction(vk::Device, char*);
alias CmdDrawMeshTasksNativeFn = fn void (
    vk::CommandBuffer command_buffer,
    uint group_count_x,
    uint group_count_y,
    uint group_count_z,
);
alias CmdDrawMeshTasksIndirectNativeFn = fn void (
    vk::CommandBuffer command_buffer,
    vk::Buffer buffer,
    vk::DeviceSize offset,
    uint draw_count,
    uint stride,
);
alias CmdDrawMeshTasksIndirectCountNativeFn = fn void (
    vk::CommandBuffer command_buffer,
    vk::Buffer buffer,
    vk::DeviceSize offset,
    vk::Buffer count_buffer,
    vk::DeviceSize count_buffer_offset,
    uint max_draw_count,
    uint stride,
);

struct VkInstanceDispatchPlan {
    bool debug;
    bool surface;
    bool win32_surface;
    bool wayland_surface;
    bool xlib_surface;
}

struct VkDeviceDispatchPlan {
    bool debug;
    bool presentation;
    bool hdr_metadata;
    bool generated_work;
    bool acceleration_structures;
    bool acceleration_structure_indirect_build;
    bool ray_tracing_pipelines;
    bool ray_tracing_indirect2;
    bool mesh_shaders;
}

struct VkInstanceDebugDispatch {
    vk::PFN_vkCreateDebugUtilsMessengerEXT  create_debug_messenger;
    vk::PFN_vkDestroyDebugUtilsMessengerEXT destroy_debug_messenger;
}

struct VkInstanceSurfaceDispatch {
    vk::PFN_vkCreateWin32SurfaceKHR                   create_win32_surface;
    vk::PFN_vkCreateWaylandSurfaceKHR                 create_wayland_surface;
    vk::PFN_vkCreateXlibSurfaceKHR                    create_xlib_surface;
    vk::PFN_vkDestroySurfaceKHR                       destroy_surface;
    vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR      get_surface_support;
    vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_surface_capabilities;
    vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR      get_surface_formats;
    vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR get_surface_present_modes;
}

struct VkInstanceDispatch {
    VkInstanceDebugDispatch   debug;
    VkInstanceSurfaceDispatch surface;
}

struct VkDeviceDebugDispatch {
    vk::PFN_vkSetDebugUtilsObjectNameEXT set_object_name;
    vk::PFN_vkCmdBeginDebugUtilsLabelEXT cmd_begin_label;
    vk::PFN_vkCmdEndDebugUtilsLabelEXT   cmd_end_label;
}

struct VkDevicePresentationDispatch {
    vk::PFN_vkCreateSwapchainKHR    create_swapchain;
    vk::PFN_vkDestroySwapchainKHR   destroy_swapchain;
    vk::PFN_vkGetSwapchainImagesKHR get_swapchain_images;
    vk::PFN_vkAcquireNextImageKHR   acquire_next_image;
    vk::PFN_vkQueuePresentKHR       queue_present;
    // Null without VK_EXT_hdr_metadata.
    vk::PFN_vkSetHdrMetadataEXT     set_hdr_metadata;
}

struct VkGeneratedWorkDispatch {
    vk::PFN_vkCmdExecuteGeneratedCommandsEXT         cmd_execute_generated_commands;
    vk::PFN_vkGetGeneratedCommandsMemoryRequirementsEXT get_memory_requirements;
    vk::PFN_vkCreateIndirectCommandsLayoutEXT        create_layout;
    vk::PFN_vkDestroyIndirectCommandsLayoutEXT       destroy_layout;
}

struct VkDynamicColorDispatch {
    vk::PFN_vkCmdSetColorBlendEnableEXT   set_blend_enable;
    vk::PFN_vkCmdSetColorBlendEquationEXT set_blend_equation;
    vk::PFN_vkCmdSetColorWriteMaskEXT     set_write_mask;
}

struct VkAccelerationStructureDispatch {
    vk::PFN_vkCreateAccelerationStructureKHR           create_acceleration_structure;
    vk::PFN_vkDestroyAccelerationStructureKHR          destroy_acceleration_structure;
    vk::PFN_vkGetAccelerationStructureBuildSizesKHR    get_build_sizes;
    vk::PFN_vkCmdBuildAccelerationStructuresKHR        cmd_build;
    vk::PFN_vkCmdBuildAccelerationStructuresIndirectKHR cmd_build_indirect;
    vk::PFN_vkCmdCopyAccelerationStructureKHR          cmd_copy;
    vk::PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmd_write_properties;
    vk::PFN_vkGetAccelerationStructureDeviceAddressKHR get_device_address;
}

struct VkRayTracingPipelineDispatch {
    vk::PFN_vkCreateRayTracingPipelinesKHR         create_pipelines;
    vk::PFN_vkGetRayTracingShaderGroupHandlesKHR   get_shader_group_handles;
    vk::PFN_vkGetRayTracingShaderGroupStackSizeKHR get_shader_group_stack_size;
    vk::PFN_vkCmdSetRayTracingPipelineStackSizeKHR cmd_set_stack_size;
    vk::PFN_vkCmdTraceRaysKHR                      cmd_trace_rays;
    vk::PFN_vkCmdTraceRaysIndirectKHR              cmd_trace_rays_indirect;
    vk::PFN_vkCmdTraceRaysIndirect2KHR             cmd_trace_rays_indirect2;
}

struct VkMeshShaderDispatch {
    CmdDrawMeshTasksNativeFn              cmd_draw_mesh_tasks;
    CmdDrawMeshTasksIndirectNativeFn      cmd_draw_mesh_tasks_indirect;
    CmdDrawMeshTasksIndirectCountNativeFn cmd_draw_mesh_tasks_indirect_count;
}

struct VkDeviceDispatch {
    VkDeviceDebugDispatch        debug;
    VkDevicePresentationDispatch presentation;
    VkGeneratedWorkDispatch      generated_work;
    VkDynamicColorDispatch       dynamic_color;
    VkAccelerationStructureDispatch acceleration_structures;
    VkRayTracingPipelineDispatch    ray_tracing_pipelines;
    VkMeshShaderDispatch            mesh_shaders;
}

fn VkInstanceDispatch load_vk_instance_dispatch(
    vk::Instance instance,
    InstanceProcLoader loader,
    VkInstanceDispatchPlan plan,
) {
    VkInstanceDispatch dispatch;
    if (plan.debug) {
        dispatch.debug = {
            .create_debug_messenger = (vk::PFN_vkCreateDebugUtilsMessengerEXT)loader(
                instance,
                "vkCreateDebugUtilsMessengerEXT",
            ),
            .destroy_debug_messenger = (vk::PFN_vkDestroyDebugUtilsMessengerEXT)loader(
                instance,
                "vkDestroyDebugUtilsMessengerEXT",
            ),
        };
    }
    if (plan.surface) {
        dispatch.surface.destroy_surface = (vk::PFN_vkDestroySurfaceKHR)loader(
            instance,
            "vkDestroySurfaceKHR",
        );
        dispatch.surface.get_surface_support = (vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR)loader(
            instance,
            "vkGetPhysicalDeviceSurfaceSupportKHR",
        );
        dispatch.surface.get_surface_capabilities = (vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)loader(
            instance,
            "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
        );
        dispatch.surface.get_surface_formats = (vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)loader(
            instance,
            "vkGetPhysicalDeviceSurfaceFormatsKHR",
        );
        dispatch.surface.get_surface_present_modes = (vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)loader(
            instance,
            "vkGetPhysicalDeviceSurfacePresentModesKHR",
        );
    }
    if (plan.surface && plan.win32_surface) {
        dispatch.surface.create_win32_surface = (vk::PFN_vkCreateWin32SurfaceKHR)loader(
            instance,
            "vkCreateWin32SurfaceKHR",
        );
    }
    if (plan.surface && plan.wayland_surface) {
        dispatch.surface.create_wayland_surface = (vk::PFN_vkCreateWaylandSurfaceKHR)loader(
            instance,
            "vkCreateWaylandSurfaceKHR",
        );
    }
    if (plan.surface && plan.xlib_surface) {
        dispatch.surface.create_xlib_surface = (vk::PFN_vkCreateXlibSurfaceKHR)loader(
            instance,
            "vkCreateXlibSurfaceKHR",
        );
    }
    return dispatch;
}

fn VkDeviceDispatch load_vk_device_dispatch(
    vk::Device device,
    DeviceProcLoader loader,
    VkDeviceDispatchPlan plan,
) {
    VkDeviceDispatch dispatch;
    if (plan.debug) {
        dispatch.debug = {
            .set_object_name = (vk::PFN_vkSetDebugUtilsObjectNameEXT)loader(
                device,
                "vkSetDebugUtilsObjectNameEXT",
            ),
            .cmd_begin_label = (vk::PFN_vkCmdBeginDebugUtilsLabelEXT)loader(
                device,
                "vkCmdBeginDebugUtilsLabelEXT",
            ),
            .cmd_end_label = (vk::PFN_vkCmdEndDebugUtilsLabelEXT)loader(
                device,
                "vkCmdEndDebugUtilsLabelEXT",
            ),
        };
    }
    if (plan.presentation) {
        dispatch.presentation = {
            .create_swapchain = (vk::PFN_vkCreateSwapchainKHR)loader(
                device,
                "vkCreateSwapchainKHR",
            ),
            .destroy_swapchain = (vk::PFN_vkDestroySwapchainKHR)loader(
                device,
                "vkDestroySwapchainKHR",
            ),
            .get_swapchain_images = (vk::PFN_vkGetSwapchainImagesKHR)loader(
                device,
                "vkGetSwapchainImagesKHR",
            ),
            .acquire_next_image = (vk::PFN_vkAcquireNextImageKHR)loader(
                device,
                "vkAcquireNextImageKHR",
            ),
            .queue_present = (vk::PFN_vkQueuePresentKHR)loader(
                device,
                "vkQueuePresentKHR",
            ),
        };
    }
    if (plan.presentation && plan.hdr_metadata) {
        dispatch.presentation.set_hdr_metadata = (vk::PFN_vkSetHdrMetadataEXT)loader(
            device,
            "vkSetHdrMetadataEXT",
        );
    }
    if (plan.generated_work) {
        dispatch.generated_work = {
            .cmd_execute_generated_commands = (vk::PFN_vkCmdExecuteGeneratedCommandsEXT)loader(
                device,
                "vkCmdExecuteGeneratedCommandsEXT",
            ),
            .get_memory_requirements = (vk::PFN_vkGetGeneratedCommandsMemoryRequirementsEXT)loader(
                device,
                "vkGetGeneratedCommandsMemoryRequirementsEXT",
            ),
            .create_layout = (vk::PFN_vkCreateIndirectCommandsLayoutEXT)loader(
                device,
                "vkCreateIndirectCommandsLayoutEXT",
            ),
            .destroy_layout = (vk::PFN_vkDestroyIndirectCommandsLayoutEXT)loader(
                device,
                "vkDestroyIndirectCommandsLayoutEXT",
            ),
        };
    }
    if (plan.acceleration_structures) {
        dispatch.acceleration_structures = {
            .create_acceleration_structure =
                (vk::PFN_vkCreateAccelerationStructureKHR)loader(
                    device,
                    "vkCreateAccelerationStructureKHR",
                ),
            .destroy_acceleration_structure =
                (vk::PFN_vkDestroyAccelerationStructureKHR)loader(
                    device,
                    "vkDestroyAccelerationStructureKHR",
                ),
            .get_build_sizes =
                (vk::PFN_vkGetAccelerationStructureBuildSizesKHR)loader(
                    device,
                    "vkGetAccelerationStructureBuildSizesKHR",
                ),
            .cmd_build =
                (vk::PFN_vkCmdBuildAccelerationStructuresKHR)loader(
                    device,
                    "vkCmdBuildAccelerationStructuresKHR",
                ),
            .cmd_copy =
                (vk::PFN_vkCmdCopyAccelerationStructureKHR)loader(
                    device,
                    "vkCmdCopyAccelerationStructureKHR",
                ),
            .cmd_write_properties =
                (vk::PFN_vkCmdWriteAccelerationStructuresPropertiesKHR)loader(
                    device,
                    "vkCmdWriteAccelerationStructuresPropertiesKHR",
                ),
            .get_device_address =
                (vk::PFN_vkGetAccelerationStructureDeviceAddressKHR)loader(
                    device,
                    "vkGetAccelerationStructureDeviceAddressKHR",
                ),
        };
        if (plan.acceleration_structure_indirect_build) {
            dispatch.acceleration_structures.cmd_build_indirect =
                (vk::PFN_vkCmdBuildAccelerationStructuresIndirectKHR)loader(
                    device,
                    "vkCmdBuildAccelerationStructuresIndirectKHR",
                );
        }
    }
    if (plan.ray_tracing_pipelines) {
        dispatch.ray_tracing_pipelines = {
            .create_pipelines =
                (vk::PFN_vkCreateRayTracingPipelinesKHR)loader(
                    device,
                    "vkCreateRayTracingPipelinesKHR",
                ),
            .get_shader_group_handles =
                (vk::PFN_vkGetRayTracingShaderGroupHandlesKHR)loader(
                    device,
                    "vkGetRayTracingShaderGroupHandlesKHR",
                ),
            .get_shader_group_stack_size =
                (vk::PFN_vkGetRayTracingShaderGroupStackSizeKHR)loader(
                    device,
                    "vkGetRayTracingShaderGroupStackSizeKHR",
                ),
            .cmd_set_stack_size =
                (vk::PFN_vkCmdSetRayTracingPipelineStackSizeKHR)loader(
                    device,
                    "vkCmdSetRayTracingPipelineStackSizeKHR",
                ),
            .cmd_trace_rays = (vk::PFN_vkCmdTraceRaysKHR)loader(
                device,
                "vkCmdTraceRaysKHR",
            ),
            .cmd_trace_rays_indirect =
                (vk::PFN_vkCmdTraceRaysIndirectKHR)loader(
                    device,
                    "vkCmdTraceRaysIndirectKHR",
                ),
        };
        if (plan.ray_tracing_indirect2) {
            dispatch.ray_tracing_pipelines.cmd_trace_rays_indirect2 =
                (vk::PFN_vkCmdTraceRaysIndirect2KHR)loader(
                    device,
                    "vkCmdTraceRaysIndirect2KHR",
                );
        }
    }
    if (plan.mesh_shaders) {
        dispatch.mesh_shaders = {
            .cmd_draw_mesh_tasks = (CmdDrawMeshTasksNativeFn)loader(
                device,
                "vkCmdDrawMeshTasksEXT",
            ),
            .cmd_draw_mesh_tasks_indirect =
                (CmdDrawMeshTasksIndirectNativeFn)loader(
                    device,
                    "vkCmdDrawMeshTasksIndirectEXT",
                ),
            .cmd_draw_mesh_tasks_indirect_count =
                (CmdDrawMeshTasksIndirectCountNativeFn)loader(
                    device,
                    "vkCmdDrawMeshTasksIndirectCountEXT",
                ),
        };
    }
    dispatch.dynamic_color = {
        .set_blend_enable = (vk::PFN_vkCmdSetColorBlendEnableEXT)loader(
            device,
            "vkCmdSetColorBlendEnableEXT",
        ),
        .set_blend_equation = (vk::PFN_vkCmdSetColorBlendEquationEXT)loader(
            device,
            "vkCmdSetColorBlendEquationEXT",
        ),
        .set_write_mask = (vk::PFN_vkCmdSetColorWriteMaskEXT)loader(
            device,
            "vkCmdSetColorWriteMaskEXT",
        ),
    };
    return dispatch;
}

fn bool instance_dispatch_supports_debug_messenger(VkInstanceDispatch* dispatch) {
    return dispatch.debug.create_debug_messenger != null
        && dispatch.debug.destroy_debug_messenger != null;
}

fn bool device_dispatch_supports_labels(VkDeviceDispatch* dispatch) {
    return dispatch.debug.cmd_begin_label != null
        && dispatch.debug.cmd_end_label != null;
}

fn bool instance_dispatch_supports_presentation(VkInstanceDispatch* dispatch) {
    return dispatch.surface.get_surface_support != null
        && dispatch.surface.get_surface_capabilities != null
        && dispatch.surface.get_surface_formats != null
        && dispatch.surface.get_surface_present_modes != null;
}

fn bool device_dispatch_supports_presentation(VkDeviceDispatch* dispatch) {
    return dispatch.presentation.create_swapchain != null
        && dispatch.presentation.destroy_swapchain != null
        && dispatch.presentation.get_swapchain_images != null
        && dispatch.presentation.acquire_next_image != null
        && dispatch.presentation.queue_present != null;
}

fn bool device_dispatch_supports_generated_work(VkDeviceDispatch* dispatch) {
    return dispatch.generated_work.cmd_execute_generated_commands != null
        && dispatch.generated_work.get_memory_requirements != null
        && dispatch.generated_work.create_layout != null
        && dispatch.generated_work.destroy_layout != null;
}

fn bool device_dispatch_supports_acceleration_structures(VkDeviceDispatch* dispatch) {
    return dispatch.acceleration_structures.create_acceleration_structure != null
        && dispatch.acceleration_structures.destroy_acceleration_structure != null
        && dispatch.acceleration_structures.get_build_sizes != null
        && dispatch.acceleration_structures.cmd_build != null
        && dispatch.acceleration_structures.cmd_copy != null
        && dispatch.acceleration_structures.cmd_write_properties != null
        && dispatch.acceleration_structures.get_device_address != null;
}

fn bool device_dispatch_supports_indirect_acceleration_structure_builds(
    VkDeviceDispatch* dispatch,
) {
    return dispatch.acceleration_structures.cmd_build_indirect != null;
}

fn bool device_dispatch_supports_mesh_shaders(VkDeviceDispatch* dispatch) {
    return dispatch.mesh_shaders.cmd_draw_mesh_tasks != null
        && dispatch.mesh_shaders.cmd_draw_mesh_tasks_indirect != null
        && dispatch.mesh_shaders.cmd_draw_mesh_tasks_indirect_count != null;
}

fn bool device_dispatch_supports_ray_tracing_pipelines(
    VkDeviceDispatch* dispatch,
) {
    return dispatch.ray_tracing_pipelines.create_pipelines != null
        && dispatch.ray_tracing_pipelines.get_shader_group_handles != null
        && dispatch.ray_tracing_pipelines.get_shader_group_stack_size != null
        && dispatch.ray_tracing_pipelines.cmd_set_stack_size != null
        && dispatch.ray_tracing_pipelines.cmd_trace_rays != null;
}

fn bool device_dispatch_supports_indirect_ray_tracing(
    VkDeviceDispatch* dispatch,
) {
    return dispatch.ray_tracing_pipelines.cmd_trace_rays_indirect != null;
}

fn bool device_dispatch_supports_indirect2_ray_tracing(
    VkDeviceDispatch* dispatch,
) {
    return dispatch.ray_tracing_pipelines.cmd_trace_rays_indirect2 != null;
}

fn bool device_dispatch_supports_dynamic_color(VkDeviceDispatch* dispatch) {
    return dispatch.dynamic_color.set_blend_enable != null
        && dispatch.dynamic_color.set_blend_equation != null
        && dispatch.dynamic_color.set_write_mask != null;
}

<* Loader instance version, or 0 if unavailable. A real `vk` call, so it pulls
   libvulkan.so.1 into the link. *>
fn uint probe_vulkan_version() @private {
    uint version = 0;
    if (catch vk::try_enumerate_instance_version(&version)) return 0;
    return version;
}

<* CPU-only VMA virtual-block round-trip. A real `vma` call, so it pulls
   libVulkanMemoryAllocator.a and stdc++ into the link. *>
fn bool probe_vma_allocator() @private {
    vma::VirtualBlockCreateInfo info = { .size = 4096 };
    if (try block = vma::try_create_virtual_block(&info)) {
        defer block.destroy();
        return true;
    }
    return false;
}

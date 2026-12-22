module gpu::internal::vk @private;

import gpu @public;
import vk;
import std::core::mem;

alias InstanceExtensionQuery = fn bool(ZString name);

const ZString VALIDATION_LAYER      = "VK_LAYER_KHRONOS_validation";
const ZString DEBUG_UTILS_EXTENSION = "VK_EXT_debug_utils";
const ZString SURFACE_EXTENSION              = "VK_KHR_surface";
const ZString SURFACE_CAPABILITIES_EXTENSION = "VK_KHR_get_surface_capabilities2";
const ZString SURFACE_MAINTENANCE_EXTENSION  = "VK_EXT_surface_maintenance1";
const ZString SURFACE_MAINTENANCE_KHR_EXTENSION = "VK_KHR_surface_maintenance1";
const ZString SURFACE_COLOR_SPACE_EXTENSION  = "VK_EXT_swapchain_colorspace";
const ZString WAYLAND_SURFACE_EXTENSION = "VK_KHR_wayland_surface";
const ZString XLIB_SURFACE_EXTENSION    = "VK_KHR_xlib_surface";
const ZString WIN32_SURFACE_EXTENSION   = "VK_KHR_win32_surface";
const uint MAX_INSTANCE_EXTENSIONS = 9;

struct VkInstanceDesc {
    bool enable_validation;
    bool enable_debug_utils;
    bool enable_available_surfaces;
    ZString application_name;
    vk::DebugUtilsMessengerCreateInfoEXT* debug_messenger_info;
}

struct VkInstanceCapabilities {
    bool debug_utils;
    bool surface;
    bool surface_maintenance;
    bool surface_maintenance_khr;
    bool surface_color_space;
    bool win32_surface;
    bool wayland_surface;
    bool xlib_surface;
}

struct VkInstanceCreateResult {
    vk::Instance           instance;
    VkInstanceCapabilities capabilities;
}

fn bool instance_supports_extension(ZString name) @private {
    uint count = 0;
    if (catch vk::try_enumerate_instance_extension_properties(null, &count, null)) return false;
    if (count == 0) return false;

    @pool() {
        vk::ExtensionProperties[] properties =
            mem::talloc_array(vk::ExtensionProperties, (sz)count);
        if (catch vk::try_enumerate_instance_extension_properties(
            null,
            &count,
            properties.ptr,
        )) return false;
        for (uint i = 0; i < count; i++) {
            if (((ZString)&properties[i].extension_name[0]).str_view()
                == name.str_view()) return true;
        }
    };
    return false;
}

fn VkInstanceCapabilities resolve_instance_capabilities(
    VkInstanceDesc* desc,
    InstanceExtensionQuery supports,
) {
    VkInstanceCapabilities capabilities;
    if (desc == null || supports == null) return capabilities;

    capabilities.debug_utils = desc.enable_debug_utils
        && supports(DEBUG_UTILS_EXTENSION);
    capabilities.surface = desc.enable_available_surfaces
        && supports(SURFACE_EXTENSION);
    if (capabilities.surface) {
        bool surface_capabilities = supports(SURFACE_CAPABILITIES_EXTENSION);
        capabilities.surface_maintenance = surface_capabilities
            && supports(SURFACE_MAINTENANCE_EXTENSION);
        capabilities.surface_maintenance_khr = surface_capabilities
            && supports(SURFACE_MAINTENANCE_KHR_EXTENSION);
        capabilities.surface_color_space =
            supports(SURFACE_COLOR_SPACE_EXTENSION);
        capabilities.wayland_surface =
            supports(WAYLAND_SURFACE_EXTENSION);
        capabilities.xlib_surface =
            supports(XLIB_SURFACE_EXTENSION);
        capabilities.win32_surface =
            supports(WIN32_SURFACE_EXTENSION);
    }
    return capabilities;
}

fn bool should_create_debug_messenger(
    VkInstanceCapabilities capabilities,
    bool requested,
) => requested && capabilities.debug_utils;

fn bool should_report_debug_messenger_unavailable(
    VkInstanceCapabilities capabilities,
    bool requested,
) => requested && !capabilities.debug_utils;

<* Open the Vulkan loader before anything calls into Vulkan.
   @return? gpu::BACKEND_LOADER_MISSING, gpu::UNSUPPORTED_BACKEND *>
fn void? load_vulkan_loader() {
    if (catch failure = vk::load_loader()) return map_loader_fault(failure)~;
}

<* A missing loader has its own fault; one lacking a Vulkan 1.3 core command
   cannot run the backend at all. *>
fn fault map_loader_fault(fault failure) {
    if (failure == vk::LOADER_NOT_FOUND) return gpu::BACKEND_LOADER_MISSING;
    return gpu::UNSUPPORTED_BACKEND;
}

<* Create one Vulkan 1.3 discovery instance from backend-owned configuration. *>
fn VkInstanceCreateResult? create_vk_instance(VkInstanceDesc* desc) {
    VkInstanceCreateResult result;
    VkInstanceCapabilities capabilities =
        resolve_instance_capabilities(desc, &instance_supports_extension);
    @pool() {
        vk::ApplicationInfo app = vk::application_info()
            .set_application_name(
                desc.application_name == null
                    ? (char*)"gpu.c3l"
                    : (char*)desc.application_name,
            )
            .set_api_version(API_VERSION_1_3);
        vk::InstanceCreateInfo create_info =
            vk::instance_create_info().set_application_info(&app);

        ZString[1] layers = { VALIDATION_LAYER };
        ZString[MAX_INSTANCE_EXTENSIONS] extensions;
        uint extension_count = 0;
        if (desc.enable_validation) {
            create_info = create_info.set_enabled_layer_names(layers[..]);
            if (capabilities.debug_utils && desc.debug_messenger_info != null) {
                create_info = create_info.set_next(desc.debug_messenger_info);
            }
        }
        if (capabilities.debug_utils) {
            extensions[extension_count++] = DEBUG_UTILS_EXTENSION;
        }
        if (capabilities.surface) {
            extensions[extension_count++] = SURFACE_EXTENSION;
            if (capabilities.surface_maintenance || capabilities.surface_maintenance_khr) {
                extensions[extension_count++] = SURFACE_CAPABILITIES_EXTENSION;
            }
            if (capabilities.surface_maintenance) {
                extensions[extension_count++] = SURFACE_MAINTENANCE_EXTENSION;
            }
            if (capabilities.surface_maintenance_khr) {
                extensions[extension_count++] = SURFACE_MAINTENANCE_KHR_EXTENSION;
            }
            if (capabilities.surface_color_space) {
                extensions[extension_count++] = SURFACE_COLOR_SPACE_EXTENSION;
            }
            if (capabilities.wayland_surface) {
                extensions[extension_count++] = WAYLAND_SURFACE_EXTENSION;
            }
            if (capabilities.xlib_surface) {
                extensions[extension_count++] = XLIB_SURFACE_EXTENSION;
            }
            if (capabilities.win32_surface) {
                extensions[extension_count++] = WIN32_SURFACE_EXTENSION;
            }
        }
        if (extension_count > 0) {
            create_info =
                create_info.set_enabled_extension_names(extensions[:extension_count]);
        }

        check_backend_create_result(
            vk::create_instance(&create_info, null, &result.instance),
        )!;
    };
    result.capabilities = capabilities;
    return result;
}

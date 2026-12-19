module gpu::internal::vk @private;

import gpu::internal @public;
import gpu @public;
import vk;
import std::core::mem;

const uint API_VERSION_1_2 @private = (1u << 22) | (2u << 12);

struct ShaderHeapSupport {
    bool               indexing;
    IndexingHeapLimits limits;
}

struct VkAdapterState {
    vk::PhysicalDevice                 physical_device;
    vk::PhysicalDeviceProperties       properties;
    vk::PhysicalDeviceDriverProperties driver_properties;
    ShaderHeapSupport                  shader_heap;
    RayTracingCandidateSupport         ray_tracing;
    gpu::MeshShaderCaps                mesh_shaders;
    bool                               device_baseline_supported;
    gpu::AdapterInfo                   info;
    gpu::AdapterDiagnostics            diagnostics;
}

fn gpu::AdapterClass adapter_class(vk::PhysicalDeviceType device_type) {
    switch (device_type) {
        case vk::PhysicalDeviceType.INTEGRATED_GPU: return gpu::AdapterClass.INTEGRATED;
        case vk::PhysicalDeviceType.DISCRETE_GPU:   return gpu::AdapterClass.DISCRETE;
        case vk::PhysicalDeviceType.VIRTUAL_GPU:    return gpu::AdapterClass.VIRTUAL;
        case vk::PhysicalDeviceType.CPU:            return gpu::AdapterClass.SOFTWARE;
        default:                                    return gpu::AdapterClass.OTHER;
    }
}

fn gpu::BackendVersion backend_version(uint version) {
    return {
        .major = (version >> 22) & 0x7Fu,
        .minor = (version >> 12) & 0x3FFu,
        .patch = version & 0xFFFu,
    };
}

fn gpu::AdapterMemoryInfo query_adapter_memory(vk::PhysicalDevice physical_device) {
    vk::PhysicalDeviceMemoryProperties properties;
    vk::get_physical_device_memory_properties(physical_device, &properties);
    uint host_visible = (uint)vk::MemoryPropertyFlagBits.HOST_VISIBLE_BIT;
    uint device_local = (uint)vk::MemoryPropertyFlagBits.DEVICE_LOCAL_BIT;
    bool[vk::MAX_MEMORY_HEAPS] host_visible_heaps;
    bool[vk::MAX_MEMORY_HEAPS] device_local_host_visible_heaps;
    for (uint i = 0; i < properties.memory_type_count; i++) {
        vk::MemoryType* memory_type = &properties.memory_types[i];
        uint flags = (uint)memory_type.property_flags;
        if ((flags & host_visible) == 0) continue;
        host_visible_heaps[memory_type.heap_index] = true;
        if ((flags & device_local) != 0) {
            device_local_host_visible_heaps[memory_type.heap_index] = true;
        }
    }

    gpu::AdapterMemoryInfo info;
    for (uint i = 0; i < properties.memory_heap_count; i++) {
        vk::MemoryHeap* heap = &properties.memory_heaps[i];
        if (((uint)heap.flags & (uint)vk::MemoryHeapFlagBits.DEVICE_LOCAL_BIT) != 0) {
            info.device_local_bytes += heap.size;
        }
        if (host_visible_heaps[i]) info.host_visible_bytes += heap.size;
        if (device_local_host_visible_heaps[i]) {
            info.device_local_host_visible_bytes += heap.size;
        }
    }
    return info;
}

fn gpu::AdapterQueueInfo query_adapter_queues(vk::PhysicalDevice physical_device) {
    uint count = 0;
    vk::get_physical_device_queue_family_properties(physical_device, &count, null);
    gpu::AdapterQueueInfo info;
    if (count == 0) return info;

    @pool() {
        vk::QueueFamilyProperties[] families =
            mem::talloc_array(vk::QueueFamilyProperties, (sz)count);
        vk::get_physical_device_queue_family_properties(
            physical_device,
            &count,
            families.ptr,
        );
        foreach (&family : families[:count]) {
            if (family.queue_count == 0) continue;
            uint flags = (uint)family.queue_flags;
            if ((flags & (uint)vk::QueueFlagBits.GRAPHICS_BIT) != 0) {
                info.available.graphics = true;
            }
            if ((flags & (uint)vk::QueueFlagBits.COMPUTE_BIT) != 0) {
                info.available.compute = true;
            }
            if ((flags & ((uint)vk::QueueFlagBits.GRAPHICS_BIT
                    | (uint)vk::QueueFlagBits.COMPUTE_BIT
                    | (uint)vk::QueueFlagBits.TRANSFER_BIT)) != 0) {
                info.available.transfer = true;
            }
        }
    };
    return info;
}

fn bool device_baseline_supported(
    vk::PhysicalDevice physical_device,
    RuntimeConfig* config,
    ShaderHeapSupport* shader_heap,
) {
    if (config == null || shader_heap == null) return false;
    return candidate_satisfies(
        candidate:   physical_device,
        config:      config,
        shader_heap: shader_heap,
    );
}

fn ShaderHeapSupport query_shader_heap_support(
    vk::PhysicalDevice physical_device,
) {
    vk::PhysicalDeviceVulkan12Features features12 =
        vk::physical_device_vulkan12features();
    vk::PhysicalDeviceFeatures2 features2 =
        vk::physical_device_features2().set_next(&features12);
    vk::get_physical_device_features2(physical_device, &features2);
    return {
        .indexing = heap_indexing_supported(
            &features2.features,
            &features12,
        ),
        .limits = query_indexing_heap_limits(physical_device),
    };
}

fn void initialize_adapter(
    VkAdapterState* adapter,
    vk::PhysicalDevice physical_device,
    RuntimeConfig* config,
) {
    adapter.physical_device = physical_device;
    vk::get_physical_device_properties(physical_device, &adapter.properties);
    if (adapter.properties.api_version >= API_VERSION_1_3) {
        adapter.shader_heap = query_shader_heap_support(physical_device);
    } else {
        adapter.shader_heap = {};
    }
    adapter.device_baseline_supported = device_baseline_supported(
        physical_device,
        config,
        &adapter.shader_heap,
    );
    adapter.ray_tracing = query_ray_tracing_candidate_support(physical_device);
    adapter.mesh_shaders = query_mesh_shader_caps(physical_device);

    vk::PhysicalDeviceMaintenance4Properties buffer_limits = vk::physical_device_maintenance4properties();
    bool has_driver_properties = adapter.properties.api_version >= API_VERSION_1_2
        || device_supports_extension(physical_device, "VK_KHR_driver_properties");
    if (has_driver_properties) {
        adapter.driver_properties = vk::physical_device_driver_properties();
        void* chain = &adapter.driver_properties;
        if (adapter.properties.api_version >= API_VERSION_1_3) {
            buffer_limits = buffer_limits.set_next(chain);
            chain = &buffer_limits;
        }

        vk::PhysicalDeviceProperties2 properties = vk::physical_device_properties2().set_next(chain);
        vk::get_physical_device_properties2(physical_device, &properties);
        adapter.properties = properties.properties;
    }

    vk::PhysicalDeviceLimits* limits = &adapter.properties.limits;
    adapter.info = {
        .name             = ((ZString)&adapter.properties.device_name[0]).str_view(),
        .vendor_id        = adapter.properties.vendor_id,
        .device_id        = adapter.properties.device_id,
        .device_class     = adapter_class(adapter.properties.device_type),
        .memory           = query_adapter_memory(physical_device),
        .queues           = query_adapter_queues(physical_device),
        .limits           = {
            .max_texture_dimension_2d  = limits.max_image_dimension2d,
            .max_texture_dimension_3d  = limits.max_image_dimension3d,
            .max_texture_array_layers  = limits.max_image_array_layers,
            .max_color_attachments     = limits.max_color_attachments < gpu::MAX_COLOR_ATTACHMENTS
                ? limits.max_color_attachments : gpu::MAX_COLOR_ATTACHMENTS,
            .max_push_constant_size    = limits.max_push_constants_size,
            .max_compute_work_group_count = {
                limits.max_compute_work_group_count[0],
                limits.max_compute_work_group_count[1],
                limits.max_compute_work_group_count[2],
            },
            .max_compute_work_group_size = {
                limits.max_compute_work_group_size[0],
                limits.max_compute_work_group_size[1],
                limits.max_compute_work_group_size[2],
            },
            .max_compute_work_group_invocations = limits.max_compute_work_group_invocations,
            .max_compute_shared_memory_size     = limits.max_compute_shared_memory_size,
            .non_coherent_atom_size             = (usz)limits.non_coherent_atom_size,
            .max_draw_indirect_count           = limits.max_draw_indirect_count,
            .max_buffer_size                   = buffer_limits.max_buffer_size,
        },
    };
    adapter.diagnostics = {
        .backend_name    = "Vulkan",
        .backend_version = backend_version(adapter.properties.api_version),
        .driver_name     = has_driver_properties
            ? ((ZString)&adapter.driver_properties.driver_name[0]).str_view()
            : "unknown",
        .driver_info     = has_driver_properties
            ? ((ZString)&adapter.driver_properties.driver_info[0]).str_view()
            : "",
        .driver_version  = adapter.properties.driver_version,
    };
}

fn bool vk_adapter_supports_device_baseline(
    VkRuntimeState* state,
    uint adapter_index,
) {
    assert(
        state != null && adapter_index < state.adapters.len,
        "adapter index must be inside the runtime adapter list"
    );
    return state.adapters[adapter_index].device_baseline_supported;
}

fn bool vk_adapter_supports_ray_queries(
    VkRuntimeState* state,
    uint adapter_index,
) {
    assert(
        state != null && adapter_index < state.adapters.len,
        "adapter index must be inside the runtime adapter list"
    );
    return ray_query_candidate_supported(
        &state.adapters[adapter_index].ray_tracing,
    );
}

fn bool vk_adapter_supports_ray_tracing_pipelines(
    VkRuntimeState* state,
    uint adapter_index,
) {
    assert(
        state != null && adapter_index < state.adapters.len,
        "adapter index must be inside the runtime adapter list"
    );
    return ray_tracing_pipeline_candidate_supported(
        &state.adapters[adapter_index].ray_tracing,
    );
}

fn bool vk_adapter_supports_mesh_shaders(
    VkRuntimeState* state,
    uint adapter_index,
) {
    assert(
        state != null && adapter_index < state.adapters.len,
        "adapter index must be inside the runtime adapter list"
    );
    return state.adapters[adapter_index].mesh_shaders.enabled;
}

fn bool vk_adapter_supports_ray_query_heap(
    VkRuntimeState* state,
    uint adapter_index,
    uint heap_capacity,
) {
    assert(
        state != null && adapter_index < state.adapters.len,
        "adapter index must be inside the runtime adapter list"
    );
    RayTracingCandidateSupport* support =
        &state.adapters[adapter_index].ray_tracing;
    uint texture_capacity = resolve_descriptor_capacity(
        state.config.texture_heap_capacity,
        gpu::DEFAULT_TEXTURE_HEAP_CAPACITY,
    );
    uint sampler_capacity = resolve_descriptor_capacity(
        state.config.sampler_heap_capacity,
        gpu::DEFAULT_SAMPLER_HEAP_CAPACITY,
    );
    return acceleration_structure_descriptor_heap_fits_limits(
        heap_capacity,
        texture_capacity,
        sampler_capacity,
        support,
    );
}

fn void? enumerate_vk_adapters(VkRuntimeState* state) {
    uint count = 0;
    check_physical_device_enumeration_result(
        vk::enumerate_physical_devices(state.instance, &count, null),
    )!;
    if (count == 0) return;
    if (count > gpu::internal::MAX_ADAPTERS_PER_RUNTIME) return gpu::SLOT_TABLE_FULL~;

    vk::PhysicalDevice[] physical_devices =
        mem::new_array(vk::PhysicalDevice, (usz)count);
    defer mem::free(physical_devices.ptr);
    check_physical_device_enumeration_result(
        vk::enumerate_physical_devices(
            state.instance,
            &count,
            physical_devices.ptr,
        ),
    )!;

    state.adapters = mem::new_array(VkAdapterState, (usz)count);
    foreach (i, physical_device : physical_devices[:count]) {
        initialize_adapter(
            &state.adapters[i],
            physical_device,
            &state.config,
        );
    }
}

fn gpu::AdapterInfo vk_get_adapter_info(VkRuntimeState* state, uint index) {
    if (state == null || index >= state.adapters.len) abort("gpu: corrupt Adapter");
    return state.adapters[index].info;
}

fn gpu::AdapterDiagnostics vk_get_adapter_diagnostics(
    VkRuntimeState* state,
    uint index,
) {
    if (state == null || index >= state.adapters.len) abort("gpu: corrupt Adapter");
    return state.adapters[index].diagnostics;
}

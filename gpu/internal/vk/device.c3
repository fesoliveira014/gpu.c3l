module gpu::internal::vk @private;

import gpu::internal @public;
import gpu @public;
import vk;
import vma;
import std::core::mem;
import std::core::env;
import std::atomic;
import std::atomic::types;
import std::thread;
import std::io;

// Disambiguates from vma::Allocator: std::core::mem's host-memory interface.
alias HostAllocator = std::core::mem::alloc::Allocator;
alias DeviceExtensionQueryFn = fn bool?(vk::PhysicalDevice physical_device, ZString extension);
alias SemaphoreCounterQueryFn @private = fn vk::Result (
    vk::Device,
    vk::Semaphore,
    ulong*,
);
alias DeviceCreateFn = fn vk::Result (
    void* user_data,
    vk::PhysicalDevice physical_device,
    vk::DeviceCreateInfo* create_info,
    vk::Device* device,
);
alias DeviceDispatchLoadFn = fn VkDeviceDispatch (
    void* user_data,
    vk::Device device,
    VkDeviceDispatchPlan plan,
);

const ZString SWAPCHAIN_EXTENSION             = "VK_KHR_swapchain";
const ZString SWAPCHAIN_MAINTENANCE_EXTENSION = "VK_EXT_swapchain_maintenance1";
const ZString SWAPCHAIN_MAINTENANCE_KHR_EXTENSION = "VK_KHR_swapchain_maintenance1";
const ZString HDR_METADATA_EXTENSION          = "VK_EXT_hdr_metadata";
const ZString DYNAMIC_STATE_3_EXTENSION       = "VK_EXT_extended_dynamic_state3";
const ZString GENERATED_WORK_EXTENSION        = "VK_EXT_device_generated_commands";
const ZString GENERATED_WORK_USAGE_EXTENSION = "VK_KHR_maintenance5";
const ZString ACCELERATION_STRUCTURE_EXTENSION =
    "VK_KHR_acceleration_structure";
const ZString RAY_QUERY_EXTENSION = "VK_KHR_ray_query";
const ZString MESH_SHADER_EXTENSION = "VK_EXT_mesh_shader";
const ZString UNIFIED_IMAGE_LAYOUTS_EXTENSION = "VK_KHR_unified_image_layouts";
const ZString RAY_TRACING_PIPELINE_EXTENSION =
    "VK_KHR_ray_tracing_pipeline";
const ZString RAY_TRACING_MAINTENANCE1_EXTENSION =
    "VK_KHR_ray_tracing_maintenance1";
const ZString DEFERRED_HOST_OPERATIONS_EXTENSION =
    "VK_KHR_deferred_host_operations";
const uint GENERATED_WORK_TOKEN_COUNT  = 2;
const uint GENERATED_WORK_TOKEN_OFFSET = 16;
const uint GENERATED_WORK_RECORD_SIZE  = 40;
// The VkSubgroupFeatureFlagBits and VkShaderStageFlagBits bits that
// gpu::SubgroupOperations and gpu::ShaderStages name.
const uint SUBGROUP_OPERATIONS_REPORTED = 0xFF;
const uint SHADER_STAGES_REPORTED       = 0x3FF1;

enum DeviceCreationCheckpoint : uint {
    NONE,
    LOGICAL_DEVICE,
    ALLOCATOR,
    COMMAND_STORAGE,
    DESCRIPTOR_HEAP,
    ACCELERATION_STRUCTURE_STATE,
    PIPELINE_SHARED,
    BEFORE_PUBLICATION,
}

struct DeviceCreationProbe {
    DeviceCreationCheckpoint fail_at;
    DeviceCreationCheckpoint reached;
    uint                     rollback_count;
}

struct DeviceCreationOps {
    void*                user_data;
    DeviceCreateFn       create;
    DeviceDispatchLoadFn load_dispatch;
}

struct VkPresentationState {
    bool           enabled;
    uint           family;
    uint           queue_index;
    vk::Queue      queue;
    Mutex          queue_mutex;
    SwapchainTable swapchains;
    // Null without swapchain maintenance; only present_with_fence tells the two apart.
    ZString        maintenance_extension;
}

struct VkShaderHeapState {
    uint                texture_capacity;
    uint                sampler_capacity;
    DescriptorHeapState descriptors;
}

struct VkDeviceState @public {
    gpu::Device                 owner;
    ulong                       resource_owner;
    vk::Instance               instance;
    VkInstanceDispatch         instance_dispatch;
    vk::PhysicalDevice         physical_device;
    vk::Device                 device;
    VkDeviceDispatch           device_dispatch;
    gpu::QueueRoles            selected_queue_roles;
    vma::Allocator             allocator;
    uint                       graphics_family;
    uint                       graphics_queue_index;
    uint                       compute_family;
    uint                       compute_queue_index;
    uint                       transfer_family;
    uint                       transfer_queue_index;
    QueueFamilies              queues;
    vk::Queue                  graphics_queue;
    vk::Queue                  compute_queue;
    vk::Queue                  transfer_queue;
    QueueCompletionState[]     queue_completions;
    uint                       graphics_completion_id;
    uint                       compute_completion_id;
    uint                       transfer_completion_id;
    gpu::DeviceCaps            caps;
    ulong                      max_timeline_semaphore_value_difference;
    bool                       debug_names;
    gpu::DebugMessageCallback  debug_callback;
    void*                      debug_user_data;
    bool                       memory_budget_enabled;
    bool                       hdr_metadata_enabled;
    bool                       device_heap_known;
    uint                       device_heap;
    bool                       draw_indirect_count;
    bool                       scalar_block_layout;
    bool                       int64_buffer_atomics;
    bool                       int64_shared_atomics;
    GeneratedWorkSupport       generated_work;
    RayTracingCandidateSupport ray_tracing_support;
    bool                       acceleration_structures_enabled;
    bool                       ray_queries_enabled;
    bool                       ray_tracing_pipelines_enabled;
    bool                       mesh_shaders_enabled;
    bool                       task_shaders_enabled;
    gpu::MeshShaderCaps        mesh_shader_caps;
    vk::PipelineLayout         mesh_layout;
    vk::ShaderStageFlags       mesh_push_stages;
    bool                       unified_layouts;
    bool                       unified_layouts_extension;
    bool                       line_and_point_topology;
    bool                       storage_read_without_format;
    // Clear color targets in two halves; see misses_clears.
    bool                       clears_in_halves;
    // Leaf lock: nothing else is taken while it is held.
    Mutex                      pending_init_mutex;
    PendingTextureInits        pending_inits;
    // Unified mode: held from taking pending initializations through
    // submitting or restoring them; see take_pending_texture_inits.
    Mutex                      init_submit_mutex;
    uint                       acceleration_structure_heap_capacity;
    VkAccelerationStructureDispatch* acceleration_structure_operations;
    VkRayTracingPipelineDispatch*    ray_tracing_pipeline_operations;
    float                      max_sampler_anisotropy;
    AllocationTable            allocations;
    TimestampPoolTable         timestamp_pools;
    AccelerationStructureTable acceleration_structures;
    // One compacted-size query per slot of `acceleration_structures`, made with
    // the first cmd_write_compacted_size.
    vk::QueryPool              compacted_size_queries;
    Mutex                      resource_mutex;
    Mutex                      texture_view_cache_mutex;
    Mutex                      command_mutex;
    ulong                      next_submit_visit_epoch;
    bool                       compute_queue_distinct;
    CommandAllocatorTable      command_allocators;
    CommandTable               commands;
    PipelineTable              pipelines;
    ShaderStore                shader_store;
    PipelineCacheTable         pipeline_cache;
    vk::PipelineLayout         graphics_layout;
    vk::PipelineLayout         compute_layout;
    vk::PipelineLayout         ray_tracing_layout;
    vk::DescriptorSetLayout    shader_pipeline_set_layout;
    vk::IndirectCommandsLayoutEXT generated_draw_layout;
    vk::IndirectCommandsLayoutEXT generated_indexed_draw_layout;
    vk::IndirectCommandsLayoutEXT generated_dispatch_layout;
    vk::PipelineCache          driver_cache;
    TextureTable               textures;
    AttachmentViewTable        attachment_views;
    SamplerTable               samplers;
    VkPresentationState        presentation;
    VkShaderHeapState          shader_heap;
    HostAllocator              host_allocator;
}

struct GeneratedWorkSupport {
    bool enabled;
    uint max_count;
}

struct CapsInputs {
    bool                     presentation_enabled;
    bool                     async_compute;
    bool                     line_polygon_mode;
    bool                     clip_distance;
    bool                     sample_rate_shading;
    bool                     line_and_point_topology;
    uint                     texture_capacity;
    uint                     sampler_capacity;
    GeneratedWorkSupport     generated_work;
    SparseTextureFeaturePlan sparse_textures;
    gpu::QueueRoles           sparse_binding_queues;
    bool                      acceleration_structures_enabled;
    bool                      ray_queries_enabled;
    bool                      ray_tracing_pipelines_enabled;
    gpu::MeshShaderCaps       mesh_shaders;
    bool                      unified_layouts;
    bool                      unified_layouts_extension;
    uint                      acceleration_structure_heap_capacity;
    RayTracingCandidateSupport ray_tracing_support;
}

struct RayTracingCandidateSupport {
    bool  acceleration_structure_extension;
    bool  ray_query_extension;
    bool  ray_tracing_pipeline_extension;
    bool  ray_tracing_maintenance1_extension;
    bool  deferred_host_operations_extension;
    bool  acceleration_structure;
    bool  acceleration_structure_indirect_build;
    bool  ray_query;
    bool  ray_tracing_pipeline;
    bool  ray_tracing_pipeline_trace_rays_indirect;
    bool  ray_tracing_pipeline_trace_rays_indirect2;
    bool  descriptor_update_after_bind;
    bool  buffer_device_address;
    bool  runtime_descriptor_array;
    bool  descriptor_partially_bound;
    bool  descriptor_update_unused_while_pending;
    bool  spirv_1_4;
    bool  acceleration_structure_required_commands;
    bool  ray_tracing_pipeline_required_commands;
    bool  triangle_vertex_format;
    ulong max_geometry_count;
    ulong max_primitive_count;
    ulong max_instance_count;
    uint  max_descriptor_count;
    uint  max_per_stage_descriptor_count;
    uint  max_per_stage_resources;
    uint  max_all_pools_descriptors;
    uint  scratch_alignment;
    uint  max_ray_recursion_depth;
    uint  max_ray_dispatch_invocation_count;
    gpu::Vec3u max_ray_dispatch_dimensions;
    uint  shader_group_handle_size;
    uint  shader_group_handle_alignment;
    uint  shader_group_base_alignment;
    uint  max_shader_group_stride;
    uint  max_ray_hit_attribute_size;
}

fn bool acceleration_structure_candidate_supported(
    RayTracingCandidateSupport* support,
) {
    return support != null
        && support.acceleration_structure_extension
        && support.deferred_host_operations_extension
        && support.acceleration_structure
        && support.descriptor_update_after_bind
        && support.buffer_device_address
        && support.runtime_descriptor_array
        && support.descriptor_partially_bound
        && support.descriptor_update_unused_while_pending
        && support.spirv_1_4
        && support.acceleration_structure_required_commands
        && support.triangle_vertex_format
        && support.max_geometry_count > 0
        && support.max_primitive_count > 0
        && support.max_instance_count > 0
        && support.max_descriptor_count > 0
        && support.max_per_stage_descriptor_count > 0
        && support.max_per_stage_resources > 0
        && support.max_all_pools_descriptors > 0
        && support.scratch_alignment > 0;
}

fn bool ray_query_candidate_supported(RayTracingCandidateSupport* support) {
    return acceleration_structure_candidate_supported(support)
        && support.ray_query_extension
        && support.ray_query;
}

fn bool ray_tracing_pipeline_candidate_supported(
    RayTracingCandidateSupport* support,
) {
    return acceleration_structure_candidate_supported(support)
        && support.ray_tracing_pipeline_extension
        && support.ray_tracing_pipeline
        && support.ray_tracing_pipeline_required_commands
        && support.max_ray_recursion_depth > 0
        && support.max_ray_dispatch_invocation_count > 0
        && support.max_ray_dispatch_dimensions.x > 0
        && support.max_ray_dispatch_dimensions.y > 0
        && support.max_ray_dispatch_dimensions.z > 0
        && support.shader_group_handle_size > 0
        && support.shader_group_handle_alignment > 0
        && support.shader_group_base_alignment > 0
        && support.max_shader_group_stride > 0
        && support.max_ray_hit_attribute_size > 0;
}

fn bool ray_tracing_indirect2_candidate_supported(
    RayTracingCandidateSupport* support,
) {
    return support != null
        && support.ray_tracing_maintenance1_extension
        && support.ray_tracing_pipeline_trace_rays_indirect2;
}

fn bool acceleration_structure_descriptor_heap_fits_limits(
    uint heap_capacity,
    uint texture_capacity,
    uint sampler_capacity,
    RayTracingCandidateSupport* support,
) {
    if (!acceleration_structure_candidate_supported(support)) return false;
    HeapDescriptorTotals totals = descriptor_heap_totals(
        texture_capacity,
        sampler_capacity,
    );
    return heap_capacity > 0
        && heap_capacity <= support.max_descriptor_count
        && heap_capacity <= support.max_per_stage_descriptor_count
        && totals.per_stage_resources + (ulong)heap_capacity
            <= (ulong)support.max_per_stage_resources
        && totals.all_pools_descriptors + (ulong)heap_capacity
            <= (ulong)support.max_all_pools_descriptors;
}

fn uint narrow_ray_query_limit(ulong value) =>
    value > (ulong)uint::max ? uint::max : (uint)value;

fn gpu::AccelerationStructureCaps normalize_acceleration_structure_caps(
    bool enabled,
    uint heap_capacity,
    uint texture_capacity,
    uint sampler_capacity,
    RayTracingCandidateSupport* support,
) {
    if (!enabled || !acceleration_structure_descriptor_heap_fits_limits(
        heap_capacity,
        texture_capacity,
        sampler_capacity,
        support,
    )) return {};
    return {
        .enabled = true,
        .indirect_build = support.acceleration_structure_indirect_build,
        .heap_capacity = heap_capacity,
        .max_geometry_count = narrow_ray_query_limit(
            support.max_geometry_count,
        ),
        .max_primitive_count = narrow_ray_query_limit(
            support.max_primitive_count,
        ),
        .max_instance_count = narrow_ray_query_limit(
            support.max_instance_count,
        ),
        .scratch_alignment = (usz)support.scratch_alignment,
    };
}

fn gpu::RayTracingPipelineCaps normalize_ray_tracing_pipeline_caps(
    bool enabled,
    RayTracingCandidateSupport* support,
) {
    if (!enabled || !ray_tracing_pipeline_candidate_supported(support)) {
        return {};
    }
    return {
        .enabled                           = true,
        .indirect_dispatch                 =
            support.ray_tracing_pipeline_trace_rays_indirect,
        .indirect2_dispatch                =
            ray_tracing_indirect2_candidate_supported(support),
        .max_recursion_depth               = support.max_ray_recursion_depth,
        .max_ray_dispatch_invocation_count =
            support.max_ray_dispatch_invocation_count,
        .max_ray_dispatch_dimensions       =
            support.max_ray_dispatch_dimensions,
        .shader_group_handle_size          = support.shader_group_handle_size,
        .shader_group_handle_alignment     =
            support.shader_group_handle_alignment,
        .shader_group_base_alignment       =
            support.shader_group_base_alignment,
        .max_shader_group_stride           = support.max_shader_group_stride,
        .max_hit_attribute_size            =
            support.max_ray_hit_attribute_size,
    };
}

fn uint ray_dispatch_dimension_limit(uint group_count, uint group_size) {
    ulong limit = (ulong)group_count * group_size;
    return limit > uint::max ? uint::max : (uint)limit;
}

<* Mesh shading caps of a physical device; `enabled` is false without the
   extension or its mesh feature. *>
fn gpu::MeshShaderCaps query_mesh_shader_caps(vk::PhysicalDevice physical_device) {
    if (!device_supports_extension(physical_device, MESH_SHADER_EXTENSION)) return {};
    vk::PhysicalDeviceMeshShaderFeaturesEXT features =
        vk::physical_device_mesh_shader_features_ext();
    vk::PhysicalDeviceFeatures2 features2 =
        vk::physical_device_features2().set_next(&features);
    vk::get_physical_device_features2(physical_device, &features2);
    if (features.mesh_shader == 0) return {};
    vk::PhysicalDeviceMeshShaderPropertiesEXT properties =
        vk::physical_device_mesh_shader_properties_ext();
    vk::PhysicalDeviceProperties2 properties2 =
        vk::physical_device_properties2().set_next(&properties);
    vk::get_physical_device_properties2(physical_device, &properties2);
    return {
        .enabled      = true,
        .task_shaders = features.task_shader != 0,
        .max_task_work_group_count = {
            properties.max_task_work_group_count[0],
            properties.max_task_work_group_count[1],
            properties.max_task_work_group_count[2],
        },
        .max_mesh_work_group_count = {
            properties.max_mesh_work_group_count[0],
            properties.max_mesh_work_group_count[1],
            properties.max_mesh_work_group_count[2],
        },
        .max_task_work_group_total_count = properties.max_task_work_group_total_count,
        .max_mesh_work_group_total_count = properties.max_mesh_work_group_total_count,
        .max_mesh_output_vertices   = properties.max_mesh_output_vertices,
        .max_mesh_output_primitives = properties.max_mesh_output_primitives,
    };
}

fn RayTracingCandidateSupport query_ray_tracing_candidate_support(
    vk::PhysicalDevice physical_device,
) @private {
    vk::PhysicalDeviceAccelerationStructureFeaturesKHR acceleration_features =
        vk::physical_device_acceleration_structure_features_khr();
    vk::PhysicalDeviceRayQueryFeaturesKHR ray_query_features =
        vk::physical_device_ray_query_features_khr()
            .set_next(&acceleration_features);
    vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR maintenance1_features =
        vk::physical_device_ray_tracing_maintenance1features_khr()
            .set_next(&ray_query_features);
    vk::PhysicalDeviceRayTracingPipelineFeaturesKHR ray_pipeline_features =
        vk::physical_device_ray_tracing_pipeline_features_khr()
            .set_next(&maintenance1_features);
    vk::PhysicalDeviceVulkan12Features features12 =
        vk::physical_device_vulkan12features().set_next(&ray_pipeline_features);
    vk::PhysicalDeviceFeatures2 features2 =
        vk::physical_device_features2().set_next(&features12);
    vk::get_physical_device_features2(physical_device, &features2);

    vk::PhysicalDeviceAccelerationStructurePropertiesKHR properties =
        vk::physical_device_acceleration_structure_properties_khr();
    vk::PhysicalDeviceRayTracingPipelinePropertiesKHR ray_pipeline_properties =
        vk::physical_device_ray_tracing_pipeline_properties_khr()
            .set_next(&properties);
    vk::PhysicalDeviceVulkan12Properties properties12 =
        vk::physical_device_vulkan12properties()
            .set_next(&ray_pipeline_properties);
    vk::PhysicalDeviceProperties2 properties2 =
        vk::physical_device_properties2().set_next(&properties12);
    vk::get_physical_device_properties2(physical_device, &properties2);

    vk::FormatProperties2 format_properties = vk::format_properties2();
    vk::get_physical_device_format_properties2(
        physical_device,
        vk::Format.R32G32B32_SFLOAT,
        &format_properties,
    );
    uint vertex_format_bit = (uint)vk::FormatFeatureFlagBits
        .ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR;
    bool acceleration_extension = device_supports_extension(
        physical_device,
        ACCELERATION_STRUCTURE_EXTENSION,
    );
    bool ray_query_extension = device_supports_extension(
        physical_device,
        RAY_QUERY_EXTENSION,
    );
    bool ray_pipeline_extension = device_supports_extension(
        physical_device,
        RAY_TRACING_PIPELINE_EXTENSION,
    );
    bool ray_tracing_maintenance1_extension = device_supports_extension(
        physical_device,
        RAY_TRACING_MAINTENANCE1_EXTENSION,
    );
    bool deferred_host_extension = device_supports_extension(
        physical_device,
        DEFERRED_HOST_OPERATIONS_EXTENSION,
    );
    return {
        .acceleration_structure_extension = acceleration_extension,
        .ray_query_extension = ray_query_extension,
        .ray_tracing_pipeline_extension = ray_pipeline_extension,
        .ray_tracing_maintenance1_extension =
            ray_tracing_maintenance1_extension,
        .deferred_host_operations_extension = deferred_host_extension,
        .acceleration_structure = acceleration_features.acceleration_structure
            != 0,
        .acceleration_structure_indirect_build = acceleration_features
            .acceleration_structure_indirect_build != 0,
        .ray_query = ray_query_features.ray_query != 0,
        .ray_tracing_pipeline = ray_pipeline_features.ray_tracing_pipeline != 0,
        .ray_tracing_pipeline_trace_rays_indirect = ray_pipeline_features
            .ray_tracing_pipeline_trace_rays_indirect != 0,
        .ray_tracing_pipeline_trace_rays_indirect2 = maintenance1_features
            .ray_tracing_pipeline_trace_rays_indirect2 != 0,
        .descriptor_update_after_bind = acceleration_features
            .descriptor_binding_acceleration_structure_update_after_bind != 0,
        .buffer_device_address = features12.buffer_device_address != 0,
        .runtime_descriptor_array = features12.runtime_descriptor_array != 0,
        .descriptor_partially_bound =
            features12.descriptor_binding_partially_bound != 0,
        .descriptor_update_unused_while_pending =
            features12.descriptor_binding_update_unused_while_pending != 0,
        .spirv_1_4 = properties2.properties.api_version >= API_VERSION_1_2,
        .acceleration_structure_required_commands = acceleration_extension
            && deferred_host_extension,
        .ray_tracing_pipeline_required_commands = ray_pipeline_extension,
        .triangle_vertex_format =
            ((uint)format_properties.format_properties.buffer_features
                & vertex_format_bit) != 0,
        .max_geometry_count = properties.max_geometry_count,
        .max_primitive_count = properties.max_primitive_count,
        .max_instance_count = properties.max_instance_count,
        .max_descriptor_count = properties
            .max_descriptor_set_update_after_bind_acceleration_structures,
        .max_per_stage_descriptor_count = properties
            .max_per_stage_descriptor_update_after_bind_acceleration_structures,
        .max_per_stage_resources = properties12
            .max_per_stage_update_after_bind_resources,
        .max_all_pools_descriptors = properties12
            .max_update_after_bind_descriptors_in_all_pools,
        .scratch_alignment = properties
            .min_acceleration_structure_scratch_offset_alignment,
        .max_ray_recursion_depth =
            ray_pipeline_properties.max_ray_recursion_depth,
        .max_ray_dispatch_invocation_count =
            ray_pipeline_properties.max_ray_dispatch_invocation_count,
        .max_ray_dispatch_dimensions = {
            .x = ray_dispatch_dimension_limit(
                properties2.properties.limits.max_compute_work_group_count[0],
                properties2.properties.limits.max_compute_work_group_size[0],
            ),
            .y = ray_dispatch_dimension_limit(
                properties2.properties.limits.max_compute_work_group_count[1],
                properties2.properties.limits.max_compute_work_group_size[1],
            ),
            .z = ray_dispatch_dimension_limit(
                properties2.properties.limits.max_compute_work_group_count[2],
                properties2.properties.limits.max_compute_work_group_size[2],
            ),
        },
        .shader_group_handle_size =
            ray_pipeline_properties.shader_group_handle_size,
        .shader_group_handle_alignment =
            ray_pipeline_properties.shader_group_handle_alignment,
        .shader_group_base_alignment =
            ray_pipeline_properties.shader_group_base_alignment,
        .max_shader_group_stride =
            ray_pipeline_properties.max_shader_group_stride,
        .max_ray_hit_attribute_size =
            ray_pipeline_properties.max_ray_hit_attribute_size,
    };
}

<* The name under which a driver offers swapchain maintenance, or null. A name
   counts only with the instance extension it depends on. *>
fn ZString swapchain_maintenance_name(
    VkInstanceCapabilities* capabilities,
    vk::PhysicalDevice physical_device,
    DeviceExtensionQueryFn supports,
) {
    if (capabilities.surface_maintenance
        && (supports(physical_device, SWAPCHAIN_MAINTENANCE_EXTENSION) ?? false)) {
        return SWAPCHAIN_MAINTENANCE_EXTENSION;
    }
    if (capabilities.surface_maintenance_khr
        && (supports(physical_device, SWAPCHAIN_MAINTENANCE_KHR_EXTENSION) ?? false)) {
        return SWAPCHAIN_MAINTENANCE_KHR_EXTENSION;
    }
    return null;
}

<* The swapchain maintenance extension to enable on a device, or null. *>
fn ZString query_swapchain_maintenance(
    VkInstanceCapabilities* capabilities,
    vk::PhysicalDevice physical_device,
) @private {
    ZString name = swapchain_maintenance_name(
        capabilities,
        physical_device,
        &query_device_extension_support,
    );
    if (name == null) return null;
    vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT features =
        vk::physical_device_swapchain_maintenance1features_ext();
    vk::PhysicalDeviceFeatures2 features2 =
        vk::physical_device_features2().set_next(&features);
    vk::get_physical_device_features2(physical_device, &features2);
    return features.swapchain_maintenance1 != 0 ? name : null;
}

fn GeneratedWorkSupport resolve_generated_work_support(
    bool extension_supported,
    bool maintenance5_supported,
    vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT* features,
    vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT* properties,
) {
    if (!extension_supported
        || !maintenance5_supported
        || features == null
        || properties == null
        || features.device_generated_commands == 0) return {};

    vk::ShaderStageFlags required_stages =
        vk::ShaderStageFlagBits.VERTEX_BIT
        | vk::ShaderStageFlagBits.FRAGMENT_BIT
        | vk::ShaderStageFlagBits.COMPUTE_BIT;
    if ((properties.supported_indirect_commands_shader_stages
            & required_stages) != required_stages
        || properties.max_indirect_sequence_count == 0
        || properties.max_indirect_commands_token_count
            < GENERATED_WORK_TOKEN_COUNT
        || properties.max_indirect_commands_token_offset
            < GENERATED_WORK_TOKEN_OFFSET
        || properties.max_indirect_commands_indirect_stride
            < GENERATED_WORK_RECORD_SIZE) return {};

    return {
        .enabled   = true,
        .max_count = properties.max_indirect_sequence_count,
    };
}

fn GeneratedWorkSupport query_generated_work_support(
    vk::PhysicalDevice physical_device,
    bool extension_supported,
    bool maintenance5_supported,
    vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT* features,
) @private {
    if (!extension_supported || !maintenance5_supported) return {};
    vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT properties =
        vk::physical_device_device_generated_commands_properties_ext();
    vk::PhysicalDeviceProperties2 properties2 =
        vk::physical_device_properties2().set_next(&properties);
    vk::get_physical_device_properties2(physical_device, &properties2);
    return resolve_generated_work_support(
        extension_supported:    extension_supported,
        maintenance5_supported: maintenance5_supported,
        features:               features,
        properties:             &properties,
    );
}

fn vk::Result real_semaphore_counter_query(
    vk::Device device,
    vk::Semaphore semaphore,
    ulong* value,
) @private {
    return vk::get_semaphore_counter_value(device, semaphore, value);
}

fn void? reach_device_creation_checkpoint(
    DeviceCreationProbe* probe,
    DeviceCreationCheckpoint checkpoint,
) @private {
    if (probe == null) return;
    probe.reached = checkpoint;
    if (probe.fail_at == checkpoint) return gpu::BACKEND_ERROR~;
}

fn gpu::Device? create_vk_device(
    gpu::Adapter* adapter,
    gpu::DeviceDesc* device_desc,
    gpu::Runtime* retained_runtime,
) {
    return create_vk_device_with_probe(
        adapter:          adapter,
        device_desc:      device_desc,
        retained_runtime: retained_runtime,
        probe:            null,
        creation_ops:     null,
    );
}

fn gpu::Device? create_vk_device_with_probe(
    gpu::Adapter* adapter,
    gpu::DeviceDesc* device_desc,
    gpu::Runtime* retained_runtime,
    DeviceCreationProbe* probe,
    DeviceCreationOps* creation_ops = null,
) {
    gpu::DeviceDesc normalized =
        gpu::internal::normalize_device_desc(device_desc);
    gpu::internal::RuntimeData* runtime_data = gpu::internal::require_adapter(adapter);
    VkRuntimeState* runtime_state = runtime_data.state;
    if (runtime_state == null) abort("gpu: corrupt Adapter");

    VkAdapterState* adapter_state = &runtime_state.adapters[adapter.adapter_index];
    gpu::Surface requested_surface = normalized.surface;
    vk::SurfaceKHR presentation_surface = (vk::SurfaceKHR)null;
    if (requested_surface.is_valid()) {
        gpu::internal::SurfaceData* surface_data =
            gpu::internal::require_surface(&requested_surface);
        gpu::internal::RuntimeData* surface_runtime =
            gpu::internal::resolve_runtime(&surface_data.runtime);
        if (surface_runtime != runtime_data) abort("gpu: mismatched Surface");
        presentation_surface = (vk::SurfaceKHR)surface_data.backend_surface;
    }
    return create_vk_device_from_runtime(
        config:                     &runtime_state.config,
        instance:                   runtime_state.instance,
        physical_device:            adapter_state.physical_device,
        retained_runtime:           retained_runtime,
        adapter:                    adapter,
        runtime_state:              runtime_state,
        presentation_surface:       presentation_surface,
        presentation_surface_owner: requested_surface.is_valid()
            ? &requested_surface
            : null,
        queue_request:               &normalized.queues,
        enable_sparse_textures:      normalized.enable_sparse_textures,
        enable_ray_queries:          normalized.enable_ray_queries,
        enable_ray_tracing_pipelines:
            normalized.enable_ray_tracing_pipelines,
        enable_mesh_shaders:         normalized.enable_mesh_shaders,
        unified_layouts:             normalized.unified_layouts,
        shader_heap_support:         &adapter_state.shader_heap,
        probe:                       probe,
        creation_ops:                creation_ops,
    );
}

fn void? validate_device_baseline_support(
    VkRuntimeState* runtime_state,
    uint adapter_index,
) {
    if (runtime_state == null) abort("gpu: corrupt Adapter");
    if (adapter_index >= runtime_state.adapters.len) abort("gpu: corrupt Adapter");

    VkShaderHeapState shader_heap =
        resolve_shader_heap_state(&runtime_state.config);
    VkDeviceState diagnostic_state = {
        .debug_callback    = runtime_state.config.debug_callback,
        .debug_user_data   = runtime_state.config.debug_user_data,
    };
    validate_shader_heap_support(
        &diagnostic_state,
        &shader_heap,
        &runtime_state.adapters[adapter_index].shader_heap,
    )!;
}

fn gpu::Device? create_vk_device_from_runtime(
    RuntimeConfig* config,
    vk::Instance instance,
    vk::PhysicalDevice physical_device,
    gpu::Runtime* retained_runtime = null,
    gpu::Adapter* adapter = null,
    VkRuntimeState* runtime_state = null,
    vk::SurfaceKHR presentation_surface = (vk::SurfaceKHR)null,
    gpu::Surface* presentation_surface_owner = null,
    gpu::QueueRequest* queue_request = null,
    bool enable_sparse_textures = false,
    bool enable_ray_queries = false,
    bool enable_ray_tracing_pipelines = false,
    bool enable_mesh_shaders = false,
    bool unified_layouts = false,
    ShaderHeapSupport* shader_heap_support = null,
    DeviceCreationProbe* probe = null,
    DeviceCreationOps* creation_ops = null,
) @private {
    VkDeviceState* state = mem::new(VkDeviceState);
    state.resource_owner = gpu::internal::allocate_device_resource_owner()!;
    defer catch {
        destroy_state(state);
        if (probe != null) probe.rollback_count++;
    }
    state.host_allocator = &allocators::LIBC_ALLOCATOR;
    state.debug_callback = config.debug_callback;
    state.debug_user_data = config.debug_user_data;
    state.debug_names = config.debug_names;
    state.resource_mutex.init()!;
    state.pending_init_mutex.init()!;
    state.init_submit_mutex.init()!;
    state.texture_view_cache_mutex.init()!;
    state.command_mutex.init()!;

    state.shader_heap = resolve_shader_heap_state(config);

    state.presentation.enabled = presentation_surface != null;
    if (state.presentation.enabled) state.presentation.queue_mutex.init()!;
    bool debug_utils_enabled;
    QueueFamilies families;
    assert(
        instance != null && physical_device != null && runtime_state != null,
        "instance, physical_device and runtime_state must not be null"
    );
    state.instance = instance;
    debug_utils_enabled = runtime_state.instance_capabilities.debug_utils;
    if (state.presentation.enabled) {
        state.instance_dispatch.surface = runtime_state.dispatch.surface;
        state.presentation.maintenance_extension = query_swapchain_maintenance(
            &runtime_state.instance_capabilities,
            physical_device,
        );
    }
    state.physical_device = physical_device;
    state.clears_in_halves = misses_clears(physical_device);
    state.acceleration_structures_enabled =
        enable_ray_queries || enable_ray_tracing_pipelines;
    state.ray_queries_enabled = enable_ray_queries;
    state.ray_tracing_pipelines_enabled = enable_ray_tracing_pipelines;
    state.unified_layouts = unified_layouts;
    state.acceleration_structure_heap_capacity =
        state.acceleration_structures_enabled
        ? config.acceleration_structure_heap_capacity
        : 0;
    state.ray_tracing_support =
        query_ray_tracing_candidate_support(physical_device);
    if (state.acceleration_structures_enabled
        && !acceleration_structure_candidate_supported(
            &state.ray_tracing_support,
        )) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (enable_ray_queries
        && !ray_query_candidate_supported(&state.ray_tracing_support)) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (enable_ray_tracing_pipelines
        && !ray_tracing_pipeline_candidate_supported(
            &state.ray_tracing_support,
        )) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (state.acceleration_structures_enabled
        && !acceleration_structure_descriptor_heap_fits_limits(
            config.acceleration_structure_heap_capacity,
            state.shader_heap.texture_capacity,
            state.shader_heap.sampler_capacity,
            &state.ray_tracing_support,
        )) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (enable_ray_tracing_pipelines
        && !ray_tracing_queue_request_compatible(queue_request)) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (enable_mesh_shaders) {
        state.mesh_shader_caps = query_mesh_shader_caps(physical_device);
        if (!state.mesh_shader_caps.enabled) return gpu::UNSUPPORTED_FEATURE~;
        state.mesh_shaders_enabled = true;
        state.task_shaders_enabled = state.mesh_shader_caps.task_shaders;
    }
    families = presentation_surface == null
        ? select_queue_families(
            physical_device: state.physical_device,
            request:         queue_request,
            require_sparse_binding: enable_sparse_textures,
        )!
        : select_queue_families_for_surface(
            runtime:                runtime_state,
            physical_device:        state.physical_device,
            surface:                presentation_surface,
            request:                queue_request,
            require_sparse_binding: enable_sparse_textures,
        )!;
    if (enable_ray_tracing_pipelines) {
        vk::QueueFlags graphics_flags = (vk::QueueFlags)0;
        if (families.selected.graphics) {
            graphics_flags = query_queue_family_flags(
                state.physical_device,
                families.graphics,
            )!;
        }
        if (!ray_tracing_queue_selection_compatible(
            &families,
            graphics_flags,
        )) {
            return gpu::UNSUPPORTED_FEATURE~;
        }
    }

    bool generated_work_extension = device_supports_extension(
        state.physical_device,
        GENERATED_WORK_EXTENSION,
    );
    bool generated_work_usage_extension = generated_work_extension
        && device_supports_extension(
            state.physical_device,
            GENERATED_WORK_USAGE_EXTENSION,
        );
    vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT generated_work_features =
        vk::physical_device_device_generated_commands_features_ext();
    vk::PhysicalDeviceMaintenance5FeaturesKHR maintenance5_features =
        vk::physical_device_maintenance5features_khr();
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT dynamic_color_features =
        vk::physical_device_extended_dynamic_state3features_ext();
    vk::PhysicalDeviceVulkan13Features features13 =
        vk::physical_device_vulkan13features();
    vk::PhysicalDeviceAccelerationStructureFeaturesKHR
        acceleration_structure_features =
            vk::physical_device_acceleration_structure_features_khr();
    vk::PhysicalDeviceRayQueryFeaturesKHR ray_query_features =
        vk::physical_device_ray_query_features_khr();
    vk::PhysicalDeviceRayTracingPipelineFeaturesKHR ray_pipeline_features =
        vk::physical_device_ray_tracing_pipeline_features_khr();
    vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified_layouts_features =
        vk::physical_device_unified_image_layouts_features_khr();
    bool unified_layouts_extension = state.unified_layouts
        && device_supports_extension(state.physical_device, UNIFIED_IMAGE_LAYOUTS_EXTENSION);
    if (generated_work_usage_extension) {
        maintenance5_features = maintenance5_features.set_next(&generated_work_features);
        features13 = features13.set_next(&maintenance5_features);
    }
    if (unified_layouts_extension) {
        unified_layouts_features = unified_layouts_features.set_next(features13.p_next);
        features13 = features13.set_next(&unified_layouts_features);
    }
    if (state.acceleration_structures_enabled) {
        acceleration_structure_features =
            acceleration_structure_features.set_next(features13.p_next);
        features13 = features13.set_next(&acceleration_structure_features);
    }
    if (state.ray_queries_enabled) {
        ray_query_features = ray_query_features.set_next(
            features13.p_next,
        );
        features13 = features13.set_next(&ray_query_features);
    }
    if (state.ray_tracing_pipelines_enabled) {
        ray_pipeline_features = ray_pipeline_features.set_next(
            features13.p_next,
        );
        features13 = features13.set_next(&ray_pipeline_features);
    }
    dynamic_color_features = dynamic_color_features.set_next(features13.p_next);
    features13 = features13.set_next(&dynamic_color_features);
    vk::PhysicalDeviceVulkan12Features features12 =
        vk::physical_device_vulkan12features().set_next(&features13);
    vk::PhysicalDeviceVulkan11Features features11 =
        vk::physical_device_vulkan11features().set_next(&features12);
    vk::PhysicalDeviceFeatures2 features2 =
        vk::physical_device_features2().set_next(&features11);
    vk::get_physical_device_features2(state.physical_device, &features2);
    state.unified_layouts_extension = unified_layouts_extension
        && unified_layouts_features.unified_image_layouts != 0;
    SparseTextureFeaturePlan sparse_texture_plan =
        resolve_sparse_texture_feature_plan(
            enable_sparse_textures,
            &features2.features,
        )!;
    check_required_dynamic_state3_extension(
        state.physical_device,
        state,
    )!;
    if (missing_required_feature(
        base:          &features2.features,
        v11:           &features11,
        v12:           &features12,
        v13:           &features13,
        dynamic_color: &dynamic_color_features,
    ).len) return gpu::UNSUPPORTED_FEATURE~;
    state.line_and_point_topology = query_dynamic_raster_properties(state.physical_device)
        .dynamic_primitive_topology_unrestricted != 0;
    state.storage_read_without_format = features2.features.shader_storage_image_read_without_format != 0;
    state.draw_indirect_count = features12.draw_indirect_count != 0;
    state.scalar_block_layout = features12.scalar_block_layout != 0;
    state.int64_buffer_atomics = features12.shader_buffer_int64atomics != 0;
    state.int64_shared_atomics = features12.shader_shared_int64atomics != 0;
    state.generated_work = query_generated_work_support(
        physical_device:        state.physical_device,
        extension_supported:    generated_work_extension,
        maintenance5_supported: generated_work_usage_extension
            && maintenance5_features.maintenance5 != 0,
        features:               &generated_work_features,
    );
    bool line_polygon_mode = line_polygon_mode_supported(&features2.features);
    bool clip_distance = clip_distance_supported(&features2.features);
    bool sample_rate_shading = sample_rate_shading_supported(&features2.features);

    if (features2.features.sampler_anisotropy != 0) {
        vk::PhysicalDeviceProperties anisotropy_props;
        vk::get_physical_device_properties(state.physical_device, &anisotropy_props);
        state.max_sampler_anisotropy = anisotropy_props.limits.max_sampler_anisotropy;
    }
    ShaderHeapSupport queried_support;
    if (shader_heap_support == null) {
        queried_support = {
            .missing_feature = missing_heap_feature(
                &features2.features,
                &features12,
            ),
            .limits = query_indexing_heap_limits(state.physical_device),
        };
        shader_heap_support = &queried_support;
    }
    validate_shader_heap_support(
        state,
        &state.shader_heap,
        shader_heap_support,
    )!;

    state.selected_queue_roles = families.selected;
    if (families.selected.graphics) {
        state.graphics_family = families.graphics;
        state.graphics_queue_index = families.graphics_index;
    }
    if (families.selected.compute) {
        state.compute_family = families.compute;
        state.compute_queue_index = families.compute_index;
    }
    if (families.selected.transfer) {
        state.transfer_family = families.transfer;
        state.transfer_queue_index = families.transfer_index;
    }
    state.queues = families;
    if (state.presentation.enabled) {
        state.presentation.family = families.present;
        state.presentation.queue_index = families.present_index;
    }

    create_logical_device(
        state:               state,
        families:            &families,
        line_polygon_mode:   line_polygon_mode,
        clip_distance:       clip_distance,
        sample_rate_shading: sample_rate_shading,
        sparse_texture_plan: &sparse_texture_plan,
        creation_ops:        creation_ops,
    )!;
    reach_device_creation_checkpoint(probe, DeviceCreationCheckpoint.LOGICAL_DEVICE)!;
    VkDeviceDispatchPlan dispatch_plan = {
        .debug                   = debug_utils_enabled,
        .presentation            = state.presentation.enabled,
        .hdr_metadata            = state.hdr_metadata_enabled,
        .generated_work          = state.generated_work.enabled,
        .acceleration_structures = state.acceleration_structures_enabled,
        .acceleration_structure_indirect_build =
            state.acceleration_structures_enabled
            && state.ray_tracing_support
                .acceleration_structure_indirect_build,
        .ray_tracing_pipelines   = state.ray_tracing_pipelines_enabled,
        .ray_tracing_indirect2   = state.ray_tracing_pipelines_enabled
            && ray_tracing_indirect2_candidate_supported(
                &state.ray_tracing_support,
            ),
        .mesh_shaders            = state.mesh_shaders_enabled,
    };
    state.device_dispatch = creation_ops != null
            && creation_ops.load_dispatch != null
        ? creation_ops.load_dispatch(
            creation_ops.user_data,
            state.device,
            dispatch_plan,
        )
        : load_vk_device_dispatch(
            state.device,
            &vk::get_device_proc_addr,
            dispatch_plan,
        );
    if (state.presentation.enabled
        && (!instance_dispatch_supports_presentation(&state.instance_dispatch)
            || !device_dispatch_supports_presentation(&state.device_dispatch))) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (state.generated_work.enabled
        && !device_dispatch_supports_generated_work(&state.device_dispatch)) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (state.mesh_shaders_enabled
        && !device_dispatch_supports_mesh_shaders(&state.device_dispatch)) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (state.acceleration_structures_enabled
        && !device_dispatch_supports_acceleration_structures(&state.device_dispatch)) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (state.ray_tracing_pipelines_enabled
        && !device_dispatch_supports_ray_tracing_pipelines(
            &state.device_dispatch,
        )) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    state.ray_tracing_support.ray_tracing_pipeline_trace_rays_indirect2 =
        dispatch_plan.ray_tracing_indirect2
        && device_dispatch_supports_indirect2_ray_tracing(
            &state.device_dispatch,
        );
    state.ray_tracing_support.acceleration_structure_indirect_build =
        dispatch_plan.acceleration_structure_indirect_build
        && device_dispatch_supports_indirect_acceleration_structure_builds(
            &state.device_dispatch,
        );
    if (state.ray_tracing_pipelines_enabled
        && state.ray_tracing_support
            .ray_tracing_pipeline_trace_rays_indirect
        && !device_dispatch_supports_indirect_ray_tracing(
            &state.device_dispatch,
        )) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (state.acceleration_structures_enabled) {
        state.acceleration_structure_operations =
            &state.device_dispatch.acceleration_structures;
    }
    if (state.ray_tracing_pipelines_enabled) {
        state.ray_tracing_pipeline_operations =
            &state.device_dispatch.ray_tracing_pipelines;
    }
    if (!device_dispatch_supports_dynamic_color(&state.device_dispatch)) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    if (families.selected.graphics) {
        vk::get_device_queue(
            device:             state.device,
            queue_family_index: state.graphics_family,
            queue_index:        state.graphics_queue_index,
            p_queue:            &state.graphics_queue,
        );
    }
    state.compute_queue_distinct = families.async_compute;
    if (families.selected.compute) {
        if (graphics_compute_alias(families)) {
            state.compute_queue = state.graphics_queue;
        } else {
            vk::get_device_queue(
                device:             state.device,
                queue_family_index: families.compute,
                queue_index:        families.compute_index,
                p_queue:            &state.compute_queue,
            );
        }
    }
    if (families.selected.transfer) {
        if (graphics_transfer_alias(families)) {
            state.transfer_queue = state.graphics_queue;
        } else if (compute_transfer_alias(families)) {
            state.transfer_queue = state.compute_queue;
        } else {
            vk::get_device_queue(
                device:             state.device,
                queue_family_index: state.transfer_family,
                queue_index:        state.transfer_queue_index,
                p_queue:            &state.transfer_queue,
            );
        }
    }
    if (state.presentation.enabled) {
        vk::get_device_queue(
            device:             state.device,
            queue_family_index: state.presentation.family,
            queue_index:        state.presentation.queue_index,
            p_queue:            &state.presentation.queue,
        );
    }

    create_vk_allocator(state)!;
    select_device_heap(state);
    reach_device_creation_checkpoint(probe, DeviceCreationCheckpoint.ALLOCATOR)!;
    state.allocations.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    state.allocations.slots = mem::new_array(
        AllocationCell,
        resolve_descriptor_capacity(
            config.allocation_capacity,
            gpu::DEFAULT_ALLOCATION_CAPACITY,
        ),
    );
    state.timestamp_pools.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.TIMESTAMP_POOL,
    );
    state.timestamp_pools.slots = mem::new_array(
        TimestampPoolCell,
        MAX_TIMESTAMP_POOLS,
    );

    state.command_allocators.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.COMMAND_ALLOCATOR,
    );
    state.command_allocators.slots = mem::new_array(
        CommandAllocatorCell,
        MAX_COMMAND_ALLOCATORS,
    );
    state.commands.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.COMMAND,
    );
    state.commands.slots = mem::new_array(CommandCell, MAX_COMMAND_LISTS);
    reach_device_creation_checkpoint(probe, DeviceCreationCheckpoint.COMMAND_STORAGE)!;
    uint pipeline_capacity =
        resolve_descriptor_capacity(config.pipeline_capacity, gpu::MAX_PIPELINES);
    state.pipelines.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.PIPELINE,
    );
    state.pipelines.slots = mem::new_array(PipelineCell, pipeline_capacity);
    state.textures.owner = gpu::internal::resource_owner_tag(state.resource_owner, gpu::internal::ResourceOwnerKind.TEXTURE);
    state.textures.slots = mem::new_array(
        TextureCell,
        resolve_descriptor_capacity(
            config.texture_capacity,
            gpu::DEFAULT_TEXTURE_CAPACITY,
        ),
    );
    state.attachment_views.owner = gpu::internal::resource_owner_tag(
        state.resource_owner,
        gpu::internal::ResourceOwnerKind.ATTACHMENT_VIEW,
    );
    state.attachment_views.slots = mem::new_array(
        AttachmentViewCell,
        gpu::DEFAULT_ATTACHMENT_VIEW_CAPACITY,
    );
    if (state.presentation.enabled) {
        state.presentation.swapchains.owner = gpu::internal::resource_owner_tag(state.resource_owner, gpu::internal::ResourceOwnerKind.SWAPCHAIN);
        state.presentation.swapchains.slots = mem::new_array(SwapchainCell, gpu::MAX_SWAPCHAINS);
    }
    create_sampler_table(state)!;
    if (state.acceleration_structures_enabled) {
        create_acceleration_structure_state(state);
    }
    create_descriptor_heap(state)!;
    reach_device_creation_checkpoint(probe, DeviceCreationCheckpoint.DESCRIPTOR_HEAP)!;
    if (state.acceleration_structures_enabled) {
        reach_device_creation_checkpoint(
            probe,
            DeviceCreationCheckpoint.ACCELERATION_STRUCTURE_STATE,
        )!;
    }
    create_pipeline_shared(
        state,
        config.pipeline_cache_data,
        pipeline_capacity,
    )!;
    reach_device_creation_checkpoint(probe, DeviceCreationCheckpoint.PIPELINE_SHARED)!;
    CapsInputs caps_inputs = {
        .presentation_enabled  = state.presentation.enabled,
        .async_compute         = state.compute_queue_distinct,
        .line_polygon_mode     = line_polygon_mode,
        .clip_distance         = clip_distance,
        .sample_rate_shading   = sample_rate_shading,
        .line_and_point_topology = state.line_and_point_topology,
        .texture_capacity      = state.shader_heap.texture_capacity,
        .sampler_capacity      = state.shader_heap.sampler_capacity,
        .generated_work        = state.generated_work,
        .sparse_textures       = sparse_texture_plan,
        .sparse_binding_queues = families.sparse_binding_queues,
        .acceleration_structures_enabled =
            state.acceleration_structures_enabled,
        .ray_queries_enabled   = state.ray_queries_enabled,
        .ray_tracing_pipelines_enabled =
            state.ray_tracing_pipelines_enabled,
        .mesh_shaders          = state.mesh_shader_caps,
        .unified_layouts       = state.unified_layouts,
        .unified_layouts_extension = state.unified_layouts_extension,
        .acceleration_structure_heap_capacity =
            config.acceleration_structure_heap_capacity,
        .ray_tracing_support     = state.ray_tracing_support,
    };
    state.caps = build_caps(
        base:                    &features2.features,
        v12:                     &features12,
        physical_device:         state.physical_device,
        inputs:                  &caps_inputs,
        max_timeline_difference: &state.max_timeline_semaphore_value_difference,
    );
    state.caps.depth_stencil_format = select_depth_stencil_format(state.physical_device);
    state.caps.timestamps = query_timestamp_caps(
        state.physical_device,
        &families,
    );

    gpu::QueueRequest request = queue_request == null
        ? gpu::internal::default_queue_request()
        : *queue_request;
    gpu::internal::QueueSelection queue_selection =
        gpu::internal::queue_selection_from_native_ids(
            request:  request,
            graphics: native_queue_id(
                families.graphics,
                families.graphics_index,
            ),
            compute: native_queue_id(
                families.compute,
                families.compute_index,
            ),
            transfer: native_queue_id(
                families.transfer,
                families.transfer_index,
            ),
        )!;
    state.caps.queues = queue_selection.selected;
    create_queue_completions(state, &queue_selection)!;
    if (state.unified_layouts) {
        state.pending_inits.handles = mem::new_array(
            gpu::TextureHandle,
            state.textures.slots.len,
        );
        create_internal_command_allocators(state)!;
    }

    reach_device_creation_checkpoint(probe, DeviceCreationCheckpoint.BEFORE_PUBLICATION)!;
    return gpu::internal::register_device(
        state:                state,
        caps:                 state.caps,
        resource_owner:       state.resource_owner,
        retained_runtime:     retained_runtime,
        adapter:              adapter,
        presentation_surface: presentation_surface_owner,
        queues:               queue_selection,
        owner:                &state.owner,
    );
}

fn bool? device_destroy_ready_with_query(
    VkDeviceState* state,
    SemaphoreCounterQueryFn query_fn,
) @private {
    foreach (&completion : state.queue_completions) {
        ulong expected = completion.published_sequence.load(
            AtomicOrdering.ACQUIRE,
        );
        if (expected == 0) continue;
        if (completion.retired_sequence.load(AtomicOrdering.ACQUIRE)
            >= expected) continue;

        ulong current;
        check_device_result(
            state,
            query_queue_timeline(
                state:      state,
                operation:  "destroy_device",
                completion: completion,
                query_fn:   query_fn,
                completed:  &current,
            ),
        )!;
        if (current < expected) return false;
    }

    return true;
}

fn fault vk_report_root_contract_failure(
    VkDeviceState* state,
    ZString operation,
    fault public_fault,
    gpu::DebugResourceKind resource_kind,
    ZString rejected_field,
    ZString invariant,
) {
    return report_contract_failure(
        state:               state,
        operation:           operation,
        public_fault:        public_fault,
        resource_kind:       resource_kind,
        has_public_identity: false,
        index:               0,
        generation:          0,
        debug_name:          null,
        rejected_field:      rejected_field,
        invariant:           invariant,
        backend_text:        null,
    );
}

fn void? vk_check_device_destroy(VkDeviceState* state) {
    if (!device_destroy_ready_with_query(state, &real_semaphore_counter_query)!) {
        return gpu::DEVICE_BUSY~;
    }
}

fn void vk_destroy_device(VkDeviceState* state) {
    destroy_state(state);
}

<* Reverse-order cleanup after accepted destruction or partial creation. *>
fn void destroy_state(VkDeviceState* state) @private {
    if (state == null) return;
    if (state.device != null) {
        destroy_submitted_commands(state);
        destroy_internal_command_allocators(state);
        // Report before cleanup clears the diagnostic tables.
        (void)report_resource_leaks(state);
        destroy_command_table(state);
        destroy_timestamp_pool_table(state);
        if (state.command_allocators.slots.ptr != null) {
            foreach (&cell : state.command_allocators.slots[
                :state.command_allocators.next_new
            ]) {
                if (cell.used) {
                    destroy_command_allocator_slot(state, &cell.value);
                }
            }
            mem::free(state.command_allocators.slots.ptr);
            state.command_allocators.slots = {};
        }
        destroy_acceleration_structure_state(state);
        // Swapchains before textures: their wrapped image slots free here.
        if (state.presentation.swapchains.slots.ptr != null) {
            foreach (&cell : state.presentation.swapchains.slots[:state.presentation.swapchains.next_new]) {
                if (cell.used) destroy_swapchain_slot(state, &cell.value);
            }
            mem::free(state.presentation.swapchains.slots.ptr);
            state.presentation.swapchains.slots = {};
        }
        report_descriptor_leaks(state);
        destroy_descriptor_heap(state);
        destroy_sampler_table(state);
        destroy_attachment_view_table(state);
        // Internal textures remain backend-owned.
        if (state.textures.slots.ptr != null) {
            foreach (&cell : state.textures.slots[:state.textures.next_new]) {
                if (cell.used) {
                    destroy_cached_views(state, &cell.value);
                    if (cell.value.default_view != null) {
                        vk::destroy_image_view(
                            state.device,
                            cell.value.default_view,
                            null,
                        );
                    }
                    destroy_texture_image(
                        state:      state,
                        ownership:  texture_image_ownership(&cell.value),
                        image:      cell.value.image,
                        allocation: cell.value.allocation,
                    );
                }
            }
            mem::free(state.textures.slots.ptr);
            state.textures.slots = {};
        }
        destroy_allocation_table(state);
        // Cache entries own the pipelines; slots only alias them.
        if (state.pipelines.slots.ptr != null) {
            mem::free(state.pipelines.slots.ptr);
            state.pipelines.slots = {};
        }
        destroy_pipeline_shared(state);
        destroy_queue_completions(state);
        if (state.allocator != null) {
            state.allocator.destroy();
            state.allocator = (vma::Allocator)null;
        }
        vk::destroy_device(state.device, null);
        state.device = (vk::Device)null;
    }
    state.instance = (vk::Instance)null;
    if (state.resource_mutex.is_initialized())       (void)state.resource_mutex.destroy();
    if (state.pending_init_mutex.is_initialized())   (void)state.pending_init_mutex.destroy();
    if (state.init_submit_mutex.is_initialized())    (void)state.init_submit_mutex.destroy();
    if (state.pending_inits.handles.ptr != null) {
        mem::free(state.pending_inits.handles.ptr);
        state.pending_inits.handles = {};
    }
    if (state.texture_view_cache_mutex.is_initialized()) (void)state.texture_view_cache_mutex.destroy();
    if (state.command_mutex.is_initialized())        (void)state.command_mutex.destroy();
    if (state.presentation.queue_mutex.is_initialized()) (void)state.presentation.queue_mutex.destroy();
    mem::free(state);
}

<* The Vulkan name of the first required feature a device lacks, or "".
   Pure, so it is unit-testable without a device. *>
fn String missing_required_feature(
    vk::PhysicalDeviceFeatures* base,
    vk::PhysicalDeviceVulkan11Features* v11,
    vk::PhysicalDeviceVulkan12Features* v12,
    vk::PhysicalDeviceVulkan13Features* v13,
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT* dynamic_color,
) {
    if (base.shader_int64 == 0)          return "shaderInt64";
    if (base.multi_draw_indirect == 0)   return "multiDrawIndirect";
    if (base.independent_blend == 0)     return "independentBlend";
    if (base.depth_bias_clamp == 0)      return "depthBiasClamp";
    if (v11.shader_draw_parameters == 0) return "shaderDrawParameters";
    if (v12.buffer_device_address == 0)  return "bufferDeviceAddress";
    if (v12.timeline_semaphore == 0)     return "timelineSemaphore";
    if (v13.synchronization2 == 0)       return "synchronization2";
    if (v13.dynamic_rendering == 0)      return "dynamicRendering";
    if (v13.shader_zero_initialize_workgroup_memory == 0) return "shaderZeroInitializeWorkgroupMemory";
    if (dynamic_color.extended_dynamic_state3color_blend_enable == 0) {
        return "extendedDynamicState3ColorBlendEnable";
    }
    if (dynamic_color.extended_dynamic_state3color_blend_equation == 0) {
        return "extendedDynamicState3ColorBlendEquation";
    }
    if (dynamic_color.extended_dynamic_state3color_write_mask == 0) {
        return "extendedDynamicState3ColorWriteMask";
    }
    return "";
}

fn vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT
query_dynamic_raster_properties(vk::PhysicalDevice physical_device) {
    vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT dynamic_properties =
        vk::physical_device_extended_dynamic_state3properties_ext();
    vk::PhysicalDeviceProperties2 properties2 =
        vk::physical_device_properties2().set_next(&dynamic_properties);
    vk::get_physical_device_properties2(physical_device, &properties2);
    return dynamic_properties;
}

<* Optional non-solid polygon rasterization support. Pure. *>
fn bool line_polygon_mode_supported(vk::PhysicalDeviceFeatures* base) {
    return base.fill_mode_non_solid != 0;
}

<* Optional shader clip distance support. Pure. *>
fn bool clip_distance_supported(vk::PhysicalDeviceFeatures* base) {
    return base.shader_clip_distance != 0;
}

<* Optional per-sample fragment shading support. Pure. *>
fn bool sample_rate_shading_supported(vk::PhysicalDeviceFeatures* base) {
    return base.sample_rate_shading != 0;
}

<* Depth resolve modes behind a device's supportedDepthResolveModes. Pure. *>
fn gpu::DepthResolveSupport depth_resolve_support(vk::ResolveModeFlags modes) {
    return {
        .sample_zero = true,
        .min         = ((uint)modes & (uint)vk::ResolveModeFlagBits.MIN_BIT) != 0,
        .max         = ((uint)modes & (uint)vk::ResolveModeFlagBits.MAX_BIT) != 0,
    };
}

<* The Vulkan name of the first feature the descriptor heap needs and a device
   lacks, or "". Reading storage images without a format is not one: that is
   TextureFormatFeatures.storage_read_without_format of each format. Pure. *>
fn String missing_heap_feature(vk::PhysicalDeviceFeatures* base, vk::PhysicalDeviceVulkan12Features* v12) {
    if (base.shader_storage_image_write_without_format == 0)   return "shaderStorageImageWriteWithoutFormat";
    if (base.shader_sampled_image_array_dynamic_indexing == 0) return "shaderSampledImageArrayDynamicIndexing";
    if (base.shader_storage_image_array_dynamic_indexing == 0) return "shaderStorageImageArrayDynamicIndexing";
    if (v12.runtime_descriptor_array == 0)                     return "runtimeDescriptorArray";
    if (v12.shader_sampled_image_array_non_uniform_indexing == 0) {
        return "shaderSampledImageArrayNonUniformIndexing";
    }
    if (v12.shader_storage_image_array_non_uniform_indexing == 0) {
        return "shaderStorageImageArrayNonUniformIndexing";
    }
    if (v12.descriptor_binding_partially_bound == 0) return "descriptorBindingPartiallyBound";
    if (v12.descriptor_binding_sampled_image_update_after_bind == 0) {
        return "descriptorBindingSampledImageUpdateAfterBind";
    }
    if (v12.descriptor_binding_storage_image_update_after_bind == 0) {
        return "descriptorBindingStorageImageUpdateAfterBind";
    }
    if (v12.descriptor_binding_update_unused_while_pending == 0) {
        return "descriptorBindingUpdateUnusedWhilePending";
    }
    return "";
}

fn VkShaderHeapState resolve_shader_heap_state(RuntimeConfig* config) {
    assert(config != null, "runtime config must not be null");
    VkShaderHeapState state;
    state.texture_capacity = resolve_descriptor_capacity(
        config.texture_heap_capacity,
        gpu::DEFAULT_TEXTURE_HEAP_CAPACITY,
    );
    state.sampler_capacity = resolve_descriptor_capacity(
        config.sampler_heap_capacity,
        gpu::DEFAULT_SAMPLER_HEAP_CAPACITY,
    );
    return state;
}

fn void? validate_shader_heap_support(
    VkDeviceState* device,
    VkShaderHeapState* state,
    ShaderHeapSupport* support,
) {
    assert(
        device != null && state != null && support != null,
        "device, state and support must not be null"
    );
    if (support.missing_feature.len) {
        return report_contract_failure(
            state:               device,
            operation:           "create_device",
            public_fault:        gpu::UNSUPPORTED_FEATURE,
            resource_kind:       gpu::DebugResourceKind.DEVICE,
            has_public_identity: false,
            index:               0,
            generation:          0,
            debug_name:          null,
            rejected_field:      "device baseline",
            invariant:           "the device baseline requires descriptor indexing with update-after-bind support",
            backend_text:        null,
        )~;
    }
    IndexingHeapLimitFailure failure = indexing_heap_limit_failure(
        state.texture_capacity,
        state.sampler_capacity,
        support.limits,
    );
    if (failure == IndexingHeapLimitFailure.NONE) return;
    ZString rejected_field;
    ZString invariant;
    switch (failure) {
        case IndexingHeapLimitFailure.SAMPLED_IMAGES:
            rejected_field = "RuntimeDesc.texture_heap_capacity";
            invariant = "texture heap capacity must fit the sampled-image update-after-bind limit";
        case IndexingHeapLimitFailure.STORAGE_IMAGES:
            rejected_field = "RuntimeDesc.texture_heap_capacity";
            invariant = "texture heap capacity must fit the storage-image update-after-bind limit";
        case IndexingHeapLimitFailure.SAMPLERS:
            rejected_field = "RuntimeDesc.sampler_heap_capacity";
            invariant = "sampler heap capacity must fit the sampler update-after-bind limit";
        case IndexingHeapLimitFailure.PER_STAGE_RESOURCES:
            rejected_field = "RuntimeDesc.texture_heap_capacity/sampler_heap_capacity";
            invariant = "combined descriptor capacity must fit the per-stage update-after-bind resource limit";
        case IndexingHeapLimitFailure.ALL_POOLS_DESCRIPTORS:
            rejected_field = "RuntimeDesc.texture_heap_capacity/sampler_heap_capacity";
            invariant = "combined descriptor capacity must fit the all-pools update-after-bind descriptor limit";
        default:
            return gpu::BACKEND_ERROR~;
    }
    if (device.debug_callback == null) {
        HeapDescriptorTotals totals = descriptor_heap_totals(
            state.texture_capacity,
            state.sampler_capacity,
        );
        io::eprintfn(
            "gpu: descriptor capacities (tex %d, smp %d) exceed a device update-after-bind limit (set %d/%d/%d, per-stage %d/%d/%d, per-stage resources %d/%d, all-pools descriptors %d/%d)",
            state.texture_capacity,
            state.sampler_capacity,
            support.limits.max_sampled_images,
            support.limits.max_storage_images,
            support.limits.max_samplers,
            support.limits.max_per_stage_sampled_images,
            support.limits.max_per_stage_storage_images,
            support.limits.max_per_stage_samplers,
            totals.per_stage_resources,
            support.limits.max_per_stage_resources,
            totals.all_pools_descriptors,
            support.limits.max_all_pools_descriptors,
        );
    }
    return report_contract_failure(
        state:               device,
        operation:           "create_device",
        public_fault:        gpu::UNSUPPORTED_FEATURE,
        resource_kind:       gpu::DebugResourceKind.DEVICE,
        has_public_identity: false,
        index:               0,
        generation:          0,
        debug_name:          null,
        rejected_field:      rejected_field,
        invariant:           invariant,
        backend_text:        null,
    )~;
}

fn bool? query_device_extension_support_mapped(
    VkDeviceState* state,
    vk::PhysicalDevice physical_device,
    ZString extension,
    DeviceExtensionQueryFn extension_query,
) {
    bool? supported = extension_query(physical_device, extension);
    if (catch query_fault = supported) {
        vk::Result result;
        if (query_fault == vk::ERROR_OUT_OF_HOST_MEMORY) {
            result = vk::Result.ERROR_OUT_OF_HOST_MEMORY;
        } else if (query_fault == vk::ERROR_OUT_OF_DEVICE_MEMORY) {
            result = vk::Result.ERROR_OUT_OF_DEVICE_MEMORY;
        } else if (query_fault == vk::ERROR_LAYER_NOT_PRESENT) {
            result = vk::Result.ERROR_LAYER_NOT_PRESENT;
        } else {
            return gpu::BACKEND_ERROR~;
        }
        check_backend_result(state, "query_device_extension_support", result)!;
        return false;
    }
    return supported;
}

fn void? check_required_dynamic_state3_extension_with_query(
    vk::PhysicalDevice physical_device,
    DeviceExtensionQueryFn extension_query,
    VkDeviceState* state = null,
) {
    if (!query_device_extension_support_mapped(
        state:           state,
        physical_device: physical_device,
        extension:       DYNAMIC_STATE_3_EXTENSION,
        extension_query: extension_query,
    )!) return gpu::UNSUPPORTED_FEATURE~;
}

fn void? check_required_dynamic_state3_extension(
    vk::PhysicalDevice physical_device,
    VkDeviceState* state = null,
) @private {
    return check_required_dynamic_state3_extension_with_query(
        physical_device,
        &query_device_extension_support,
        state,
    );
}

<* Whether the driver loses part of a clear now and then: blocks of up to
   32 x 32 pixels keep the frame before, in about 1 of 700 to 5000 frames.
   Mesa's Intel driver does (seen with 25.2.8 on Lunar Lake), and only in its
   fast clear, which it takes for one rectangle over a whole image. *>
fn bool misses_clears(vk::PhysicalDevice physical_device) @private {
    vk::PhysicalDeviceVulkan12Properties props = vk::physical_device_vulkan12properties();
    vk::PhysicalDeviceProperties2 props2 = vk::physical_device_properties2().set_next(&props);
    vk::get_physical_device_properties2(physical_device, &props2);
    return props.driver_id == vk::DriverId.INTEL_OPEN_SOURCE_MESA;
}

fn IndexingHeapLimits query_indexing_heap_limits(vk::PhysicalDevice physical_device) @private {
    vk::PhysicalDeviceVulkan12Properties props = vk::physical_device_vulkan12properties();
    vk::PhysicalDeviceProperties2 props2 = vk::physical_device_properties2().set_next(&props);
    vk::get_physical_device_properties2(physical_device, &props2);
    return {
        .max_sampled_images           = props.max_descriptor_set_update_after_bind_sampled_images,
        .max_storage_images           = props.max_descriptor_set_update_after_bind_storage_images,
        .max_samplers                 = props.max_descriptor_set_update_after_bind_samplers,
        .max_per_stage_sampled_images = props.max_per_stage_descriptor_update_after_bind_sampled_images,
        .max_per_stage_storage_images = props.max_per_stage_descriptor_update_after_bind_storage_images,
        .max_per_stage_samplers       = props.max_per_stage_descriptor_update_after_bind_samplers,
        .max_per_stage_resources      = props.max_per_stage_update_after_bind_resources,
        .max_all_pools_descriptors    = props.max_update_after_bind_descriptors_in_all_pools,
    };
}

<* What the device baseline needs and an adapter lacks, as a
   DeviceSupport.unmet_requirement, or "". *>
fn String unmet_device_baseline(
    vk::PhysicalDevice candidate,
    RuntimeConfig* config,
    ShaderHeapSupport* shader_heap,
) @private {
    vk::PhysicalDeviceProperties props;
    vk::get_physical_device_properties(candidate, &props);
    if (props.api_version < API_VERSION_1_3) return "Vulkan 1.3";
    if (catch select_queue_families(candidate)) return "queue topology";
    if (catch check_required_dynamic_state3_extension(candidate)) return DYNAMIC_STATE_3_EXTENSION.str_view();

    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT dynamic_color_features =
        vk::physical_device_extended_dynamic_state3features_ext();
    vk::PhysicalDeviceVulkan13Features features13 =
        vk::physical_device_vulkan13features().set_next(&dynamic_color_features);
    vk::PhysicalDeviceVulkan12Features features12 = vk::physical_device_vulkan12features().set_next(&features13);
    vk::PhysicalDeviceVulkan11Features features11 = vk::physical_device_vulkan11features().set_next(&features12);
    vk::PhysicalDeviceFeatures2 features2 = vk::physical_device_features2().set_next(&features11);
    vk::get_physical_device_features2(candidate, &features2);
    String missing = missing_required_feature(
        base:          &features2.features,
        v11:           &features11,
        v12:           &features12,
        v13:           &features13,
        dynamic_color: &dynamic_color_features,
    );
    if (missing.len) return missing;
    if (shader_heap.missing_feature.len) return shader_heap.missing_feature;

    uint resolved_tex = resolve_descriptor_capacity(
        config.texture_heap_capacity,
        gpu::DEFAULT_TEXTURE_HEAP_CAPACITY,
    );
    uint resolved_smp = resolve_descriptor_capacity(
        config.sampler_heap_capacity,
        gpu::DEFAULT_SAMPLER_HEAP_CAPACITY,
    );

    if (!indexing_heap_fits_limits(
        resolved_tex,
        resolved_smp,
        shader_heap.limits,
    )) return "descriptor heap capacity";
    return "";
}

<* Enable requested feature groups and deduplicate queue families. *>
fn void? create_logical_device(
    VkDeviceState* state,
    QueueFamilies* families,
    bool line_polygon_mode,
    bool clip_distance,
    bool sample_rate_shading,
    SparseTextureFeaturePlan* sparse_texture_plan,
    DeviceCreationOps* creation_ops = null,
) @private {
    @pool() {
        uint family_capacity = gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES
            + (state.presentation.enabled ? 1 : 0);
        uint[] selected_families =
            mem::talloc_array(uint, (sz)family_capacity);
        uint queue_info_count = selected_device_queue_families(
            families,
            state.presentation.enabled,
            selected_families,
        );

        uint max_queue_count;
        foreach (family : selected_families[:queue_info_count]) {
            uint queue_count = requested_queue_count(
                families,
                family,
                state.presentation.enabled,
            );
            if (queue_count > max_queue_count) {
                max_queue_count = queue_count;
            }
        }
        float[] priorities = mem::talloc_array(float, (sz)max_queue_count);
        foreach (&priority : priorities) {
            *priority = 1.0f;
        }

        vk::DeviceQueueCreateInfo[] queue_infos =
            mem::talloc_array(vk::DeviceQueueCreateInfo, (sz)queue_info_count);
        foreach (index, family : selected_families[:queue_info_count]) {
            uint queue_count = requested_queue_count(
                families,
                family,
                state.presentation.enabled,
            );
            queue_infos[index] = vk::device_queue_create_info()
                .set_queue_family_index(family)
                .set_queue_priorities(priorities[:queue_count]);
        }
        return create_logical_device_with_queue_infos(
            state:               state,
            queue_infos:         queue_infos,
            line_polygon_mode:   line_polygon_mode,
            clip_distance:       clip_distance,
            sample_rate_shading: sample_rate_shading,
            sparse_texture_plan: sparse_texture_plan,
            creation_ops:        creation_ops,
        );
    };
}

fn void? create_logical_device_with_queue_infos(
    VkDeviceState* state,
    vk::DeviceQueueCreateInfo[] queue_infos,
    bool line_polygon_mode,
    bool clip_distance,
    bool sample_rate_shading,
    SparseTextureFeaturePlan* sparse_texture_plan,
    DeviceCreationOps* creation_ops,
) @private {

    vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT generated_work_features =
        vk::physical_device_device_generated_commands_features_ext()
            .set_device_generated_commands(vk::TRUE);
    vk::PhysicalDeviceMaintenance5FeaturesKHR maintenance5_features =
        vk::physical_device_maintenance5features_khr()
            .set_maintenance5(vk::TRUE)
            .set_next(&generated_work_features);
    vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT presentation_features =
        vk::physical_device_swapchain_maintenance1features_ext()
            .set_swapchain_maintenance1(vk::TRUE);
    vk::PhysicalDeviceVulkan13Features features13 =
        vk::physical_device_vulkan13features()
            .set_dynamic_rendering(vk::TRUE)
            .set_synchronization2(vk::TRUE)
            .set_shader_zero_initialize_workgroup_memory(vk::TRUE)
            .set_maintenance4(vk::TRUE);
    vk::PhysicalDeviceAccelerationStructureFeaturesKHR
        acceleration_structure_features =
            vk::physical_device_acceleration_structure_features_khr()
                .set_acceleration_structure(vk::TRUE)
                .set_descriptor_binding_acceleration_structure_update_after_bind(
                    vk::TRUE,
                );
    vk::PhysicalDeviceRayQueryFeaturesKHR ray_query_features =
        vk::physical_device_ray_query_features_khr()
            .set_ray_query(vk::TRUE);
    vk::PhysicalDeviceRayTracingPipelineFeaturesKHR ray_pipeline_features =
        vk::physical_device_ray_tracing_pipeline_features_khr()
            .set_ray_tracing_pipeline(vk::TRUE)
            .set_ray_tracing_pipeline_trace_rays_indirect(
                state.ray_tracing_support
                        .ray_tracing_pipeline_trace_rays_indirect
                    ? vk::TRUE
                    : vk::FALSE,
            );
    vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR maintenance1_features =
        vk::physical_device_ray_tracing_maintenance1features_khr()
            .set_ray_tracing_pipeline_trace_rays_indirect2(vk::TRUE);
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT dynamic_color_features =
        vk::physical_device_extended_dynamic_state3features_ext()
            .set_extended_dynamic_state3color_blend_enable(vk::TRUE)
            .set_extended_dynamic_state3color_blend_equation(vk::TRUE)
            .set_extended_dynamic_state3color_write_mask(vk::TRUE);
    if (state.generated_work.enabled) {
        features13 = features13.set_next(&maintenance5_features);
    }
    if (state.acceleration_structures_enabled) {
        acceleration_structure_features =
            acceleration_structure_features
                .set_acceleration_structure_indirect_build(
                    state.ray_tracing_support
                            .acceleration_structure_indirect_build
                        ? vk::TRUE
                        : vk::FALSE,
                )
                .set_next(features13.p_next);
        features13 = features13.set_next(&acceleration_structure_features);
    }
    if (state.ray_queries_enabled) {
        ray_query_features = ray_query_features.set_next(
            features13.p_next,
        );
        features13 = features13.set_next(&ray_query_features);
    }
    if (state.ray_tracing_pipelines_enabled) {
        if (ray_tracing_indirect2_candidate_supported(
                &state.ray_tracing_support,
            )) {
            maintenance1_features = maintenance1_features.set_next(
                features13.p_next,
            );
            features13 = features13.set_next(&maintenance1_features);
        }
        ray_pipeline_features = ray_pipeline_features.set_next(
            features13.p_next,
        );
        features13 = features13.set_next(&ray_pipeline_features);
    }
    dynamic_color_features = dynamic_color_features.set_next(features13.p_next);
    features13 = features13.set_next(&dynamic_color_features);
    if (state.presentation.maintenance_extension != null) {
        presentation_features = presentation_features.set_next(
            features13.p_next,
        );
        features13 = features13.set_next(&presentation_features);
    }
    vk::PhysicalDeviceMeshShaderFeaturesEXT mesh_features =
        vk::physical_device_mesh_shader_features_ext();
    mesh_features.mesh_shader = vk::TRUE;
    mesh_features.task_shader = state.task_shaders_enabled ? vk::TRUE : vk::FALSE;
    if (state.mesh_shaders_enabled) {
        mesh_features = mesh_features.set_next(features13.p_next);
        features13 = features13.set_next(&mesh_features);
    }
    vk::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified_layouts_features =
        vk::physical_device_unified_image_layouts_features_khr()
            .set_unified_image_layouts(vk::TRUE);
    if (state.unified_layouts_extension) {
        unified_layouts_features = unified_layouts_features.set_next(features13.p_next);
        features13 = features13.set_next(&unified_layouts_features);
    }
    vk::PhysicalDeviceVulkan12Features features12 = vk::physical_device_vulkan12features()
        .set_buffer_device_address(vk::TRUE)
        .set_timeline_semaphore(vk::TRUE)
        .set_next(&features13);
    features12 = features12
        .set_runtime_descriptor_array(vk::TRUE)
        .set_shader_sampled_image_array_non_uniform_indexing(vk::TRUE)
        .set_shader_storage_image_array_non_uniform_indexing(vk::TRUE)
        .set_descriptor_binding_partially_bound(vk::TRUE)
        .set_descriptor_binding_sampled_image_update_after_bind(vk::TRUE)
        .set_descriptor_binding_storage_image_update_after_bind(vk::TRUE)
        .set_descriptor_binding_update_unused_while_pending(vk::TRUE);
    if (state.draw_indirect_count) {
        features12 = features12.set_draw_indirect_count(vk::TRUE);
    }
    if (state.scalar_block_layout) {
        features12 = features12.set_scalar_block_layout(vk::TRUE);
    }
    if (state.int64_buffer_atomics) {
        features12 = features12.set_shader_buffer_int64atomics(vk::TRUE);
    }
    if (state.int64_shared_atomics) {
        features12 = features12.set_shader_shared_int64atomics(vk::TRUE);
    }
    vk::PhysicalDeviceVulkan11Features features11 = vk::physical_device_vulkan11features()
        .set_shader_draw_parameters(vk::TRUE)
        .set_next(&features12);
    vk::PhysicalDeviceFeatures2 features2 = vk::physical_device_features2().set_next(&features11);
    features2.features.shader_int64 = vk::TRUE;
    features2.features.independent_blend = vk::TRUE;
    features2.features.depth_bias_clamp = vk::TRUE;
    features2.features.sparse_binding = sparse_texture_plan.enabled
        ? vk::TRUE
        : vk::FALSE;
    features2.features.sparse_residency_image2d =
        sparse_texture_plan.image_2d ? vk::TRUE : vk::FALSE;
    features2.features.sparse_residency_image3d =
        sparse_texture_plan.image_3d ? vk::TRUE : vk::FALSE;
    if (line_polygon_mode) features2.features.fill_mode_non_solid = vk::TRUE;
    if (clip_distance) features2.features.shader_clip_distance = vk::TRUE;
    if (sample_rate_shading) features2.features.sample_rate_shading = vk::TRUE;
    if (state.max_sampler_anisotropy > 0) features2.features.sampler_anisotropy = vk::TRUE;
    features2.features.multi_draw_indirect = vk::TRUE;
    if (state.storage_read_without_format) {
        features2.features.shader_storage_image_read_without_format = vk::TRUE;
    }
    features2.features.shader_storage_image_write_without_format = vk::TRUE;
    // c3sl declares the DynamicIndexing capability for each heap index that is not a constant
    // (VUID-StandaloneSpirv-SampledImageArrayDynamicIndexing-10128).
    features2.features.shader_sampled_image_array_dynamic_indexing = vk::TRUE;
    features2.features.shader_storage_image_array_dynamic_indexing = vk::TRUE;

    state.memory_budget_enabled = device_supports_extension(state.physical_device, "VK_EXT_memory_budget");
    state.hdr_metadata_enabled = state.presentation.enabled
        && device_supports_extension(state.physical_device, HDR_METADATA_EXTENSION);
    ZString[14] extensions;
    uint extension_count = 0;
    extensions[extension_count++] = DYNAMIC_STATE_3_EXTENSION;
    if (state.memory_budget_enabled) extensions[extension_count++] = "VK_EXT_memory_budget";
    if (state.generated_work.enabled) {
        extensions[extension_count++] = GENERATED_WORK_EXTENSION;
        extensions[extension_count++] = GENERATED_WORK_USAGE_EXTENSION;
    }
    if (state.acceleration_structures_enabled) {
        extensions[extension_count++] = ACCELERATION_STRUCTURE_EXTENSION;
        extensions[extension_count++] = DEFERRED_HOST_OPERATIONS_EXTENSION;
    }
    if (state.ray_queries_enabled) {
        extensions[extension_count++] = RAY_QUERY_EXTENSION;
    }
    if (state.ray_tracing_pipelines_enabled) {
        extensions[extension_count++] = RAY_TRACING_PIPELINE_EXTENSION;
        if (ray_tracing_indirect2_candidate_supported(
                &state.ray_tracing_support,
            )) {
            extensions[extension_count++] = RAY_TRACING_MAINTENANCE1_EXTENSION;
        }
    }
    if (state.mesh_shaders_enabled) {
        extensions[extension_count++] = MESH_SHADER_EXTENSION;
    }
    if (state.unified_layouts_extension) {
        extensions[extension_count++] = UNIFIED_IMAGE_LAYOUTS_EXTENSION;
    }
    if (state.presentation.enabled) {
        if (!device_supports_extension(state.physical_device, SWAPCHAIN_EXTENSION)) {
            return gpu::UNSUPPORTED_FEATURE~;
        }
        extensions[extension_count++] = SWAPCHAIN_EXTENSION;
        if (state.presentation.maintenance_extension != null) {
            extensions[extension_count++] = state.presentation.maintenance_extension;
        }
        if (state.hdr_metadata_enabled) {
            extensions[extension_count++] = HDR_METADATA_EXTENSION;
        }
    }

    vk::DeviceCreateInfo device_info = vk::device_create_info()
        .set_next(&features2)
        .set_queue_create_infos(queue_infos);
    if (extension_count > 0) {
        device_info = device_info.set_enabled_extension_names(extensions[:extension_count]);
    }

    vk::Result create_result;
    if (creation_ops == null) {
        create_result = vk::create_device(
            physical_device: state.physical_device,
            p_create_info:   &device_info,
            p_allocator:     null,
            p_device:        &state.device,
        );
    } else {
        create_result = creation_ops.create(
            user_data:       creation_ops.user_data,
            physical_device: state.physical_device,
            create_info:     &device_info,
            device:          &state.device,
        );
    }
    check_backend_create_result(create_result)!;
}

<* True if `physical_device` advertises the named device extension. *>
fn bool? query_device_extension_support(
    vk::PhysicalDevice physical_device,
    ZString name,
) @private {
    uint count = 0;
    vk::try_enumerate_device_extension_properties(physical_device, null, &count, null)!;
    if (count == 0) return false;

    @pool() {
        vk::ExtensionProperties[] properties = mem::talloc_array(vk::ExtensionProperties, (sz)count);
        vk::try_enumerate_device_extension_properties(
            physical_device,
            null,
            &count,
            properties.ptr,
        )!;
        for (uint i = 0; i < count; i++) {
            if (((ZString)&properties[i].extension_name[0]).str_view() == name.str_view()) return true;
        }
    };
    return false;
}

fn bool device_supports_extension(vk::PhysicalDevice physical_device, ZString name) @private {
    if (try supported = query_device_extension_support(physical_device, name)) return supported;
    return false;
}

<* Report enabled capability state and configured shader heap capacities. *>
fn gpu::DeviceCaps build_caps(
    vk::PhysicalDeviceFeatures* base,
    vk::PhysicalDeviceVulkan12Features* v12,
    vk::PhysicalDevice physical_device,
    CapsInputs* inputs,
    ulong* max_timeline_difference,
) @private {
    vk::PhysicalDeviceDepthStencilResolveProperties resolve_props =
        vk::physical_device_depth_stencil_resolve_properties();
    vk::PhysicalDeviceMaintenance4Properties buffer_limits = vk::physical_device_maintenance4properties();
    vk::PhysicalDeviceSubgroupProperties subgroup_props =
        vk::physical_device_subgroup_properties().set_next(&buffer_limits);
    resolve_props = resolve_props.set_next(&subgroup_props);
    vk::PhysicalDeviceTimelineSemaphoreProperties timeline_props =
        vk::physical_device_timeline_semaphore_properties()
            .set_next(&resolve_props);
    vk::PhysicalDeviceProperties2 props2 =
        vk::physical_device_properties2().set_next(&timeline_props);
    vk::get_physical_device_properties2(physical_device, &props2);
    vk::PhysicalDeviceProperties props = props2.properties;
    *max_timeline_difference =
        timeline_props.max_timeline_semaphore_value_difference;
    return (gpu::DeviceCaps){
        .presentation_enabled       = inputs.presentation_enabled,
        .draw_indirect_count        = v12.draw_indirect_count != 0,
        .generated_work             = inputs.generated_work.enabled,
        .async_compute              = inputs.async_compute,
        .line_polygon_mode          = inputs.line_polygon_mode,
        .clip_distance              = inputs.clip_distance,
        .sample_rate_shading        = inputs.sample_rate_shading,
        .line_and_point_topology    = inputs.line_and_point_topology,
        .scalar_block_layout        = v12.scalar_block_layout != 0,
        .int64_buffer_atomics       = v12.shader_buffer_int64atomics != 0,
        .int64_shared_atomics       = v12.shader_shared_int64atomics != 0,
        .subgroups                  = {
            .size       = subgroup_props.subgroup_size,
            .operations = (gpu::SubgroupOperations)(
                (uint)subgroup_props.supported_operations & SUBGROUP_OPERATIONS_REPORTED
            ),
            .stages     = (gpu::ShaderStages)(
                (uint)subgroup_props.supported_stages & SHADER_STAGES_REPORTED
            ),
        },
        .depth_resolve_modes        = depth_resolve_support(
            resolve_props.supported_depth_resolve_modes,
        ),
        .sparse_textures            = inputs.sparse_textures.enabled
            ? (gpu::SparseTextureCaps){
                .image_2d           = inputs.sparse_textures.image_2d,
                .image_3d           = inputs.sparse_textures.image_3d,
                .nonresident_strict =
                    props.sparse_properties.residency_non_resident_strict != 0,
                .binding_queues     = inputs.sparse_binding_queues,
            }
            : {},
        .acceleration_structures    = normalize_acceleration_structure_caps(
            inputs.acceleration_structures_enabled,
            inputs.acceleration_structure_heap_capacity,
            inputs.texture_capacity,
            inputs.sampler_capacity,
            &inputs.ray_tracing_support,
        ),
        .ray_queries                = {
            .enabled = inputs.ray_queries_enabled,
        },
        .ray_tracing_pipelines      = normalize_ray_tracing_pipeline_caps(
            inputs.ray_tracing_pipelines_enabled,
            &inputs.ray_tracing_support,
        ),
        .mesh_shaders               = inputs.mesh_shaders,
        .unified_layouts            = inputs.unified_layouts,
        .unified_layouts_optimal    = inputs.unified_layouts_extension,
        .texture_heap_capacity      = inputs.texture_capacity,
        .sampler_heap_capacity      = inputs.sampler_capacity,
        .max_color_attachments      = props.limits.max_color_attachments < gpu::MAX_COLOR_ATTACHMENTS
            ? props.limits.max_color_attachments : gpu::MAX_COLOR_ATTACHMENTS,
        .max_push_constant_size     = props.limits.max_push_constants_size,
        .max_compute_work_group_count = {
            .x = props.limits.max_compute_work_group_count[0],
            .y = props.limits.max_compute_work_group_count[1],
            .z = props.limits.max_compute_work_group_count[2],
        },
        .max_compute_work_group_size = {
            props.limits.max_compute_work_group_size[0],
            props.limits.max_compute_work_group_size[1],
            props.limits.max_compute_work_group_size[2],
        },
        .max_compute_work_group_invocations = props.limits.max_compute_work_group_invocations,
        .max_compute_shared_memory_size     = props.limits.max_compute_shared_memory_size,
        .non_coherent_atom_size             = (usz)props.limits.non_coherent_atom_size,
        .max_buffer_size            = buffer_limits.max_buffer_size,
        .max_draw_indirect_count    = props.limits.max_draw_indirect_count,
        .max_generated_work_count   = inputs.generated_work.max_count,
        .max_sampler_lod_bias       = props.limits.max_sampler_lod_bias,
        .max_sampler_anisotropy     = base.sampler_anisotropy != 0 ? props.limits.max_sampler_anisotropy : 0.0f,
    };
}

fn gpu::Format select_depth_stencil_format(vk::PhysicalDevice physical_device) @private {
    gpu::Format[2] candidates = {
        gpu::Format.D24_UNORM_S8_UINT,
        gpu::Format.D32_FLOAT_S8_UINT,
    };
    foreach (format : candidates) {
        vk::FormatProperties properties;
        vk::get_physical_device_format_properties(
            physical_device,
            format_to_vk(format),
            &properties,
        );
        if (((uint)properties.optimal_tiling_features
            & (uint)vk::FormatFeatureFlagBits.DEPTH_STENCIL_ATTACHMENT_BIT) != 0) {
            return format;
        }
    }
    return gpu::Format.UNDEFINED;
}

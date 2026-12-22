module gpu::internal @private;

import gpu;
import gpu::internal::vk @public;

fn bool queue_request_is_zero(QueueRequest request) @private {
    return (uint)request.required == 0
        && (uint)request.distinct_roles == 0
        && !request.single_queue;
}

fn bool queue_request_is_valid(QueueRequest request) @private {
    uint required = (uint)request.required;
    uint distinct_roles = (uint)request.distinct_roles;
    return required != 0
        && (required & ~gpu::internal::QUEUE_ROLE_MASK) == 0
        && (distinct_roles & ~gpu::internal::QUEUE_ROLE_MASK) == 0
        && (distinct_roles & ~required) == 0
        && (!request.single_queue || distinct_roles == 0);
}

fn QueueRequest default_queue_request() @private {
    return {
        .required = {
            .graphics,
            .compute,
            .transfer,
        },
    };
}

fn bool device_desc_valid(DeviceDesc* desc) @private {
    if (desc == null || queue_request_is_zero(desc.queues)) return true;
    return queue_request_is_valid(desc.queues)
        && (!desc.surface.is_valid() || desc.queues.required.graphics);
}

fn bool ray_feature_heap_valid(
    DeviceDesc* desc,
    uint acceleration_structure_heap_capacity,
) @private {
    return !(desc.enable_ray_queries || desc.enable_ray_tracing_pipelines)
        || acceleration_structure_heap_capacity > 0;
}

fn DeviceDesc normalize_device_desc(DeviceDesc* desc) @private {
    DeviceDesc normalized = desc == null ? {} : *desc;
    if (queue_request_is_zero(normalized.queues)) {
        normalized.queues = default_queue_request();
    }
    return normalized;
}

fn DeviceSupport? evaluate_device_desc_support(
    RuntimeData* data,
    Adapter* adapter,
    DeviceDesc normalized,
    bool creation_diagnostics = false,
) @private {
    bool acceleration_structures = normalized.enable_ray_queries
        || normalized.enable_ray_tracing_pipelines;
    assert(
        ray_feature_heap_valid(
            &normalized,
            gpu::internal::vk::vk_acceleration_structure_heap_capacity(data.state),
        ),
        "RuntimeDesc.acceleration_structure_heap_capacity must be nonzero for ray features"
    );
    if (normalized.enable_ray_queries
        && !gpu::internal::vk::vk_adapter_supports_ray_queries(
            data.state,
            adapter.adapter_index,
        )) {
        return {
            .supported         = false,
            .unmet_requirement = "ray queries",
        };
    }
    if (normalized.enable_ray_tracing_pipelines
        && !gpu::internal::vk::vk_adapter_supports_ray_tracing_pipelines(
            data.state,
            adapter.adapter_index,
        )) {
        return {
            .supported         = false,
            .unmet_requirement = "ray tracing pipelines",
        };
    }
    if (normalized.enable_mesh_shaders
        && !gpu::internal::vk::vk_adapter_supports_mesh_shaders(
            data.state,
            adapter.adapter_index,
        )) {
        return {
            .supported         = false,
            .unmet_requirement = "mesh shaders",
        };
    }
    if (acceleration_structures
        && !gpu::internal::vk::vk_adapter_supports_ray_query_heap(
            data.state,
            adapter.adapter_index,
            gpu::internal::vk::vk_acceleration_structure_heap_capacity(
                data.state,
            ),
        )) {
        return {
            .supported         = false,
            .unmet_requirement = "acceleration structure heap capacity",
        };
    }
    if (normalized.enable_ray_tracing_pipelines
        && !gpu::internal::vk::ray_tracing_queue_request_compatible(
            &normalized.queues,
        )) {
        return {
            .supported         = false,
            .unmet_requirement = "ray tracing queue topology",
        };
    }

    void* backend_surface = null;
    if (normalized.surface.is_valid()) {
        SurfaceData* surface_data = require_surface(&normalized.surface);
        RuntimeData* surface_runtime = resolve_runtime(&surface_data.runtime);
        if (surface_runtime != data) {
            abort("gpu: mismatched Surface");
        }
        backend_surface = surface_data.backend_surface;
        if (!gpu::internal::vk::vk_supports_presentation(
            data.state,
            adapter.adapter_index,
            backend_surface,
        )!) {
            return {
                .supported         = false,
                .unmet_requirement = "presentation",
            };
        }
    }

    if (normalized.enable_sparse_textures
        && !gpu::internal::vk::vk_adapter_supports_sparse_textures(
            data.state,
            adapter.adapter_index,
        )!) {
        return {
            .supported         = false,
            .unmet_requirement = "sparse textures",
        };
    }

    QueueRequest queues = normalized.queues;
    if (!gpu::internal::vk::vk_supports_queue_request(
        state:                  data.state,
        adapter_index:          adapter.adapter_index,
        request:                &queues,
        backend_surface:        backend_surface,
        require_sparse_binding: normalized.enable_sparse_textures,
        require_ray_tracing:    normalized.enable_ray_tracing_pipelines,
    )!) {
        return {
            .supported         = false,
            .unmet_requirement = normalized.enable_sparse_textures
                ? "sparse queue topology"
                : normalized.enable_ray_tracing_pipelines
                    ? "ray tracing queue topology"
                    : "queue topology",
        };
    }
    String unmet_baseline = gpu::internal::vk::vk_adapter_unmet_baseline(
        data.state,
        adapter.adapter_index,
    );
    if (unmet_baseline.len) {
        if (creation_diagnostics) {
            gpu::internal::vk::validate_device_baseline_support(
                data.state,
                adapter.adapter_index,
            )!;
        }
        return {
            .supported         = false,
            .unmet_requirement = unmet_baseline,
        };
    }

    return { .supported = true };
}

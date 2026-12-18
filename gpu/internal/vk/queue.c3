module gpu::internal::vk @private;

import gpu::internal @public;
import gpu @public;
import vk;
import std::thread;
import std::core::mem;
import std::core::env;
import std::atomic;
import std::atomic::types;

alias QueueFamilyFlags @private = vk::QueueFlags;
alias QueueSubmit2Fn @private = fn vk::Result (
    vk::Queue,
    uint,
    vk::SubmitInfo2*,
    vk::Fence,
);
alias SubmissionCheckpointFn @private @feat(TESTING) = fn void (
    void*,
    SubmissionCheckpoint,
);

const uint MAX_QUEUE_FAMILIES = gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES + 4;

enum SubmissionCheckpoint : uint @feat(TESTING) {
    NATIVE_ACCEPTED,
    BATCHES_PUBLISHED,
    TOKEN_PUBLISHED,
    // Unified mode: a texture initialization batch and its point are published.
    INIT_PUBLISHED,
}

struct QueueSubmitOps @private {
    QueueSubmit2Fn              submit;
    SemaphoreCounterQueryFn     counter_query;
    BarrierEmitOps              swapchain_barrier @feat(TESTING);
    void*                       checkpoint_user_data @feat(TESTING);
    SubmissionCheckpointFn      checkpoint @feat(TESTING);
}

struct QueueFamilies {
    gpu::QueueRoles selected;
    gpu::QueueRoles sparse_binding_queues;
    uint graphics;
    uint graphics_index;
    uint compute;
    uint compute_index;
    uint transfer;
    uint transfer_index;
    uint present;
    uint present_index;
    bool presentation;
    bool async_compute;
}

struct QueueCompletionState {
    vk::Queue                     queue;
    vk::Semaphore                 timeline;
    Mutex                         submission_mutex;
    Mutex                         retirement_mutex;
    QueueSubmitScratch*           submit_scratch;
    CommandRecord*                submitted_head;
    CommandRecord*                submitted_tail;
    SparseBindReference*          sparse_bind_head;
    SparseBindReference*          sparse_bind_tail;
    uint                          submitted_count;
    uint                          sparse_bind_count;
    gpu::QueueRoles               roles;
    QueueFamilyFlags              queue_flags;
    ulong                         native_id;
    ulong                         next_sequence;
    Atomic{ulong}                 published_sequence;
    Atomic{ulong}                 retired_sequence;
    ulong                         pending_sparse_sequence;
    // Unified mode: the latest point on this queue whose batch initialized
    // textures queue identity j may access; j's later batches wait for it.
    Atomic{ulong}[gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES]
                                  init_sequence_for;
    CommandAllocatorSlot*         internal_allocator;
    bool                          bound;
}

struct ResolvedCompletionWait {
    QueueCompletionState*   source;
    vk::PipelineStageFlags2 stages;
    ulong                   sequence;
}

struct QueueSubmitScratch {
    ResolvedCompletionWait[gpu::MAX_SUBMIT_COMPLETION_WAITS]
        completion_waits;
    CommandRecord*[gpu::MAX_SUBMIT_COMMAND_LISTS]
        records;
    CommandRecord*[gpu::MAX_SUBMIT_COMMAND_LISTS + 2]
        batch;
    vk::CommandBufferSubmitInfo[gpu::MAX_SUBMIT_COMMAND_LISTS + 2]
        command_buffer_infos;
    vk::SemaphoreSubmitInfo[
        gpu::MAX_SUBMIT_COMPLETION_WAITS
            + 2
            + gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES
    ] wait_infos;
}

struct SubmitInputs {
    CommandRecord*[] records;
    ResolvedCompletionWait[]        completion_waits;
    SwapchainSlot*                  swapchain;
    vk::PipelineStageFlags2         readiness_stages;
}

fn bool ray_tracing_queue_request_compatible(gpu::QueueRequest* request) {
    gpu::QueueRequest normalized = request == null
        ? gpu::internal::default_queue_request()
        : *request;
    return normalized.required.graphics || normalized.required.compute;
}

fn bool ray_tracing_queue_selection_compatible(
    QueueFamilies* selection,
    vk::QueueFlags graphics_flags,
) {
    if (selection == null) return false;
    if (selection.selected.compute) return true;
    return selection.selected.graphics
        && queue_flags_include(
            graphics_flags,
            vk::QueueFlagBits.COMPUTE_BIT,
        );
}

fn vk::Result real_queue_submit2(
    vk::Queue queue,
    uint submit_count,
    vk::SubmitInfo2* submits,
    vk::Fence fence,
) @private {
    return vk::queue_submit2(queue, submit_count, submits, fence);
}

fn vk::QueueFlags? query_queue_family_flags(
    vk::PhysicalDevice physical_device,
    uint family,
) @private {
    uint count;
    vk::get_physical_device_queue_family_properties(
        physical_device,
        &count,
        null,
    );
    if (count == 0 || family >= count) return gpu::BACKEND_ERROR~;

    @pool() {
        vk::QueueFamilyProperties[] families =
            mem::talloc_array(vk::QueueFamilyProperties, (sz)count);
        vk::get_physical_device_queue_family_properties(
            physical_device,
            &count,
            families.ptr,
        );
        if (family >= count) return gpu::BACKEND_ERROR~;
        return families[family].queue_flags;
    };
}

fn bool queue_family_supports_graphics(
    vk::QueueFamilyProperties properties,
) @private {
    return ((uint)properties.queue_flags
        & (uint)vk::QueueFlagBits.GRAPHICS_BIT) != 0;
}

fn bool queue_family_supports_compute(
    vk::QueueFamilyProperties properties,
) @private {
    return ((uint)properties.queue_flags
        & (uint)vk::QueueFlagBits.COMPUTE_BIT) != 0;
}

fn bool queue_family_supports_transfer(
    vk::QueueFamilyProperties properties,
) @private {
    uint flags = (uint)properties.queue_flags;
    uint transfer_flags = (uint)vk::QueueFlagBits.GRAPHICS_BIT
        | (uint)vk::QueueFlagBits.COMPUTE_BIT
        | (uint)vk::QueueFlagBits.TRANSFER_BIT;
    return (flags & transfer_flags) != 0;
}

fn bool queue_family_is_transfer_only(
    vk::QueueFamilyProperties properties,
) @private {
    uint flags = (uint)properties.queue_flags;
    return (flags & (uint)vk::QueueFlagBits.TRANSFER_BIT) != 0
        && (flags & (uint)vk::QueueFlagBits.GRAPHICS_BIT) == 0
        && (flags & (uint)vk::QueueFlagBits.COMPUTE_BIT) == 0;
}

fn bool queue_family_supports_kind(
    vk::QueueFamilyProperties properties,
    gpu::QueueKind kind,
) @private {
    switch (kind) {
        case gpu::QueueKind.GRAPHICS:
            return queue_family_supports_graphics(properties);
        case gpu::QueueKind.COMPUTE:
            return queue_family_supports_compute(properties);
        case gpu::QueueKind.TRANSFER:
            return queue_family_supports_transfer(properties);
    }
}

fn bool queue_role_is_available(
    vk::QueueFamilyProperties[] families,
    gpu::QueueKind kind,
) @private {
    foreach (properties : families) {
        if (properties.queue_count > 0
            && queue_family_supports_kind(properties, kind)) {
            return true;
        }
    }
    return false;
}

fn bool queue_role_is_selected(
    gpu::QueueRoles selected,
    gpu::QueueKind kind,
) @private {
    switch (kind) {
        case gpu::QueueKind.GRAPHICS: return selected.graphics;
        case gpu::QueueKind.COMPUTE:  return selected.compute;
        case gpu::QueueKind.TRANSFER: return selected.transfer;
    }
}

fn ulong native_queue_id(uint family, uint index) @private {
    return ((ulong)family << 32) | (ulong)index;
}

fn uint native_queue_family(ulong id) @private => (uint)(id >> 32);
fn uint native_queue_index(ulong id) @private => (uint)id;

fn ulong selected_native_queue(
    QueueFamilies* selection,
    gpu::QueueKind kind,
) @private {
    switch (kind) {
        case gpu::QueueKind.GRAPHICS:
            return native_queue_id(selection.graphics, selection.graphics_index);
        case gpu::QueueKind.COMPUTE:
            return native_queue_id(selection.compute, selection.compute_index);
        case gpu::QueueKind.TRANSFER:
            return native_queue_id(selection.transfer, selection.transfer_index);
    }
}

fn bool graphics_compute_alias(QueueFamilies selection) @private {
    return selection.selected.graphics
        && selection.selected.compute
        && selection.graphics == selection.compute
        && selection.graphics_index == selection.compute_index;
}

fn bool graphics_transfer_alias(QueueFamilies selection) @private {
    return selection.selected.graphics
        && selection.selected.transfer
        && selection.graphics == selection.transfer
        && selection.graphics_index == selection.transfer_index;
}

fn bool compute_transfer_alias(QueueFamilies selection) @private {
    return selection.selected.compute
        && selection.selected.transfer
        && selection.compute == selection.transfer
        && selection.compute_index == selection.transfer_index;
}

fn bool selection_satisfies_request(
    QueueFamilies selection,
    gpu::QueueRequest request,
) @private {
    bool graphics_alias = request.required.graphics
        && ((request.required.compute && graphics_compute_alias(selection))
            || (request.required.transfer && graphics_transfer_alias(selection)));
    bool compute_alias = request.required.compute
        && ((request.required.graphics && graphics_compute_alias(selection))
            || (request.required.transfer && compute_transfer_alias(selection)));
    bool transfer_alias = request.required.transfer
        && ((request.required.graphics && graphics_transfer_alias(selection))
            || (request.required.compute && compute_transfer_alias(selection)));
    return !(request.distinct_roles.graphics && graphics_alias)
        && !(request.distinct_roles.compute && compute_alias)
        && !(request.distinct_roles.transfer && transfer_alias)
        && (!request.single_queue
            || selected_native_identity_count(selection) == 1);
}

fn bool assign_presentation_queue(
    QueueFamilies* selection,
    bool[] presentation_support,
    bool selected_only = false,
) @private {
    if (selection.selected.graphics
        && presentation_support[selection.graphics]) {
        selection.present = selection.graphics;
        selection.present_index = selection.graphics_index;
        selection.presentation = true;
        return true;
    }
    if (selection.selected.compute
        && presentation_support[selection.compute]) {
        selection.present = selection.compute;
        selection.present_index = selection.compute_index;
        selection.presentation = true;
        return true;
    }
    if (selection.selected.transfer
        && presentation_support[selection.transfer]) {
        selection.present = selection.transfer;
        selection.present_index = selection.transfer_index;
        selection.presentation = true;
        return true;
    }
    if (selected_only) return false;
    foreach (family, supported : presentation_support) {
        if (!supported) continue;
        selection.present = (uint)family;
        selection.present_index = 0;
        selection.presentation = true;
        return true;
    }
    return false;
}

fn uint presentation_selection_tier(QueueFamilies selection) @private {
    if (!selection.presentation) return 0;
    if (selection.selected.graphics
        && selection.present == selection.graphics
        && selection.present_index == selection.graphics_index) {
        return 0;
    }
    if (selection.selected.compute
        && selection.present == selection.compute
        && selection.present_index == selection.compute_index) {
        return 1;
    }
    if (selection.selected.transfer
        && selection.present == selection.transfer
        && selection.present_index == selection.transfer_index) {
        return 2;
    }
    return 3;
}

fn uint selected_native_identity_count(QueueFamilies selection) @private {
    uint count;
    if (selection.selected.graphics) count++;
    if (selection.selected.compute && !graphics_compute_alias(selection)) count++;
    if (selection.selected.transfer
        && !graphics_transfer_alias(selection)
        && !compute_transfer_alias(selection)) {
        count++;
    }
    return count;
}

fn uint compute_preference_tier(
    QueueFamilies selection,
    vk::QueueFamilyProperties[] families,
) @private {
    if (!selection.selected.compute) return 0;
    if (selection.selected.graphics
        && selection.graphics == selection.compute) {
        return selection.graphics_index == selection.compute_index ? 2 : 0;
    }
    uint compute_flags = (uint)families[selection.compute].queue_flags;
    bool graphics_capable =
        (compute_flags & (uint)vk::QueueFlagBits.GRAPHICS_BIT) != 0;
    if (!selection.selected.graphics) return graphics_capable ? 1 : 0;
    return graphics_capable ? 3 : 1;
}

fn uint transfer_preference_tier(
    QueueFamilies selection,
    vk::QueueFamilyProperties[] families,
) @private {
    if (!selection.selected.transfer) return 0;
    if (queue_family_is_transfer_only(families[selection.transfer])) return 0;
    if (graphics_transfer_alias(selection)) return 1;
    if (compute_transfer_alias(selection)) return 2;
    if (selection.selected.graphics
        && selection.graphics == selection.transfer) {
        return 3;
    }
    if (selection.selected.compute
        && selection.compute == selection.transfer) {
        return 4;
    }
    return 5;
}

fn uint distinct_selection_tier(
    QueueFamilies selection,
    vk::QueueFamilyProperties[] families,
    gpu::QueueRequest request,
) @private {
    uint tier;
    if (request.distinct_roles.compute) {
        uint flags = (uint)families[selection.compute].queue_flags;
        if ((flags & (uint)vk::QueueFlagBits.GRAPHICS_BIT) != 0) tier++;
    }
    if (request.distinct_roles.transfer
        && !queue_family_is_transfer_only(families[selection.transfer])) {
        tier++;
    }
    return tier;
}

fn bool selection_is_preferred(
    QueueFamilies candidate,
    QueueFamilies current,
    vk::QueueFamilyProperties[] families,
    gpu::QueueRequest request,
) @private {
    uint candidate_tier = presentation_selection_tier(candidate);
    uint current_tier = presentation_selection_tier(current);
    if (candidate_tier != current_tier) return candidate_tier < current_tier;

    candidate_tier = distinct_selection_tier(candidate, families, request);
    current_tier = distinct_selection_tier(current, families, request);
    if (candidate_tier != current_tier) return candidate_tier < current_tier;

    candidate_tier = compute_preference_tier(candidate, families);
    current_tier = compute_preference_tier(current, families);
    if (candidate_tier != current_tier) return candidate_tier < current_tier;

    candidate_tier = transfer_preference_tier(candidate, families);
    current_tier = transfer_preference_tier(current, families);
    if (candidate_tier != current_tier) return candidate_tier < current_tier;

    candidate_tier = selected_native_identity_count(candidate);
    current_tier = selected_native_identity_count(current);
    if (candidate_tier != current_tier) return candidate_tier < current_tier;

    if (candidate.selected.graphics
        && candidate.graphics != current.graphics) {
        return candidate.graphics < current.graphics;
    }
    if (candidate.selected.graphics
        && candidate.graphics_index != current.graphics_index) {
        return candidate.graphics_index < current.graphics_index;
    }
    if (candidate.selected.compute
        && candidate.compute != current.compute) {
        return candidate.compute < current.compute;
    }
    if (candidate.selected.compute
        && candidate.compute_index != current.compute_index) {
        return candidate.compute_index < current.compute_index;
    }
    if (candidate.selected.transfer
        && candidate.transfer != current.transfer) {
        return candidate.transfer < current.transfer;
    }
    if (candidate.selected.transfer
        && candidate.transfer_index != current.transfer_index) {
        return candidate.transfer_index < current.transfer_index;
    }
    if (candidate.presentation && candidate.present != current.present) {
        return candidate.present < current.present;
    }
    if (candidate.presentation
        && candidate.present_index != current.present_index) {
        return candidate.present_index < current.present_index;
    }
    return false;
}

fn uint selectable_queue_count(uint count) @private {
    return count < gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES
        ? count
        : gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES;
}

fn QueueFamilies? pick_queue_families_impl(
    vk::QueueFamilyProperties[] families,
    bool[] presentation_support,
    bool require_presentation,
    bool require_sparse_binding,
    gpu::QueueRequest request,
) @private {
    if ((request.required.graphics
            && !queue_role_is_available(families, gpu::QueueKind.GRAPHICS))
        || (request.required.compute
            && !queue_role_is_available(families, gpu::QueueKind.COMPUTE))
        || (request.required.transfer
            && !queue_role_is_available(families, gpu::QueueKind.TRANSFER))) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    assert(
        !require_presentation || presentation_support.len == families.len,
        "presentation support must cover every queue family"
    );

    QueueFamilies base = {
        .selected = request.required,
    };
    QueueFamilies best;
    bool found;
    usz graphics_family_count = base.selected.graphics ? families.len : 1;
    for (usz graphics_family = 0;
        graphics_family < graphics_family_count;
        graphics_family++) {
        if (base.selected.graphics
            && !queue_family_supports_graphics(families[graphics_family])) {
            continue;
        }
        uint graphics_count = base.selected.graphics
            ? selectable_queue_count(families[graphics_family].queue_count)
            : 1;
        for (uint graphics_index = 0;
            graphics_index < graphics_count;
            graphics_index++) {
            usz compute_family_count = base.selected.compute ? families.len : 1;
            for (usz compute_family = 0;
                compute_family < compute_family_count;
                compute_family++) {
                if (base.selected.compute
                    && !queue_family_supports_compute(families[compute_family])) {
                    continue;
                }
                uint compute_count = base.selected.compute
                    ? selectable_queue_count(families[compute_family].queue_count)
                    : 1;
                for (uint compute_index = 0;
                    compute_index < compute_count;
                    compute_index++) {
                    usz transfer_family_count =
                        base.selected.transfer ? families.len : 1;
                    for (usz transfer_family = 0;
                        transfer_family < transfer_family_count;
                        transfer_family++) {
                        if (base.selected.transfer
                            && !queue_family_supports_transfer(
                                families[transfer_family],
                            )) {
                            continue;
                        }
                        uint transfer_count = base.selected.transfer
                            ? selectable_queue_count(
                                families[transfer_family].queue_count,
                            )
                            : 1;
                        for (uint transfer_index = 0;
                            transfer_index < transfer_count;
                            transfer_index++) {
                            QueueFamilies candidate = base;
                            if (candidate.selected.graphics) {
                                candidate.graphics = (uint)graphics_family;
                                candidate.graphics_index = graphics_index;
                            }
                            if (candidate.selected.compute) {
                                candidate.compute = (uint)compute_family;
                                candidate.compute_index = compute_index;
                            }
                            if (candidate.selected.transfer) {
                                candidate.transfer = (uint)transfer_family;
                                candidate.transfer_index = transfer_index;
                            }
                            candidate.async_compute =
                                candidate.selected.graphics
                                && candidate.selected.compute
                                && !graphics_compute_alias(candidate);
                            if (!selection_satisfies_request(
                                candidate,
                                request,
                            )) {
                                continue;
                            }
                            if (require_presentation
                                && !assign_presentation_queue(
                                    &candidate,
                                    presentation_support,
                                    request.single_queue,
                                )) {
                                continue;
                            }
                            candidate.sparse_binding_queues =
                                sparse_binding_queue_roles(
                                    &candidate,
                                    families,
                                );
                            if (require_sparse_binding
                                && (uint)candidate.sparse_binding_queues == 0) {
                                continue;
                            }
                            if (!found || selection_is_preferred(
                                candidate: candidate,
                                current:   best,
                                families:  families,
                                request:   request,
                            )) {
                                best = candidate;
                                found = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if (!found) return gpu::UNSUPPORTED_FEATURE~;
    return best;
}

fn QueueFamilies? pick_queue_families_for_request(
    vk::QueueFamilyProperties[] families,
    gpu::QueueRequest request,
    bool require_sparse_binding = false,
) {
    return pick_queue_families_impl(
        families:               families,
        presentation_support:   {},
        require_presentation:   false,
        require_sparse_binding: require_sparse_binding,
        request:                request,
    );
}

fn QueueFamilies? pick_queue_families_for_surface_request(
    vk::QueueFamilyProperties[] families,
    bool[] presentation_support,
    gpu::QueueRequest request,
    bool require_sparse_binding = false,
) {
    return pick_queue_families_impl(
        families:               families,
        presentation_support:   presentation_support,
        require_presentation:   true,
        require_sparse_binding: require_sparse_binding,
        request:                request,
    );
}

fn uint requested_queue_count(
    QueueFamilies* selection,
    uint family,
    bool include_presentation,
) {
    uint count;
    if (selection.selected.graphics && selection.graphics == family) {
        count = selection.graphics_index + 1;
    }
    if (selection.selected.compute
        && selection.compute == family
        && count <= selection.compute_index) {
        count = selection.compute_index + 1;
    }
    if (selection.selected.transfer
        && selection.transfer == family
        && count <= selection.transfer_index) {
        count = selection.transfer_index + 1;
    }
    if (include_presentation
        && selection.presentation
        && selection.present == family
        && count <= selection.present_index) {
        count = selection.present_index + 1;
    }
    return count;
}

fn uint append_queue_family(
    uint[] out_families,
    uint count,
    uint family,
) @private {
    foreach (selected : out_families[:count]) {
        if (selected == family) return count;
    }
    out_families[count] = family;
    return count + 1;
}

fn uint selected_device_queue_families(
    QueueFamilies* selection,
    bool include_presentation,
    uint[] out_families,
) {
    uint count;
    if (selection.selected.graphics) {
        count = append_queue_family(out_families, count, selection.graphics);
    }
    if (selection.selected.compute) {
        count = append_queue_family(out_families, count, selection.compute);
    }
    if (selection.selected.transfer) {
        count = append_queue_family(out_families, count, selection.transfer);
    }
    if (include_presentation && selection.presentation) {
        count = append_queue_family(out_families, count, selection.present);
    }
    return count;
}

fn QueueFamilies? select_queue_families(
    vk::PhysicalDevice physical_device,
    gpu::QueueRequest* request = null,
    bool require_sparse_binding = false,
) {
    uint count = 0;
    vk::get_physical_device_queue_family_properties(physical_device, &count, null);
    if (count == 0) return gpu::UNSUPPORTED_FEATURE~;

    @pool() {
        vk::QueueFamilyProperties[] families = mem::talloc_array(vk::QueueFamilyProperties, (sz)count);
        vk::get_physical_device_queue_family_properties(physical_device, &count, families.ptr);
        gpu::QueueRequest resolved = request == null
            ? gpu::internal::default_queue_request()
            : *request;
        return pick_queue_families_for_request(
            families[:count],
            resolved,
            require_sparse_binding,
        );
    };
}

fn QueueFamilies? select_queue_families_for_surface(
    VkRuntimeState* runtime,
    vk::PhysicalDevice physical_device,
    vk::SurfaceKHR surface,
    gpu::QueueRequest* request = null,
    bool require_sparse_binding = false,
) {
    if (runtime == null || runtime.dispatch.surface.get_surface_support == null) {
        return gpu::UNSUPPORTED_FEATURE~;
    }
    uint count = 0;
    vk::get_physical_device_queue_family_properties(physical_device, &count, null);
    if (count == 0) return gpu::UNSUPPORTED_FEATURE~;

    @pool() {
        vk::QueueFamilyProperties[] families =
            mem::talloc_array(vk::QueueFamilyProperties, (sz)count);
        bool[] presentation_support = mem::talloc_array(bool, (sz)count);
        vk::get_physical_device_queue_family_properties(
            physical_device,
            &count,
            families.ptr,
        );
        for (uint index = 0; index < count; index++) {
            uint supported = 0;
            check_surface_result(runtime.dispatch.surface.get_surface_support(
                physical_device,
                index,
                surface,
                &supported,
            ))!;
            presentation_support[index] = supported != 0;
        }
        gpu::QueueRequest resolved = request == null
            ? gpu::internal::default_queue_request()
            : *request;
        return pick_queue_families_for_surface_request(
            families:               families[:count],
            presentation_support:   presentation_support,
            request:                resolved,
            require_sparse_binding: require_sparse_binding,
        );
    };
}

fn bool? vk_supports_queue_request(
    VkRuntimeState* state,
    uint adapter_index,
    gpu::QueueRequest* request,
    void* backend_surface,
    bool require_sparse_binding = false,
    bool require_ray_tracing = false,
) {
    if (state == null || request == null || adapter_index >= state.adapters.len) {
        abort("gpu: corrupt Adapter");
    }

    vk::PhysicalDevice physical_device = state.adapters[adapter_index].physical_device;
    QueueFamilies? selection = backend_surface == null
        ? select_queue_families(
            physical_device,
            request,
            require_sparse_binding,
        )
        : select_queue_families_for_surface(
            runtime:                state,
            physical_device:        physical_device,
            surface:                (vk::SurfaceKHR)backend_surface,
            request:                request,
            require_sparse_binding: require_sparse_binding,
        );
    if (catch selection_fault = selection) {
        if (selection_fault == gpu::UNSUPPORTED_FEATURE) return false;
        return selection_fault~;
    }
    if (require_ray_tracing) {
        vk::QueueFlags graphics_flags = (vk::QueueFlags)0;
        if (selection.selected.graphics) {
            graphics_flags = query_queue_family_flags(
                physical_device,
                selection.graphics,
            )!;
        }
        if (!ray_tracing_queue_selection_compatible(
            &selection,
            graphics_flags,
        )) {
            return false;
        }
    }
    return true;
}

fn uint resource_queue_families(
    VkDeviceState* state,
    gpu::QueueRoles access,
    uint[] out_families,
) {
    uint count;
    if (access.graphics) {
        count = append_queue_family(out_families, count, state.graphics_family);
    }
    if (access.compute) {
        count = append_queue_family(out_families, count, state.compute_family);
    }
    if (access.transfer) {
        count = append_queue_family(out_families, count, state.transfer_family);
    }
    return count;
}

<* Distinct queue families in use, for CONCURRENT-shared resources. *>
fn uint used_queue_families(VkDeviceState* state, uint[] out_families) {
    uint count;
    if (state.selected_queue_roles.graphics) {
        count = append_queue_family(out_families, count, state.graphics_family);
    }
    if (state.selected_queue_roles.compute) {
        count = append_queue_family(out_families, count, state.compute_family);
    }
    if (state.selected_queue_roles.transfer) {
        count = append_queue_family(out_families, count, state.transfer_family);
    }
    return count;
}

<* Selected graphics and private presentation families for swapchain sharing. *>
fn uint swapchain_queue_families(
    VkDeviceState* state,
    uint[] out_families,
) {
    uint count;
    if (state.selected_queue_roles.graphics) {
        count = append_queue_family(
            out_families,
            count,
            state.graphics_family,
        );
    }
    return append_queue_family(
        out_families,
        count,
        state.presentation.family,
    );
}

fn void? bind_queue_completion_role(
    VkDeviceState* state,
    gpu::internal::QueueSelection* selection,
    gpu::QueueKind kind,
) @private {
    if (!queue_role_is_selected(selection.selected, kind)) return;

    uint identity = gpu::internal::queue_selection_id(selection, kind);
    ulong native_id = selected_native_queue(&state.queues, kind);
    QueueCompletionState* completion = &state.queue_completions[identity];
    if (completion.bound) {
        if (completion.native_id != native_id) return gpu::BACKEND_ERROR~;
        return;
    }

    completion.queue_flags = query_queue_family_flags(
        state.physical_device,
        native_queue_family(native_id),
    )!;

    selection.compute_capable[identity] = queue_flags_include(
        completion.queue_flags,
        vk::QueueFlagBits.COMPUTE_BIT,
    );
    completion.native_id = native_id;
    completion.bound = true;
    vk::get_device_queue(
        device:             state.device,
        queue_family_index: native_queue_family(native_id),
        queue_index:        native_queue_index(native_id),
        p_queue:            &completion.queue,
    );
}

fn void? create_queue_completions(
    VkDeviceState* state,
    gpu::internal::QueueSelection* selection,
) @private {
    assert(
        state != null && selection != null && selection.identity_count > 0,
        "queue selection must name at least one queue"
    );
    state.queue_completions = mem::new_array(
        QueueCompletionState,
        (usz)selection.identity_count,
    );
    foreach (&completion : state.queue_completions) {
        completion.submission_mutex.init()!;
        completion.retirement_mutex.init()!;
        completion.submit_scratch = mem::new(QueueSubmitScratch);
        completion.published_sequence.store(0, AtomicOrdering.RELAXED);
        completion.retired_sequence.store(0, AtomicOrdering.RELAXED);
        foreach (&sequence : completion.init_sequence_for) {
            sequence.store(0, AtomicOrdering.RELAXED);
        }
    }

    bind_queue_completion_role(
        state,
        selection,
        gpu::QueueKind.GRAPHICS,
    )!;
    bind_queue_completion_role(
        state,
        selection,
        gpu::QueueKind.COMPUTE,
    )!;
    bind_queue_completion_role(
        state,
        selection,
        gpu::QueueKind.TRANSFER,
    )!;

    if (selection.selected.graphics) {
        state.graphics_completion_id = gpu::internal::queue_selection_id(
            selection,
            gpu::QueueKind.GRAPHICS,
        );
    }
    if (selection.selected.compute) {
        state.compute_completion_id = gpu::internal::queue_selection_id(
            selection,
            gpu::QueueKind.COMPUTE,
        );
    }
    if (selection.selected.transfer) {
        state.transfer_completion_id = gpu::internal::queue_selection_id(
            selection,
            gpu::QueueKind.TRANSFER,
        );
    }

    foreach (identity, &completion : state.queue_completions) {
        if (!completion.bound) return gpu::BACKEND_ERROR~;
        completion.roles = selection.identity_roles[identity];
        completion.timeline = create_private_timeline(state)!;
    }
}

<* Unified mode: one library-owned allocator per bound queue for the
   initialization and swapchain transition lists. *>
fn void? create_internal_command_allocators(VkDeviceState* state) {
    gpu::CommandAllocatorDesc desc = {
        .command_buffer_capacity = gpu::DEFAULT_COMMAND_ALLOCATOR_CAPACITY,
        .debug_name              = "gpu.c3l unified layouts",
    };
    foreach (i, &completion : state.queue_completions) {
        if (!completion.bound) continue;
        gpu::Queue queue = { .id = (uint)i, .roles = completion.roles };
        CommandAllocatorSlot* slot = mem::new(CommandAllocatorSlot);
        if (catch err = initialize_command_allocator_slot(
            state: state,
            queue: queue,
            desc:  &desc,
            slot:  slot,
        )) {
            mem::free(slot);
            return err~;
        }
        if (catch err = slot.mutex.init()) {
            destroy_command_allocator_slot(state, slot);
            mem::free(slot);
            return gpu::BACKEND_ERROR~;
        }
        completion.internal_allocator = slot;
    }
}

fn void destroy_internal_command_allocators(VkDeviceState* state) {
    if (state.queue_completions.ptr == null) return;
    foreach (&completion : state.queue_completions) {
        CommandAllocatorSlot* slot = completion.internal_allocator;
        if (slot == null) continue;
        destroy_command_allocator_slot(state, slot);
        if (slot.mutex.is_initialized()) (void)slot.mutex.destroy();
        mem::free(slot);
        completion.internal_allocator = null;
    }
}

fn void destroy_queue_completions(VkDeviceState* state) @private {
    if (state == null || state.queue_completions.ptr == null) return;
    foreach (&completion : state.queue_completions) {
        completion.published_sequence.store(0, AtomicOrdering.RELAXED);
        completion.retired_sequence.store(0, AtomicOrdering.RELAXED);
        if (completion.timeline != null && state.device != null) {
            vk::destroy_semaphore(state.device, completion.timeline, null);
            completion.timeline = (vk::Semaphore)null;
        }
        if (completion.submission_mutex.is_initialized()) {
            (void)completion.submission_mutex.destroy();
        }
        if (completion.retirement_mutex.is_initialized()) {
            (void)completion.retirement_mutex.destroy();
        }
        if (completion.submit_scratch != null) {
            mem::free(completion.submit_scratch);
            completion.submit_scratch = null;
        }
    }
    mem::free(state.queue_completions.ptr);
    state.queue_completions = {};
}

fn QueueCompletionState* queue_completion_state(
    VkDeviceState* state,
    uint queue_id,
) {
    if (state == null
        || state.queue_completions.ptr == null
        || queue_id >= state.queue_completions.len) {
        abort("gpu: malformed Queue");
    }
    QueueCompletionState* completion = &state.queue_completions[queue_id];
    if (!completion.bound || completion.timeline == null) {
        abort("gpu: malformed Queue");
    }
    return completion;
}

fn uint primary_completion_id(
    VkDeviceState* state,
    gpu::QueueKind kind,
) @private {
    switch (kind) {
        case gpu::QueueKind.COMPUTE:  return state.compute_completion_id;
        case gpu::QueueKind.TRANSFER: return state.transfer_completion_id;
        default:                      return state.graphics_completion_id;
    }
}

fn QueueCompletionState* queue_completion_for_kind(
    VkDeviceState* state,
    gpu::QueueKind kind,
) @private {
    QueueCompletionState* completion = queue_completion_state(
        state,
        primary_completion_id(state, kind),
    );
    bool supported;
    switch (kind) {
        case gpu::QueueKind.GRAPHICS: supported = completion.roles.graphics;
        case gpu::QueueKind.COMPUTE:  supported = completion.roles.compute;
        case gpu::QueueKind.TRANSFER: supported = completion.roles.transfer;
    }
    if (!supported) abort("gpu: mismatched Queue");
    return completion;
}

fn gpu::Queue queue_token_for_kind(
    VkDeviceState* state,
    gpu::QueueKind kind,
) @private {
    QueueCompletionState* completion = queue_completion_for_kind(state, kind);
    return {
        .device = state.owner,
        .id     = primary_completion_id(state, kind),
        .roles  = completion.roles,
    };
}

fn void? require_queue_completion_headroom_with_query(
    VkDeviceState* state,
    QueueCompletionState* completion,
    SemaphoreCounterQueryFn query_fn,
) @private {
    if (completion.next_sequence == gpu::internal::MAX_COMPLETION_SEQUENCE) {
        return gpu::SLOT_TABLE_FULL~;
    }

    ulong prospective = completion.next_sequence + 1;
    ulong completed = completion.retired_sequence.load(
        AtomicOrdering.ACQUIRE,
    );
    ulong limit = state.max_timeline_semaphore_value_difference;
    if (prospective <= completed || prospective - completed <= limit) return;

    check_backend_result(
        state:     state,
        operation: "submit",
        result:    query_queue_timeline(
            state:      state,
            operation:  "submit",
            completion: completion,
            query_fn:   query_fn,
            completed:  &completed,
        ),
    )!;
    retire_observed_queue(state, completion, completed);
    completed = completion.retired_sequence.load(AtomicOrdering.ACQUIRE);
    if (prospective > completed && prospective - completed > limit) {
        return gpu::DEVICE_BUSY~;
    }
}

<* Reserve the next point while holding the queue's submission lock. *>
fn gpu::CompletionPoint? reserve_queue_completion_locked(
    VkDeviceState* state,
    gpu::Queue queue,
) @private {
    if (state == null || queue.device != state.owner) {
        abort("gpu: foreign Queue");
    }
    QueueCompletionState* completion = queue_completion_state(
        state,
        queue.id,
    );
    if ((uint)completion.roles != (uint)queue.roles) {
        abort("gpu: mismatched Queue");
    }
    return gpu::internal::next_completion_point(queue, &completion.next_sequence);
}

fn gpu::CompletionPoint? reserve_queue_completion(
    VkDeviceState* state,
    gpu::Queue queue,
) {
    QueueCompletionState* completion = queue_completion_state(
        state,
        queue.id,
    );
    completion.submission_mutex.lock()!!;
    defer completion.submission_mutex.unlock();
    return reserve_queue_completion_locked(state, queue);
}

fn void cancel_queue_completion_locked(
    VkDeviceState* state,
    gpu::CompletionPoint point,
) @private {
    if (state == null || point.device != state.owner || !point.is_valid()) {
        abort("gpu: foreign CompletionPoint");
    }
    QueueCompletionState* completion = queue_completion_state(
        state,
        gpu::internal::completion_point_queue_id(point),
    );
    ulong sequence = gpu::internal::completion_point_sequence(point);
    ulong published = completion.published_sequence.load(
        AtomicOrdering.ACQUIRE,
    );
    if (sequence != completion.next_sequence || sequence <= published) {
        abort("gpu: corrupt CompletionPoint");
    }
    completion.next_sequence--;
}

<* Publish a point only after its native queue submission succeeds. *>
fn void publish_queue_completion_locked(
    VkDeviceState* state,
    gpu::CompletionPoint point,
) @private {
    if (state == null || point.device != state.owner || !point.is_valid()) {
        abort("gpu: foreign CompletionPoint");
    }
    uint queue_id = gpu::internal::completion_point_queue_id(point);
    ulong sequence = gpu::internal::completion_point_sequence(point);
    QueueCompletionState* completion = queue_completion_state(
        state,
        queue_id,
    );
    ulong published = completion.published_sequence.load(
        AtomicOrdering.ACQUIRE,
    );
    if (sequence != published + 1 || sequence > completion.next_sequence) {
        abort("gpu: corrupt CompletionPoint");
    }
    completion.published_sequence.store(sequence, AtomicOrdering.RELEASE);
}

fn void publish_queue_completion(
    VkDeviceState* state,
    gpu::CompletionPoint point,
) {
    QueueCompletionState* completion = queue_completion_state(
        state,
        gpu::internal::completion_point_queue_id(point),
    );
    completion.submission_mutex.lock()!!;
    defer completion.submission_mutex.unlock();
    publish_queue_completion_locked(state, point);
}

fn QueueCompletionState* published_queue_completion_state(
    VkDeviceState* state,
    uint queue_id,
    ulong sequence,
) @private {
    QueueCompletionState* completion = queue_completion_state(
        state,
        queue_id,
    );
    if (sequence == 0
        || sequence > completion.published_sequence.load(
            AtomicOrdering.ACQUIRE,
        )) {
        abort("gpu: malformed CompletionPoint");
    }
    return completion;
}

<* Selected graphics and private presentation queues used by a swapchain. *>
fn uint swapchain_idle_queues(
    VkDeviceState* state,
    vk::Queue[] out_queues,
) {
    uint count = 0;
    if (state.selected_queue_roles.graphics) {
        out_queues[count++] = state.graphics_queue;
    }
    if (!state.selected_queue_roles.graphics
        || state.presentation.queue != state.graphics_queue) {
        out_queues[count++] = state.presentation.queue;
    }
    return count;
}

<* Aliased semantic roles share the selected queue identity's submission mutex. *>
fn Mutex* queue_mutex_for(VkDeviceState* state, gpu::QueueKind kind) @private {
    QueueCompletionState* completion = queue_completion_for_kind(state, kind);
    return &completion.submission_mutex;
}

fn Mutex* native_queue_mutex_for(VkDeviceState* state, vk::Queue queue) @private {
    foreach (&completion : state.queue_completions) {
        if (completion.bound && completion.queue == queue) {
            return &completion.submission_mutex;
        }
    }
    return &state.presentation.queue_mutex;
}

fn Mutex* present_queue_mutex_for(VkDeviceState* state) @private {
    return native_queue_mutex_for(state, state.presentation.queue);
}

fn ulong next_submit_visit_epoch_locked(VkDeviceState* state) @private {
    if (state.next_submit_visit_epoch == ulong::max) {
        foreach (&cell : state.commands.slots[:state.commands.next_new]) {
            if (cell.used) cell.record.submit_visit_epoch = 0;
        }
        state.next_submit_visit_epoch = 1;
        return 1;
    }
    state.next_submit_visit_epoch++;
    return state.next_submit_visit_epoch;
}

fn CommandRecord*[]? claim_submit_records_locked(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::ExecutableCommandList[] tokens,
    CommandRecord*[] storage,
) @private {
    CommandRecord*[] records = storage[:tokens.len];
    if (tokens.len == 0) return records;

    ulong epoch = next_submit_visit_epoch_locked(state);
    foreach (i, &token : tokens) {
        CommandRecord* record =
            gpu::internal::direct_command_record(
                token.record,
                token.generation,
                token.device_identity,
                gpu::internal::HandleKind.EXECUTABLE_COMMAND_LIST,
            );
        if (record.device != queue.device
            || record.device_state != state) {
            abort("gpu: foreign ExecutableCommandList");
        }
        gpu::internal::executable_record_phase(record)!;
        CommandRecord* backend = record;
        if (backend.queue != queue) abort("gpu: mismatched Queue");
        if (backend.submit_visit_epoch == epoch) {
            return gpu::COMMAND_RECORDING_ERROR~;
        }
        backend.submit_visit_epoch = epoch;
        records[i] = record;
    }
    foreach (record : records) {
        record.state = gpu::internal::CommandState.SUBMITTING;
    }
    return records;
}

fn void rollback_submit_claim(
    VkDeviceState* state,
    CommandRecord*[] records,
) @private {
    {
        state.command_mutex.lock()!!;
        defer state.command_mutex.unlock();
        foreach (record : records) {
            if (record.state == gpu::internal::CommandState.SUBMITTING) {
                record.state = gpu::internal::CommandState.EXECUTABLE;
            }
        }
    }
    foreach (record : records) {
        if (!record.internal) continue;
        record.init_textures = {};
        discard_internal_commands(state, record);
    }
}

<* Unified mode: prepend the acquire transition and append the present
   transition as library-recorded lists; every created list is discarded on
   failure. Texture initialization goes in its own batch
   (`submit_texture_init_batch_locked`). *>
fn CommandRecord*[]? record_unified_batch(
    VkDeviceState* state,
    QueueCompletionState* completion,
    gpu::Queue queue,
    CommandRecord*[] records,
    SwapchainSlot* swapchain,
    QueueSubmitOps* ops,
) @private {
    BarrierEmitOps barrier_ops = barrier_emit_ops_real();
    $if env::TESTING:
        if (ops.swapchain_barrier.emit != null) barrier_ops = ops.swapchain_barrier;
    $endif
    QueueSubmitScratch* scratch = completion.submit_scratch;
    CommandRecord*[2] created;
    usz created_count = 0;
    defer catch {
        for (usz i = 0; i < created_count; i++) {
            discard_internal_commands(state, created[i]);
        }
    }
    usz count = 0;
    if (swapchain != null) {
        CommandRecord* prologue = begin_internal_commands(state, completion, queue)!;
        created[created_count++] = prologue;
        record_swapchain_transition(
            state:   state,
            record:  prologue,
            texture: swapchain.textures[swapchain.pending_image],
            acquire: true,
            ops:     &barrier_ops,
        );
        end_internal_commands(state, prologue)!;
        scratch.batch[count++] = prologue;
    }
    foreach (record : records) scratch.batch[count++] = record;
    if (swapchain != null) {
        CommandRecord* epilogue = begin_internal_commands(state, completion, queue)!;
        created[created_count++] = epilogue;
        record_swapchain_transition(
            state:   state,
            record:  epilogue,
            texture: swapchain.textures[swapchain.pending_image],
            acquire: false,
            ops:     &barrier_ops,
        );
        end_internal_commands(state, epilogue)!;
        scratch.batch[count++] = epilogue;
    }
    return scratch.batch[:count];
}

<* Unified mode: take every pending texture a queue with `roles` may access
   into `take` and return whether init_submit_mutex is now held: it is held
   exactly while the take is non-empty, from the take until the take is
   submitted (`submit_texture_init_batch_locked`) or restored
   (`restore_pending_texture_inits`), so the two look atomic to other
   submits. Lock order: device operation pin > init submit > device/resource
   > pending init, and init submit > queue submission. Only the submit path
   takes it, never with a resource, queue or retirement lock held.

   Fast path, without the mutex: a texture created before this call counts in
   `pending_inits.outstanding` for each of its roles until its initialization
   point is stored in `init_sequence_for` (a seq_cst store before the seq_cst
   decrement) or it is destroyed. A zero load for every role of this queue
   therefore means each such texture's point is already stored, so the wait
   computed later from a seq_cst load of `init_sequence_for` covers it. A
   non-zero load takes the mutex, which waits for an in-flight submitter.
   @param [&out] take
*>
fn bool take_pending_texture_inits(
    VkDeviceState* state,
    gpu::QueueRoles roles,
    PendingInitTake* take,
) @private {
    *take = {};
    if (!state.pending_inits.has_outstanding(roles)) return false;
    state.init_submit_mutex.lock()!!;
    *take = retain_pending_texture_inits(state, roles);
    if (take.handles.len > 0) return true;
    state.init_submit_mutex.unlock();
    return false;
}

<* Unified mode: record one initialization list for the textures of `take`
   and submit it as a batch of its own, which waits on nothing but an earlier
   sparse bind on the same queue, so other queues that wait for it wait only
   for this queue's earlier work. Requires the queue's submission lock and
   init_submit_mutex.

   Once the native submit succeeds, its point is stored in
   `init_sequence_for` for every other queue identity that may access the
   textures and the take is settled, both before the record and the point are
   published: from then on a retirement on any thread may unpin the textures
   and free the array, which the record owns. Waiting on the point is valid
   as soon as its signal is submitted. On success the take is emptied; on
   failure it is unchanged and the caller restores it. *>
fn void? submit_texture_init_batch_locked(
    VkDeviceState* state,
    QueueCompletionState* completion,
    gpu::Queue queue,
    PendingInitTake* take,
    QueueSubmitOps* ops,
) @private {
    CommandRecord* record = begin_internal_commands(state, completion, queue)!;
    defer catch discard_internal_commands(state, record);
    record_texture_init_barriers(state, record, take.handles);
    end_internal_commands(state, record)!;

    vk::CommandBufferSubmitInfo command_info = vk::command_buffer_submit_info()
        .set_command_buffer(record.command_buffer);
    vk::SemaphoreSubmitInfo signal_info = vk::semaphore_submit_info()
        .set_semaphore(completion.timeline)
        .set_stage_mask(vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT);
    vk::SubmitInfo2 submit = vk::submit_info2()
        .set_command_buffer_infos((&command_info)[:1]);
    vk::SemaphoreSubmitInfo sparse_wait;
    if (completion.pending_sparse_sequence > 0) {
        sparse_wait = vk::semaphore_submit_info()
            .set_semaphore(completion.timeline)
            .set_value(completion.pending_sparse_sequence)
            .set_stage_mask(vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT);
        submit = submit.set_wait_semaphore_infos((&sparse_wait)[:1]);
    }

    drain_queue_if_needed_with_query(
        state,
        completion,
        ops.counter_query,
    )!;
    require_queue_completion_headroom_with_query(
        state:      state,
        completion: completion,
        query_fn:   ops.counter_query,
    )!;
    gpu::CompletionPoint point = reserve_queue_completion_locked(
        state,
        queue,
    )!;
    ulong sequence = gpu::internal::completion_point_sequence(point);
    signal_info.value = sequence;
    submit = submit.set_signal_semaphore_infos((&signal_info)[:1]);
    // A lost device consumes the batch without native work, like the
    // caller's batch; the point is complete once published.
    if (!device_lost(state)) {
        vk::Result result = ops.submit(
            completion.queue,
            1,
            &submit,
            (vk::Fence)null,
        );
        if (!absorb_device_loss(state, "submit", result)
            && result != vk::Result.SUCCESS) {
            cancel_queue_completion_locked(state, point);
            check_backend_result(
                state:     state,
                operation: "submit",
                result:    result,
            )!;
        }
    }

    gpu::QueueRoles[gpu::internal::MAX_SELECTED_QUEUE_IDENTITIES] identity_roles;
    foreach (i, &other : state.queue_completions) {
        if (other.bound) identity_roles[i] = other.roles;
    }
    uint targets = texture_init_targets(
        identity_roles[:state.queue_completions.len],
        queue.id,
        take.roles(),
    );
    foreach (i, &sequence_for : completion.init_sequence_for) {
        if ((targets & (1u << (uint)i)) == 0) continue;
        sequence_for.store(sequence, AtomicOrdering.SEQ_CONSISTENT);
    }
    state.pending_inits.settle(take);

    record.init_textures = take.handles;
    *take = {};
    completion.retirement_mutex.lock()!!;
    publish_pending_commands_locked(
        state,
        completion,
        (&record)[:1],
        point,
    );
    completion.retirement_mutex.unlock();
    record.state = gpu::internal::CommandState.SUBMITTED;
    publish_queue_completion_locked(state, point);
    $if env::TESTING:
        reach_submission_checkpoint(
            ops,
            SubmissionCheckpoint.INIT_PUBLISHED,
        );
    $endif
}

<* Unified mode: wait for other queues' published texture initializations
   that this queue may touch and that neither retired nor an application
   wait at every stage already covers. Requires the queue's submission lock;
   `take_pending_texture_inits` explains why the loads see every
   initialization of a texture created before the submit call. *>
fn usz append_texture_init_wait_infos(
    VkDeviceState* state,
    gpu::Queue queue,
    vk::SemaphoreSubmitInfo[] waits,
    usz next_wait,
    ResolvedCompletionWait[] completion_waits,
) @private {
    if (!state.unified_layouts) return next_wait;
    foreach (i, &source : state.queue_completions) {
        if ((uint)i == queue.id || !source.bound) continue;
        ulong sequence = source.init_sequence_for[queue.id].load(
            AtomicOrdering.SEQ_CONSISTENT,
        );
        if (sequence == 0) continue;
        ulong covered = 0;
        foreach (&wait : completion_waits) {
            if (wait.source != source || wait.sequence <= covered) continue;
            if (((ulong)wait.stages
                & (ulong)vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT) == 0) {
                continue;
            }
            covered = wait.sequence;
        }
        if (!texture_init_wait_needed(
            sequence,
            source.retired_sequence.load(AtomicOrdering.ACQUIRE),
            covered,
        )) {
            continue;
        }
        waits[next_wait++] = vk::semaphore_submit_info()
            .set_semaphore(source.timeline)
            .set_value(sequence)
            .set_stage_mask(vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT);
    }
    return next_wait;
}

fn SubmitInputs? resolve_and_claim_submit_inputs(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::SubmitDesc* desc,
    QueueCompletionState* target,
    ResolvedCompletionWait[] completion_wait_storage,
    CommandRecord*[] record_storage,
) {
    SubmitInputs inputs;
    gpu::Device device = queue.device;
    bool has_readiness = desc.readiness != gpu::SWAPCHAIN_READINESS_INVALID;
    if (has_readiness) {
        if (!desc.readiness.is_valid()
            || desc.readiness.device != device) {
            abort("gpu: foreign SwapchainReadiness");
        }
        if (state.unified_layouts) {
            inputs.readiness_stages =
                vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT;
        } else {
            inputs.readiness_stages = submit_wait_stages_to_vk(
                stages:         desc.readiness_before,
                flags:          target.queue_flags,
                generated_work: false,
                ray_queries:    state.acceleration_structures_enabled,
                ray_tracing_pipelines: state.ray_tracing_pipelines_enabled,
                mesh_shaders:   state.mesh_shaders_enabled,
                task_shaders:   state.task_shaders_enabled,
            );
        }
        gpu::SwapchainHandle handle = swapchain_handle_from_readiness(
            state,
            desc.readiness,
        );
        inputs.swapchain = state.presentation.swapchains.get(handle);
        swapchain_submit_guard(
            acquire_pending:      inputs.swapchain.acquire_pending,
            readiness_consumed:   inputs.swapchain.readiness_consumed,
            expected_acquisition: inputs.swapchain.acquisition,
            provided_acquisition: swapchain_readiness_acquisition(
                desc.readiness,
            ),
        )!;
    }

    if (desc.completion_waits.len > 0) {
        inputs.completion_waits = completion_wait_storage[
            :desc.completion_waits.len
        ];
        foreach (i, wait : desc.completion_waits) {
            gpu::CompletionPoint point = wait.point;
            if (point.device != device) abort("gpu: foreign CompletionPoint");
            ulong sequence = gpu::internal::completion_point_sequence(point);
            QueueCompletionState* source = published_queue_completion_state(
                state,
                gpu::internal::completion_point_queue_id(point),
                sequence,
            );
            vk::PipelineStageFlags2 stages = submit_wait_stages_to_vk(
                stages:         wait.before,
                flags:          target.queue_flags,
                generated_work: state.generated_work.enabled,
                ray_queries:    state.acceleration_structures_enabled,
                ray_tracing_pipelines: state.ray_tracing_pipelines_enabled,
                mesh_shaders:   state.mesh_shaders_enabled,
                task_shaders:   state.task_shaders_enabled,
            );
            inputs.completion_waits[i] = {
                .source   = source,
                .stages   = stages,
                .sequence = sequence,
            };
        }
    }

    if (desc.command_lists.len > 0) {
        state.command_mutex.lock()!!;
        defer state.command_mutex.unlock();
        inputs.records = claim_submit_records_locked(
            state,
            queue,
            desc.command_lists,
            record_storage,
        )!;
    }

    return inputs;
}

fn usz append_completion_wait_infos(
    vk::SemaphoreSubmitInfo[] waits,
    usz next_wait,
    ResolvedCompletionWait[] completion_waits,
) @private {
    foreach (&wait : completion_waits) {
        waits[next_wait++] = vk::semaphore_submit_info()
            .set_semaphore(wait.source.timeline)
            .set_value(wait.sequence)
            .set_stage_mask(wait.stages);
    }
    return next_wait;
}

fn void reach_submission_checkpoint(
    QueueSubmitOps* ops,
    SubmissionCheckpoint checkpoint,
) @feat(TESTING) {
    if (ops.checkpoint == null) return;
    ops.checkpoint(ops.checkpoint_user_data, checkpoint);
}

<* Submit executable command lists and signal the queue-owned completion
   timeline. Preparation and native failure leave every token retryable. *>
fn gpu::CompletionPoint? vk_submit_with_ops(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::SubmitDesc* desc,
    QueueSubmitOps* ops,
) @private {
    gpu::CompletionPoint submitted;
    vk::SemaphoreSubmitInfo[2] signal_infos;

    QueueCompletionState* completion = queue_completion_state(
        state,
        queue.id,
    );
    QueueSubmitScratch* scratch = completion.submit_scratch;
    if (scratch == null) unreachable();
    // Unified mode: pending textures are taken before the queue lock, since
    // the take pins them under the resource lock, but initialized only once
    // the caller's inputs are valid, so a rejected submit leaves no GPU work.
    // The unlock is registered before the restore, so a restore runs with
    // init_submit_mutex held.
    PendingInitTake init_take;
    bool init_locked = state.unified_layouts && take_pending_texture_inits(
        state,
        completion.roles,
        &init_take,
    );
    defer {
        if (init_locked) state.init_submit_mutex.unlock();
    }
    defer catch restore_pending_texture_inits(state, &init_take);
    completion.submission_mutex.lock()!!;
    defer completion.submission_mutex.unlock();

    SubmitInputs inputs = resolve_and_claim_submit_inputs(
        state:  state,
        queue:  queue,
        desc:   desc,
        target: completion,
        completion_wait_storage: scratch.completion_waits[..],
        record_storage:          scratch.records[..],
    )!;
    vk::SubmitInfo2 submit = vk::submit_info2();
    CommandRecord*[] records = inputs.records;
    bool claimed = records.len > 0;
    defer catch {
        if (claimed) rollback_submit_claim(state, records);
    }
    if (init_locked) {
        submit_texture_init_batch_locked(
            state:      state,
            completion: completion,
            queue:      queue,
            take:       &init_take,
            ops:        ops,
        )!;
        state.init_submit_mutex.unlock();
        init_locked = false;
    }
    if (state.unified_layouts) {
        records = record_unified_batch(
            state:      state,
            completion: completion,
            queue:      queue,
            records:    records,
            swapchain:  inputs.swapchain,
            ops:        ops,
        )!;
        claimed = records.len > 0;
    }

    if (records.len > 0) {
        foreach (i, record : records) {
            scratch.command_buffer_infos[i] = vk::command_buffer_submit_info()
                .set_command_buffer(
                    record.command_buffer,
                );
        }
        submit = submit.set_command_buffer_infos(
            scratch.command_buffer_infos[:records.len],
        );
    }

    SwapchainSlot* swapchain = inputs.swapchain;
    bool waits_for_sparse_bind = completion.pending_sparse_sequence > 0;
    usz next_wait = append_completion_wait_infos(
        waits:            scratch.wait_infos[..],
        next_wait:        0,
        completion_waits: inputs.completion_waits,
    );
    if (swapchain != null) {
        scratch.wait_infos[next_wait++] = vk::semaphore_submit_info()
            .set_semaphore(swapchain.pending_acquire_semaphore)
            .set_stage_mask(inputs.readiness_stages);
    }
    if (waits_for_sparse_bind) {
        scratch.wait_infos[next_wait++] = vk::semaphore_submit_info()
            .set_semaphore(completion.timeline)
            .set_value(completion.pending_sparse_sequence)
            .set_stage_mask(
                vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT,
            );
    }
    next_wait = append_texture_init_wait_infos(
        state:            state,
        queue:            queue,
        waits:            scratch.wait_infos[..],
        next_wait:        next_wait,
        completion_waits: inputs.completion_waits,
    );
    if (next_wait > 0) {
        submit = submit.set_wait_semaphore_infos(
            scratch.wait_infos[:next_wait],
        );
    }

    usz signal_count = (usz)(swapchain != null ? 1 : 0) + 1;
    usz next_signal;
    if (swapchain != null) {
        signal_infos[next_signal++] = vk::semaphore_submit_info()
            .set_semaphore(
                swapchain.present_semaphores[swapchain.pending_image],
            )
            .set_stage_mask(
                vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT,
            );
    }

    vk::SemaphoreSubmitInfo* completion_signal =
        &signal_infos[next_signal++];
    *completion_signal = vk::semaphore_submit_info()
        .set_semaphore(completion.timeline)
        .set_stage_mask(
            vk::PipelineStageFlagBits2.STAGE_2_ALL_COMMANDS_BIT,
        );
    submit = submit.set_signal_semaphore_infos(
        signal_infos[:signal_count],
    );

    drain_queue_if_needed_with_query(
        state,
        completion,
        ops.counter_query,
    )!;
    require_queue_completion_headroom_with_query(
        state:      state,
        completion: completion,
        query_fn:   ops.counter_query,
    )!;
    gpu::CompletionPoint point = reserve_queue_completion_locked(
        state,
        queue,
    )!;
    completion_signal.value = gpu::internal::completion_point_sequence(point);

    // A lost device consumes the inputs without native work; the point is
    // complete as soon as it is published.
    bool lost = device_lost(state);
    if (!lost) {
        vk::Result result = ops.submit(
            completion.queue,
            1,
            &submit,
            (vk::Fence)null,
        );
        if (absorb_device_loss(state, "submit", result)) {
            lost = true;
        } else if (result != vk::Result.SUCCESS) {
            cancel_queue_completion_locked(state, point);
            check_backend_result(
                state:     state,
                operation: "submit",
                result:    result,
            )!;
        }
    }
    if (waits_for_sparse_bind) completion.pending_sparse_sequence = 0;

    $if env::TESTING:
        reach_submission_checkpoint(
            ops,
            SubmissionCheckpoint.NATIVE_ACCEPTED,
        );
    $endif

    completion.retirement_mutex.lock()!!;
    publish_pending_commands_locked(
        state,
        completion,
        records,
        point,
    );
    completion.retirement_mutex.unlock();
    $if env::TESTING:
        reach_submission_checkpoint(
            ops,
            SubmissionCheckpoint.BATCHES_PUBLISHED,
        );
    $endif
    if (swapchain != null) {
        commit_swapchain_submit(swapchain, point);
    }
    foreach (record : records) {
        record.state = gpu::internal::CommandState.SUBMITTED;
    }
    publish_queue_completion_locked(state, point);
    if (lost) retire_observed_queue(state, completion, ulong::max);
    $if env::TESTING:
        reach_submission_checkpoint(
            ops,
            SubmissionCheckpoint.TOKEN_PUBLISHED,
        );
    $endif
    submitted = point;
    claimed = false;
    return submitted;
}

fn gpu::CompletionPoint? vk_submit_with_queries(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::SubmitDesc* desc,
    QueueSubmit2Fn submit_fn,
    SemaphoreCounterQueryFn counter_query_fn,
) @private {
    QueueSubmitOps ops = {
        .submit        = submit_fn,
        .counter_query = counter_query_fn,
    };
    return vk_submit_with_ops(
        state: state,
        queue: queue,
        desc:  desc,
        ops:   &ops,
    );
}

fn gpu::CompletionPoint? vk_submit_with_checkpoint(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::SubmitDesc* desc,
    QueueSubmit2Fn submit_fn,
    SubmissionCheckpointFn checkpoint,
    void* user_data,
) @feat(TESTING) {
    QueueSubmitOps ops = {
        .submit               = submit_fn,
        .counter_query        = &real_semaphore_counter_query,
        .checkpoint_user_data = user_data,
        .checkpoint           = checkpoint,
    };
    return vk_submit_with_ops(
        state: state,
        queue: queue,
        desc:  desc,
        ops:   &ops,
    );
}

fn gpu::CompletionPoint? vk_submit_with(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::SubmitDesc* desc,
    QueueSubmit2Fn submit_fn,
) @private {
    return vk_submit_with_queries(
        state:            state,
        queue:            queue,
        desc:             desc,
        submit_fn:        submit_fn,
        counter_query_fn: &real_semaphore_counter_query,
    );
}

fn gpu::CompletionPoint? vk_submit(
    VkDeviceState* state,
    gpu::Queue queue,
    gpu::SubmitDesc* desc,
) {
    return vk_submit_with(state, queue, desc, &real_queue_submit2);
}

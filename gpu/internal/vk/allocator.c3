module gpu::internal::vk @private;

import gpu::internal @public;
import gpu @public;
import vk;
import vma;
import std::core::mem;

<* Create the per-device VMA allocator. VMA is built with static Vulkan
   functions, which resolve to the entry points vk.c3l defines over the loader
   it opened at run time, so it needs no function table (`vulkan_functions = null`). The buffer-device-address flag is
   mandatory; the memory-budget flag tracks the enabled extension. *>
fn void? create_vk_allocator(VkDeviceState* state) {
    vma::AllocatorCreateInfo info = {
        .instance           = state.instance,
        .physical_device    = state.physical_device,
        .device             = state.device,
        .vulkan_api_version = API_VERSION_1_3,
        .vulkan_functions   = null,
        .flags = {
            .buffer_device_address = true,
            .ext_memory_budget     = state.memory_budget_enabled,
            .khr_maintenance5       = state.generated_work.enabled,
        },
    };
    check_backend_create_result(vma::create_allocator(&info, &state.allocator))!;
}

fn bool local_heap(vk::MemoryHeap* heap) @private {
    return ((uint)heap.flags & (uint)vk::MemoryHeapFlagBits.DEVICE_LOCAL_BIT) != 0;
}

<* Map the chosen memory type, including on devices with a second local BAR heap. *>
fn uint? preferred_heap_index(vk::PhysicalDeviceMemoryProperties* properties, uint type_index) {
    if (type_index >= properties.memory_type_count || type_index >= vk::MAX_MEMORY_TYPES) return gpu::UNSUPPORTED_FEATURE~;

    uint heap = properties.memory_types[type_index].heap_index;
    if (heap >= properties.memory_heap_count || heap >= gpu::MAX_MEMORY_HEAPS || !local_heap(&properties.memory_heaps[heap])) {
        return gpu::UNSUPPORTED_FEATURE~;
    }

    return heap;
}

<* Ask VMA once, without allocating GPU memory. A missing estimate never prevents device creation. *>
fn void select_device_heap(VkDeviceState* state) {
    state.device_heap_known = false;
    state.device_heap = 0;

    vk::PhysicalDeviceMemoryProperties properties;
    vk::get_physical_device_memory_properties(state.physical_device, &properties);

    uint[MAX_QUEUE_FAMILIES] families;
    uint count = used_queue_families(state, families[..]);
    gpu::AllocationDesc desc = { .size = 1024 * 1024, .memory_class = GPU_PRIVATE, .access = state.selected_queue_roles };
    vk::BufferCreateInfo buffer = allocation_buffer_create_info(
        desc:                            &desc,
        queue_families:                  families[:count],
        acceleration_structures_enabled: state.acceleration_structures_enabled,
        ray_tracing_pipelines_enabled:   state.ray_tracing_pipelines_enabled,
    );

    vma::AllocationCreateInfo allocation = memory_class_to_vma(desc.memory_class);
    uint index;
    if (state.allocator.find_memory_type_index_for_buffer_info(&buffer, &allocation, &index) != vk::Result.SUCCESS) return;

    uint? heap = preferred_heap_index(&properties, index);
    if (catch heap) return;

    gpu::TextureDesc desc_image = {
        .width = 64, .height = 64, .format = RGBA8_UNORM,
        .usage = { .sampled, .storage },
        .access = state.selected_queue_roles,
    };
    bool? supported = texture_desc_supported(state, &desc_image);
    if (catch supported) return;

    if (supported) {
        vk::ImageCreateInfo image = make_texture_create_info(&desc_image, families[:count]);
        if (state.allocator.find_memory_type_index_for_image_info(&image, &allocation, &index) != vk::Result.SUCCESS) return;

        uint? image_heap = preferred_heap_index(&properties, index);
        if (catch image_heap) return;
        if (image_heap != heap) return;
    }

    state.device_heap = heap;
    state.device_heap_known = true;
}

<* Read driver pressure independently from VMA's retained blocks. *>
fn gpu::MemoryHeapBudget heap_snapshot(
    vk::MemoryHeap* heap,
    vma::Budget* allocated,
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT* driver,
    uint index,
) {
    // Some drivers report zero usage even while allocator blocks are resident.
    bool have_usage = driver && (driver.heap_usage[index] || !allocated.statistics.block_bytes);
    bool have_budget = driver && driver.heap_budget[index];
    ulong usage = have_usage ? (ulong)driver.heap_usage[index] : (ulong)allocated.usage;
    ulong budget = have_budget ? (ulong)driver.heap_budget[index] : (ulong)allocated.budget;

    return {
        .device_local     = local_heap(heap),
        .estimated        = !have_usage || !have_budget || budget > heap.size,
        .usage            = usage,
        .budget           = budget > heap.size ? (ulong)heap.size : budget,
        .allocation_bytes = (ulong)allocated.statistics.allocation_bytes,
        .block_bytes      = (ulong)allocated.statistics.block_bytes,
    };
}

fn gpu::MemoryStats vk_get_memory_stats(VkDeviceState* state) {
    if (state.allocator == null) abort("gpu: corrupt Device");

    vk::PhysicalDeviceMemoryBudgetPropertiesEXT driver = vk::physical_device_memory_budget_properties_ext();
    vk::PhysicalDeviceMemoryProperties2 properties = vk::physical_device_memory_properties2();
    if (state.memory_budget_enabled) properties.p_next = &driver;

    vk::get_physical_device_memory_properties2(state.physical_device, &properties);
    uint heap_count = properties.memory_properties.memory_heap_count;
    if (heap_count > (uint)gpu::MAX_MEMORY_HEAPS) heap_count = (uint)gpu::MAX_MEMORY_HEAPS;

    vma::Budget[vk::MAX_MEMORY_HEAPS] budgets;
    state.allocator.get_heap_budgets(&budgets[0]);

    gpu::MemoryStats stats = {
        .heap_count = heap_count,
        .device_heap = state.device_heap,
        .device_heap_known = state.device_heap_known,
        .memory_budget_supported = state.memory_budget_enabled,
    };

    for (uint i = 0; i < heap_count; i++) {
        stats.heaps[i] = heap_snapshot(
            heap:      &properties.memory_properties.memory_heaps[i],
            allocated: &budgets[i],
            driver:    state.memory_budget_enabled ? &driver : null,
            index:     i,
        );
        stats.live_allocation_count += (ulong)budgets[i].statistics.allocation_count;
    }

    stats.texture_view_count = state.shader_heap.descriptors.texture_view_count;
    stats.texture_capacity = (uint)state.textures.slots.len;
    stats.allocation_capacity = (uint)state.allocations.slots.len;
    stats.acceleration_structure_capacity = (uint)state.acceleration_structures.slots.len;
    if (state.textures.slots.ptr != null) {
        foreach (&cell : state.textures.slots[:state.textures.next_new]) {
            if (cell.used) stats.texture_count++;
        }
    }

    return stats;
}

fn String vk_build_memory_report(VkDeviceState* state, bool detailed) {
    if (state.allocator == null) abort("gpu: corrupt Device");

    ZString vma_string;
    state.allocator.build_stats_string(&vma_string, detailed ? vk::TRUE : vk::FALSE);
    defer state.allocator.free_stats_string(vma_string);
    return vma_string.str_view().copy(mem);
}

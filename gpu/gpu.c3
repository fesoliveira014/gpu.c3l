module gpu;

import gpu::internal @public;
import gpu::internal::vk @public;
import std::atomic;
import std::atomic::types;

// ---- Handle predicates ----

<* Test whether the device handle differs from the invalid zero sentinel.
   @return "True for a nonzero handle; this does not prove live provenance." *>
fn bool Device.is_valid(self) => (ulong)self != 0;

// Owner-bearing handles require both fields to be nonzero.
<* Test whether the allocation token has nonzero owner and generation fields.
   @return "True for a structurally valid token; this does not prove live provenance." *>
fn bool GpuAllocation.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete allocation identities.
   @return "True when owner, index, and generation are equal." *>
fn bool GpuAllocation.equals(self, GpuAllocation other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the texture handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool TextureHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete texture identities.
   @return "True when owner, index, and generation are equal." *>
fn bool TextureHandle.equals(self, TextureHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether an acceleration-structure handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool AccelerationStructureHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete acceleration-structure identities.
   @return "True when owner, index, and generation are equal." *>
fn bool AccelerationStructureHandle.equals(self, AccelerationStructureHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the attachment-view handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool AttachmentViewHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete attachment-view identities.
   @return "True when owner, index, and generation are equal." *>
fn bool AttachmentViewHandle.equals(self, AttachmentViewHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the texture view has a nonzero owner, index, and generation.
   @return "True for a structurally valid view; this does not prove live provenance." *>
fn bool TextureView.is_valid(self) {
    return self.owner != 0 && self.index.is_valid() && self.generation != 0;
}

<* Compare complete texture-view identities.
   @return "True when owner, index, and generation are equal." *>
fn bool TextureView.equals(self, TextureView other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether an acceleration-structure view has nonzero ownership, index,
   and generation fields.
   @return "True for a structurally valid view; this does not prove live provenance." *>
fn bool AccelerationStructureView.is_valid(self) {
    return self.owner != 0 && self.index.is_valid() && self.generation != 0;
}

<* Compare complete acceleration-structure-view identities.
   @return "True when owner, index, and generation are equal." *>
fn bool AccelerationStructureView.equals(self, AccelerationStructureView other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the pipeline handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool PipelineHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete pipeline identities.
   @return "True when owner, index, and generation are equal." *>
fn bool PipelineHandle.equals(self, PipelineHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the swapchain handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool SwapchainHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete swapchain identities.
   @return "True when owner, index, and generation are equal." *>
fn bool SwapchainHandle.equals(self, SwapchainHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the command-allocator handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool CommandAllocatorHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete command-allocator identities.
   @return "True when owner, index, and generation are equal." *>
fn bool CommandAllocatorHandle.equals(self, CommandAllocatorHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test whether the timestamp-pool handle has nonzero owner and generation fields.
   @return "True for a structurally valid handle; this does not prove live provenance." *>
fn bool TimestampPoolHandle.is_valid(self) => self.owner != 0 && self.generation != 0;

<* Compare complete timestamp-pool identities.
   @return "True when owner, index, and generation are equal." *>
fn bool TimestampPoolHandle.equals(self, TimestampPoolHandle other) @operator(==) {
    return self.owner == other.owner
        && self.index == other.index
        && self.generation == other.generation;
}

<* Test only whether this value differs from the invalid token sentinel.
   This does not validate live provenance or recording phase.
   @return "True for a structurally valid recording token." *>
fn bool CommandList.is_valid(&self) => self.record != null && self.generation != 0 && self.device_identity != 0;

<* Test only whether this value differs from the invalid token sentinel.
   This does not validate live provenance or executable phase.
   @return "True for a structurally valid executable token." *>
fn bool ExecutableCommandList.is_valid(&self) =>
    self.record != null
        && self.generation != 0
        && self.device_identity != 0;

<* Test whether a texture heap index differs from the invalid zero sentinel.
   @return "True for a nonzero index; this does not prove live provenance." *>
fn bool TextureIndex.is_valid(self) => (uint)self != 0;

<* Test whether a sampler heap index differs from the invalid zero sentinel.
   @return "True for a nonzero index; this does not prove live provenance." *>
fn bool SamplerIndex.is_valid(self) => (uint)self != 0;

<* Test whether an acceleration-structure heap index differs from zero.
   @return "True for a nonzero index; this does not prove live provenance." *>
fn bool AccelerationStructureIndex.is_valid(self) => (uint)self != 0;

<* Test whether the runtime token differs from the invalid zero value.
   @return "True for a nonzero token; this does not prove live provenance." *>
fn bool Runtime.is_valid(self) => (ulong)self != 0;

// ---- Runtime and devices ----

<* Test whether the adapter token differs from the invalid zero value.
   @return "True for a nonzero token; this does not prove live provenance." *>
fn bool Adapter.is_valid(self) => (ulong)self != 0;

<* Return one borrowed adapter from this runtime-owned view.
   @param index : "Zero-based index within the view."
   @return "A borrowed adapter valid until runtime destruction."
   @require self != null : "self must not be null"
   @require index < self.count : "index must be less than the adapter count" *>
fn Adapter AdapterList.get(&self, uint index) {
    gpu::internal::RuntimeData* data = gpu::internal::require_runtime(&self.runtime);
    assert(index < data.adapter_count, "index must be less than the runtime adapter count");
    return {
        .adapter_index      = (ushort)index,
        .runtime_index      = (ushort)self.runtime.index,
        .runtime_generation = self.runtime.generation,
    };
}

<* Test whether the surface token differs from the invalid zero value.
   @return "True for a nonzero token; this does not prove live provenance." *>
fn bool Surface.is_valid(self) => (ulong)self != 0;

<* Test whether a queue has a structurally valid owning device.
   @return "True for a structurally valid queue; this does not prove live provenance." *>
fn bool Queue.is_valid(self) => self.device.is_valid();

<* Compare complete selected-queue identities.
   @return "True when device, identity, and roles are equal." *>
fn bool Queue.equals(self, Queue other) @operator(==) {
    return self.device == other.device
        && self.id == other.id
        && (uint)self.roles == (uint)other.roles;
}

<* Initialize backend discovery. Importing gpu performs no initialization.
   The first successful call opens the system Vulkan loader, which stays open
   until the process exits; a machine without one gets BACKEND_LOADER_MISSING.
   The descriptor is borrowed only for the call; callback user data must remain
   valid for every callback until runtime destruction.
   @param desc : "Borrowed runtime configuration."
   @return "An owning runtime token, or a recoverable initialization or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::runtime_desc_valid(desc) : "desc capacities must not exceed MAX_SHADER_HEAP_CAPACITY and desc.pipeline_cache_data must have a pointer when nonempty" *>
fn Runtime? create_runtime(RuntimeDesc* desc) {
    return gpu::internal::vk::create_vk_runtime(desc);
}

<* Destroy a runtime.
   Preconditions: every surface and device owned by it is destroyed.
   Always checked: live identity and dependent counts.
   Runtime failures: RESOURCE_IN_USE preserves the runtime for retry.
   @param runtime : "Owning token to destroy; success replaces it with the invalid value. The zero handle is a no-op."
   @return "Success, or a recoverable resource-in-use fault." *>
fn void? destroy_runtime(Runtime* runtime) {
    if (runtime != null && !runtime.is_valid()) return;
    gpu::internal::RuntimeData* data = gpu::internal::require_runtime(runtime);
    if (data.live_surface_count > 0 || data.live_device_count.load(AtomicOrdering.ACQUIRE) > 0) {
        return RESOURCE_IN_USE~;
    }
    gpu::internal::vk::VkRuntimeState* state = data.state;
    data.state = null;
    data.adapter_count = 0;
    data.used = false;
    *runtime = RUNTIME_INVALID;
    gpu::internal::vk::destroy_vk_runtime_state(state);
}

<* Return an allocation-free view of the runtime's borrowed adapters.
   @param runtime : "Live runtime whose immutable adapter cache is borrowed."
   @return "A runtime-owned adapter view." *>
fn AdapterList enumerate_adapters(Runtime* runtime) {
    gpu::internal::RuntimeData* data =
        gpu::internal::require_runtime(runtime);
    return {
        .runtime = *runtime,
        .count   = data.adapter_count,
    };
}

<* Query backend-neutral information for a borrowed adapter.
   Returned strings are read-only and remain valid until runtime destruction.
   @param adapter : "Borrowed adapter token."
   @return "Cached adapter information." *>
fn AdapterInfo get_adapter_info(Adapter* adapter) {
    gpu::internal::RuntimeData* data =
        gpu::internal::require_adapter(adapter);
    return gpu::internal::vk::vk_get_adapter_info(
        data.state,
        adapter.adapter_index,
    );
}

<* Query backend and driver identity for diagnostics and logging.
   Returned strings are read-only and remain valid until runtime destruction.
   @param adapter : "Borrowed adapter token."
   @return "Cached diagnostic identity." *>
fn AdapterDiagnostics get_adapter_diagnostics(Adapter* adapter) {
    gpu::internal::RuntimeData* data =
        gpu::internal::require_adapter(adapter);
    return gpu::internal::vk::vk_get_adapter_diagnostics(
        data.state,
        adapter.adapter_index,
    );
}

<* Query semantic descriptor support without enabling device state.
   A requirement the adapter cannot meet is reported in the result, with
   `unmet_requirement` as a borrowed static label; for the device baseline it
   names the missing driver feature or extension. Ray queries and ray-tracing
   pipelines need a nonzero `RuntimeDesc.acceleration_structure_heap_capacity`.
   @param adapter : "Borrowed adapter to evaluate."
   @param desc : "Borrowed requirements; null selects the zero-value defaults."
   @return "The support result, or a recoverable backend query fault."
   @require gpu::internal::device_desc_valid(desc) : "desc.queues must be zero or a valid queue request that includes graphics when desc.surface is set" *>
fn DeviceSupport? supports_device_desc(Adapter* adapter, DeviceDesc* desc = null) {
    DeviceDesc normalized = gpu::internal::normalize_device_desc(desc);
    gpu::internal::RuntimeData* data = gpu::internal::require_adapter(adapter);
    return gpu::internal::evaluate_device_desc_support(
        data,
        adapter,
        normalized,
    );
}

<* Return whether an adapter can present to a surface from the same runtime.
   The adapter and surface are borrowed for the call and must share a runtime.
   @param adapter : "Borrowed adapter to query."
   @param surface : "Borrowed runtime-owned surface."
   @return "Presentation support, or a recoverable backend query fault." *>
fn bool? supports_presentation(Adapter* adapter, Surface* surface) {
    gpu::internal::RuntimeData* adapter_runtime = gpu::internal::require_adapter(adapter);
    gpu::internal::SurfaceData* surface_data = gpu::internal::require_surface(surface);
    gpu::internal::RuntimeData* surface_runtime = gpu::internal::resolve_runtime(&surface_data.runtime);
    if (surface_runtime != adapter_runtime) {
        abort("gpu: mismatched Surface");
    }
    return gpu::internal::vk::vk_supports_presentation(
        adapter_runtime.state,
        adapter.adapter_index,
        surface_data.backend_surface,
    );
}

<* Report whether the library has observed the loss of this device.
   Loss is observed by calls that reach the driver, such as submission,
   completion polling and waits, and presentation; this query never calls the
   driver. Once true it stays true until the device is destroyed. Thread-safe.
   After loss, calls keep succeeding without GPU effect and GPU results are
   undefined.
   @param device : "Live device to query."
   @return "Whether device loss has been observed." *>
fn bool is_device_lost(Device* device) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return operation.slot.lost.load(AtomicOrdering.ACQUIRE);
}

<* Snapshot the selected device's immutable capabilities.
   @param device : "Live device to query."
   @return "The device capabilities." *>
fn DeviceCaps get_device_caps(Device* device) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return operation.data.caps;
}

<* Create a device from one exact borrowed adapter.
   The descriptor is borrowed only for the call. The caller owns the returned
   token and releases it with `destroy_device`. Ray queries and ray-tracing
   pipelines need a nonzero `RuntimeDesc.acceleration_structure_heap_capacity`.
   @param adapter : "Borrowed adapter that owns the requested capabilities."
   @param desc : "Borrowed semantic requirements; null selects the documented defaults."
   @return "An owning device token, or a recoverable support, capacity, allocation, or backend fault."
   @require gpu::internal::device_desc_valid(desc) : "desc.queues must be zero or a valid queue request that includes graphics when desc.surface is set" *>
fn Device? create_device(Adapter* adapter, DeviceDesc* desc = null) {
    DeviceDesc normalized = gpu::internal::normalize_device_desc(desc);
    gpu::internal::RuntimeData* runtime_data = gpu::internal::require_adapter(adapter);
    DeviceSupport support = gpu::internal::evaluate_device_desc_support(
        data:                 runtime_data,
        adapter:              adapter,
        normalized:           normalized,
        creation_diagnostics: true,
    )!;
    if (!support.supported) return UNSUPPORTED_FEATURE~;
    gpu::internal::vk::validate_device_baseline_support(
        runtime_data.state,
        adapter.adapter_index,
    )!;
    if (!gpu::internal::device_slot_available()) return SLOT_TABLE_FULL~;
    Runtime runtime = {
        .index      = adapter.runtime_index,
        .generation = adapter.runtime_generation,
    };
    gpu::internal::runtime_retain_device(&runtime)!;
    Device device;
    bool retain_transferred = false;
    defer catch {
        if ((ulong)device != 0) {
            (void)destroy_device(&device);
        }
        if (!retain_transferred) {
            (void)gpu::internal::runtime_release_device(&runtime);
        }
    }
    device = gpu::internal::vk::create_vk_device(adapter, &normalized, &runtime)!;
    retain_transferred = true;
    return device;
}

<* Destroy a quiescent device.
   Preconditions: no live children, host operations, or incomplete queue work.
   Externally synchronize against every other call on the device; a call that
   overlaps destruction terminates.
   Always checked: device identity, children, pins, closing state, and progress.
   Runtime failures: RESOURCE_IN_USE or DEVICE_BUSY preserves the token.
   @param device : "Owning device token; success replaces it with the invalid value. The zero handle is a no-op."
   @return "Success, or a recoverable resource-in-use or busy fault." *>
fn void? destroy_device(Device* device) {
    if (device != null && !device.is_valid()) return;
    gpu::internal::validate_device_token(device);
    gpu::internal::DeviceSlot* slot = &gpu::internal::device_slots[device.index];
    gpu::internal::DeviceSlotControl closing;
    gpu::internal::DeviceData data;
    {
        gpu::internal::lock_device_registry();
        defer gpu::internal::unlock_device_registry();
        gpu::internal::DeviceSlotControl control = (gpu::internal::DeviceSlotControl)slot.control.load(AtomicOrdering.ACQUIRE);
        if (control.generation != device.generation
            || (control.state != gpu::internal::DEVICE_SLOT_LIVE
                && control.state != gpu::internal::DEVICE_SLOT_CLOSING)) {
            abort("gpu: stale Device");
        }
        if (control.state == gpu::internal::DEVICE_SLOT_CLOSING) {
            abort("gpu: Device used concurrently with destroy_device");
        }
        if (slot.live_children.load(AtomicOrdering.ACQUIRE) > 0) return RESOURCE_IN_USE~;
        gpu::internal::DeviceSlotControl state_step = { .state = 1 };
        ulong previous = slot.control.add((ulong)state_step, AtomicOrdering.ACQUIRE_RELEASE);
        closing = (gpu::internal::DeviceSlotControl)previous;
        closing.state = gpu::internal::DEVICE_SLOT_CLOSING;
        if (closing.pins > 0) {
            (void)slot.control.sub((ulong)state_step, AtomicOrdering.RELEASE);
            // Every retained pin has a live child, so with none left a pin
            // belongs to a host operation running concurrently with destroy.
            abort("gpu: Device used concurrently with destroy_device");
        }
        if (slot.live_children.load(AtomicOrdering.ACQUIRE) > 0) {
            (void)slot.control.sub((ulong)state_step, AtomicOrdering.RELEASE);
            return RESOURCE_IN_USE~;
        }
        if (catch readiness_fault =
            gpu::internal::vk::vk_check_device_destroy(slot.data.state)) {
            (void)slot.control.sub((ulong)state_step, AtomicOrdering.RELEASE);
            return readiness_fault~;
        }
        if (slot.live_children.load(AtomicOrdering.ACQUIRE) > 0) {
            (void)slot.control.sub((ulong)state_step, AtomicOrdering.RELEASE);
            return RESOURCE_IN_USE~;
        }
        data = slot.data;
    }
    gpu::internal::vk::vk_destroy_device(data.state);
    {
        gpu::internal::lock_device_registry();
        defer gpu::internal::unlock_device_registry();
        slot.data = {};
        slot.live_children.store(0, AtomicOrdering.RELAXED);
        slot.lost.store(false, AtomicOrdering.RELAXED);
        closing.pins = 0;
        if (closing.generation == gpu::internal::MAX_DEVICE_GENERATION) {
            closing.state = gpu::internal::DEVICE_SLOT_RETIRED;
        } else {
            closing.generation++;
            closing.state = gpu::internal::DEVICE_SLOT_FREE;
        }
        closing.reserved = 0;
        slot.control.store((ulong)closing, AtomicOrdering.RELEASE);
    }
    *device = DEVICE_INVALID;
    if (data.runtime_retained) gpu::internal::runtime_release_device(&data.runtime)!;
}

<* Return a device-owned queue identity for a semantic role. Aliased roles
   return the same token. A dead device terminates. `kind` must be a role the
   device exposes, as listed in `DeviceCaps.queues`. The token remains valid
   while the device is live.
   @param device : "Live device whose selected queue is queried."
   @param kind : "Semantic queue role the device exposes."
   @return "A device-owned queue token." *>
fn Queue get_queue(Device* device, QueueKind kind) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_selected_queue_kind(&operation, kind);
    return {
        .device = *device,
        .id     = gpu::internal::selected_queue_id(&operation, kind),
        .roles  = gpu::internal::selected_queue_roles(&operation, kind),
    };
}

<* Return a live queue's device-local identity and supported roles.
   A stale, foreign, or malformed token terminates.
   @param device : "Live device expected to own the queue."
   @param queue : "Selected queue token to inspect."
   @return "Stable queue information." *>
fn QueueInfo get_queue_info(Device* device, Queue queue) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue(&operation, device, queue);

    return {
        .id               = queue.id,
        .roles            = queue.roles,
        .supports_compute = queue.roles.compute || operation.data.queues.compute_capable[queue.id],
    };
}

// ---- Memory and resources ----

<* Derive a sub-range without bounds or overflow checks. Use only when the
   caller has already proved the range, or deliberately needs an invalid span
   for validation testing. The returned view inherits the allocation lifetime.
   @param offset : "Byte offset relative to this span."
   @param size : "Byte size of the derived span."
   @return "A non-owning span with unchecked offset arithmetic." *>
fn GpuSpan GpuSpan.unchecked_subspan(self, usz offset, usz size) {
    return {
        .owner      = self.owner,
        .index      = self.index,
        .generation = self.generation,
        .offset     = self.offset + offset,
        .size       = size,
    };
}

<* Derive a non-empty exact-sized range within this immediate parent.
   The returned view inherits the allocation lifetime.
   @param offset : "Byte offset relative to this span."
   @param size : "Nonzero byte size of the derived span."
   @return "A non-owning subspan."
   @require size > 0 : "size must be greater than 0"
   @require offset <= self.size && size <= self.size - offset : "offset + size must not exceed the span size"
   @require offset <= usz::max - self.offset : "offset must not overflow the span base offset" *>
fn GpuSpan GpuSpan.subspan(self, usz offset, usz size) {
    return self.unchecked_subspan(offset, size);
}

<* Owning identity of the allocation this span was carved from. Not validated
   for liveness.
   @return "The allocation token whose range contains this span." *>
fn GpuAllocation GpuSpan.allocation(self) {
    return { .owner = self.owner, .index = self.index, .generation = self.generation };
}

<* Derive a non-empty exact-sized mapped range within this immediate parent.
   The returned views inherit the owning allocation's lifetime and perform no
   synchronization. The derived byte pointer has no alignment guarantee beyond
   `char`.
   @param offset : "Byte offset relative to this mapped span."
   @param size : "Nonzero byte size of the derived mapped span."
   @return "A consistent non-owning mapped subspan."
   @require self.bytes.len == self.span.size : "bytes.len must equal span.size"
   @require size > 0 : "size must be greater than 0"
   @require offset <= self.span.size && size <= self.span.size - offset : "offset + size must not exceed the span size"
   @require offset <= usz::max - self.span.offset : "offset must not overflow the span base offset"
   @require (ulong)offset <= ulong::max - (ulong)self.address : "offset must not overflow the mapped GPU address" *>
fn MappedGpuSpan MappedGpuSpan.subspan(self, usz offset, usz size) {
    GpuSpan child = self.span.unchecked_subspan(offset, size);
    return {
        .span    = child,
        .bytes   = self.bytes[offset : size],
        .address = self.address + (GpuAddress)offset,
    };
}

<* Test whether the compatibility value has a complete nonzero payload.
   @return "True for a structurally valid compatibility value." *>
fn bool TextureCompatibility.is_valid(self) {
    uint128 raw = (uint128)self;
    ulong payload = (ulong)raw;
    return (ulong)(raw >> 64) != 0
        && (uint)payload != 0
        && payload >> 32 == 0;
}

<* Allocate caller-managed GPU storage.
   Buffer sizes above `DeviceCaps.max_buffer_size` return `UNSUPPORTED_FEATURE`.
   This limit does not apply to texture memory.
   The descriptor is borrowed only for the call. The caller owns the returned
   allocation and frees it with `free_allocation` after GPU use is quiescent.
   `desc.access` must name only queue roles the device selected; a violation
   panics in safe builds.
   @param device : "Live device that will own the allocation."
   @param desc : "Borrowed size, memory-class, access, alignment, and debug-name description."
   @return "An owning allocation token, or a recoverable unsupported-feature, capacity, allocation, or backend fault."
   @require desc != null : "desc must not be null"
   @require desc.size > 0 : "desc.size must be greater than 0"
   @require gpu::internal::memory_class_is_known(desc.memory_class) : "desc.memory_class must be a defined MemoryClass"
   @require gpu::internal::allocation_alignment_valid(desc.alignment) : "desc.alignment must be zero or a power of two"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles"
   @require gpu::internal::texture_requirements_valid(desc) : "desc.texture_requirements must be empty unless desc.memory_class is TEXTURE, which needs at least one requirement with nonzero size, a power-of-two alignment and a complete compatibility value"
   @require gpu::internal::allocation_covers_texture_requirements(desc) : "desc.size must cover every texture requirement" *>
fn GpuAllocation? allocate_memory(Device* device, AllocationDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    AllocationDesc normalized = gpu::internal::validated_allocation_desc(&operation, desc)!;
    GpuAllocation allocation =
        gpu::internal::vk::vk_allocate_memory(operation.state, &normalized)!;
    gpu::internal::retain_device_children(&operation);
    return allocation;
}

<* Free quiescent storage.
   Preconditions: no command, texture, or descriptor still uses the allocation.
   Always checked: live identity, ownership, and detected dependents.
   Runtime failures: faults preserve the owning token.
   @param device : "Live device that owns the allocation."
   @param allocation : "Owning allocation token; success replaces it with the invalid value. The zero handle is a no-op."
   @return "Success, or a recoverable in-use fault." *>
fn void? free_allocation(Device* device, GpuAllocation* allocation) {
    if (allocation == null) abort("gpu: null GpuAllocation");
    if (*allocation == (GpuAllocation){}) return;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    if (!allocation.is_valid()) abort("gpu: malformed GpuAllocation");
    gpu::internal::validate_resource_owner(
        &operation,
        allocation.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    gpu::internal::vk::vk_free_allocation(operation.state, *allocation)!;
    gpu::internal::release_device_children(&operation);
    *allocation = GPU_ALLOCATION_INVALID;
}

<* Return immutable properties for a live allocation.
   @param device : "Live device that owns the allocation."
   @param allocation : "Allocation token to query."
   @return "Immutable allocation properties." *>
fn AllocationInfo get_allocation_info(Device* device, GpuAllocation allocation) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        allocation.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    return gpu::internal::vk::vk_get_allocation_info(operation.state, allocation);
}

<* Borrow the allocation's complete range.
   The returned non-owning span remains valid only while the allocation is live.
   The allocation must not be texture memory (`MemoryClass.TEXTURE`); a
   violation panics in safe builds.
   @param device : "Live device that owns the allocation."
   @param allocation : "Buffer allocation whose complete range is borrowed."
   @return "A non-owning span." *>
fn GpuSpan get_allocation_span(Device* device, GpuAllocation allocation) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        allocation.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    return gpu::internal::vk::vk_get_allocation_span(operation.state, allocation);
}

<* Borrow the CPU mapping for a live host-visible span.
   The slice inherits the allocation lifetime; callers synchronize CPU access.
   The span must be nonempty, lie within its buffer allocation, and belong to a
   host-mapped class; a violation panics in safe builds.
   @param device : "Live device that owns the span."
   @param span : "Non-owning host-visible allocation range."
   @return "A borrowed mapped byte slice."
   @require span.size > 0 : "span.size must be greater than 0" *>
fn char[] get_span_mapping(Device* device, GpuSpan span) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_span_mapping(operation.state, span);
}

<* Return the stable nonzero address of a live span.
   The address inherits the allocation lifetime.
   The span must be nonempty and lie within its buffer allocation; a violation
   panics in safe builds.
   @param device : "Live device that owns the span."
   @param span : "Non-owning allocation range."
   @return "The span's GPU address."
   @require span.size > 0 : "span.size must be greater than 0" *>
fn GpuAddress get_span_address(Device* device, GpuSpan span) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_span_address(operation.state, span);
}

<* Borrow consistent CPU and GPU views of a live host-visible span.
   The mapping and address are independent public queries; the caller must keep
   the owning allocation live for the complete call and result lifetime. The
   result performs no synchronization. The span must be nonempty, lie within
   its buffer allocation, and belong to a host-mapped class; a violation
   panics in safe builds.
   @param device : "Live device that owns the span."
   @param span : "Non-owning host-visible allocation range."
   @return "Consistent borrowed views, or a recoverable backend fault if the mapping does not cover the span."
   @require span.size > 0 : "span.size must be greater than 0" *>
fn MappedGpuSpan? mapped_gpu_span(Device* device, GpuSpan span) {
    char[] bytes = get_span_mapping(device, span);
    if (bytes.len != span.size) return BACKEND_ERROR~;
    GpuAddress address = get_span_address(device, span);
    return {
        .span    = span,
        .bytes   = bytes,
        .address = address,
    };
}

<* Allocate a mapped class and borrow its complete span, mapping, and address.
   Sizes above `DeviceCaps.max_buffer_size` return `UNSUPPORTED_FEATURE`.
   `desc.memory_class` must be a host-mapped class, never `GPU_PRIVATE` or
   `TEXTURE`, and `desc.access` must name only queue roles the device selected;
   a violation panics in safe builds. Free with `free_allocation` on `span.allocation()`.
   @param device : "Live device that will own the allocation."
   @param desc : "Borrowed allocation description with a mapped memory class."
   @return "Consistent borrowed views of the new allocation, or a recoverable unsupported-feature or allocation fault. A failed view frees the allocation and returns the view fault; a rollback that cannot free the allocation is unrecoverable and panics after reporting the allocation as abandoned."
   @require desc != null : "desc must not be null"
   @require desc.size > 0 : "desc.size must be greater than 0"
   @require desc.memory_class != MemoryClass.GPU_PRIVATE && desc.memory_class != MemoryClass.TEXTURE : "desc.memory_class must be a host-mapped class"
   @require gpu::internal::memory_class_is_known(desc.memory_class) : "desc.memory_class must be a defined MemoryClass"
   @require gpu::internal::allocation_alignment_valid(desc.alignment) : "desc.alignment must be zero or a power of two"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles"
   @require desc.texture_requirements.len == 0 : "desc.texture_requirements must be empty for a host-mapped class" *>
fn MappedGpuSpan? allocate_mapped_memory(Device* device, AllocationDesc* desc) {
    return gpu::internal::allocate_mapped_allocation(device, desc);
}

<* Make CPU writes to a live mapped allocation range visible to the GPU.
   Required unless `AllocationInfo.coherent` is true; coherent ranges are
   no-ops. This call does not submit or wait. The span must be nonempty, lie
   within its buffer allocation, and belong to a host-mapped class; a
   violation panics in safe builds.
   @param device : "Live device that owns the span."
   @param span : "Mapped range whose CPU writes become visible."
   @return "Success, or a recoverable backend fault."
   @require span.size > 0 : "span.size must be greater than 0" *>
fn void? flush_mapped_span(Device* device, GpuSpan span) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        span.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    return gpu::internal::vk::vk_flush_mapped_span(operation.state, span);
}

<* After the relevant GPU completion point, make its writes visible to CPU
   reads. Required unless `AllocationInfo.coherent` is true; coherent ranges
   are no-ops. This call does not wait. The span must be nonempty, lie within
   its buffer allocation, and belong to a host-mapped class; a violation
   panics in safe builds.
   @param device : "Live device that owns the span."
   @param span : "Mapped range whose GPU writes become visible."
   @return "Success, or a recoverable backend fault."
   @require span.size > 0 : "span.size must be greater than 0" *>
fn void? invalidate_mapped_span(Device* device, GpuSpan span) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        span.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    return gpu::internal::vk::vk_invalidate_mapped_span(operation.state, span);
}

<* Snapshot per-heap memory usage, live counts and table capacities.
   Values are advisory under concurrent mutation.
   @param device : "Live device to query."
   @return "A memory statistics snapshot." *>
fn MemoryStats get_memory_stats(Device* device) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_memory_stats(operation.state);
}

<* Build a human-readable memory report.
   The caller owns and frees the returned string; values are advisory under
   concurrent mutation.
   @param device : "Live device to query."
   @param detailed : "Whether to include detailed allocation information."
   @return "An owned report string." *>
fn String build_memory_report(Device* device, bool detailed) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_build_memory_report(operation.state, detailed);
}

<* Size of one texture axis at a mip level: halved per level, never below one.
   @param size : "Base extent of the axis."
   @param mip : "Zero-based mip level."
   @return "The mip extent along that axis." *>
fn uint texture_mip_dimension(uint size, uint mip) {
    if (mip >= 32) return 1;
    uint extent = size >> mip;
    return extent == 0 ? 1 : extent;
}

<* Tightly packed bytes of one array layer of a mip level, as
   cmd_copy_buffer_to_texture and cmd_copy_texture_to_buffer consume it:
   whole blocks per row, block rows per slice, 3D slices back to back.
   @param desc : "Borrowed texture description."
   @param mip : "Zero-based mip level below the description's mip count."
   @return "The byte footprint."
   @require desc != null : "desc must not be null"
   @require mip < gpu::internal::texture_mip_levels(desc) : "mip must be below the description's mip count"
   @require gpu::internal::format_aspect_block(desc.format, TextureAspect.AUTO).bytes != 0 : "desc.format must be defined and must not be a combined depth-stencil format" *>
fn usz texture_mip_bytes(TextureDesc* desc, uint mip) {
    return texture_mip_aspect_bytes(desc, mip, TextureAspect.AUTO);
}

<* Tightly packed bytes of one aspect of one array layer of a mip. The depth
   aspect of a combined format is 4 bytes per texel and stencil is 1; `AUTO`
   must not be used with a combined format.
   @param desc : "Borrowed texture description."
   @param mip : "Zero-based mip level below the description's mip count."
   @param aspect : "Aspect to size; AUTO for single-aspect formats."
   @return "The byte footprint."
   @require desc != null : "desc must not be null"
   @require mip < gpu::internal::texture_mip_levels(desc) : "mip must be below the description's mip count"
   @require gpu::internal::texture_aspect_valid(aspect) : "aspect must be a defined TextureAspect"
   @require aspect != TextureAspect.DEPTH || gpu::internal::format_has_depth(desc.format) : "aspect DEPTH needs desc.format with depth"
   @require aspect != TextureAspect.STENCIL || gpu::internal::format_has_stencil(desc.format) : "aspect STENCIL needs desc.format with stencil"
   @require gpu::internal::format_aspect_block(desc.format, aspect).bytes != 0 : "desc.format must be defined and AUTO must not be used for a combined depth-stencil format" *>
fn usz texture_mip_aspect_bytes(TextureDesc* desc, uint mip, TextureAspect aspect) {
    gpu::internal::FormatBlock block = gpu::internal::format_aspect_block(desc.format, aspect);
    usz row_blocks = ((usz)texture_mip_dimension(desc.width, mip) + block.width - 1)
        / block.width;
    usz block_rows = ((usz)texture_mip_dimension(desc.height, mip) + block.height - 1)
        / block.height;
    usz slices = (usz)texture_mip_dimension(
        gpu::internal::texture_desc_native_depth(desc),
        mip,
    );
    return row_blocks * block_rows * slices * block.bytes;
}

<* Query library-creatable features for a format. Individual feature bits do
   not guarantee that a combination is supported. Sample counts cover an
   attachment-only usage; use supports_texture_desc for a sampled multisample
   texture.
   @param device : "Live device to query."
   @param format : "Public texel format to inspect."
   @return "Format support flags, or a recoverable allocation or backend fault." *>
fn TextureFormatSupport? get_texture_format_support(Device* device, Format format) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_texture_format_support(operation.state, format);
}

<* Return whether an exact descriptor is creatable by the backend and adapter.
   This checks capabilities only; allocation can still fail for lack of memory.
   @param device : "Live device to query."
   @param desc : "Borrowed exact texture description."
   @return "Whether the descriptor is supported, or a recoverable backend query fault."
   @require desc != null : "desc must not be null" *>
fn bool? supports_texture_desc(Device* device, TextureDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    if (!gpu::internal::queue_access_is_valid(&operation, desc.access)) return false;
    return gpu::internal::vk::vk_supports_texture_desc(operation.state, desc);
}

<* Return exact storage requirements for a texture descriptor.
   @param device : "Live device to query."
   @param desc : "Borrowed texture description."
   @return "Placement requirements, or a recoverable unsupported-feature or backend fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles"
   @require gpu::internal::texture_desc_valid(desc) : "desc must have nonzero width and height, a mip chain no longer than the full chain, a supported format, at least one usage, a defined sample count, and valid multisample, 3D, cube, depth and block-compressed combinations" *>
fn TextureRequirements? get_texture_requirements(Device* device, TextureDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue_access(&operation, desc.access);
    return gpu::internal::vk::vk_get_texture_requirements(operation.state, desc);
}

<* Create an independently allocated texture.
   The descriptor is borrowed only for the call. The returned handle owns the
   image; shader access goes through a `TextureIndex`. Release it with
   `destroy_texture`.
   @param device : "Live device that will own the texture."
   @param desc : "Borrowed texture description."
   @return "An owning texture handle, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles"
   @require gpu::internal::texture_desc_valid(desc) : "desc must have nonzero width and height, a mip chain no longer than the full chain, a supported format, at least one usage, a defined sample count, and valid multisample, 3D, cube, depth and block-compressed combinations" *>
fn TextureHandle? create_texture(Device* device, TextureDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue_access(&operation, desc.access);
    TextureHandle texture =
        gpu::internal::vk::vk_create_texture(operation.state, desc)!;
    gpu::internal::retain_device_children(&operation);
    return texture;
}

<* Create a texture in caller-owned texture memory.
   The texture borrows the placement allocation, which must outlive it.
   `offset` must be a multiple of the texture's required alignment, and the
   allocation must be non-dedicated texture memory with enough alignment and
   access, compatible with the texture, hold the range at `offset`, and not
   overlap another placed texture; a violation panics in safe builds.
   @param device : "Live device that owns the placement allocation."
   @param desc : "Borrowed texture description."
   @param allocation : "Caller-owned compatible texture-memory allocation."
   @param offset : "Aligned byte offset within the allocation."
   @return "An owning texture handle, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles"
   @require gpu::internal::texture_desc_valid(desc) : "desc must have nonzero width and height, a mip chain no longer than the full chain, a supported format, at least one usage, a defined sample count, and valid multisample, 3D, cube, depth and block-compressed combinations" *>
fn TextureHandle? create_placed_texture(
    Device* device,
    TextureDesc* desc,
    GpuAllocation allocation,
    usz offset,
) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue_access(&operation, desc.access);
    gpu::internal::validate_resource_owner(
        &operation,
        allocation.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    TextureHandle texture = gpu::internal::vk::vk_create_placed_texture(
        state:     operation.state,
        desc:      desc,
        placement: allocation,
        offset:    offset,
    )!;
    gpu::internal::retain_device_children(&operation);
    return texture;
}

<* Create a texture and independently owned dedicated storage atomically.
   Both descriptors are borrowed only for the call. On success the caller owns
   both returned tokens and destroys the texture before freeing the allocation.
   `allocation_desc.size` must equal the texture's requirements and its
   alignment must cover them, and the texture's memory types must intersect
   those of `allocation_desc.texture_requirements`; a violation panics in safe
   builds.
   @param device : "Live device that will own both resources."
   @param desc : "Borrowed texture description."
   @param allocation_desc : "Borrowed compatible dedicated-allocation description."
   @return "The owning texture and allocation pair, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles"
   @require gpu::internal::texture_desc_valid(desc) : "desc must have nonzero width and height, a mip chain no longer than the full chain, a supported format, at least one usage, a defined sample count, and valid multisample, 3D, cube, depth and block-compressed combinations"
   @require allocation_desc != null : "allocation_desc must not be null"
   @require allocation_desc.memory_class == MemoryClass.TEXTURE : "allocation_desc.memory_class must be TEXTURE"
   @require allocation_desc.size > 0 : "allocation_desc.size must be greater than 0"
   @require gpu::internal::allocation_alignment_valid(allocation_desc.alignment) : "allocation_desc.alignment must be zero or a power of two"
   @require gpu::internal::queue_access_shape_valid(allocation_desc.access) : "allocation_desc.access must be nonzero and name only known queue roles"
   @require gpu::internal::texture_requirements_valid(allocation_desc) : "allocation_desc.texture_requirements must be nonempty with nonzero sizes, power-of-two alignments and complete compatibility values"
   @require gpu::internal::allocation_covers_texture_requirements(allocation_desc) : "allocation_desc.size must cover every texture requirement"
   @require gpu::internal::queue_roles_are_subset(desc.access, allocation_desc.access) : "desc.access must be a subset of allocation_desc.access" *>
fn DedicatedTexture? create_dedicated_texture(Device* device, TextureDesc* desc, AllocationDesc* allocation_desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue_access(&operation, desc.access);
    gpu::internal::validate_queue_access(&operation, allocation_desc.access);
    AllocationDesc normalized = *allocation_desc;
    normalized.alignment = gpu::internal::normalized_allocation_alignment(
        allocation_desc.alignment,
    );
    gpu::internal::validate_texture_allocation(
        operation:       &operation,
        desc:            allocation_desc,
        alignment:       &normalized.alignment,
        allow_dedicated: true,
    )!;
    DedicatedTexture created = gpu::internal::vk::vk_create_dedicated_texture(
        operation.state,
        desc,
        &normalized,
    )!;
    gpu::internal::retain_device_children(&operation, 2);
    return created;
}

<* Destroy a texture after its descriptors and command use complete.
   Always checked: live identity, ownership, and detected dependents.
   Runtime failures: faults preserve the handle; placed storage stays caller-owned.
   A swapchain-owned texture must not be destroyed; a violation panics in safe
   builds.
   @param device : "Live device that owns the texture."
   @param texture : "Owning texture handle to destroy. The zero handle is a no-op."
   @return "Success, or a recoverable in-use or backend fault." *>
fn void? destroy_texture(Device* device, TextureHandle texture) {
    if (texture == (TextureHandle){}) return;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(&operation, texture.owner, gpu::internal::ResourceOwnerKind.TEXTURE);
    gpu::internal::vk::vk_destroy_texture(operation.state, texture)!;
    gpu::internal::release_device_children(&operation);
}

<* Publish one texture view in the shader-visible heap. The returned
   owner-bearing view contains the raw generation-free index stored in shader data.
   The texture must carry sampled or storage usage, the view range must lie
   inside the texture, a cube view needs a cube-compatible sampled texture and
   exactly six layers, and a combined depth-stencil texture needs a description
   that selects one aspect. A `DEPTH` or `STENCIL` aspect must name an aspect the
   format has. These rules read texture state, so a violation panics in safe
   builds.
   @param device : "Live device that owns the texture."
   @param texture : "Texture whose subresources are exposed."
   @param desc : "Borrowed view description; null selects the full default view."
   @return "An owning view token, or a recoverable capacity or allocation fault."
   @require gpu::internal::texture_view_desc_valid(desc) : "desc.aspect must be a defined TextureAspect and the end of desc's mip and layer ranges must not overflow" *>
fn TextureView? create_texture_view(Device* device, TextureHandle texture, TextureViewDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(&operation, texture.owner, gpu::internal::ResourceOwnerKind.TEXTURE);
    TextureView view =
        gpu::internal::vk::vk_create_texture_view(operation.state, texture, desc)!;
    gpu::internal::retain_device_children(&operation);
    return view;
}

<* Batch-publish texture views.
   `out_views.len` must equal `descs.len`; an empty batch succeeds. A fault leaves
   heap allocation, generations, cached native views, and outputs unchanged.
   Every texture must carry sampled or storage usage, and each view must satisfy
   the rules of `create_texture_view`; those rules read texture state, so a
   violation panics in safe builds.
   @param device : "Live device that owns every input texture."
   @param descs : "Borrowed batch of texture and view descriptions."
   @param out_views : "Caller-owned output slice with exactly the input length."
   @return "Success, or a recoverable capacity or allocation fault."
   @require out_views.len == descs.len : "out_views.len must equal descs.len"
   @require gpu::internal::texture_view_create_descs_valid(descs) : "descs[].view.aspect must be a defined TextureAspect and the end of each mip and layer range must not overflow" *>
fn void? create_texture_views(Device* device, TextureViewCreateDesc[] descs, TextureView[] out_views) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    if (descs.len == 0) return;
    foreach (&desc : descs) {
        gpu::internal::validate_resource_owner(
            &operation,
            desc.texture.owner,
            gpu::internal::ResourceOwnerKind.TEXTURE,
        );
    }
    gpu::internal::vk::vk_create_texture_views(operation.state, descs, out_views)!;
    gpu::internal::retain_device_children(&operation, (ulong)descs.len);
}

<* Release one texture view. General slots are recycled unless their
   generation is exhausted; reserved slots remain reserved. The destroyed
   view is no longer usable.
   Preconditions: GPU references to the index are complete. Any later use
   of the slot must refer to a newly published live view.
   Always checked: live identity and ownership.
   @param device : "Live device that owns the view."
   @param view : "Owning view token to destroy. The zero handle is a no-op." *>
fn void destroy_texture_view(Device* device, TextureView view) {
    if (view == (TextureView){}) return;
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        view.owner,
        gpu::internal::ResourceOwnerKind.TEXTURE_VIEW,
    );
    gpu::internal::vk::vk_destroy_texture_view(operation.state, view)!!;
    gpu::internal::release_device_children(&operation);
}

<* Reserve `count` contiguous ascending texture-heap slots that
   `create_texture_view` never hands out. Slots are carved downward from the
   top of the heap; the general region ends where reservations begin.
   @param device : "Live device that owns the heap."
   @param count : "Nonzero number of slots."
   @return "The reserved range, or a recoverable capacity fault."
   @require count > 0 : "count must be greater than 0" *>
fn TextureIndexRange? reserve_texture_indices(Device* device, uint count) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_reserve_texture_indices(operation.state, count);
}

<* Release a whole reservation. Every slot must be empty. The range must lie
   inside the reserved region and every slot in it must be reserved; those rules
   read heap state, so a violation panics in safe builds. Releasing the lowest
   reservation returns it and any released reservations above it to the
   general region; releasing a higher one leaves a hole until those below go.
   A slot whose generation is exhausted stays reserved and out of both
   regions.
   @param device : "Live device that owns the heap."
   @param range : "A range returned by `reserve_texture_indices`. The zero handle is a no-op."
   @return "Success, or a recoverable in-use fault."
   @require (range.count == 0) == !range.base.is_valid() : "range must be the zero value or have a valid base and a nonzero count" *>
fn void? release_texture_indices(Device* device, TextureIndexRange range) {
    if (range.count == 0 && !range.base.is_valid()) return;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_release_texture_indices(operation.state, range);
}

<* Publish a view into one reserved slot. Same rules and hazard rule as
   `create_texture_view`; the returned index equals `slot`. The slot must lie
   inside a live reservation; that rule reads heap state, so a violation panics
   in safe builds.
   @param device : "Live device that owns the texture."
   @param slot : "A slot inside a live reservation."
   @param texture : "Texture whose subresources are exposed."
   @param desc : "Borrowed view description; null selects the full default view."
   @return "An owning view token, or a recoverable in-use or allocation fault."
   @require slot.is_valid() : "slot must be a valid TextureIndex"
   @require gpu::internal::texture_view_desc_valid(desc) : "desc.aspect must be a defined TextureAspect and the end of desc's mip and layer ranges must not overflow" *>
fn TextureView? create_texture_view_at(Device* device, TextureIndex slot, TextureHandle texture, TextureViewDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(&operation, texture.owner, gpu::internal::ResourceOwnerKind.TEXTURE);
    TextureView view = gpu::internal::vk::vk_create_texture_view_at(
        state:   operation.state,
        slot:    slot,
        texture: texture,
        desc:    desc,
    )!;
    gpu::internal::retain_device_children(&operation);
    return view;
}

<* Rewrite the descriptor behind a live view without changing its index. The
   texture and description follow the rules of `create_texture_view`: sampled or
   storage usage, a range inside the texture, cube and aspect rules; a violation
   panics in safe builds.
   The token is rewritten with a new generation; older copies are stale. The
   slot must not be read by executing commands.
   @param device : "Live device that owns the view."
   @param view : "Live view token, rewritten on success."
   @param texture : "Texture the slot will expose."
   @param desc : "Borrowed view description; null selects the full default view."
   @return "Success, or a recoverable capacity or allocation fault."
   @require gpu::internal::texture_view_desc_valid(desc) : "desc.aspect must be a defined TextureAspect and the end of desc's mip and layer ranges must not overflow" *>
fn void? update_texture_view(Device* device, TextureView* view, TextureHandle texture, TextureViewDesc* desc) {
    if (view == null) abort("gpu: null TextureView");
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(&operation, view.owner, gpu::internal::ResourceOwnerKind.TEXTURE_VIEW);
    gpu::internal::validate_resource_owner(&operation, texture.owner, gpu::internal::ResourceOwnerKind.TEXTURE);
    return gpu::internal::vk::vk_update_texture_view(
        state:   operation.state,
        view:    view,
        texture: texture,
        desc:    desc,
    );
}

<* Create an unbound single-layer, single-sample color sparse texture.
   Creation binds no memory; sparse page allocations remain caller-owned.
   @param device : "Live sparse-enabled device that will own the texture."
   @param desc : "Borrowed sparse texture description."
   @return "An owning texture handle, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::sparse_texture_desc_valid(desc) : "desc must be a valid single-layer, uncompressed, non-depth texture description with no attachment usage"
   @require gpu::internal::queue_access_shape_valid(desc.access) : "desc.access must be nonzero and name only known queue roles" *>
fn TextureHandle? create_sparse_texture(Device* device, TextureDesc* desc) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue_access(&operation, desc.access);
    TextureHandle texture =
        gpu::internal::vk::vk_create_sparse_texture(operation.state, desc)!;
    gpu::internal::retain_device_children(&operation);
    return texture;
}

<* Return the immutable requirements cached for a live sparse texture. The
   texture must have been created by `create_sparse_texture`; that rule reads
   texture state, so a violation panics in safe builds.
   @param device : "Live device that owns the texture."
   @param texture : "Live sparse texture handle."
   @return "The cached requirements." *>
fn SparseTextureRequirements get_sparse_texture_requirements(Device* device, TextureHandle texture) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        texture.owner,
        gpu::internal::ResourceOwnerKind.TEXTURE,
    );
    return gpu::internal::vk::vk_get_sparse_texture_requirements(
        operation.state,
        texture,
    );
}

<* Bind or unbind caller-owned memory for sparse color tiles and color or
   metadata mip tails. Every explicit point is preserved, including same-queue
   waits. The library orders the bind with adjacent work on the target queue
   and retains the texture through completion. The caller keeps allocations
   live through completion and keeps resident bytes exclusive until an ordered
   unbind or replacement and every prior GPU user complete. The library retains
   no residency map. The caller externally synchronizes submit, present, and
   sparse-bind host calls on the same native queue, including aliased roles.
   The queue must be a sparse-binding queue named by
   `DeviceCaps.sparse_textures.binding_queues` and `desc.texture` must be a
   sparse texture. Tile binds must target mips below the aspect's
   `mip_tail_first_lod`, be tile-aligned and inside the mip extent, end
   partial tiles at the mip edge, and use z offset 0 and z extent 1 on 2D
   textures. Opaque binds must name an aspect listed in the texture's sparse
   requirements, be page-aligned, and lie inside that aspect's mip tail. Each
   backing allocation must be non-dedicated texture memory compatible with
   `get_sparse_texture_requirements`, admit the texture's queue access, hold
   the bound range, and be addressed at an `allocation_offset` that is a
   multiple of the sparse page alignment; backing ranges in one call must not
   overlap each other or the memory of a placed texture. Those rules read
   device and texture state, so a violation panics in safe builds.
   @param queue : "Sparse-binding queue that executes the bind."
   @param desc : "Borrowed texture, tile and opaque binds, and completion waits."
   @return "The completion point of the bind, or a recoverable capacity, allocation, or device fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::sparse_bind_desc_valid(desc) : "desc.tiles, desc.opaque and desc.waits must hold at most MAX_SPARSE_TILE_BINDS, MAX_SPARSE_OPAQUE_BINDS and MAX_SPARSE_BIND_WAITS entries, desc.tiles and desc.opaque must hold at least one bind in total, tile binds must use the color aspect with a nonzero extent and an offset no greater than int::max, opaque binds must use a defined aspect with a nonzero size, an unbind must use allocation_offset 0, and tile boxes of one mip and opaque ranges of one aspect must not overlap" *>
fn CompletionPoint? bind_sparse_texture_memory(Queue queue, SparseTextureBindDesc* desc) {
    Device device = queue.device;
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(&device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue(&operation, &device, queue);
    return gpu::internal::vk::vk_bind_sparse_texture_memory(
        operation.state,
        queue,
        desc,
    );
}

<* Intern and publish an immutable device-lifetime sampler index. Identical
   semantic descriptions return the same value; debug_name is not semantic.
   Active anisotropy must be within the exact range reported by DeviceCaps;
   values above the maximum are not clamped. `desc.mip_lod_bias` magnitude and
   `desc.max_anisotropy` must not exceed the device caps; those rules read the
   device, so a violation panics in safe builds.
   @param device : "Live device whose sampler heap owns the index."
   @param desc : "Borrowed semantic sampler description."
   @return "A stable device-lifetime sampler index, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::sampler_desc_valid(desc) : "desc filters, address modes and compare op must be defined values, desc.mip_lod_bias, desc.min_lod and desc.max_lod must be finite, desc.min_lod must not exceed desc.max_lod, and desc.max_anisotropy must be finite and at least 1.0 when anisotropy is enabled" *>
fn SamplerIndex? intern_sampler(Device* device, SamplerDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_sampler_desc(&operation, desc)!;
    return gpu::internal::vk::vk_intern_sampler(operation.state, desc);
}

<* Return persistent and caller-owned scratch requirements for an acceleration
   structure capacity descriptor.
   `desc.geometries.len` of a bottom-level description must not exceed
   `DeviceCaps.acceleration_structures.max_geometry_count`; that rule reads
   device caps, so a violation panics in safe builds.
   @param device : "Live ray-query-enabled device to query."
   @param desc : "Borrowed immutable BLAS or TLAS capacity descriptor."
   @return "Storage and scratch requirements, or a recoverable support fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_desc_valid(desc) : "desc must have known flags without both prefer_fast_trace and prefer_fast_build, a compacted_size only with allow_compaction, a defined kind, geometries of one defined kind with nonzero counts, a defined index type and a primitive total that fits in uint for a bottom-level structure, and a nonzero max_instance_count with no geometries for a top-level structure" *>
fn AccelerationStructureRequirements? get_acceleration_structure_requirements(
    Device* device,
    AccelerationStructureDesc* desc,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_acceleration_structure_requirements(
        operation.state,
        desc,
    );
}

<* Create an acceleration structure with internally managed persistent storage.
   A storage buffer above `DeviceCaps.max_buffer_size` returns `UNSUPPORTED_FEATURE`.
   `desc.geometries.len` of a bottom-level description must not exceed
   `DeviceCaps.acceleration_structures.max_geometry_count`; that rule reads
   device caps, so a violation panics in safe builds.
   @param device : "Live ray-query-enabled device that will own the structure."
   @param desc : "Borrowed immutable BLAS or TLAS capacity descriptor."
   @return "An owning handle, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_desc_valid(desc) : "desc must have known flags without both prefer_fast_trace and prefer_fast_build, a compacted_size only with allow_compaction, a defined kind, geometries of one defined kind with nonzero counts, a defined index type and a primitive total that fits in uint for a bottom-level structure, and a nonzero max_instance_count with no geometries for a top-level structure" *>
fn AccelerationStructureHandle? create_acceleration_structure(Device* device, AccelerationStructureDesc* desc) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    AccelerationStructureHandle acceleration_structure =
        gpu::internal::vk::vk_create_acceleration_structure(
            operation.state,
            desc,
        )!;
    gpu::internal::retain_device_children(&operation);
    return acceleration_structure;
}

<* Create an acceleration structure in caller-owned compatible GPU memory.
   The allocation must outlive the structure. The allocation must be buffer
   memory with acceleration-structure storage usage, `offset` must be aligned
   to the reported storage alignment, the storage must fit inside the
   allocation, and the range must not overlap another placed structure; those
   rules read allocation state, so a violation panics in safe builds.
   `desc.geometries.len` of a bottom-level description must not exceed
   `DeviceCaps.acceleration_structures.max_geometry_count`; that rule reads
   device caps, so a violation panics in safe builds.
   @param device : "Live device that owns the placement allocation."
   @param desc : "Borrowed immutable BLAS or TLAS capacity descriptor."
   @param allocation : "Caller-owned compatible allocation."
   @param offset : "Aligned byte offset within the allocation."
   @return "An owning handle, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_desc_valid(desc) : "desc must have known flags without both prefer_fast_trace and prefer_fast_build, a compacted_size only with allow_compaction, a defined kind, geometries of one defined kind with nonzero counts, a defined index type and a primitive total that fits in uint for a bottom-level structure, and a nonzero max_instance_count with no geometries for a top-level structure" *>
fn AccelerationStructureHandle? create_placed_acceleration_structure(
    Device* device,
    AccelerationStructureDesc* desc,
    GpuAllocation allocation,
    usz offset,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        allocation.owner,
        gpu::internal::ResourceOwnerKind.ALLOCATION,
    );
    AccelerationStructureHandle acceleration_structure =
        gpu::internal::vk::vk_create_placed_acceleration_structure(
            state:      operation.state,
            desc:       desc,
            allocation: allocation,
            offset:     offset,
        )!;
    gpu::internal::retain_device_children(&operation);
    return acceleration_structure;
}

<* Create an acceleration structure and dedicated persistent allocation
   atomically. Destroy the structure before freeing the returned allocation.
   A storage buffer above `DeviceCaps.max_buffer_size` returns `UNSUPPORTED_FEATURE`.
   `desc.geometries.len` of a bottom-level description must not exceed
   `DeviceCaps.acceleration_structures.max_geometry_count`; that rule reads
   device caps, so a violation panics in safe builds.
   @param device : "Live ray-query-enabled device that will own both resources."
   @param desc : "Borrowed immutable BLAS or TLAS capacity descriptor."
   @return "The owning structure and allocation pair, or a recoverable support, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_desc_valid(desc) : "desc must have known flags without both prefer_fast_trace and prefer_fast_build, a compacted_size only with allow_compaction, a defined kind, geometries of one defined kind with nonzero counts, a defined index type and a primitive total that fits in uint for a bottom-level structure, and a nonzero max_instance_count with no geometries for a top-level structure" *>
fn DedicatedAccelerationStructure? create_dedicated_acceleration_structure(
    Device* device,
    AccelerationStructureDesc* desc,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    DedicatedAccelerationStructure created =
        gpu::internal::vk::vk_create_dedicated_acceleration_structure(
            operation.state,
            desc,
        )!;
    gpu::internal::retain_device_children(&operation, 2);
    return created;
}

<* Destroy an acceleration structure after its final GPU use without waiting.
   Live views make destruction retryable; GPU lifetime is caller-owned.
   @param device : "Live device that owns the structure."
   @param acceleration_structure : "Owning structure handle to destroy. The zero handle is a no-op."
   @return "Success, or a recoverable in-use fault." *>
fn void? destroy_acceleration_structure(Device* device, AccelerationStructureHandle acceleration_structure) {
    if (acceleration_structure == ACCELERATION_STRUCTURE_HANDLE_INVALID) return;
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        acceleration_structure.owner,
        gpu::internal::ResourceOwnerKind.ACCELERATION_STRUCTURE,
    );
    gpu::internal::vk::vk_destroy_acceleration_structure(
        operation.state,
        acceleration_structure,
    )!;
    gpu::internal::release_device_children(&operation);
}

<* Return the ordinary GPU address of a live bottom-level acceleration
   structure. Top-level structures are not address inputs to instances; the
   structure must be bottom-level, and that rule reads structure state, so a
   violation panics in safe builds.
   @param device : "Live device that owns the BLAS."
   @param acceleration_structure : "Live bottom-level structure handle."
   @return "A nonzero BLAS address, or a recoverable support or backend fault." *>
fn GpuAddress? get_acceleration_structure_address(Device* device, AccelerationStructureHandle acceleration_structure) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        acceleration_structure.owner,
        gpu::internal::ResourceOwnerKind.ACCELERATION_STRUCTURE,
    );
    return gpu::internal::vk::vk_get_acceleration_structure_address(
        operation.state,
        acceleration_structure,
    );
}

<* Pack one exact 64-byte TLAS instance for a bottom-level structure. The
   referenced structure must be bottom-level; that rule reads structure state,
   so a violation panics in safe builds.
   @param device : "Live device that owns the referenced BLAS."
   @param desc : "Borrowed transform, BLAS, mask, index, and flag values."
   @return "A packed instance, or a recoverable support or backend fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_instance_desc_valid(desc) : "desc.custom_index must fit 24 bits, desc.mask must fit 8 bits, and desc.flags must use known bits and not combine force_opaque with force_non_opaque" *>
fn AccelerationStructureInstance? make_acceleration_structure_instance(
    Device* device,
    AccelerationStructureInstanceDesc* desc,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        desc.bottom_level.owner,
        gpu::internal::ResourceOwnerKind.ACCELERATION_STRUCTURE,
    );
    GpuAddress address =
        gpu::internal::vk::vk_get_acceleration_structure_address(
            operation.state,
            desc.bottom_level,
        )!;
    return gpu::internal::pack_acceleration_structure_instance(
        desc,
        address,
    );
}

<* Publish a live TLAS in the shader-visible acceleration-structure heap. The
   structure must be top-level; a violation panics in safe builds.
   @param device : "Live ray-query-enabled device that owns the TLAS."
   @param acceleration_structure : "Live top-level structure to publish."
   @return "An owning view containing its raw shader index, or a recoverable capacity or allocation fault." *>
fn AccelerationStructureView? create_acceleration_structure_view(
    Device* device,
    AccelerationStructureHandle acceleration_structure,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        acceleration_structure.owner,
        gpu::internal::ResourceOwnerKind.ACCELERATION_STRUCTURE,
    );
    AccelerationStructureView view =
        gpu::internal::vk::vk_create_acceleration_structure_view(
            operation.state,
            acceleration_structure,
        )!;
    gpu::internal::retain_device_children(&operation);
    return view;
}

<* Retire one shader-visible TLAS view after caller-managed GPU completion.
   @param device : "Live device that owns the view."
   @param view : "Owning acceleration-structure view to destroy. The zero handle is a no-op." *>
fn void destroy_acceleration_structure_view(Device* device, AccelerationStructureView view) {
    if (view == ACCELERATION_STRUCTURE_VIEW_INVALID) return;
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        view.owner,
        gpu::internal::ResourceOwnerKind.ACCELERATION_STRUCTURE_VIEW,
    );
    gpu::internal::vk::vk_destroy_acceleration_structure_view(
        operation.state,
        view,
    )!!;
    gpu::internal::release_device_children(&operation);
}

// ---- Shaders and pipelines ----

<* Construct disabled blending with the selected write mask.
   @param write_mask : "Color channels written by the target."
   @return "A caller-owned color-target state with blending disabled." *>
fn ColorTargetState color_blend_disabled(ColorWriteMask write_mask = COLOR_WRITE_ALL) {
    return { .write_mask = write_mask };
}

<* Construct conventional source-alpha blending with RGBA writes.
   @return "A caller-owned conventional alpha-blend target state." *>
fn ColorTargetState alpha_blend() {
    return {
        .blend = {
            .enable    = true,
            .src_color = BlendFactor.SRC_ALPHA,
            .dst_color = BlendFactor.ONE_MINUS_SRC_ALPHA,
            .color_op  = BlendOp.ADD,
            .src_alpha = BlendFactor.ONE,
            .dst_alpha = BlendFactor.ONE_MINUS_SRC_ALPHA,
            .alpha_op  = BlendOp.ADD,
        },
        .write_mask = COLOR_WRITE_ALL,
    };
}

<* Construct premultiplied-alpha blending with RGBA writes.
   @return "A caller-owned premultiplied-alpha target state." *>
fn ColorTargetState premultiplied_alpha_blend() {
    return {
        .blend = {
            .enable    = true,
            .src_color = BlendFactor.ONE,
            .dst_color = BlendFactor.ONE_MINUS_SRC_ALPHA,
            .color_op  = BlendOp.ADD,
            .src_alpha = BlendFactor.ONE,
            .dst_alpha = BlendFactor.ONE_MINUS_SRC_ALPHA,
            .alpha_op  = BlendOp.ADD,
        },
        .write_mask = COLOR_WRITE_ALL,
    };
}

<* Construct additive blending with RGBA writes.
   @return "A caller-owned additive-blend target state." *>
fn ColorTargetState additive_blend() {
    return {
        .blend = {
            .enable    = true,
            .src_color = BlendFactor.ONE,
            .dst_color = BlendFactor.ONE,
            .color_op  = BlendOp.ADD,
            .src_alpha = BlendFactor.ONE,
            .dst_alpha = BlendFactor.ONE,
            .alpha_op  = BlendOp.ADD,
        },
        .write_mask = COLOR_WRITE_ALL,
    };
}

<* Fill caller-owned targets with one state and return a borrowed packet.
   The returned slice aliases `targets` and inherits its lifetime.
   @param targets : "Caller-owned target storage to fill."
   @param state : "State copied into every target."
   @return "A non-owning color-state packet over targets." *>
fn ColorState uniform_color_state(ColorTargetState[] targets, ColorTargetState state) {
    foreach (&target : targets) *target = state;
    return { .targets = targets };
}

<* Create a compute pipeline. Identical descriptors may alias one backend
   pipeline under distinct handles. Ownership: release with destroy_pipeline,
   once per create. The descriptor and shader bytes are borrowed only for the
   call.
   @param device : "Live device that will own the pipeline handle."
   @param desc : "Borrowed compute pipeline description."
   @return "An owning pipeline handle, or a recoverable invalid-shader, support, capacity, allocation, or compilation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::shader_entry_point_valid(desc.shader.entry_point) : "desc.shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long" *>
fn PipelineHandle? create_compute_pipeline(Device* device, ComputePipelineDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    PipelineHandle pipeline =
        gpu::internal::vk::vk_create_compute_pipeline(operation.state, desc)!;
    gpu::internal::retain_device_children(&operation);
    return pipeline;
}

<* Create a graphics pipeline targeting dynamic rendering. The layout is fixed:
   the global heap set plus a 16-byte vertex/fragment root push range.
   Descriptors identical in immutable state alias one backend pipeline under
   distinct handles. Depth state is bound separately during command recording.
   At most MAX_COLOR_ATTACHMENTS color targets. Ownership:
   release with destroy_pipeline, once per create. The descriptor, shaders, and
   color-format slice are borrowed only for the call. `min_sample_shading`
   must lie in [0, 1]. `min_sample_shading` above 0, and a stage that
   declares SampleRateShading, need DeviceCaps.sample_rate_shading.
   @param device : "Live device that will own the pipeline handle."
   @param desc : "Borrowed graphics pipeline description."
   @return "An owning pipeline handle, or a recoverable invalid-shader, support, capacity, allocation, or compilation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::shader_entry_point_valid(desc.vertex_shader.entry_point) : "desc.vertex_shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long"
   @require gpu::internal::shader_entry_point_valid(desc.fragment_shader.entry_point) : "desc.fragment_shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long"
   @require desc.color_formats.len <= MAX_COLOR_ATTACHMENTS : "desc.color_formats.len must not exceed MAX_COLOR_ATTACHMENTS"
   @require desc.color_formats.len == 0 || desc.color_formats.ptr != null : "desc.color_formats must not be a null slice with nonzero length"
   @require gpu::internal::color_formats_valid(desc.color_formats) : "each desc.color_formats entry must be a defined color format"
   @require gpu::internal::depth_format_valid(desc.depth_format) : "desc.depth_format must be UNDEFINED or a depth-stencil format"
   @require desc.color_formats.len > 0 || desc.depth_format != Format.UNDEFINED : "desc needs at least one color format or a depth format"
   @require gpu::internal::sample_count_valid(desc.sample_count) : "desc.sample_count must be a defined SampleCount"
   @require gpu::internal::min_sample_shading_valid(desc.min_sample_shading) : "desc.min_sample_shading must be in [0, 1]"
   @require gpu::internal::polygon_mode_valid(desc.polygon_mode) : "desc.polygon_mode must be a defined PolygonMode" *>
fn PipelineHandle? create_graphics_pipeline(Device* device, GraphicsPipelineDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    PipelineHandle pipeline =
        gpu::internal::vk::vk_create_graphics_pipeline(operation.state, desc)!;
    gpu::internal::retain_device_children(&operation);
    return pipeline;
}

<* Create a mesh pipeline. Needs DeviceDesc.enable_mesh_shaders; a task
   shader needs DeviceCaps.mesh_shaders.task_shaders. The mesh root travels
   in vertex_root_gpu; raster.topology is ignored.
   @param device : "Live device."
   @param desc : "Borrowed mesh pipeline description."
   @return "Owning pipeline handle, or a recoverable invalid-shader, support, or capacity fault."
   @require desc != null : "desc must not be null"
   @require desc.task_shader.spirv.len == 0 || gpu::internal::shader_entry_point_valid(desc.task_shader.entry_point) : "desc.task_shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long"
   @require gpu::internal::shader_entry_point_valid(desc.mesh_shader.entry_point) : "desc.mesh_shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long"
   @require gpu::internal::shader_entry_point_valid(desc.fragment_shader.entry_point) : "desc.fragment_shader.entry_point must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long"
   @require desc.color_formats.len <= MAX_COLOR_ATTACHMENTS : "desc.color_formats.len must not exceed MAX_COLOR_ATTACHMENTS"
   @require desc.color_formats.len == 0 || desc.color_formats.ptr != null : "desc.color_formats must not be a null slice with nonzero length"
   @require gpu::internal::color_formats_valid(desc.color_formats) : "each desc.color_formats entry must be a defined color format"
   @require gpu::internal::depth_format_valid(desc.depth_format) : "desc.depth_format must be UNDEFINED or a depth-stencil format"
   @require desc.color_formats.len > 0 || desc.depth_format != Format.UNDEFINED : "desc needs at least one color format or a depth format"
   @require gpu::internal::sample_count_valid(desc.sample_count) : "desc.sample_count must be a defined SampleCount"
   @require gpu::internal::polygon_mode_valid(desc.polygon_mode) : "desc.polygon_mode must be a defined PolygonMode" *>
fn PipelineHandle? create_mesh_pipeline(Device* device, MeshPipelineDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    PipelineHandle pipeline =
        gpu::internal::vk::vk_create_mesh_pipeline(operation.state, desc)!;
    gpu::internal::retain_device_children(&operation);
    return pipeline;
}

<* Create a KHR ray-tracing pipeline. Shader groups are ordered ray
   generation, miss, hit, then callable. A zero recursion depth selects one.
   Identical immutable descriptors may alias one backend pipeline under
   distinct owning handles. All descriptor slices and shader bytes are borrowed
   only for the call. `desc.max_recursion_depth` must not exceed
   `DeviceCaps` `ray_tracing_pipelines.max_recursion_depth`; that rule reads
   device state, so a violation panics in safe builds.
   @param device : "Live device created with enable_ray_tracing_pipelines."
   @param desc : "Borrowed structured ray-tracing pipeline description."
   @return "An owning pipeline handle, or a recoverable invalid-shader, support, capacity, allocation, or compilation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::ray_tracing_pipeline_desc_valid(desc) : "desc.ray_generation_shaders must be non-empty, no shader slice may be null with a nonzero length, and the shader group and stage counts must fit uint"
   @require gpu::internal::ray_tracing_hit_groups_valid(desc.hit_groups) : "desc.hit_groups[].kind must be a defined RayTracingHitGroupKind, TRIANGLES groups must not have an intersection shader and PROCEDURAL groups must have one"
   @require gpu::internal::ray_tracing_entry_points_valid(desc) : "every shader entry_point in desc must be null or between 1 and MAX_SHADER_ENTRY_POINT_BYTES bytes long" *>
fn PipelineHandle? create_ray_tracing_pipeline(Device* device, RayTracingPipelineDesc* desc) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    PipelineHandle pipeline =
        gpu::internal::vk::vk_create_ray_tracing_pipeline(
            operation.state,
            desc,
        )!;
    gpu::internal::retain_device_children(&operation);
    return pipeline;
}

<* Return deterministic ray-generation, miss, hit, and callable group ranges
   for a live ray-tracing pipeline. The result contains no borrowed storage.
   The pipeline must be a ray-tracing pipeline; that rule reads pipeline
   state, so a violation panics in safe builds.
   @param device : "Live device that owns pipeline."
   @param pipeline : "Live ray-tracing pipeline handle."
   @return "The pipeline group ranges." *>
fn RayTracingPipelineInfo get_ray_tracing_pipeline_info(Device* device, PipelineHandle pipeline) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_ray_tracing_pipeline_info(
        operation.state,
        pipeline,
    );
}

<* Copy exact native shader-group handles for a contiguous group range.
   `out.len` must equal `group_count * shader_group_handle_size`; zero groups
   require an empty output and perform no backend call. The pipeline must be a
   ray-tracing pipeline and `first_group + group_count` must not exceed its
   total group count; these rules and the output length read pipeline and
   device state, so a violation panics in safe builds.
   @param device : "Live device that owns pipeline."
   @param pipeline : "Live ray-tracing pipeline handle."
   @param first_group : "First group in the deterministic pipeline order."
   @param group_count : "Number of contiguous handles to copy."
   @param out : "Caller-owned exact-size output bytes."
   @return "Success, or a recoverable backend fault." *>
fn void? get_ray_tracing_shader_group_handles(
    Device* device,
    PipelineHandle pipeline,
    uint first_group,
    uint group_count,
    char[] out,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::vk::vk_get_ray_tracing_shader_group_handles(
        operation.state,
        pipeline,
        first_group,
        group_count,
        out,
    )!;
}

<* Return the byte requirement for one present shader role in a live
   ray-tracing group. The role and group category must match. The pipeline
   must be a ray-tracing pipeline, `group` must be below its total group
   count, and `group_shader` must name a shader present in the selected group;
   these rules read pipeline state, so a violation panics in safe builds.
   @param device : "Live device that owns pipeline."
   @param pipeline : "Live ray-tracing pipeline handle."
   @param group : "Group index in the deterministic pipeline order."
   @param group_shader : "Shader role present in the selected group."
   @return "The native byte requirement, or a recoverable backend fault."
   @require group_shader == RayTracingGroupShader.GENERAL || group_shader == RayTracingGroupShader.CLOSEST_HIT || group_shader == RayTracingGroupShader.ANY_HIT || group_shader == RayTracingGroupShader.INTERSECTION : "group_shader must be a defined RayTracingGroupShader" *>
fn ulong? get_ray_tracing_shader_group_stack_size(
    Device* device,
    PipelineHandle pipeline,
    uint group,
    RayTracingGroupShader group_shader,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_ray_tracing_shader_group_stack_size(
        state:        operation.state,
        pipeline:     pipeline,
        group:        group,
        group_shader: group_shader,
    );
}

<* Release one returned pipeline handle.
   Preconditions: recorded and submitted use of this handle is complete.
   Always checked: live identity and ownership.
   Runtime failures: faults preserve this alias; shared backend state is refcounted.
   @param device : "Live device that owns the pipeline."
   @param pipeline : "Owning pipeline handle to release. The zero handle is a no-op."
   @return "Success, or a recoverable in-use fault." *>
fn void? destroy_pipeline(Device* device, PipelineHandle pipeline) {
    if (pipeline == (PipelineHandle){}) return;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(&operation, pipeline.owner, gpu::internal::ResourceOwnerKind.PIPELINE);
    gpu::internal::vk::vk_destroy_pipeline(operation.state, pipeline)!;
    gpu::internal::release_device_children(&operation);
}

<* Byte size of the driver pipeline cache blob. The cache grows as pipelines
   are built — re-query before each export. Must not be called concurrently
   with pipeline creation.
   @param device : "Live device whose cache is queried."
   @return "The current cache byte size, or a recoverable backend fault." *>
fn usz? get_pipeline_cache_size(Device* device) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_pipeline_cache_size(operation.state);
}

<* Fill `out` with the driver pipeline cache blob and return the bytes
   written. `out.len` must be at least the size returned by
   `get_pipeline_cache_size`; that rule reads cache state, so a violation
   panics in safe builds. Feed the blob to RuntimeDesc.pipeline_cache_data before creating a
   later runtime and device. Must not be called concurrently with pipeline
   creation.
   @param device : "Live device whose cache is exported."
   @param out : "Caller-owned output storage sized from a fresh cache-size query."
   @return "Bytes written, or a recoverable backend fault." *>
fn usz? get_pipeline_cache_data(Device* device, char[] out) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_pipeline_cache_data(operation.state, out);
}

// ---- Commands and rendering ----

<* Create one fixed-capacity command allocator for an exact selected queue.
   Zero command-buffer capacity defaults to 32; acceleration-structure geometry
   capacity stays disabled at zero. Storage scales with their product.
   Generated-work storage is sized by reserve_generated_work.
   `command_buffer_capacity` must not exceed MAX_COMMAND_ALLOCATOR_CAPACITY and
   its product with `max_acceleration_structure_geometries_per_build` must fit
   `uint`. A nonzero `max_acceleration_structure_geometries_per_build` must not
   exceed `DeviceCaps` `acceleration_structures.max_geometry_count`; that rule
   reads device state, so a violation panics in safe builds. Creation may fault
   for unsupported acceleration-structure recording, host/device allocation
   failure, or a full allocator table.
   @param device : "Live device that will own the allocator."
   @param queue : "Exact selected queue the allocator records for."
   @param desc : "Borrowed capacity description; null or zero fields select defaults."
   @return "An owning allocator, or a recoverable unsupported-feature, capacity, or allocation fault."
   @require desc == null || desc.command_buffer_capacity <= MAX_COMMAND_ALLOCATOR_CAPACITY : "desc.command_buffer_capacity must not exceed MAX_COMMAND_ALLOCATOR_CAPACITY"
   @require desc == null || gpu::internal::command_allocator_geometry_capacity_fits(desc) : "desc.command_buffer_capacity times desc.max_acceleration_structure_geometries_per_build must fit in uint" *>
fn CommandAllocator? create_command_allocator(Device* device, Queue queue, CommandAllocatorDesc* desc = null) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue(&operation, device, queue);
    CommandAllocatorDesc normalized = desc == null ? {} : *desc;
    if (normalized.command_buffer_capacity == 0) {
        normalized.command_buffer_capacity = DEFAULT_COMMAND_ALLOCATOR_CAPACITY;
    }
    if (normalized.max_acceleration_structure_geometries_per_build > 0) {
        if (!operation.data.caps.acceleration_structures.enabled) {
            return UNSUPPORTED_FEATURE~;
        }
        assert(
            normalized.max_acceleration_structure_geometries_per_build
                <= operation.data.caps.acceleration_structures.max_geometry_count,
            "desc.max_acceleration_structure_geometries_per_build must not exceed DeviceCaps.acceleration_structures.max_geometry_count"
        );
    }
    CommandAllocator allocator = {
        .device = *device,
        .queue  = queue,
    };
    allocator.handle = gpu::internal::vk::vk_create_command_allocator(
        operation.state,
        queue,
        &normalized,
    )!;
    ulong expected_owner = gpu::internal::resource_owner_tag(
        operation.data.resource_owner,
        gpu::internal::ResourceOwnerKind.COMMAND_ALLOCATOR,
    );
    if (!allocator.handle.is_valid()
        || allocator.handle.owner != expected_owner) {
        (void)gpu::internal::vk::vk_destroy_command_allocator(
            operation.state,
            allocator.handle,
        );
        return BACKEND_ERROR~;
    }
    gpu::internal::retain_device_children(&operation);
    return allocator;
}

<* Destroy a quiescent allocator.
   Preconditions: all recording, executable, and submitted units are retired.
   Always checked: identity, ownership, and allocator lifecycle.
   Runtime failures: RESOURCE_IN_USE preserves the token.
   @param allocator : "Owning allocator; success replaces it with the zero value. The zero handle is a no-op."
   @return "Success, or a recoverable resource-in-use fault." *>
fn void? destroy_command_allocator(CommandAllocator* allocator) {
    if (allocator == null) abort("gpu: null CommandAllocator");
    if (allocator.handle == COMMAND_ALLOCATOR_HANDLE_INVALID) return;
    if (!allocator.handle.is_valid()) abort("gpu: malformed CommandAllocator");
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&allocator.device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_command_allocator(&operation, allocator);
    gpu::internal::vk::vk_destroy_command_allocator(
        operation.state,
        allocator.handle,
    )!;
    *allocator = {};
    gpu::internal::release_device_children(&operation);
}

<* Reserve generated-work storage for one pipeline and command kind on a
   quiescent allocator. The backend derives the exact private storage the
   requested command count and concurrency imply; the allocator's fixed
   reservation table bounds replacement. Reservation is transactional: on
   failure the previous matching reservation stays published and usable.
   A preprocessing buffer above `DeviceCaps.max_buffer_size` returns `UNSUPPORTED_FEATURE`.
   The caller externally synchronizes the allocator. `desc.kind` must be a
   defined `GeneratedWorkKind`, `desc.max_commands_per_list` and
   `desc.concurrent_lists` must be greater than 0, and the pipeline must match
   the kind: graphics for DRAW and DRAW_INDEXED, compute for DISPATCH.
   `desc.max_commands_per_list` must not exceed `DeviceCaps`
   `max_generated_work_count`. The pipeline and limit rules read pipeline and
   device state, so a violation panics in safe builds.
   @param allocator : "Live quiescent allocator that owns the reservation."
   @param desc : "Borrowed pipeline, work-kind, command-count, and concurrency description."
   @return "Success, or a recoverable unsupported-feature, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::generated_work_kind_valid(desc.kind) : "desc.kind must be a defined GeneratedWorkKind"
   @require desc.max_commands_per_list > 0 : "desc.max_commands_per_list must be greater than 0"
   @require desc.concurrent_lists > 0 : "desc.concurrent_lists must be greater than 0" *>
fn void? reserve_generated_work(CommandAllocator* allocator, GeneratedWorkReservationDesc* desc) {
    if (allocator == null) abort("gpu: null CommandAllocator");
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&allocator.device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_command_allocator(&operation, allocator);
    gpu::internal::validate_resource_owner(
        &operation,
        desc.pipeline.owner,
        gpu::internal::ResourceOwnerKind.PIPELINE,
    );
    assert(
        desc.max_commands_per_list <= operation.data.caps.max_generated_work_count,
        "desc.max_commands_per_list must not exceed DeviceCaps.max_generated_work_count"
    );
    return gpu::internal::vk::vk_reserve_generated_work(
        operation.state,
        allocator,
        desc,
    );
}

<* Release one generated-work reservation from a quiescent allocator.
   Release never waits for GPU work.
   The caller externally synchronizes the allocator.
   @param allocator : "Live quiescent allocator that owns the reservation."
   @param pipeline : "Exact pipeline named by the reservation."
   @param kind : "Generated-work record kind named by the reservation."
   @return "Success, or a recoverable unsupported-feature, in-use, or resource-state fault."
   @require gpu::internal::generated_work_kind_valid(kind) : "kind must be a defined GeneratedWorkKind" *>
fn void? release_generated_work(CommandAllocator* allocator, PipelineHandle pipeline, GeneratedWorkKind kind) {
    if (allocator == null) abort("gpu: null CommandAllocator");
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&allocator.device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_command_allocator(&operation, allocator);
    gpu::internal::validate_resource_owner(
        &operation,
        pipeline.owner,
        gpu::internal::ResourceOwnerKind.PIPELINE,
    );
    return gpu::internal::vk::vk_release_generated_work(
        state:     operation.state,
        allocator: allocator,
        pipeline:  pipeline,
        kind:      kind,
    );
}

<* Begin recording through an explicit allocator. Recording, ending, or submitting
   commands does not retain application resources. Keep them alive and unmodified
   as required until their last GPU use completes. Destroy and update calls
   do not infer shader use or wait for completion.
   Preconditions: allocator use follows its threading and queue contract.
   Always checked: live identity, ownership, and fixed-unit availability.
   Runtime failures: DEVICE_BUSY when every free unit is still in flight (wait
   on an older completion point and retry); COMMAND_ALLOCATOR_CAPACITY_EXCEEDED
   when every unit is held by open recordings or unsubmitted lists (submit or
   discard one and retry, or use a larger allocator). Both preserve the
   allocator; success retains its device.
   The allocator and returned token are confined to one recording thread.
   @param allocator : "Live allocator with one available fixed recording unit."
   @return "A recording token, or a recoverable capacity or busy fault." *>
fn CommandList? begin_commands(CommandAllocator* allocator) {
    if (allocator == null) abort("gpu: null CommandAllocator");
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&allocator.device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_command_allocator(&operation, allocator);
    CommandList commands;
    gpu::internal::vk::vk_begin_commands(
        operation.state,
        allocator,
        &commands,
    )!;
    gpu::internal::retain_device_children(&operation);
    gpu::internal::transfer_device_operation_pin(&operation);
    return commands;
}

<* Finish and consume a recording token without retaining application resources.
   Preconditions: the command list is recording outside a render pass.
   Always checked: token identity and authoritative phase.
   Runtime failures: failure leaves the token recording. The token and all
   aliases are confined to one thread until this operation succeeds.
   @param commands : "Recording token consumed on success."
   @return "An executable token, or a recoverable command-state fault." *>
fn ExecutableCommandList? end_commands(CommandList* commands) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::DeviceOperation operation =
        gpu::internal::command_operation(record);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::vk::vk_end_commands(operation.state, record)!;
    ExecutableCommandList executable;
    gpu::internal::publish_executable_command_list(record, &executable);
    *commands = {};
    return executable;
}

<* Consume an unfinished recording.
   Preconditions: aliases are thread-confined and have not been consumed.
   Always checked: token identity and authoritative recording phase.
   Runtime failures: failure preserves the token.
   @param commands : "Recording token consumed on success. The zero handle is a no-op."
   @return "Success, or a recoverable command-state fault." *>
fn void? discard_commands(CommandList* commands) {
    if (commands == null) abort("gpu: null CommandList");
    if (commands.record == null && commands.generation == 0 && commands.device_identity == 0) return;
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    gpu::internal::DeviceOperation operation = gpu::internal::command_operation(
        record,
    );
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::vk::vk_discard_commands(
        operation.state,
        record,
        false,
    )!;
    *commands = {};
    gpu::internal::release_device_children(&operation);
    (void)gpu::internal::release_retained_device_pins(&operation);
}

<* Consume an executable token without submitting it.
   Preconditions: aliases are thread-confined and have not been consumed.
   Always checked: token identity and authoritative executable phase.
   Runtime failures: failure preserves the token.
   @param commands : "Executable token consumed on success. The zero handle is a no-op."
   @return "Success, or a recoverable command-state fault." *>
fn void? discard_executable_commands(ExecutableCommandList* commands) {
    if (commands == null) abort("gpu: null ExecutableCommandList");
    if (commands.record == null && commands.generation == 0 && commands.device_identity == 0) return;
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::executable_command(commands)!;
    gpu::internal::DeviceOperation operation = gpu::internal::command_operation(
        record,
    );
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::vk::vk_discard_commands(
        operation.state,
        record,
        true,
    )!;
    *commands = {};
    gpu::internal::release_device_children(&operation);
    (void)gpu::internal::release_retained_device_pins(&operation);
}

<* Open a balanced label region on the recording thread; no-op without debug utils.
   Requires a live unconsumed token and readable non-null label text for this call.
   Invalid token/phase or null label aborts in every build mode. *>
fn void cmd_begin_label(CommandList* commands, ZString label, float[4] color = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    if (label == null) abort("Label is required");
    gpu::internal::vk::vk_cmd_begin_label(record, label, color);
}

<* Close a matching label region on the recording thread; no-op without debug utils.
   Requires a live unconsumed recording token.
   Invalid token or phase aborts in every build mode. *>
fn void cmd_end_label(CommandList* commands) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::vk_cmd_end_label(record);
}

<* Record a buffer-to-buffer copy; surrounding barriers are caller-owned.
   Preconditions: usage and queue access are valid.
   Always checked: token phase, identity, and safe lowering.
   `desc.src.size` must not exceed `desc.dst.size`. `desc.src` and `desc.dst`
   must each lie within its buffer allocation; a violation panics in safe
   builds.
   @param commands : "Live recording token."
   @param desc : "Borrowed exact source and destination ranges."
   @return "Success, or a recoverable command fault."
   @require desc != null : "desc must not be null"
   @require desc.src.size > 0 : "desc.src.size must be greater than 0"
   @require desc.dst.size > 0 : "desc.dst.size must be greater than 0"
   @require desc.src.size <= desc.dst.size : "desc.src.size must not exceed desc.dst.size" *>
fn void? cmd_copy_buffer(CommandList* commands, BufferCopyDesc* desc) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_copy_buffer(record, desc);
}

<* Record a 32-bit-pattern fill over dst.
   Preconditions: four-byte alignment, usage, queue access, and surrounding barriers are valid.
   Always checked: token phase, identity, and safe lowering. `dst` must be
   nonempty and lie within its buffer allocation; a violation panics in safe
   builds.
   @param commands : "Live recording token."
   @param dst : "Destination GPU span."
   @param value : "Repeated 32-bit fill pattern."
   @return "Success, or a recoverable command fault."
   @require dst.size > 0 : "dst.size must be greater than 0" *>
fn void? cmd_fill_buffer(CommandList* commands, GpuSpan dst, uint value) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_fill_buffer(record, dst, value);
}

<* Record a dimension-aware buffer-to-texture copy; the effective layout is
   TRANSFER_DST and surrounding barriers remain caller-owned.
   Preconditions: descriptor resources, usage, queue access, and barriers are valid.
   Always checked: token phase, identities, and safe lowering.
   `desc.aspect` must be a defined aspect the texture format has, and `AUTO` must
   not select a combined depth-stencil format. `desc.mip` must be below the
   texture's mip count and the region must lie within the mip extent and the
   texture's array layers: a 3D texture uses layer 0 and selects depth through
   `z` and `depth`, a 2D texture uses `z` 0 and depth at most 1, and a zero
   extent selects the remainder from the origin. `desc.row_length_texels` must
   be zero or at least the copy width, and the buffer span must hold the whole
   copy. These rules read texture state, so a violation panics in safe builds.
   The resolved buffer offset must be a multiple of four and of the aspect's
   texel block size. A misaligned offset returns INVALID_RESOURCE_STATE in all builds.
   @param commands : "Live recording token."
   @param desc : "Borrowed source-span and destination-texture region."
   @return "Success, or a recoverable command fault."
   @require desc != null : "desc must not be null"
   @require desc.src.size > 0 : "desc.src.size must be greater than 0"
   @require gpu::internal::texture_aspect_valid(desc.aspect) : "desc.aspect must be a defined TextureAspect" *>
fn void? cmd_copy_buffer_to_texture(CommandList* commands, BufferTextureCopyDesc* desc) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_copy_buffer_to_texture(record, desc);
}

<* Clear whole color subresources on a graphics or compute queue outside a pass.
   Use the transfer destination layout and provide the surrounding memory barriers.
   Set unsigned_integer for unsigned integer formats and use ClearColor.uint_rgba.
   INVALID_RESOURCE_STATE reports a queue without graphics or compute capability,
   missing queue access or transfer destination usage, a compressed, depth or
   multisampled texture, a mismatched color type, or an invalid mip or layer range.
   @param commands : "Live recording token."
   @param desc : "Texture, range and format-compatible color."
   @return? COMMAND_RECORDING_ERROR, INVALID_RESOURCE_STATE
   @require desc != null : "desc must not be null" *>
fn void? cmd_clear_color_texture(CommandList* commands, ColorTextureClear* desc) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);

    return gpu::internal::vk::vk_cmd_clear_color_texture(record, desc);
}

<* Record a dimension-aware texture-to-buffer copy; the effective layout is
   TRANSFER_SRC and surrounding barriers remain caller-owned.
   Preconditions: descriptor resources, usage, queue access, and barriers are valid.
   Always checked: token phase, identities, and safe lowering.
   `desc.aspect` must be a defined aspect the texture format has, and `AUTO` must
   not select a combined depth-stencil format. `desc.mip` must be below the
   texture's mip count and the region must lie within the mip extent and the
   texture's array layers: a 3D texture uses layer 0 and selects depth through
   `z` and `depth`, a 2D texture uses `z` 0 and depth at most 1, and a zero
   extent selects the remainder from the origin. `desc.row_length_texels` must
   be zero or at least the copy width, and the buffer span must hold the whole
   copy. These rules read texture state, so a violation panics in safe builds.
   The resolved buffer offset must be a multiple of four and of the aspect's
   texel block size. A misaligned offset returns INVALID_RESOURCE_STATE in all builds.
   @param commands : "Live recording token."
   @param desc : "Borrowed source-texture and destination-span region."
   @return "Success, or a recoverable command fault."
   @require desc != null : "desc must not be null"
   @require desc.dst.size > 0 : "desc.dst.size must be greater than 0"
   @require gpu::internal::texture_aspect_valid(desc.aspect) : "desc.aspect must be a defined TextureAspect" *>
fn void? cmd_copy_texture_to_buffer(CommandList* commands, TextureBufferCopyDesc* desc) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_copy_texture_to_buffer(record, desc);
}

<* Record a texture-to-texture copy; the effective layouts are TRANSFER_SRC
   for the source and TRANSFER_DST for the destination, and surrounding
   barriers remain caller-owned.
   Always checked: token phase and identities. The textures must have equal
   formats and sample counts and the transfer usages; both must be 3D or both
   not; a 3D copy selects no array layers; `desc.aspect` must be an aspect the
   format has, and `AUTO` must not select a combined depth-stencil format; the
   regions must fit both textures and be block aligned; and regions inside one
   texture must not overlap. Those rules read texture state, so a violation
   panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param desc : "Borrowed source and destination region."
   @return "Success, or a recoverable command fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::texture_aspect_valid(desc.aspect) : "desc.aspect must be a defined TextureAspect" *>
fn void? cmd_copy_texture(CommandList* commands, TextureCopyDesc* desc) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_copy_texture(record, desc);
}

<* Record one full BLAS or TLAS build using caller-owned input and scratch
   spans. The command inserts no barrier. Each input span and the scratch span
   must be nonempty, lie within its buffer allocation, and the scratch span
   must cover the build scratch size reported by
   `get_acceleration_structure_requirements`; a violation panics in safe builds.
   `desc.destination` must match the build: a top-level destination takes no
   geometries and between one and its `max_instance_count` instances; a
   bottom-level destination takes exactly its geometries, each of its kind,
   with vertex and primitive counts within its maxima, a transform exactly
   when it has one, no indices and at least three vertices per primitive for
   non-indexed triangles, and no instances. Those rules read destination
   state, so a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param desc : "Borrowed destination, dynamic inputs, and build scratch."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_build_desc_valid(desc) : "desc.geometries[] must have a defined kind, nonzero primitive and vertex counts, a vertex_stride of at least 12 or an aabbs stride of at least 24, and a stride times count that fits in usz" *>
fn void? cmd_build_acceleration_structure(CommandList* commands, AccelerationStructureBuildDesc* desc) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_build_acceleration_structure(record, desc);
}

<* Record an in-place acceleration-structure update using caller-owned input
   and update scratch spans. The application orders a compatible update-enabled
   build before execution; recording needs no host wait and inserts no barrier.
   Each input span and the scratch span must be nonempty, lie within its buffer
   allocation, and the scratch span must cover the update scratch size reported
   by `get_acceleration_structure_requirements`; a violation panics in safe
   builds.
   `desc.destination` must match the build: a top-level destination takes no
   geometries and between one and its `max_instance_count` instances; a
   bottom-level destination takes exactly its geometries, each of its kind,
   with vertex and primitive counts within its maxima, a transform exactly
   when it has one, no indices and at least three vertices per primitive for
   non-indexed triangles, and no instances. An update destination must have been created with
   `flags.allow_update`. Those rules read destination
   state, so a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param desc : "Borrowed destination, matching dynamic inputs, and update scratch."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_build_desc_valid(desc) : "desc.geometries[] must have a defined kind, nonzero primitive and vertex counts, a vertex_stride of at least 12 or an aabbs stride of at least 24, and a stride times count that fits in usz" *>
fn void? cmd_update_acceleration_structure(CommandList* commands, AccelerationStructureBuildDesc* desc) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_update_acceleration_structure(record, desc);
}

<* Record one GPU-ranged BLAS or TLAS build. The descriptor counts are CPU
   maxima; each triangle `vertex_count` is the exact `maxVertex + 1` bound.
   `ranges` begins with one packed AccelerationStructureIndirectBuildRange per
   BLAS geometry, or one for a TLAS, at fixed 16-byte stride. Its address must
   be four-byte aligned and its allocation must support indirect use.
   Preconditions: acceleration-structure indirect builds are enabled; every
   GPU primitive count is no greater than its descriptor maximum; zero is
   valid. Each GPU count plus offset fits the corresponding explicit input
   span. The command is recorded outside a render pass on a graphics or compute
   queue and inserts no barrier. Order a GPU producer with a barrier whose
   destination contains both `indirect` and `acceleration_structure_build`.
   The caller keeps the destination, inputs, scratch, and range span alive and
   unmodified as required through their final GPU use. Every span must lie
   within its buffer allocation and the scratch span must cover the build
   scratch size reported by `get_acceleration_structure_requirements`; a
   violation panics in safe builds.
   `desc.destination` must match the build: a top-level destination takes no
   geometries and between one and its `max_instance_count` instances; a
   bottom-level destination takes exactly its geometries, each of its kind,
   with vertex and primitive counts within its maxima, a transform exactly
   when it has one, no indices and at least three vertices per primitive for
   non-indexed triangles, and no instances. Those rules read destination
   state, so a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param desc : "Borrowed destination, maximum-count inputs, and build scratch."
   @param ranges : "Caller-owned GPU-authored fixed-stride range records."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_build_desc_valid(desc) : "desc.geometries[] must have a defined kind, nonzero primitive and vertex counts, a vertex_stride of at least 12 or an aabbs stride of at least 24, and a stride times count that fits in usz"
   @require ranges.size > 0 : "ranges.size must be greater than 0" *>
fn void? cmd_build_acceleration_structure_indirect(
    CommandList* commands,
    AccelerationStructureBuildDesc* desc,
    GpuSpan ranges,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_build_acceleration_structure_indirect(
        record,
        desc,
        ranges,
    );
}

<* Record one in-place GPU-ranged acceleration-structure update. Descriptor
   counts remain CPU maxima and triangle `vertex_count` remains the exact
   `maxVertex + 1` bound. The fixed 16-byte packet, capability, alignment,
   ownership, queue, render-scope, barrier, and lifetime rules are identical to
   cmd_build_acceleration_structure_indirect.
   Preconditions: an update-enabled build precedes execution on the GPU and every
   GPU-authored actual count equals the corresponding actual count from its
   prior build or update, while remaining within the supplied CPU maximum and
   explicit input span. The library does not inspect or read back the packet.
   Every span must lie within its buffer allocation and the scratch span must
   cover the update scratch size reported by
   `get_acceleration_structure_requirements`; a violation panics in safe builds.
   `desc.destination` must match the build: a top-level destination takes no
   geometries and between one and its `max_instance_count` instances; a
   bottom-level destination takes exactly its geometries, each of its kind,
   with vertex and primitive counts within its maxima, a transform exactly
   when it has one, no indices and at least three vertices per primitive for
   non-indexed triangles, and no instances. An update destination must have been created with
   `flags.allow_update`. Those rules read destination
   state, so a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param desc : "Borrowed destination, maximum-count inputs, and update scratch."
   @param ranges : "Caller-owned GPU-authored fixed-stride range records."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::acceleration_structure_build_desc_valid(desc) : "desc.geometries[] must have a defined kind, nonzero primitive and vertex counts, a vertex_stride of at least 12 or an aabbs stride of at least 24, and a stride times count that fits in usz"
   @require ranges.size > 0 : "ranges.size must be greater than 0" *>
fn void? cmd_update_acceleration_structure_indirect(
    CommandList* commands,
    AccelerationStructureBuildDesc* desc,
    GpuSpan ranges,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_update_acceleration_structure_indirect(
        record,
        desc,
        ranges,
    );
}

<* Record one device clone into distinct compatible storage. The application
   orders source construction before execution; no host wait or implicit barrier.
   The destination storage must be at least as large as the source storage;
   that rule reads structure state, so a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param source : "Source constructed before clone execution and kept live through completion."
   @param destination : "Compatible destination with sufficient storage, kept live through completion."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require source != destination : "source and destination must be distinct acceleration structures" *>
fn void? cmd_clone_acceleration_structure(
    CommandList* commands,
    AccelerationStructureHandle source,
    AccelerationStructureHandle destination,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_clone_acceleration_structure(
        record,
        source,
        destination,
    );
}

<* Record a device write of the storage size a compacted copy of `source` needs,
   one `ulong`, into caller storage. The write is a transfer after a device-side
   wait for the value; this call never waits on the host.
   The build of `source` must precede execution behind an
   `.acceleration_structure_build` barrier, and `source` must have been created
   with `flags.allow_compaction` and not be a compacted copy; those rules read
   structure state, so a violation panics in safe builds. Two writes for one
   structure must not execute at the same time.
   @param commands : "Live recording token outside a render pass."
   @param source : "Structure built before execution and kept live through completion."
   @param dst : "Destination GPU span, large and aligned enough for one ulong."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require gpu::internal::span_holds_records(dst, ulong::size, 1) : "dst must be nonempty and hold one packed ulong value" *>
fn void? cmd_write_compacted_size(
    CommandList* commands,
    AccelerationStructureHandle source,
    GpuSpan dst,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_write_compacted_size(
        record,
        source,
        dst,
    );
}

<* Record one device copy of `source` into the smaller storage its compacted
   form needs. The application orders source construction before execution; no
   host wait or implicit barrier. The copy traces like the source and has an
   address of its own; it can be cloned, never built, updated or compacted.
   `source` must have been created with `flags.allow_compaction`, and
   `destination` with the same descriptor and the `compacted_size` that
   `cmd_write_compacted_size` reported for `source`. Those rules read structure
   state, so a violation panics in safe builds; the reported size itself is not
   checked.
   @param commands : "Live recording token outside a render pass."
   @param source : "Source constructed before execution and kept live through completion."
   @param destination : "Compatible destination created with a compacted_size, kept live through completion."
   @return "Success, or a recoverable command, capacity, or support fault."
   @require source != destination : "source and destination must be distinct acceleration structures" *>
fn void? cmd_compact_acceleration_structure(
    CommandList* commands,
    AccelerationStructureHandle source,
    AccelerationStructureHandle destination,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_compact_acceleration_structure(
        record,
        source,
        destination,
    );
}

<* Bind the active compute, graphics, or ray-tracing pipeline for later commands.
   Preconditions: the pipeline is live and valid for later use on this queue.
   Always checked: token phase, pipeline identity, ownership, descriptor-heap
   binding prerequisites, and a safe native snapshot.
   @param commands : "Live recording token."
   @param pipeline : "Compute, graphics, or ray-tracing pipeline to bind."
   @return "Success, or a recoverable command or compatibility fault." *>
fn void? cmd_bind_pipeline(CommandList* commands, PipelineHandle pipeline) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_bind_pipeline(record, pipeline);
}

<* Borrow a trivially copyable value as an inline root payload.
   The bytes are copied during the recording call and the value need not
   outlive it; its size must be a multiple of four and at most
   `INLINE_ROOT_CAPACITY`.
   @param value : "Pointer to the payload value."
   @return "A borrowed byte slice over the value." *>
macro char[] @inline_root(value) => ((char*)value)[:@sizeof(*value)];

<* Dispatch with one root passed unchanged at offset 0; zero is valid.
   Preconditions: a compute pipeline is active, group counts fit DeviceCaps,
   root-reachable allocations admit the queue, and shaders branch before
   dereferencing zero unless relying on defined robustness.
   Always checked: token identity, authoritative recording phase, and a
   usable bound-pipeline snapshot.
   @param commands : "Live recording token."
   @param root : "Root GPU address passed unchanged; zero is valid."
   @param groups : "Workgroup counts in X, Y, and Z."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command or pipeline fault."
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_dispatch(CommandList* commands, GpuAddress root, Vec3u groups, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_dispatch(record, root, groups);
}

<* Dispatch indirectly with the root passed unchanged; zero is valid.
   Preconditions: compute state, args, queue access, barriers, and GPU-written
   group counts are valid; shaders make zero dereference safe.
   Always checked: token phase, identities, a usable bound-pipeline snapshot,
   and safe lowering. `args` must lie within its buffer allocation; a
   violation panics in safe builds.
   @param commands : "Live recording token."
   @param root : "Root GPU address passed unchanged; zero is valid."
   @param args : "Non-owning span containing one GPU-written dispatch record."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command or pipeline fault."
   @require gpu::internal::span_holds_bytes(args, DispatchIndirectCommand::size) : "args must be nonempty and hold one DispatchIndirectCommand"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_dispatch_indirect(CommandList* commands, GpuAddress root, GpuSpan args, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_dispatch_indirect(record, root, args);
}

<* Execute GPU-written dispatch records, forwarding every embedded root unchanged;
   zero roots are valid.
   Preconditions: compute state, spans, count, queue access, barriers, and
   shader zero paths are valid.
   Always checked: token phase, identities, capacity, a usable bound-pipeline
   snapshot, and safe lowering. When `max_dispatch_count` is nonzero,
   `records` and `count_span` must each lie within its buffer allocation; a
   violation panics in safe builds.
   Runtime failures: missing capability faults UNSUPPORTED_FEATURE; unavailable
   reserved scratch faults GENERATED_SCRATCH_EXHAUSTED.
   @param commands : "Live recording token."
   @param records : "Non-owning GPU-written generated-dispatch record range."
   @param count_span : "Non-owning span containing the GPU-written dispatch count."
   @param max_dispatch_count : "Maximum generated records to execute."
   @return "Success, or a recoverable command, support, or scratch-capacity fault."
   @require gpu::internal::generated_spans_hold(records, count_span, GeneratedDispatchRecord::size, max_dispatch_count) : "records must hold max_dispatch_count GeneratedDispatchRecord values and count_span one uint when max_dispatch_count is nonzero" *>
fn void? cmd_dispatch_generated(CommandList* commands, GpuSpan records, GpuSpan count_span, uint max_dispatch_count) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_dispatch_generated(
        commands:            record,
        records:            records,
        count_span:         count_span,
        max_dispatch_count: max_dispatch_count,
    );
}

<* Record one direct ray dispatch through the active ray-tracing pipeline.
   The caller owns, populates, uploads, synchronizes, and retains every SBT
   span. The command pushes one RootPush value and inserts no hidden barrier,
   bind, upload, submission, or wait. Each nonempty SBT region span must lie
   within its buffer allocation; a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param root : "Root GPU address passed unchanged to all ray-tracing stages."
   @param shader_binding_table : "Borrowed caller-owned SBT regions."
   @param dimensions : "Nonzero direct trace width, height, and depth within the selected device limits."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable pipeline or support fault."
   @require shader_binding_table != null : "shader_binding_table must not be null"
   @require gpu::internal::ray_tracing_shader_binding_table_valid(shader_binding_table) : "shader_binding_table regions must each be the zero value with stride 0 or a span with a nonzero size"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_trace_rays(
    CommandList* commands,
    GpuAddress root,
    RayTracingShaderBindingTable* shader_binding_table,
    Vec3u dimensions,
    char[] inline_root = {},
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_trace_rays(
        record,
        root,
        shader_binding_table,
        dimensions,
    );
}

<* Record one basic indirect ray dispatch through the active ray-tracing
   pipeline. The root and caller-owned SBT remain direct; only dimensions come
   from the GPU span. The command inserts no hidden synchronization or work.
   Each nonempty SBT region span must lie within its buffer allocation; a
   violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param root : "Root GPU address pushed unchanged; zero is valid."
   @param shader_binding_table : "Borrowed caller-owned direct shader binding table regions."
   @param args : "Caller-owned span beginning with one GPU-written TraceRaysIndirectCommand, valid through completion."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, pipeline, or support fault."
   @require shader_binding_table != null : "shader_binding_table must not be null"
   @require gpu::internal::ray_tracing_shader_binding_table_valid(shader_binding_table) : "shader_binding_table regions must each be the zero value with stride 0 or a span with a nonzero size"
   @require gpu::internal::span_holds_bytes(args, TraceRaysIndirectCommand::size) : "args must be nonempty and hold one TraceRaysIndirectCommand"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_trace_rays_indirect(
    CommandList* commands,
    GpuAddress root,
    RayTracingShaderBindingTable* shader_binding_table,
    GpuSpan args,
    char[] inline_root = {},
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_trace_rays_indirect(
        record,
        root,
        shader_binding_table,
        args,
    );
}

<* Record one Indirect2 ray dispatch through the active ray-tracing pipeline.
   The root stays direct; the shader binding table regions and dimensions all
   come from the GPU packet. The command inserts no hidden synchronization or
   work.
   @param commands : "Live recording token outside a render pass."
   @param root : "Root GPU address pushed unchanged; zero is valid."
   @param args : "Caller-owned span beginning with one GPU-written TraceRaysIndirectCommand2; the packet and every shader binding table allocation it addresses must remain valid through completion."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, pipeline, or support fault."
   @require gpu::internal::span_holds_bytes(args, TraceRaysIndirectCommand2::size) : "args must be nonempty and hold one TraceRaysIndirectCommand2"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_trace_rays_indirect2(CommandList* commands, GpuAddress root, GpuSpan args, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_trace_rays_indirect2(record, root, args);
}

<* Set a caller-derived byte size after binding a dynamic-stack ray pipeline.
   The value must fit uint and cover every shader execution in later traces.
   @param commands : "Live recording token outside a render pass on a compute-capable graphics or compute family."
   @param pipeline_stack_size : "Sufficient byte count, which may be zero; must fit uint."
   @return "Success, or a recoverable command, pipeline, queue, scope, or support fault."
   @require pipeline_stack_size <= uint::max : "pipeline_stack_size must fit uint" *>
fn void? cmd_set_ray_tracing_pipeline_stack_size(CommandList* commands, ulong pipeline_stack_size) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_set_ray_tracing_pipeline_stack_size(
        record,
        pipeline_stack_size,
    );
}

<* Create immutable attachment metadata and any required subresource view
   before recording. The returned handle retains its texture. The texture must
   be two-dimensional with color or depth attachment usage, and `desc.mip_level`
   and `desc.array_layer` must lie inside it; those rules read texture state, so
   a violation panics in safe builds.
   @param device : "Live device that owns the texture."
   @param desc : "Borrowed texture subresource description."
   @return "An owning attachment-view handle, or a recoverable capacity or allocation fault."
   @require desc != null : "desc must not be null" *>
fn AttachmentViewHandle? create_attachment_view(Device* device, AttachmentViewDesc* desc) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        desc.texture.owner,
        gpu::internal::ResourceOwnerKind.TEXTURE,
    );
    AttachmentViewHandle view = gpu::internal::vk::vk_create_attachment_view(
        operation.state,
        desc,
    )!;
    gpu::internal::retain_device_children(&operation);
    return view;
}

<* Destroy an attachment view.
   Preconditions: every recorded and submitted use is complete.
   Always checked: live identity and ownership.
   Runtime failures: faults preserve the view.
   @param device : "Live device that owns the attachment view."
   @param view : "Owning attachment-view handle to destroy. The zero handle is a no-op."
   @return "Success, or a recoverable resource-state fault for a swapchain-owned view." *>
fn void? destroy_attachment_view(Device* device, AttachmentViewHandle view) {
    if (view == (AttachmentViewHandle){}) return;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        &operation,
        view.owner,
        gpu::internal::ResourceOwnerKind.ATTACHMENT_VIEW,
    );
    gpu::internal::vk::vk_destroy_attachment_view(operation.state, view)!;
    gpu::internal::release_device_children(&operation);
}

<* A stencil face that keeps on fail and depth-fail with full masks. Covers
   writing an id (`ALWAYS` / `REPLACE`) and masking by id (`EQUAL` / `KEEP`).
   @param compare : "Stencil comparison."
   @param pass : "Operation when stencil and depth pass."
   @param reference : "Reference value for the comparison and REPLACE."
   @return "A caller-owned face state." *>
fn StencilFaceState stencil_face(CompareOp compare, StencilOp pass, uint reference) {
    return {
        .compare      = compare,
        .fail         = StencilOp.KEEP,
        .pass         = pass,
        .depth_fail   = StencilOp.KEEP,
        .compare_mask = STENCIL_MASK_ALL,
        .write_mask   = STENCIL_MASK_ALL,
        .reference    = reference,
    };
}

<* Construct full-area viewport/scissor with zero raster/depth state.
   The returned color packet is empty and must be supplied separately for a
   color pipeline. Dimensions must be in [1, int::max].
   @param width : "Positive render width representable as int."
   @param height : "Positive render height representable as int."
   @return "A caller-owned graphics state."
   @require width > 0 && width <= (uint)int::max : "width must be in [1, int::max]"
   @require height > 0 && height <= (uint)int::max : "height must be in [1, int::max]" *>
fn GraphicsState render_geometry_state(uint width, uint height) {
    return {
        .viewport = {
            .width     = (float)width,
            .height    = (float)height,
            .max_depth = 1.0f,
        },
        .scissor = {
            .width  = (int)width,
            .height = (int)height,
        },
        .raster = {},
        .depth  = {},
    };
}

<* Begin a render pass without changing command-buffer graphics state.
   Preconditions: attachments, layouts, queue access, dimensions, and pass phase are valid.
   Always checked: token phase, identities, and safe lowering.
   `desc.colors` must hold at most MAX_COLOR_ATTACHMENTS entries and not be a
   null slice with nonzero length. `desc.width` and `desc.height` must be both
   zero or both nonzero, and a zero extent needs at least one attachment.
   `desc.depth.resolve_mode` must be a defined `DepthResolveMode` when a depth
   resolve view is set. A depth resolve needs a depth-only attachment format;
   that rule reads view state, so a violation panics in safe builds.
   @param commands : "Live recording token outside a render pass."
   @param desc : "Borrowed attachment and render-area description copied into the command stream; a zero extent selects the first attachment's extent."
   @return "Success, or a recoverable command, resource-state, or compatibility fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::render_pass_desc_valid(desc) : "desc.colors must hold at most MAX_COLOR_ATTACHMENTS entries and not be a null slice with nonzero length, desc.width and desc.height must be both zero or both nonzero, a zero extent needs an attachment, and desc.depth.resolve_mode must be a defined DepthResolveMode when a depth resolve view is set" *>
fn void? cmd_begin_render_pass(CommandList* commands, RenderPassDesc* desc) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_begin_render_pass(record, desc);
}

<* Replace complete graphics state before or during a pass.
   Preconditions: a compatible graphics pipeline is bound, the queue is
   graphics-capable, and all state values are valid.
   Always checked: token phase and safe lowering.
   `state.color.targets` must hold at most MAX_COLOR_ATTACHMENTS entries and
   not be a null slice with nonzero length. LINES and POINTS return
   `UNSUPPORTED_FEATURE` without `DeviceCaps.line_and_point_topology`.
   @param commands : "Live recording token."
   @param state : "Borrowed complete graphics state copied into the command stream."
   @return "Success, or a recoverable command, pipeline, or support fault."
   @require state != null : "state must not be null"
   @require gpu::internal::color_state_valid(&state.color) : "state.color.targets must hold at most MAX_COLOR_ATTACHMENTS entries and not be a null slice with nonzero length" *>
fn void? cmd_set_graphics_state(CommandList* commands, GraphicsState* state) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_set_graphics_state(record, state);
}

<* End the active render pass without adding synchronization.
   Preconditions: a render pass is active.
   Always checked: token identity and authoritative render-pass phase.
   @param commands : "Live recording token inside a render pass."
   @return "Success, or a recoverable command-state fault." *>
fn void? cmd_end_render_pass(CommandList* commands) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_end_render_pass(record);
}

<* Set a viewport on the recording thread before or during a pass, after complete graphics state.
   Requires a live unconsumed token and readable viewport: finite, within device bounds, nonzero height.
   Invalid token/phase or null viewport aborts in every build mode; state is copied for this call. *>
fn void cmd_set_viewport(CommandList* commands, Viewport* viewport) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    if (viewport == null) abort("Viewport is required");
    gpu::internal::vk::vk_cmd_set_viewport(record, viewport);
}

<* Set a scissor on the recording thread before or during a pass, after complete graphics state.
   Requires a live unconsumed token and readable scissor: nonnegative, signed-representable origin/extent.
   Invalid token/phase or null scissor aborts in every build mode; overscan is valid and state is copied. *>
fn void cmd_set_scissor(CommandList* commands, ScissorRect* scissor) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    if (scissor == null) abort("Scissor is required");
    gpu::internal::vk::vk_cmd_set_scissor(record, scissor);
}

<* Draw with vertex and fragment roots passed unchanged; either may be zero.
   Preconditions: a compatible graphics pipeline, render pass, complete state,
   and queue-admitted root data; shaders make zero dereference safe.
   Always checked: token identity, authoritative render-pass phase, and a
   usable bound-pipeline snapshot.
   @param commands : "Live recording token inside a render pass."
   @param vertex_root : "Vertex root GPU address passed unchanged; zero is valid."
   @param fragment_root : "Fragment root GPU address passed unchanged; zero is valid."
   @param vertex_count : "Vertices drawn per instance."
   @param instance_count : "Instances to draw."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, pipeline, or state fault."
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw(CommandList* commands, GpuAddress vertex_root, GpuAddress fragment_root, uint vertex_count, uint instance_count, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw(
        commands:        record,
        vertex_root:    vertex_root,
        fragment_root:  fragment_root,
        vertex_count:   vertex_count,
        instance_count: instance_count,
    );
}

<* Draw indexed geometry with both roots passed unchanged; either may be zero.
   Preconditions: graphics state is valid, index_span and root data admit the
   queue, and shaders make zero dereference safe.
   Always checked: token phase, identities, a usable bound-pipeline snapshot,
   and safe lowering. `index_span` must lie within its buffer allocation; a
   violation panics in safe builds.
   @param commands : "Live recording token inside a render pass."
   @param vertex_root : "Vertex root GPU address passed unchanged; zero is valid."
   @param fragment_root : "Fragment root GPU address passed unchanged; zero is valid."
   @param index_span : "Non-owning index-data range kept alive by the caller through completion."
   @param index_count : "Indices drawn per instance."
   @param instance_count : "Instances to draw."
   @param index_type : "Index element width; defaults to U32."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, pipeline, or state fault."
   @require gpu::internal::index_span_holds_indices(index_span, index_type, index_count) : "index_span must be nonempty and hold index_count indices of index_type"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_indexed(CommandList* commands, GpuAddress vertex_root, GpuAddress fragment_root, GpuSpan index_span, uint index_count, uint instance_count, IndexType index_type = IndexType.U32, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_indexed(
        commands:        record,
        vertex_root:    vertex_root,
        fragment_root:  fragment_root,
        index_span:     index_span,
        index_count:    index_count,
        instance_count: instance_count,
        index_type:     index_type,
    );
}

<* Dispatch mesh work groups inside a render pass with a bound mesh pipeline
   and complete graphics state. Roots are pushed unchanged; zero is valid.
   Group counts must fit DeviceCaps.mesh_shaders.
   @param commands : "Live recording token inside a render pass."
   @param mesh_root : "Task or mesh stage root address."
   @param fragment_root : "Fragment root address."
   @param groups : "Task work groups with a task shader, else mesh work groups."
   @param inline_root : "Optional push payload borrowed for this call; see cmd_draw."
   @return "Success, or a recoverable command, pipeline, or support fault."
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_mesh_tasks(CommandList* commands, GpuAddress mesh_root, GpuAddress fragment_root, Vec3u groups, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_mesh_tasks(
        commands:        record,
        mesh_root:     mesh_root,
        fragment_root: fragment_root,
        groups:        groups,
    );
}

<* Dispatch mesh work groups from GPU-visible DrawMeshTasksIndirectCommand
   records; one root pair applies to every draw. Same preconditions as
   cmd_draw_mesh_tasks; args must be visible to the indirect stage.
   @param commands : "Live recording token inside a render pass."
   @param mesh_root : "Task or mesh stage root address."
   @param fragment_root : "Fragment root address."
   @param args : "Non-owning record array kept alive by the caller through completion."
   @param draw_count : "Number of records to execute."
   @param inline_root : "Optional push payload borrowed for this call; see cmd_draw."
   @return "Success, or a recoverable command, support, or pipeline fault."
   @require gpu::internal::span_holds_records(args, DrawMeshTasksIndirectCommand::size, draw_count) : "args must be nonempty and hold draw_count DrawMeshTasksIndirectCommand values"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_mesh_tasks_indirect(CommandList* commands, GpuAddress mesh_root, GpuAddress fragment_root, GpuSpan args, uint draw_count, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_mesh_tasks_indirect(
        commands:        record,
        mesh_root:     mesh_root,
        fragment_root: fragment_root,
        args:          args,
        draw_count:    draw_count,
    );
}

<* As cmd_draw_mesh_tasks_indirect with a GPU-written draw count. Needs
   DeviceCaps.draw_indirect_count.
   @param commands : "Live recording token inside a render pass."
   @param mesh_root : "Task or mesh stage root address."
   @param fragment_root : "Fragment root address."
   @param args : "Non-owning record array kept alive by the caller through completion."
   @param count_span : "Non-owning span holding the GPU-written draw count."
   @param max_draw_count : "Maximum records the GPU count may select."
   @param inline_root : "Optional push payload borrowed for this call; see cmd_draw."
   @return "Success, or a recoverable command, support, or pipeline fault."
   @require gpu::internal::span_holds_records(args, DrawMeshTasksIndirectCommand::size, max_draw_count) : "args must be nonempty and hold max_draw_count DrawMeshTasksIndirectCommand values"
   @require gpu::internal::span_holds_bytes(count_span, uint::size) : "count_span must be nonempty and hold one uint"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_mesh_tasks_indirect_count(CommandList* commands, GpuAddress mesh_root, GpuAddress fragment_root, GpuSpan args, GpuSpan count_span, uint max_draw_count, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_mesh_tasks_indirect_count(
        commands:         record,
        mesh_root:      mesh_root,
        fragment_root:  fragment_root,
        args:           args,
        count_span:     count_span,
        max_draw_count: max_draw_count,
    );
}

<* Draw indirectly with one root pair passed unchanged to every draw; zero is valid.
   Preconditions: graphics state, args, count, queue access, and barriers are valid;
   root data admits the queue and shaders make zero dereference safe.
   Always checked: token phase, identities, a usable bound-pipeline snapshot,
   and safe lowering. `args` must lie within its buffer allocation; a
   violation panics in safe builds.
   @param commands : "Live recording token inside a render pass."
   @param vertex_root : "Vertex root GPU address passed unchanged; zero is valid."
   @param fragment_root : "Fragment root GPU address passed unchanged; zero is valid."
   @param args : "Non-owning array of indirect draw records kept alive by the caller through completion."
   @param draw_count : "Number of indirect records to execute."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, pipeline, or state fault."
   @require gpu::internal::span_holds_records(args, DrawIndirectCommand::size, draw_count) : "args must be nonempty and hold draw_count DrawIndirectCommand values"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_indirect(CommandList* commands, GpuAddress vertex_root, GpuAddress fragment_root, GpuSpan args, uint draw_count, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_indirect(
        commands:       record,
        vertex_root:   vertex_root,
        fragment_root: fragment_root,
        args:          args,
        draw_count:    draw_count,
    );
}

<* Indexed indirect draw with one unchanged root pair; zero is valid.
   Preconditions: graphics state, spans, count, queue access, and barriers are
   valid; shader zero paths and GPU-written index bounds are caller-owned.
   Always checked: token phase, identities, a usable bound-pipeline snapshot,
   and safe lowering. `args` and `index_span` must each lie within its buffer
   allocation; a violation panics in safe builds.
   @param commands : "Live recording token inside a render pass."
   @param vertex_root : "Vertex root GPU address passed unchanged; zero is valid."
   @param fragment_root : "Fragment root GPU address passed unchanged; zero is valid."
   @param args : "Non-owning array of indexed indirect records kept alive by the caller through completion."
   @param draw_count : "Number of indirect records to execute."
   @param index_span : "Non-owning index-data range kept alive by the caller through completion."
   @param index_type : "Index element width; defaults to U32."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, pipeline, or state fault."
   @require gpu::internal::span_holds_records(args, DrawIndexedIndirectCommand::size, draw_count) : "args must be nonempty and hold draw_count DrawIndexedIndirectCommand values"
   @require index_span.size > 0 : "index_span.size must be greater than 0"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_indexed_indirect(CommandList* commands, GpuAddress vertex_root, GpuAddress fragment_root, GpuSpan args, uint draw_count, GpuSpan index_span, IndexType index_type = IndexType.U32, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_indexed_indirect(
        commands:       record,
        vertex_root:   vertex_root,
        fragment_root: fragment_root,
        args:          args,
        draw_count:    draw_count,
        index_span:    index_span,
        index_type:    index_type,
    );
}

<* Count-buffer indexed draw with one unchanged root pair; zero is valid.
   Preconditions: graphics state, spans, counts, queue access, barriers, shader
   zero paths, and GPU-written index bounds are valid.
   Always checked: token phase, identities, a usable bound-pipeline snapshot,
   and safe lowering. `args`, `count_span` and `index_span` must each lie
   within its buffer allocation; a violation panics in safe builds.
   Runtime failures: unsupported count execution faults UNSUPPORTED_FEATURE.
   @param commands : "Live recording token inside a render pass."
   @param vertex_root : "Vertex root GPU address passed unchanged; zero is valid."
   @param fragment_root : "Fragment root GPU address passed unchanged; zero is valid."
   @param args : "Non-owning array of indexed indirect records kept alive by the caller through completion."
   @param count_span : "Non-owning span containing the GPU-written draw count."
   @param max_draw_count : "Maximum records the GPU count may select."
   @param index_span : "Non-owning index-data range kept alive by the caller through completion."
   @param index_type : "Index element width; defaults to U32."
   @param inline_root : "Optional payload copied into the push block during this call at the bound pipeline's payload offset; empty pushes the header only. Length must be a multiple of four and at most INLINE_ROOT_CAPACITY. The payload must also fit ROOT_PUSH_CAPACITY from that offset and the reflected push block; that rule reads pipeline state, so a violation panics in safe builds."
   @return "Success, or a recoverable command, support, pipeline, or state fault."
   @require gpu::internal::span_holds_records(args, DrawIndexedIndirectCommand::size, max_draw_count) : "args must be nonempty and hold max_draw_count DrawIndexedIndirectCommand values"
   @require gpu::internal::span_holds_bytes(count_span, uint::size) : "count_span must be nonempty and hold one uint"
   @require index_span.size > 0 : "index_span.size must be greater than 0"
   @require gpu::internal::inline_root_valid(inline_root) : "inline_root.len must be a multiple of 4 and at most INLINE_ROOT_CAPACITY" *>
fn void? cmd_draw_indexed_indirect_count(CommandList* commands, GpuAddress vertex_root, GpuAddress fragment_root, GpuSpan args, GpuSpan count_span, uint max_draw_count, GpuSpan index_span, IndexType index_type = IndexType.U32, char[] inline_root = {}) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    gpu::internal::vk::set_inline_root(record, inline_root);
    return gpu::internal::vk::vk_cmd_draw_indexed_indirect_count(
        commands:        record,
        vertex_root:    vertex_root,
        fragment_root:  fragment_root,
        args:           args,
        count_span:     count_span,
        max_draw_count: max_draw_count,
        index_span:     index_span,
        index_type:     index_type,
    );
}

<* Execute GPU-written draw records, forwarding every embedded root unchanged;
   zero roots are valid.
   Preconditions: graphics state, spans, count, queue access, barriers, and
   shader zero paths are valid.
   Always checked: token phase, identities, capacity, a usable bound-pipeline
   snapshot, and safe lowering. When `max_draw_count` is nonzero, `records`
   and `count_span` must each lie within its buffer allocation; a violation
   panics in safe builds.
   Runtime failures: missing capability faults UNSUPPORTED_FEATURE; unavailable
   reserved scratch faults GENERATED_SCRATCH_EXHAUSTED.
   @param commands : "Live recording token inside a render pass."
   @param records : "Non-owning GPU-written generated-draw record range."
   @param count_span : "Non-owning span containing the GPU-written draw count."
   @param max_draw_count : "Maximum generated records to execute."
   @return "Success, or a recoverable command, support, or scratch-capacity fault."
   @require gpu::internal::generated_spans_hold(records, count_span, GeneratedDrawRecord::size, max_draw_count) : "records must hold max_draw_count GeneratedDrawRecord values and count_span one uint when max_draw_count is nonzero" *>
fn void? cmd_draw_generated(CommandList* commands, GpuSpan records, GpuSpan count_span, uint max_draw_count) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_draw_generated(
        commands:        record,
        records:        records,
        count_span:     count_span,
        max_draw_count: max_draw_count,
    );
}

<* Execute indexed GPU-written records, forwarding every embedded root unchanged;
   zero roots are valid.
   Preconditions: graphics state, spans, count, queue access, barriers, shader
   zero paths, and GPU-written index bounds are valid.
   Always checked: token phase, identities, capacity, a usable bound-pipeline
   snapshot, and safe lowering. When `max_draw_count` is nonzero, `records`,
   `count_span` and `index_span` must each lie within its buffer allocation; a
   violation panics in safe builds.
   Runtime failures: missing capability faults UNSUPPORTED_FEATURE; unavailable
   reserved scratch faults GENERATED_SCRATCH_EXHAUSTED.
   @param commands : "Live recording token inside a render pass."
   @param records : "Non-owning GPU-written indexed generated-draw record range."
   @param count_span : "Non-owning span containing the GPU-written draw count."
   @param max_draw_count : "Maximum generated records to execute."
   @param index_span : "Non-owning index-data range kept alive by the caller through completion."
   @param index_type : "Index element width; defaults to U32."
   @return "Success, or a recoverable command, support, or scratch-capacity fault."
   @require gpu::internal::generated_spans_hold(records, count_span, GeneratedDrawIndexedRecord::size, max_draw_count) : "records must hold max_draw_count GeneratedDrawIndexedRecord values and count_span one uint when max_draw_count is nonzero"
   @require max_draw_count == 0 || index_span.size > 0 : "index_span.size must be greater than 0 when max_draw_count is nonzero" *>
fn void? cmd_draw_indexed_generated(CommandList* commands, GpuSpan records, GpuSpan count_span, uint max_draw_count, GpuSpan index_span, IndexType index_type = IndexType.U32) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_draw_indexed_generated(
        commands:        record,
        records:        records,
        count_span:     count_span,
        max_draw_count: max_draw_count,
        index_span:     index_span,
        index_type:     index_type,
    );
}

// ---- Synchronization and submission ----

<* Test whether a completion point has a device and nonzero sequence.
   @return "True for a structurally valid point; this does not prove live provenance." *>
fn bool CompletionPoint.is_valid(self) => self.device.is_valid() && gpu::internal::completion_point_sequence(self) != 0;

<* Compare complete completion-point identities.
   @return "True when device and packed queue sequence are equal." *>
fn bool CompletionPoint.equals(self, CompletionPoint other) @operator(==) {
    return self.device == other.device && self.payload == other.payload;
}

<* Construct a sampled, read-only texture state at `stages`. This inserts no
   synchronization; pass the result to a texture barrier.
   @param stages : "Consumer execution stages."
   @return "A caller-owned sampled read state." *>
fn TextureState sampled_at(StageMask stages) {
    return {
        .layout = TextureLayout.SAMPLED,
        .stages = stages,
        .access = { .read },
    };
}

<* Construct a storage texture state at `stages`, preserving `access`. This
   inserts no synchronization; pass the result to a texture barrier.
   @param stages : "Consumer execution stages."
   @param access : "Storage read/write intent."
   @return "A caller-owned storage state." *>
fn TextureState storage_at(StageMask stages, TextureAccess access) {
    return {
        .layout = TextureLayout.STORAGE,
        .stages = stages,
        .access = access,
    };
}

<* Construct a semantic transition for a selected texture range.
   `UNDEFINED` is source-only.
   @param texture : "Texture handle named by the transition."
   @param view : "Selected subresource range; the zero value selects the full default view."
   @param before : "Prior semantic state."
   @param after : "Next semantic state."
   @return "A caller-owned transition."
   @require gpu::internal::texture_layout_valid(before.layout) : "before.layout must be a defined layout"
   @require gpu::internal::texture_layout_valid(after.layout) : "after.layout must be a defined layout"
   @require after.layout != TextureLayout.UNDEFINED : "after.layout must not be UNDEFINED" *>
fn TextureBarrier texture_view_transition(
    TextureHandle texture,
    TextureViewDesc view,
    TextureState before,
    TextureState after,
) {
    return {
        .texture = texture,
        .view    = view,
        .before  = before,
        .after   = after,
    };
}

<* Construct a semantic transition for the whole texture.
   `UNDEFINED` is source-only.
   @param texture : "Texture handle named by the transition."
   @param before : "Prior semantic state."
   @param after : "Next semantic state."
   @return "A caller-owned full-range transition."
   @require gpu::internal::texture_layout_valid(before.layout) : "before.layout must be a defined layout"
   @require gpu::internal::texture_layout_valid(after.layout) : "after.layout must be a defined layout"
   @require after.layout != TextureLayout.UNDEFINED : "after.layout must not be UNDEFINED" *>
fn TextureBarrier texture_transition(TextureHandle texture, TextureState before, TextureState after) {
    return texture_view_transition(
        texture: texture,
        view:    {},
        before:  before,
        after:   after,
    );
}

<* Record a global semantic execution and memory barrier.
   Preconditions: stages are known, consistent, and queue-supported.
   Always checked: token identity, authoritative phase, and
   `index_input` on the source side.
   @param commands : "Live recording token."
   @param barrier : "Borrowed source and destination execution scopes."
   @return "Success, or a recoverable command fault."
   @require barrier != null : "barrier must not be null" *>
fn void? cmd_barrier(CommandList* commands, Barrier* barrier) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_barrier(record, barrier);
}

<* Record an explicit semantic texture transition.
   Preconditions: the texture, range, states, usage, and queue access are valid.
   Always checked: token phase, texture identity, and safe lowering.
   `barrier.view.aspect` must be `AUTO`. The view's base mip and layer and its
   mip and layer counts must lie inside the texture; that rule reads texture
   state, so a violation panics in safe builds.
   @param commands : "Live recording token."
   @param barrier : "Borrowed texture, subresource range, and semantic states."
   @return "Success, or a recoverable command fault."
   @require barrier != null : "barrier must not be null"
   @require barrier.view.aspect == TextureAspect.AUTO : "barrier.view.aspect must be AUTO" *>
fn void? cmd_texture_barrier(CommandList* commands, TextureBarrier* barrier) {
    gpu::internal::vk::CommandRecord* record = gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_texture_barrier(record, barrier);
}

<* Create a caller-owned timestamp pool. Slots are uninitialized and must be
   reset with `cmd_reset_timestamps` before their first write.
   @param device : "Live device that will own the pool."
   @param desc : "Borrowed pool capacity and debug-name description."
   @return "An owning pool handle, or a recoverable unsupported-feature, capacity, or allocation fault."
   @require desc != null : "desc must not be null"
   @require desc.capacity > 0 : "desc.capacity must be greater than 0" *>
fn TimestampPoolHandle? create_timestamp_pool(Device* device, TimestampPoolDesc* desc) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    if ((uint)operation.data.caps.timestamps.queues == 0) {
        return UNSUPPORTED_FEATURE~;
    }
    TimestampPoolHandle pool =
        gpu::internal::vk::vk_create_timestamp_pool(operation.state, desc)!;
    gpu::internal::retain_device_children(&operation);
    return pool;
}

<* Destroy a pool after all recorded and submitted uses have retired.
   @param device : "Live device that owns the pool."
   @param pool : "Owning pool handle to destroy. The zero handle is a no-op." *>
fn void destroy_timestamp_pool(Device* device, TimestampPoolHandle pool) {
    if (pool == (TimestampPoolHandle){}) return;
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        operation: &operation,
        owner:     pool.owner,
        kind:      gpu::internal::ResourceOwnerKind.TIMESTAMP_POOL,
    );
    gpu::internal::vk::vk_destroy_timestamp_pool(operation.state, pool)!!;
    gpu::internal::release_device_children(&operation);
}

<* Reset a nonempty pool range outside a render pass.
   `first + count` must not exceed the pool capacity; that rule reads pool
   state, so a violation panics in safe builds.
   @param commands : "Live recording token."
   @param pool : "Pool whose slots will be reset."
   @param first : "First slot in the reset range."
   @param count : "Number of slots to reset."
   @return "Success, or a recoverable command fault."
   @require count > 0 : "count must be greater than 0" *>
fn void? cmd_reset_timestamps(
    CommandList* commands,
    TimestampPoolHandle pool,
    uint first,
    uint count,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_reset_timestamps(
        record: record,
        pool: pool,
        first: first,
        count: count,
    );
}

<* Write one timestamp at exactly one executable pipeline stage.
   `index` must be less than the pool capacity; that rule reads pool state, so
   a violation panics in safe builds.
   @param commands : "Live recording token."
   @param pool : "Pool that receives the timestamp."
   @param index : "Destination slot index."
   @param stage : "Single executable stage to timestamp."
   @return "Success, or a recoverable command fault." *>
fn void? cmd_write_timestamp(
    CommandList* commands,
    TimestampPoolHandle pool,
    uint index,
    StageMask stage,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_write_timestamp(
        record: record,
        pool: pool,
        index: index,
        stage: stage,
    );
}

<* Resolve packed `ulong` values with a device-side wait into aligned caller
   storage. Every slot must have been reset and written; an unwritten slot can
   stall the queue indefinitely. This call never waits on the host.
   `first + count` must not exceed the pool capacity; that rule reads pool
   state, so a violation panics in safe builds.
   @param commands : "Live recording token."
   @param pool : "Pool containing the timestamp values."
   @param first : "First slot to resolve."
   @param count : "Number of slots to resolve."
   @param dst : "Destination GPU span, large and aligned enough for packed ulong values."
   @return "Success, or a recoverable command or alignment fault."
   @require count > 0 : "count must be greater than 0"
   @require gpu::internal::span_holds_records(dst, ulong::size, count) : "dst must be nonempty and hold count packed ulong values" *>
fn void? cmd_resolve_timestamps(
    CommandList* commands,
    TimestampPoolHandle pool,
    uint first,
    uint count,
    GpuSpan dst,
) {
    gpu::internal::vk::CommandRecord* record =
        gpu::internal::recording_command(commands);
    return gpu::internal::vk::vk_cmd_resolve_timestamps(
        record: record,
        pool: pool,
        first: first,
        count: count,
        destination: dst,
    );
}

<* Read packed timestamp values without waiting.
   The caller orders this read after GPU completion and externally synchronizes
   mutation or destruction of the same pool. `DEVICE_BUSY` leaves
   `out[0..count]` unspecified. `first + count` must not exceed the pool
   capacity; that rule reads pool state, so a violation panics in safe builds.
   @param device : "Live device that owns the pool."
   @param pool : "Pool to read."
   @param first : "First slot to read."
   @param count : "Number of slots to read."
   @param out : "Caller-owned output slice with at least count elements."
   @return "Success, or a recoverable busy or backend fault."
   @require count > 0 : "count must be greater than 0"
   @require out.len >= count : "out must hold at least count values"
   @require out.ptr != null : "out must not be null" *>
fn void? read_timestamps(
    Device* device,
    TimestampPoolHandle pool,
    uint first,
    uint count,
    ulong[] out,
) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_resource_owner(
        operation: &operation,
        owner:     pool.owner,
        kind:      gpu::internal::ResourceOwnerKind.TIMESTAMP_POOL,
    );
    return gpu::internal::vk::vk_read_timestamps(
        state: operation.state,
        pool:  pool,
        first: first,
        count: count,
        out:   out,
    );
}

<* Convert same-native-queue timestamp values with role-specific modular wrap.
   @param caps : "Borrowed timestamp capabilities for the owning device."
   @param queue : "Semantic role for the native queue that produced both values."
   @param begin : "Earlier raw timestamp value."
   @param end : "Later raw timestamp value."
   @return "Elapsed nanoseconds, or a recoverable unsupported-feature fault for a role the capabilities do not support."
   @require caps != null : "caps must not be null"
   @require gpu::internal::queue_kind_valid(queue) : "queue must be a defined QueueKind"
   @require gpu::internal::timestamp_caps_valid(caps, queue) : "caps must report 1..64 valid bits for the role and a positive period_ns" *>
fn double? timestamp_delta_ns(
    TimestampCaps* caps,
    QueueKind queue,
    ulong begin,
    ulong end,
) {
    uint valid_bits;
    switch (queue) {
        case GRAPHICS:
            if (!caps.queues.graphics) return UNSUPPORTED_FEATURE~;
            valid_bits = caps.graphics_valid_bits;
        case COMPUTE:
            if (!caps.queues.compute) return UNSUPPORTED_FEATURE~;
            valid_bits = caps.compute_valid_bits;
        case TRANSFER:
            if (!caps.queues.transfer) return UNSUPPORTED_FEATURE~;
            valid_bits = caps.transfer_valid_bits;
        default:
            return UNSUPPORTED_FEATURE~;
    }
    ulong mask = valid_bits == 64
        ? ulong::max
        : ((ulong)1 << valid_bits) - 1;
    begin &= mask;
    end &= mask;
    ulong elapsed = end >= begin
        ? end - begin
        : (mask - begin) + end + 1;
    return (double)elapsed * (double)caps.period_ns;
}

<* Submit executable command lists and return reusable queue progress.
   Neither submission nor its completion point retains application resources.
   Keep them alive and unmodified as required through their last GPU use.
   Preconditions: externally synchronize the queue; every list targets it and
   waits/readiness name valid scopes and live same-device values.
   Always checked: queue/point identity, exact record queue, authoritative
   executable phase, duplicates, and all-or-nothing claim/rollback. Wait stages
   the target queue or enabled features cannot execute panic in safe builds.
   `desc` must be nonnull; `desc.command_lists` and `desc.completion_waits`
   must not exceed `MAX_SUBMIT_COMMAND_LISTS` and `MAX_SUBMIT_COMPLETION_WAITS`;
   every wait stage must be known and exclude host and present; and nonzero
   readiness needs a graphics queue. Without unified layouts,
   `desc.readiness_before` must be a valid wait mask without indirect or
   index_input when readiness is set and empty when it is not; that rule reads
   device state, so a violation panics in safe builds. With unified layouts,
   `desc.readiness_before` is ignored. A command list recorded for a different
   queue aborts.
   Runtime failures: capacity, busy, and backend faults preserve inputs;
   success consumes every list and any valid swapchain readiness. The caller
   externally synchronizes submit, present, and sparse-bind host calls on the
   same native queue, including aliased roles.
   @param queue : "Exact selected queue that executes the submission."
   @param desc : "Borrowed waits and mutable executable-token batch; success clears command tokens and invalidates valid readiness."
   @return "A reusable completion point, or a recoverable capacity, busy, or backend fault."
   @require desc != null : "desc must not be null"
   @require gpu::internal::submit_desc_valid(desc) : "desc.command_lists and desc.completion_waits must not exceed MAX_SUBMIT_COMMAND_LISTS and MAX_SUBMIT_COMPLETION_WAITS, and every wait stage must be known and exclude host and present"
   @require desc.readiness == SWAPCHAIN_READINESS_INVALID || queue.roles.graphics : "desc.readiness requires a graphics queue" *>
fn CompletionPoint? submit(Queue queue, SubmitDesc* desc) {
    Device device = queue.device;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_queue(&operation, &device, queue);
    foreach (wait : desc.completion_waits) {
        gpu::internal::validate_completion_point(&operation, &device, wait.point);
    }
    if (desc.readiness != SWAPCHAIN_READINESS_INVALID) {
        if (!desc.readiness.is_valid()) abort("gpu: malformed SwapchainReadiness");
        if (desc.readiness.device != device) abort("gpu: foreign SwapchainReadiness");
        if (!operation.data.caps.unified_layouts) {
            assert(
                gpu::internal::submit_wait_stage_mask_valid(desc.readiness_before)
                    && !desc.readiness_before.indirect
                    && !desc.readiness_before.index_input,
                "desc.readiness_before must be a valid wait mask without indirect or index_input when the device lacks unified layouts"
            );
        }
    } else if (!operation.data.caps.unified_layouts) {
        assert(
            (uint)desc.readiness_before == 0,
            "desc.readiness_before must be empty when desc.readiness is not set"
        );
    }
    CompletionPoint point = gpu::internal::vk::vk_submit(
        operation.state,
        queue,
        desc,
    )!;
    foreach (&commands : desc.command_lists) {
        *commands = {};
    }
    return point;
}

<* Return whether the queue has completed this point.
   Preconditions: the owning device remains live.
   Always checked: point identity, ownership, publication, and device state.
   Runtime failures: backend failure preserves the point. After device loss
   every point reports complete. This operation never waits and does not
   consume the point.
   @param point : "Reusable queue completion point."
   @return "Whether completion has occurred, or a recoverable backend fault." *>
fn bool? poll_completion(CompletionPoint point) {
    Device device = point.device;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_completion_point(&operation, &device, point);
    return gpu::internal::vk::vk_poll_completion(
        operation.state,
        gpu::internal::completion_point_queue_id(point),
        gpu::internal::completion_point_sequence(point),
    );
}

<* Wait up to timeout_ns for the queue to complete this point.
   Preconditions: the owning device remains live.
   Always checked: point identity, ownership, publication, and device state.
   Runtime failures: WAIT_TIMEOUT or backend failure preserves the point.
   After device loss the wait returns immediately. The wait does not consume
   the point.
   @param point : "Reusable queue completion point."
   @param timeout_ns : "Maximum host wait in nanoseconds; TIMEOUT_INFINITE waits without a deadline."
   @return "Success, or a recoverable timeout or backend fault." *>
fn void? wait_completion(CompletionPoint point, ulong timeout_ns = TIMEOUT_INFINITE) {
    Device device = point.device;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(&device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_completion_point(&operation, &device, point);
    return gpu::internal::vk::vk_wait_completion(
        state:      operation.state,
        queue_id:   gpu::internal::completion_point_queue_id(point),
        sequence:   gpu::internal::completion_point_sequence(point),
        timeout_ns: timeout_ns,
    );
}

// ---- Presentation and diagnostics ----

<* Test whether swapchain readiness has a device and nonzero payload.
   @return "True for a structurally valid one-shot value; this does not prove live provenance." *>
fn bool SwapchainReadiness.is_valid(self) => self.device.is_valid() && self.payload != 0;

<* Compare complete swapchain-readiness identities.
   @return "True when device and one-shot payload are equal." *>
fn bool SwapchainReadiness.equals(self, SwapchainReadiness other) @operator(==) {
    return self.device == other.device && self.payload == other.payload;
}

<* Destroy a surface.
   Preconditions: every borrowing swapchain is destroyed.
   Always checked: live identity, runtime ownership, and dependent count.
   Runtime failures: RESOURCE_IN_USE preserves the surface for retry.
   @param surface : "Owning token to destroy; success replaces it with the invalid value. The zero handle is a no-op."
   @return "Success, or a recoverable resource-in-use fault." *>
fn void? destroy_surface(Surface* surface) {
    if (surface != null && !surface.is_valid()) return;
    gpu::internal::SurfaceData* data = gpu::internal::require_surface(surface);
    if (data.live_swapchain_count > 0) return RESOURCE_IN_USE~;
    Runtime runtime = data.runtime;
    gpu::internal::RuntimeData* runtime_data = gpu::internal::require_runtime(&runtime);
    void* backend_surface = data.backend_surface;
    data.runtime = RUNTIME_INVALID;
    data.backend_surface = null;
    data.live_swapchain_count = 0;
    data.used = false;
    *surface = SURFACE_INVALID;
    gpu::internal::vk::vk_destroy_surface(
        runtime_data.state,
        backend_surface,
    );
    gpu::internal::runtime_release_surface(&runtime)!!;
}

<* Create a swapchain for the exact surface selected at device creation.
   The surface remains owned by its runtime and must outlive the swapchain.
   The descriptor and its slices are borrowed only for the call.
   @param device : "Live presentation-enabled device."
   @param surface : "Borrowed matching runtime-owned surface."
   @param desc : "Borrowed requested extent, format, image count, usage, and present mode."
   @return "An owning swapchain handle, or a recoverable support, capacity, allocation, or surface fault."
   @require desc != null : "desc must not be null"
   @require desc.preferred_surface_formats.len <= MAX_PREFERRED_SURFACE_FORMATS : "desc.preferred_surface_formats must hold at most MAX_PREFERRED_SURFACE_FORMATS entries" *>
fn SwapchainHandle? create_swapchain(Device* device, Surface* surface, SwapchainDesc* desc) {
    if (surface == null) {
        abort("gpu: null Surface");
    }
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::DeviceData* device_data = operation.data;
    gpu::internal::SurfaceData* surface_data = gpu::internal::require_surface(surface);
    if (!device_data.runtime_retained) return INVALID_RESOURCE_STATE~;
    if (!device_data.presentation_surface.is_valid()) return UNSUPPORTED_FEATURE~;
    gpu::internal::RuntimeData* device_runtime = gpu::internal::require_runtime(&device_data.runtime);
    gpu::internal::RuntimeData* surface_runtime = gpu::internal::resolve_runtime(&surface_data.runtime);
    if ((ulong)*surface != (ulong)device_data.presentation_surface
        || surface_runtime != device_runtime) {
        abort("gpu: mismatched Surface");
    }
    SwapchainHandle swapchain = gpu::internal::vk::vk_create_swapchain(
        operation.state,
        surface,
        desc,
    )!;
    gpu::internal::retain_device_children(&operation);
    return swapchain;
}

<* Actual format, color space, extent, image count, and present mode selected for a
   swapchain. Dormant swapchains return the dormant sentinel snapshot.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Swapchain to query."
   @return "The current immutable configuration snapshot." *>
fn SwapchainInfo get_swapchain_info(Device* device, SwapchainHandle swapchain) {
    gpu::internal::DeviceOperation operation =
        gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_swapchain_info(
        operation.state,
        swapchain,
    );
}

<* Present modes the swapchain's surface supports. Unsupported requested
   modes fall back to FIFO at creation; query this to pick deliberately.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Swapchain whose surface modes are queried."
   @return "Supported present modes, or a recoverable surface fault." *>
fn PresentModeSupport? get_present_mode_support(Device* device, SwapchainHandle swapchain) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_present_mode_support(
        operation.state,
        swapchain,
    );
}

<* Formats and color spaces the swapchain's surface offers now.
   The list changes when the window moves to another display or the user
   switches the display's HDR mode; resize_swapchain follows such a change.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Swapchain whose surface formats are queried."
   @param storage : "Receives the pairs; MAX_SURFACE_FORMATS entries always suffice, further pairs are dropped."
   @return "The filled part of storage, or a recoverable surface fault." *>
fn SurfaceFormat[]? get_surface_formats(Device* device, SwapchainHandle swapchain, SurfaceFormat[] storage) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_get_surface_formats(
        operation.state,
        swapchain,
        storage,
    );
}

<* Tell the display what the content of an HDR swapchain was made for.
   The swapchain keeps the metadata, gives it again after every resize, and
   holds it back while it presents in SRGB_NONLINEAR.
   Displays use it for their own tone mapping; the pixels are not changed.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Externally synchronized swapchain the metadata describes."
   @param metadata : "Borrowed mastering display and content light levels."
   @return "Success, or UNSUPPORTED_FEATURE when the driver takes no metadata."
   @require metadata != null : "metadata must not be null" *>
fn void? set_hdr_metadata(Device* device, SwapchainHandle swapchain, HdrMetadata* metadata) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_set_hdr_metadata(
        operation.state,
        swapchain,
        metadata,
    );
}

<* Recreate a quiescent swapchain under the same handle at a new extent.
   The format and color space are chosen again from what the surface offers.
   Preconditions: no pending acquisition, presentation, command, or view use.
   Always checked: live identity, ownership, lifecycle state, and extent safety.
   Runtime failures: failed or zero-clamped rebuild leaves it dormant; other
   faults preserve it, and successful resize stales prior image handles. After
   device loss, resize leaves the swapchain dormant and succeeds. This
   operation never waits.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Quiescent swapchain to recreate."
   @param width : "Requested surface width."
   @param height : "Requested surface height."
   @return "Success, including a dormant zero extent or a lost device, or a recoverable in-use, surface, or allocation fault." *>
fn void? resize_swapchain(Device* device, SwapchainHandle swapchain, uint width, uint height) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_resize_swapchain(
        state:  operation.state,
        handle: swapchain,
        width:  width,
        height: height,
    );
}

<* Acquire with a nonblocking default; finite values are nanoseconds.
   Preconditions: externally synchronize the swapchain and ensure platform
   progress before using TIMEOUT_INFINITE.
   Always checked: live identity, ownership, and acquisition lifecycle.
   Runtime failures: WAIT_TIMEOUT and surface/swapchain faults preserve it.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Externally synchronized swapchain to acquire from."
   @param timeout_ns : "Maximum host wait in nanoseconds; zero is nonblocking."
   @return "A one-shot acquired image, or a recoverable timeout, lifecycle, or surface fault." *>
fn AcquiredImage? acquire_next_image(Device* device, SwapchainHandle swapchain, ulong timeout_ns = 0) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_acquire_next_image(
        operation.state,
        swapchain,
        timeout_ns,
    );
}

<* Present an acquired image after its readiness-consuming submit.
   Preconditions: externally synchronize the image and pass that submit's point.
   Externally synchronize submit, present, and sparse-bind host calls on the
   same native queue, including aliased roles.
   Always checked: image/point identity, ownership, publication, and lifecycle.
   A stale or already-presented image returns INVALID_RESOURCE_STATE. An image
   whose index or texture does not match the current acquisition, or a point
   other than the one the readiness-consuming submit returned, aborts.
   Runtime failures: host/device out-of-memory and pre-submit WAIT_TIMEOUT
   preserve the image. Success and every other submitted result consume it.
   @param device : "Live device that owns the acquired image."
   @param image : "Externally synchronized acquired image; consumed results replace it with the zero value."
   @param render_completion : "Completion point returned by the readiness-consuming render submission."
   @return "Success, or a recoverable timeout, lifecycle, surface, or backend fault."
   @require image != null : "image must not be null" *>
fn void? present(Device* device, AcquiredImage* image, CompletionPoint render_completion) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::validate_completion_point(&operation, device, render_completion);
    gpu::internal::vk::vk_present(
        operation.state,
        image,
        render_completion,
    )!;
    *image = {};
}

<* Wait for every presentation pending when the call begins.
   Preconditions: the device and swapchain are live, the surface and native
   display or window remain alive, platform progress is pumped, and the caller
   externally synchronizes acquire, present, resize, and destroy on the
   swapchain. Establish command completion with wait_completion first, then
   call this before resize_swapchain or destroy_swapchain.
   Always checked: live identity, ownership, and device state.
   WAIT_TIMEOUT is nonblocking when timeout_ns is zero, preserves the handle
   and all pending presentations, and emits no diagnostic. Other runtime
   failures (out-of-host/device memory or backend failure) also preserve the
   handle and pending state. After device loss every pending presentation
   counts as complete. This call consumes
   neither the swapchain handle nor an acquired image, waits no completion
   point, and retires no command units.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Borrowed swapchain handle whose presentations are waited."
   @param timeout_ns : "Maximum host wait in nanoseconds; TIMEOUT_INFINITE waits without a deadline and zero is nonblocking."
   @return "Success, or a recoverable timeout, allocation, or backend fault." *>
fn void? wait_swapchain_presentations(Device* device, SwapchainHandle swapchain, ulong timeout_ns = TIMEOUT_INFINITE) {
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    return gpu::internal::vk::vk_wait_swapchain_presentations(
        state:      operation.state,
        handle:     swapchain,
        timeout_ns: timeout_ns,
    );
}

<* Destroy a swapchain without waiting.
   Preconditions: no pending acquisition, presentation, command, or view use.
   Always checked: live identity, ownership, and lifecycle state.
   Runtime failures: detected use faults without consuming the handle.
   @param device : "Live device that owns the swapchain."
   @param swapchain : "Owning swapchain handle to destroy. The zero handle is a no-op."
   @return "Success, or a recoverable in-use or surface fault." *>
fn void? destroy_swapchain(Device* device, SwapchainHandle swapchain) {
    if (swapchain == (SwapchainHandle){}) return;
    gpu::internal::DeviceOperation operation = gpu::internal::begin_device_operation(device);
    defer gpu::internal::end_device_operation(&operation);
    gpu::internal::vk::vk_destroy_swapchain(operation.state, swapchain)!;
    gpu::internal::release_device_children(&operation);
}

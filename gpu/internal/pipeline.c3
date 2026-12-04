module gpu::internal @private;

import std::hash::fnv64a;

const uint SPIRV_MAGIC @private                    = 0x07230203;
const usz SPIRV_HEADER_SIZE @private               = 20;
const usz SHADER_ENTRY_POINT_CAP @private          = gpu::MAX_SHADER_ENTRY_POINT_BYTES + 1;
const uint SPIRV_OPCODE_MASK @private              = 0xFFFF;
const uint SPIRV_WORD_COUNT_SHIFT @private         = 16;
const uint SPIRV_OP_CAPABILITY @private            = 17;
const uint SPIRV_OP_ENTRY_POINT @private           = 15;
const uint SPIRV_OP_EXECUTION_MODE @private        = 16;
const uint SPIRV_EXECUTION_MODE_LOCAL_SIZE @private = 17;
const uint SPIRV_CAPABILITY_CLIP_DISTANCE @private = 32;
const uint SPIRV_CAPABILITY_SAMPLE_RATE_SHADING @private = 35;
const uint SPIRV_CAPABILITY_INT64_ATOMICS @private = 12;
// GroupNonUniform to GroupNonUniformQuad are 61 to 68, in the order of the
// VkSubgroupFeatureFlagBits bits 0 to 7.
const uint SPIRV_CAPABILITY_GROUP_NON_UNIFORM @private      = 61;
const uint SPIRV_CAPABILITY_GROUP_NON_UNIFORM_QUAD @private = 68;
// OpGroupNonUniformElect to OpGroupNonUniformQuadSwap, then RotateKHR,
// QuadAllKHR, QuadAnyKHR, and PartitionEXT.
const uint SPIRV_OP_GROUP_NON_UNIFORM_FIRST @private = 333;
const uint SPIRV_OP_GROUP_NON_UNIFORM_LAST @private  = 366;
const uint[*] SPIRV_OP_GROUP_NON_UNIFORM_LATER @private = { 4431, 5110, 5111, 5296 };
const uint SPIRV_OP_TYPE_INT @private     = 21;
const uint SPIRV_OP_TYPE_POINTER @private = 32;
// The integer atomic instructions: OpAtomicLoad (227) to OpAtomicXor (242).
const uint SPIRV_OP_ATOMIC_FIRST @private = 227;
const uint SPIRV_OP_ATOMIC_STORE @private = 228;
const uint SPIRV_OP_ATOMIC_LAST @private  = 242;
// Instructions with a result type and a result id that can give a pointer:
// OpFunctionParameter, OpVariable, OpLoad, OpAccessChain, OpInBoundsAccessChain,
// OpPtrAccessChain, OpInBoundsPtrAccessChain, OpCopyObject, OpConvertUToPtr,
// OpBitcast, OpSelect, and OpPhi.
const uint[*] SPIRV_OP_POINTER_RESULTS @private = { 55, 59, 61, 65, 66, 67, 70, 83, 120, 124, 169, 245 };
const uint SPIRV_STORAGE_CLASS_UNIFORM @private                 = 2;
const uint SPIRV_STORAGE_CLASS_WORKGROUP @private               = 4;
const uint SPIRV_STORAGE_CLASS_STORAGE_BUFFER @private          = 12;
const uint SPIRV_STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER @private = 5349;

<* The memory that 64-bit integer atomic operations of a module may touch. *>
bitstruct Int64AtomicMemory : uint {
    bool buffer : 0;
    bool shared : 1;
}

enum ShaderRole : int {
    COMPUTE,
    VERTEX,
    FRAGMENT,
    RAY_GENERATION,
    MISS,
    CLOSEST_HIT,
    ANY_HIT,
    INTERSECTION,
    CALLABLE,
    TASK,
    MESH,
}

<* What the 64-bit atomic scan knows about one SPIR-V id. *>
struct SpirvIdInfo {
    // For a pointer type: its storage class plus one. Zero for other ids.
    uint pointer_class;
    // For a value: the id of its pointer type. Zero when it is not a pointer.
    uint pointer_type;
    // For a type: it is a 64-bit integer. For a pointer type: it points to one.
    bool int64;
}

fn ulong shader_identity_hash(char[] spirv) @private {
    ulong digest = fnv64a::hash(spirv);
    return digest == 0 ? 1 : digest;
}

<* Whether the module's leading capability instructions name the capability. Pure. *>
fn bool spirv_declares_capability(uint[] words, uint capability) @private {
    usz index = SPIRV_HEADER_SIZE / uint::size;
    while (index + 1 < words.len) {
        uint opcode = words[index] & SPIRV_OPCODE_MASK;
        uint word_count = words[index] >> SPIRV_WORD_COUNT_SHIFT;
        if (opcode != SPIRV_OP_CAPABILITY || word_count < 2) return false;
        if (words[index + 1] == capability) return true;
        index += word_count;
    }
    return false;
}

<* Whether the name is null, which selects `main`, or between 1 and
   MAX_SHADER_ENTRY_POINT_BYTES bytes long. *>
fn bool shader_entry_point_valid(ZString entry_point) @private {
    if (entry_point == null) return true;
    usz length = (usz)entry_point.len();
    return length > 0 && length <= gpu::MAX_SHADER_ENTRY_POINT_BYTES;
}

<* Whether the fraction lies in [0, 1]; NaN and infinities are not. *>
fn bool min_sample_shading_valid(float fraction) @private {
    return fraction >= 0.0f && fraction <= 1.0f;
}

fn bool polygon_mode_valid(gpu::PolygonMode mode) @private {
    switch (mode) {
        case gpu::PolygonMode.FILL:
        case gpu::PolygonMode.LINE:
            return true;
        default:
            return false;
    }
}

<* Whether every entry is a defined, color-renderable format. *>
fn bool color_formats_valid(gpu::Format[] formats) @private {
    foreach (format : formats) {
        if (format_is_depth_stencil(format) || !texture_format_in_backend_profile(format)) {
            return false;
        }
    }
    return true;
}

fn bool depth_format_valid(gpu::Format format) @private {
    return format == gpu::Format.UNDEFINED || format_is_depth_stencil(format);
}

<* Whether a hit-group array holds only defined kinds with the intersection
   shader the kind requires. *>
fn bool ray_tracing_hit_groups_valid(gpu::RayTracingHitGroupDesc[] groups) @private {
    foreach (&group : groups) {
        switch (group.kind) {
            case gpu::RayTracingHitGroupKind.TRIANGLES:
                if (group.intersection_shader != null) return false;
            case gpu::RayTracingHitGroupKind.PROCEDURAL:
                if (group.intersection_shader == null) return false;
            default:
                return false;
        }
    }
    return true;
}

<* Whether a binding-table region is the canonical empty value with stride 0,
   or a nonempty span. *>
fn bool ray_tracing_shader_binding_table_region_valid(
    gpu::RayTracingShaderBindingTableRegion* region,
) @private {
    gpu::GpuSpan span = region.span;
    bool empty = span.owner == 0
        && span.index == 0
        && span.generation == 0
        && span.offset == 0
        && span.size == 0;
    return empty ? region.stride == 0 : span.size > 0;
}

fn bool ray_tracing_shader_binding_table_valid(
    gpu::RayTracingShaderBindingTable* table,
) @private {
    return ray_tracing_shader_binding_table_region_valid(&table.ray_generation)
        && ray_tracing_shader_binding_table_region_valid(&table.miss)
        && ray_tracing_shader_binding_table_region_valid(&table.hit)
        && ray_tracing_shader_binding_table_region_valid(&table.callable);
}

<* Whether the descriptor has ray generation shaders, no null slice with a
   length, and counts that fit `uint` per slice, as group totals and as stage
   totals. *>
fn bool ray_tracing_pipeline_desc_valid(gpu::RayTracingPipelineDesc* desc) @private {
    if (desc.ray_generation_shaders.len == 0) return false;
    if ((desc.ray_generation_shaders.ptr == null)
        || (desc.miss_shaders.len > 0 && desc.miss_shaders.ptr == null)
        || (desc.hit_groups.len > 0 && desc.hit_groups.ptr == null)
        || (desc.callable_shaders.len > 0 && desc.callable_shaders.ptr == null)) {
        return false;
    }
    if (desc.ray_generation_shaders.len > uint::max
        || desc.miss_shaders.len > uint::max
        || desc.hit_groups.len > uint::max
        || desc.callable_shaders.len > uint::max) {
        return false;
    }
    ulong groups = (ulong)desc.ray_generation_shaders.len
        + desc.miss_shaders.len
        + desc.hit_groups.len
        + desc.callable_shaders.len;
    if (groups > uint::max) return false;
    ulong stages = (ulong)desc.ray_generation_shaders.len
        + desc.miss_shaders.len
        + desc.callable_shaders.len;
    foreach (&group : desc.hit_groups) {
        if (group.closest_hit_shader != null) stages++;
        if (group.any_hit_shader != null) stages++;
        if (group.intersection_shader != null) stages++;
    }
    return stages <= uint::max;
}

<* Whether every shader in the descriptor has a valid entry-point name. Assumes
   `ray_tracing_pipeline_desc_valid`. *>
fn bool ray_tracing_entry_points_valid(gpu::RayTracingPipelineDesc* desc) @private {
    foreach (&shader : desc.ray_generation_shaders) {
        if (!shader_entry_point_valid(shader.entry_point)) return false;
    }
    foreach (&shader : desc.miss_shaders) {
        if (!shader_entry_point_valid(shader.entry_point)) return false;
    }
    foreach (&shader : desc.callable_shaders) {
        if (!shader_entry_point_valid(shader.entry_point)) return false;
    }
    foreach (&group : desc.hit_groups) {
        if (group.closest_hit_shader != null
            && !shader_entry_point_valid(group.closest_hit_shader.entry_point)) return false;
        if (group.any_hit_shader != null
            && !shader_entry_point_valid(group.any_hit_shader.entry_point)) return false;
        if (group.intersection_shader != null
            && !shader_entry_point_valid(group.intersection_shader.entry_point)) return false;
    }
    return true;
}

<* The workgroup size that an OpExecutionMode LocalSize instruction gives the
   entry point `entry_point`, or zero when the module has none. Pure. *>
fn uint[3] spirv_local_size(uint[] words, String entry_point) @private {
    uint entry_id = 0;
    usz index = SPIRV_HEADER_SIZE / uint::size;
    while (index < words.len) {
        uint opcode = words[index] & SPIRV_OPCODE_MASK;
        uint word_count = words[index] >> SPIRV_WORD_COUNT_SHIFT;
        if (word_count == 0 || index + word_count > words.len) break;
        if (opcode == SPIRV_OP_ENTRY_POINT && word_count > 3) {
            String name = (String)((char*)&words[index + 3])[:(usz)(word_count - 3) * uint::size];
            if (name.len > entry_point.len && name[:entry_point.len] == entry_point && name[entry_point.len] == 0) {
                entry_id = words[index + 2];
            }
        } else if (opcode == SPIRV_OP_EXECUTION_MODE && word_count >= 6 && entry_id != 0
            && words[index + 1] == entry_id && words[index + 2] == SPIRV_EXECUTION_MODE_LOCAL_SIZE) {
            return { words[index + 3], words[index + 4], words[index + 5] };
        }
        index += word_count;
    }
    return {};
}

<* The subgroup groups that the module's leading capability instructions
   name, as VkSubgroupFeatureFlagBits values. Pure. *>
fn uint spirv_subgroup_operations(uint[] words) @private {
    uint operations = 0;
    usz index = SPIRV_HEADER_SIZE / uint::size;
    while (index + 1 < words.len) {
        uint opcode = words[index] & SPIRV_OPCODE_MASK;
        uint word_count = words[index] >> SPIRV_WORD_COUNT_SHIFT;
        if (opcode != SPIRV_OP_CAPABILITY || word_count < 2) break;
        uint capability = words[index + 1];
        if (capability >= SPIRV_CAPABILITY_GROUP_NON_UNIFORM
            && capability <= SPIRV_CAPABILITY_GROUP_NON_UNIFORM_QUAD) {
            operations |= 1u << (capability - SPIRV_CAPABILITY_GROUP_NON_UNIFORM);
        }
        index += word_count;
    }
    return operations;
}

<* Whether the module has a group operation instruction. A subgroup built-in
   value alone is not one. Pure. *>
fn bool spirv_has_group_operation(uint[] words) @private {
    usz index = SPIRV_HEADER_SIZE / uint::size;
    while (index < words.len) {
        uint opcode = words[index] & SPIRV_OPCODE_MASK;
        uint word_count = words[index] >> SPIRV_WORD_COUNT_SHIFT;
        if (word_count == 0) return false;
        if (opcode >= SPIRV_OP_GROUP_NON_UNIFORM_FIRST && opcode <= SPIRV_OP_GROUP_NON_UNIFORM_LAST) return true;
        foreach (later : SPIRV_OP_GROUP_NON_UNIFORM_LATER) {
            if (opcode == later) return true;
        }
        index += word_count;
    }
    return false;
}

<* The memory that the 64-bit integer atomic instructions of a module touch,
   found from the pointer operand of each instruction. Buffer memory includes
   physical buffer memory. When the scan cannot find the type of a pointer
   operand, or the module is malformed, it reports both kinds. Pure. *>
fn Int64AtomicMemory spirv_int64_atomic_memory(uint[] words) @private {
    Int64AtomicMemory unknown = { .buffer = true, .shared = true };
    if (words.len < SPIRV_HEADER_SIZE / uint::size) return unknown;
    uint bound = words[3];
    // Each id has its own instruction, so a valid bound is below the word count.
    if (bound > words.len) return unknown;

    Int64AtomicMemory memory;
    @pool() {
        SpirvIdInfo[] ids = mem::temp_array(SpirvIdInfo, bound);
        usz index = SPIRV_HEADER_SIZE / uint::size;
        while (index < words.len) {
            uint opcode = words[index] & SPIRV_OPCODE_MASK;
            uint word_count = words[index] >> SPIRV_WORD_COUNT_SHIFT;
            if (word_count == 0 || index + word_count > words.len) return unknown;
            uint[] operands = words[index + 1 : word_count - 1];
            index += word_count;

            if (opcode == SPIRV_OP_TYPE_INT && operands.len >= 2) {
                if (operands[0] >= bound) return unknown;
                ids[operands[0]].int64 = operands[1] == 64;
                continue;
            }
            if (opcode == SPIRV_OP_TYPE_POINTER && operands.len >= 3) {
                if (operands[0] >= bound || operands[2] >= bound) return unknown;
                ids[operands[0]].pointer_class = operands[1] + 1;
                ids[operands[0]].int64 = ids[operands[2]].int64;
                continue;
            }
            bool pointer_result = false;
            foreach (candidate : SPIRV_OP_POINTER_RESULTS) {
                if (opcode == candidate) pointer_result = true;
            }
            if (pointer_result && operands.len >= 2) {
                if (operands[0] >= bound || operands[1] >= bound) return unknown;
                if (ids[operands[0]].pointer_class != 0) ids[operands[1]].pointer_type = operands[0];
                continue;
            }
            if (opcode < SPIRV_OP_ATOMIC_FIRST || opcode > SPIRV_OP_ATOMIC_LAST) continue;

            usz pointer_operand = opcode == SPIRV_OP_ATOMIC_STORE ? 0 : 2;
            if (operands.len <= pointer_operand || operands[pointer_operand] >= bound) return unknown;
            uint pointer_type = ids[operands[pointer_operand]].pointer_type;
            if (pointer_type == 0) return unknown;
            if (!ids[pointer_type].int64) continue;
            switch (ids[pointer_type].pointer_class - 1) {
                case SPIRV_STORAGE_CLASS_WORKGROUP:
                    memory.shared = true;
                case SPIRV_STORAGE_CLASS_UNIFORM:
                case SPIRV_STORAGE_CLASS_STORAGE_BUFFER:
                case SPIRV_STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER:
                    memory.buffer = true;
            }
        }
    };
    return memory;
}

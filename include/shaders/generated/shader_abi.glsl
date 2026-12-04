// The GLSL twins of the shader-visible records of gpu/gpu.c3i, for GLSL
// shaders. The schema generator is retired: change both sides together. The
// path stays for the shaders that include it. c3sl shaders import gpu instead.
#ifndef GPU_CORE_SHADER_ABI_GLSL
#define GPU_CORE_SHADER_ABI_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

struct RootPush {
    uint64_t root_gpu;
};

struct GraphicsRootPush {
    uint64_t vertex_root_gpu;
    uint64_t fragment_root_gpu;
};

struct AccelerationStructureInstance {
    vec4 transform_row_0;
    vec4 transform_row_1;
    vec4 transform_row_2;
    uint custom_index_and_mask;
    uint record_offset_and_flags;
    uint64_t acceleration_structure;
};

struct DrawIndirectCommand {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

struct DrawIndexedIndirectCommand {
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
};

struct DispatchIndirectCommand {
    uint x;
    uint y;
    uint z;
};

struct DrawMeshTasksIndirectCommand {
    uint x;
    uint y;
    uint z;
};

struct TraceRaysIndirectCommand {
    uint width;
    uint height;
    uint depth;
};

struct TraceRaysIndirectCommand2 {
    uint64_t ray_generation_record_address;
    uint64_t ray_generation_record_size;
    uint64_t miss_table_address;
    uint64_t miss_table_size;
    uint64_t miss_table_stride;
    uint64_t hit_table_address;
    uint64_t hit_table_size;
    uint64_t hit_table_stride;
    uint64_t callable_table_address;
    uint64_t callable_table_size;
    uint64_t callable_table_stride;
    uint width;
    uint height;
    uint depth;
    uint _pad0;
};

struct AccelerationStructureIndirectBuildRange {
    uint primitive_count;
    uint primitive_offset;
    uint first_vertex;
    uint transform_offset;
};

struct GeneratedDrawRecord {
    uint64_t vertex_root_gpu;
    uint64_t fragment_root_gpu;
    DrawIndirectCommand arguments;
};

struct GeneratedDrawIndexedRecord {
    uint64_t vertex_root_gpu;
    uint64_t fragment_root_gpu;
    DrawIndexedIndirectCommand arguments;
    uint _pad0;
};

struct GeneratedDispatchRecord {
    uint64_t root_gpu;
    DispatchIndirectCommand arguments;
    uint _pad0;
};

#endif

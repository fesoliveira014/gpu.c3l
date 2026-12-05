// The push block headers that pipeline creation checks in each shader: the
// root pointer of a compute or ray tracing pipeline, and the two root
// pointers of a graphics pipeline. The checks tie them to RootPush and
// GraphicsRootPush.
module gpu::internal @private;

import gpu;

struct RootAbiMemberSpec @private {
    uint offset;
    uint size;
    uint scalar_width;
    bool scalar_signed;
    bool integer;
}

struct RootAbiSpec @private {
    uint block_size;
    uint member_count;
    RootAbiMemberSpec[2] members;
}

const RootAbiSpec ROOT_PUSH_ABI @private = {
    .block_size   = 8,
    .member_count = 1,
    .members      = {
        {
            .offset        = 0,
            .size          = 8,
            .scalar_width  = 64,
            .scalar_signed = false,
            .integer       = true,
        },
        {},
    },
};
$assert ROOT_PUSH_ABI.block_size == RootPush::size;
$assert ROOT_PUSH_ABI.member_count == RootPush::members.len;
$assert ROOT_PUSH_ABI.members[0].offset == $reflect(RootPush.root_gpu).offset;
$assert ROOT_PUSH_ABI.members[0].size == GpuAddress::size;

const RootAbiSpec GRAPHICS_ROOT_PUSH_ABI @private = {
    .block_size   = 16,
    .member_count = 2,
    .members      = {
        {
            .offset        = 0,
            .size          = 8,
            .scalar_width  = 64,
            .scalar_signed = false,
            .integer       = true,
        },
        {
            .offset        = 8,
            .size          = 8,
            .scalar_width  = 64,
            .scalar_signed = false,
            .integer       = true,
        },
    },
};
$assert GRAPHICS_ROOT_PUSH_ABI.block_size == GraphicsRootPush::size;
$assert GRAPHICS_ROOT_PUSH_ABI.member_count == GraphicsRootPush::members.len;
$assert GRAPHICS_ROOT_PUSH_ABI.members[0].offset == $reflect(GraphicsRootPush.vertex_root_gpu).offset;
$assert GRAPHICS_ROOT_PUSH_ABI.members[0].size == GpuAddress::size;
$assert GRAPHICS_ROOT_PUSH_ABI.members[1].offset == $reflect(GraphicsRootPush.fragment_root_gpu).offset;
$assert GRAPHICS_ROOT_PUSH_ABI.members[1].size == GpuAddress::size;

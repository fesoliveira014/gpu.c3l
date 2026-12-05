module gpu_test;
import test_shader;

import gpu::internal @public;
import gpu @public;
import gpu::internal::vk @public;
import spvreflect;
import vk;
import c3sl;

// Headless (lavapipe): pipeline-time reflection validation against the
// heap convention. Fixtures come from test/shaders/ via scripts/build_shaders.py.

const char[*] REFLECT_HEAP_SPIRV        = heap_write::COMP_SPIRV;
const char[*] REFLECT_BUFFERS_SPIRV     = root_pointer::COMP_SPIRV;
const char[*] REFLECT_BAD_SET_SPIRV     = bad_set::COMP_SPIRV;
const char[*] REFLECT_BAD_BINDING_SPIRV = $embed("shaders/bad_binding.comp.spv");
const char[*] REFLECT_HEAP_DIMENSIONS_SPIRV = heap_dimensions::COMP_SPIRV;
const char[*] REFLECT_BAD_SAMPLED_3D_SPIRV = bad_sampled_3d_binding::COMP_SPIRV;
const char[*] REFLECT_BAD_STORAGE_3D_SPIRV = bad_storage_3d_binding::COMP_SPIRV;
const char[*] REFLECT_BAD_SAMPLED_CUBE_SPIRV = bad_sampled_cube_binding::COMP_SPIRV;
const char[*] REFLECT_BAD_UNKNOWN_HEAP_SPIRV = bad_unknown_heap_binding::COMP_SPIRV;
const char[*] REFLECT_OVERSIZED_PUSH_SPIRV = oversized_push::COMP_SPIRV;
const char[*] REFLECT_INLINE_ROOT_SPIRV = root_inline::COMP_SPIRV;
const char[*] REFLECT_TINT_FRAG_SPIRV = tint::FRAG_SPIRV;
const char[*] REFLECT_PUSH_OVER_CAPACITY_SPIRV = push_over_capacity::COMP_SPIRV;
const char[*] REFLECT_PUSH_HEADER_OVERLAP_SPIRV = push_header_overlap::VERT_SPIRV;
const char[*] REFLECT_VERTEX_SPIRV = offscreen::VERT_SPIRV;
const char[*] REFLECT_FRAGMENT_SPIRV = offscreen::FRAG_SPIRV;
const char[*] REFLECT_NO_PUSH_SPIRV     = no_push::MAIN_SPIRV;
const char[*] REFLECT_SIGNED_SPIRV      = root_signed::COMP_SPIRV;
const char[*] REFLECT_U32_SPIRV         = root_u32::COMP_SPIRV;
const char[*] REFLECT_FLOAT64_SPIRV     = root_float64::COMP_SPIRV;
const char[*] REFLECT_VECTOR_SPIRV      = root_vector::COMP_SPIRV;
const char[*] REFLECT_MATRIX_SPIRV      = root_matrix::COMP_SPIRV;
const char[*] REFLECT_ARRAY_SPIRV       = root_array::COMP_SPIRV;
const char[*] REFLECT_NESTED_SPIRV      = $embed("shaders/root_nested.comp.spv");
const char[*] REFLECT_BOOL_SPIRV        = $embed("shaders/root_bool.comp.spv");
const char[*] REFLECT_REF_SPIRV         = $embed("shaders/root_ref.comp.spv");
const char[*] REFLECT_MEMBER_COUNT_SPIRV = root_two_members::COMP_SPIRV;
const char[*] REFLECT_WRONG_OFFSET_SPIRV =
    $embed("shaders/root_wrong_offset.comp.spv");
const char[*] REFLECT_MULTIPLE_BLOCKS_SPIRV =
    $embed("shaders/root_multiple_blocks.comp.spv");
const char[*] REFLECT_MULTI_ENTRY_SPIRV =
    $embed("shaders/multi_entry_root.comp.spv");
const char[*] REFLECT_REVERSED_GRAPHICS_SPIRV =
    $embed("shaders/graphics_reversed_members.vert.spv");
const char[*] REFLECT_GRAPHICS_SIZE_8_SPIRV =
    $embed("shaders/graphics_size_8.vert.spv");
const char[*] REFLECT_GRAPHICS_SECOND_OFFSET_4_SPIRV =
    $embed("shaders/graphics_second_offset_4.vert.spv");
const char[*] REFLECT_RENAMED_SPIRV     = root_renamed::COMP_SPIRV;


struct ShaderDiagnosticCapture {
    uint                      calls;
    gpu::DebugMessageSeverity severity;
    gpu::DebugMessageCategory category;
    bool                      has_fault;
    fault                     public_fault;
    gpu::DebugResourceKind    resource_kind;
    bool                      has_public_identity;
    uint                      resource_index;
    uint                      resource_generation;
    int                       validation_id_number;
    char[64]                  operation;
    char[64]                  resource_name;
    char[64]                  rejected_field;
    char[128]                 invariant;
    char[128]                 backend_text;
    char[64]                  validation_id_name;
}

fn void copy_shader_diagnostic_text(char* destination, usz capacity, ZString source) {
    usz index = 0;
    if (source != null) {
        while (index + 1 < capacity && source[index] != 0) {
            destination[index] = source[index];
            index++;
        }
    }
    destination[index] = 0;
}

fn void capture_shader_diagnostic(gpu::DebugMessage* message, void* user_data) {
    ShaderDiagnosticCapture* capture = (ShaderDiagnosticCapture*)user_data;
    capture.calls++;
    capture.severity = message.severity;
    capture.category = message.category;
    capture.has_fault = message.has_fault;
    capture.public_fault = message.public_fault;
    capture.resource_kind = message.resource.kind;
    capture.has_public_identity = message.resource.has_public_identity;
    capture.resource_index = message.resource.index;
    capture.resource_generation = message.resource.generation;
    capture.validation_id_number = message.validation_id_number;
    copy_shader_diagnostic_text(&capture.operation[0], 64, message.operation);
    copy_shader_diagnostic_text(&capture.resource_name[0], 64, message.resource.debug_name);
    copy_shader_diagnostic_text(&capture.rejected_field[0], 64, message.rejected_field);
    copy_shader_diagnostic_text(&capture.invariant[0], 128, message.invariant);
    copy_shader_diagnostic_text(&capture.backend_text[0], 128, message.backend_text);
    copy_shader_diagnostic_text(&capture.validation_id_name[0], 64, message.validation_id_name);
}

fn void assert_shader_rejection(
    ShaderDiagnosticCapture* capture,
    uint before,
    fault returned,
    ZString operation,
    ZString field,
    ZString invariant,
    gpu::DebugResourceKind resource_kind,
) {
    assert(capture.calls == before + 1, "shader/pipeline rejection emits exactly one diagnostic");
    assert(((ZString)&capture.operation[0]).str_view() == operation.str_view(), "diagnostic operation is exact");
    assert(capture.has_fault && capture.public_fault == returned, "diagnostic fault matches return");
    assert(capture.resource_kind == resource_kind, "diagnostic resource kind is exact");
    assert(((ZString)&capture.rejected_field[0]).str_view() == field.str_view(), "diagnostic rejected field is exact");
    assert(((ZString)&capture.invariant[0]).str_view() == invariant.str_view(), "diagnostic invariant is exact");
}

fn gpu::Device make_diagnostic_reflection_test_device(ShaderDiagnosticCapture* capture) {
    gpu::RuntimeDesc desc = {
        .debug_callback  = capture == null ? null : &capture_shader_diagnostic,
        .debug_user_data = capture,
    };
    return create_test_device(&desc)!!;
}

fn gpu::Device make_reflection_test_device() {
    gpu::RuntimeDesc desc = {
        .enable_vulkan_validation = true,
        .application_name  = "gpu_shader_reflection_test",
    };
    return create_test_device(&desc)!!;
}

fn gpu::PipelineHandle? create_reflection_compute_pipeline(
    gpu::Device* device,
    gpu::ShaderDesc* shader_desc,
) {
    gpu::ComputePipelineDesc pipeline_desc = {
        .shader = *shader_desc,
    };
    return gpu::create_compute_pipeline(device, &pipeline_desc);
}

fn void assert_root_mismatch_reported(
    gpu::Device* device,
    ShaderDiagnosticCapture* capture,
    char[] spirv,
    gpu::internal::ShaderRole role,
    ZString invariant,
    ZString entry_point = "main",
) {
    gpu::ShaderDesc desc = {
        .spirv       = spirv,
        .entry_point = entry_point,
        .debug_name  = "root_mismatch",
    };
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::ShaderIdentityInput input;
    vk::normalize_shader_input(
        state:          state,
        desc:           &desc,
        role:           role,
        operation:      "test_root_mismatch",
        rejected_field: "ShaderDesc",
        out_input:      &input,
    )!!;
    uint before = capture.calls;
    fault mismatch_fault = @catch(vk::create_pipeline_shader_module(
        state:          state,
        code:           &input,
        operation:      "test_root_mismatch",
        rejected_field: "ShaderDesc",
    ));
    assert(mismatch_fault == gpu::SHADER_INVALID,
        "root mismatch preserves SHADER_INVALID");
    assert_shader_rejection(
        capture:       capture,
        before:        before,
        returned:      mismatch_fault,
        operation:     "test_root_mismatch",
        field:         "ShaderDesc",
        invariant:     invariant,
        resource_kind: gpu::DebugResourceKind.SHADER,
    );
}

fn void assert_shader_interface_rejected(
    gpu::Device* device,
    char[] spirv,
    ZString entry_point,
    ZString message,
) {
    gpu::ShaderDesc desc = {
        .spirv       = spirv,
        .entry_point = entry_point,
    };
    fault root_fault = @catch(create_reflection_compute_pipeline(device, &desc));
    assert(root_fault == gpu::SHADER_INVALID,
        "expected SHADER_INVALID, got %s: %s", root_fault, message);
}

fn void? check_fixture_root_abi(
    char[] spirv,
    gpu::internal::ShaderRole role,
    ZString entry_point,
) {
    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module =
        (spvreflect::ShaderModule*)&module_storage;
    if (spvreflect::create_shader_module(
        spirv.len,
        spirv.ptr,
        reflect_module,
    ) != spvreflect::ReflectResult.RESULT_SUCCESS) {
        return gpu::SHADER_INVALID~;
    }
    defer reflect_module.destroy();
    vk::check_root_push_abi(reflect_module, entry_point, role)!;
}

fn void? check_fixture_heap_convention(
    char[] spirv,
    bool acceleration_structures_enabled,
    ZString entry_point = "main",
) {
    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module =
        (spvreflect::ShaderModule*)&module_storage;
    if (spvreflect::create_shader_module(
        spirv.len,
        spirv.ptr,
        reflect_module,
    ) != spvreflect::ReflectResult.RESULT_SUCCESS) {
        return gpu::SHADER_INVALID~;
    }
    defer reflect_module.destroy();
    vk::check_heap_convention(
        reflect_module,
        entry_point,
        acceleration_structures_enabled,
    )!;
}

fn void assert_fixture_root_flag(
    char[] spirv,
    spvreflect::TypeFlags required,
) {
    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module =
        (spvreflect::ShaderModule*)&module_storage;
    assert(spvreflect::create_shader_module(
        spirv.len,
        spirv.ptr,
        reflect_module,
    ) == spvreflect::ReflectResult.RESULT_SUCCESS,
        "the malformed root fixture must remain reflectable");
    defer reflect_module.destroy();
    uint count = 0;
    assert(reflect_module.enumerate_entry_point_push_constant_blocks(
        "main",
        &count,
        null,
    ) == spvreflect::ReflectResult.RESULT_SUCCESS && count == 1,
        "the malformed root fixture must contain one push block");
    spvreflect::BlockVariable*[1] blocks;
    assert(reflect_module.enumerate_entry_point_push_constant_blocks(
        "main",
        &count,
        &blocks[0],
    ) == spvreflect::ReflectResult.RESULT_SUCCESS,
        "the malformed root fixture block must enumerate");
    spvreflect::BlockVariable* member = blocks[0].member(0);
    assert(member != null
        && ((uint)member.type_flags() & (uint)required) != 0,
        "the malformed root fixture must expose its required type flag");
}

fn void assert_fixture_root_block_shape(
    char[] spirv,
    uint expected_size,
    uint expected_members,
    ZString entry_point,
) {
    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module =
        (spvreflect::ShaderModule*)&module_storage;
    assert(spvreflect::create_shader_module(
        spirv.len,
        spirv.ptr,
        reflect_module,
    ) == spvreflect::ReflectResult.RESULT_SUCCESS,
        "the member-count fixture must remain reflectable");
    defer reflect_module.destroy();
    uint count = 0;
    assert(reflect_module.enumerate_entry_point_push_constant_blocks(
        entry_point,
        &count,
        null,
    ) == spvreflect::ReflectResult.RESULT_SUCCESS && count == 1,
        "the member-count fixture must contain one push block");
    spvreflect::BlockVariable*[1] blocks;
    assert(reflect_module.enumerate_entry_point_push_constant_blocks(
        entry_point,
        &count,
        &blocks[0],
    ) == spvreflect::ReflectResult.RESULT_SUCCESS,
        "the member-count fixture block must enumerate");
    assert(blocks[0].byte_size() == expected_size
        && blocks[0].member_count() == expected_members,
        "the member-count fixture must isolate the count mismatch");
}

fn void assert_reflected_shader_rejected(
    gpu::Device* device,
    char[] spirv,
    gpu::internal::ShaderRole role,
    ZString message,
    ZString entry_point = "main",
) {
    gpu::ShaderDesc desc = {
        .spirv       = spirv,
        .entry_point = entry_point,
    };
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::ShaderIdentityInput input;
    vk::normalize_shader_input(
        state:          state,
        desc:           &desc,
        role:           role,
        operation:      "test_shader_reflection",
        rejected_field: "ShaderDesc",
        out_input:      &input,
    )!!;
    fault shader_fault = @catch(vk::create_pipeline_shader_module(
        state:          state,
        code:           &input,
        operation:      "test_shader_reflection",
        rejected_field: "ShaderDesc",
    ));

    assert(shader_fault == gpu::SHADER_INVALID,
        "expected SHADER_INVALID, got %s: %s", shader_fault, message);
}

fn void heap_conforming_shader_accepted() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_HEAP_SPIRV[..], .entry_point = heap_write::COMP,
    };
    gpu::PipelineHandle pipeline = create_reflection_compute_pipeline(&device, &desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;
    assert(pipeline.is_valid(), "heap-conforming shader is accepted");
}

fn void dimensional_heap_bindings_are_validated() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc valid = {
        .spirv       = REFLECT_HEAP_DIMENSIONS_SPIRV[..],
        .entry_point = heap_dimensions::COMP,
    };
    gpu::PipelineHandle pipeline =
        create_reflection_compute_pipeline(&device, &valid)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;

    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_BAD_SAMPLED_3D_SPIRV[..],
        entry_point: bad_sampled_3d_binding::COMP,
        message:     "binding 3 rejects a storage image",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_BAD_STORAGE_3D_SPIRV[..],
        entry_point: bad_storage_3d_binding::COMP,
        message:     "binding 4 rejects a sampled image",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_BAD_SAMPLED_CUBE_SPIRV[..],
        entry_point: bad_sampled_cube_binding::COMP,
        message:     "binding 6 rejects a storage image",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_BAD_UNKNOWN_HEAP_SPIRV[..],
        entry_point: bad_unknown_heap_binding::COMP,
        message:     "an unknown set-0 heap binding is rejected",
    );
}

fn void ray_query_heap_reflection_distinguishes_feature_and_abi_faults() @test {
    check_fixture_heap_convention(ray_query_include::COMP_SPIRV[..], true, ray_query_include::COMP)!!;
    assert(@catch(check_fixture_heap_convention(
        ray_query_include::COMP_SPIRV[..],
        false,
        ray_query_include::COMP,
    )) == gpu::UNSUPPORTED_FEATURE,
        "a conforming binding-5 interface requires device opt-in");
    assert(@catch(check_fixture_heap_convention(
        bad_ray_query_set::COMP_SPIRV[..],
        true,
        bad_ray_query_set::COMP,
    )) == gpu::SHADER_INVALID,
        "an acceleration structure outside set zero is invalid");
    assert(@catch(check_fixture_heap_convention(
        bad_ray_query_binding::COMP_SPIRV[..],
        true,
        bad_ray_query_binding::COMP,
    )) == gpu::SHADER_INVALID,
        "an acceleration structure outside binding five is invalid");
    assert(@catch(check_fixture_heap_convention(
        bad_ray_query_type::COMP_SPIRV[..],
        true,
        bad_ray_query_type::COMP,
    )) == gpu::SHADER_INVALID,
        "binding five rejects non-acceleration-structure descriptors");
}

fn void null_entry_point_defaults_to_main() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;
    gpu::ShaderDesc desc = {
        .spirv = REFLECT_NO_PUSH_SPIRV[..],
    };
    gpu::PipelineHandle pipeline =
        create_reflection_compute_pipeline(&device, &desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;
}

fn void buffers_only_shader_accepted() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_BUFFERS_SPIRV[..], .entry_point = root_pointer::COMP,
    };
    gpu::PipelineHandle pipeline = create_reflection_compute_pipeline(&device, &desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;
    assert(pipeline.is_valid(), "buffers-only shader with no bindings is accepted");
}

fn void shader_without_push_block_accepted() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_NO_PUSH_SPIRV[..], .entry_point = no_push::MAIN,
    };
    gpu::PipelineHandle pipeline = create_reflection_compute_pipeline(&device, &desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;
    assert(pipeline.is_valid(), "a selected entry without a push block is accepted");
}

fn void malformed_root_member_shapes_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_SIGNED_SPIRV[..],
        entry_point: root_signed::COMP,
        message:     "a signed 64-bit root member faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_U32_SPIRV[..],
        entry_point: root_u32::COMP,
        message:     "a 32-bit root member faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_FLOAT64_SPIRV[..],
        entry_point: root_float64::COMP,
        message:     "a 64-bit floating root member faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_VECTOR_SPIRV[..],
        entry_point: root_vector::COMP,
        message:     "a vector root member faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_MATRIX_SPIRV[..],
        entry_point: root_matrix::COMP,
        message:     "a matrix root member faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_ARRAY_SPIRV[..],
        entry_point: root_array::COMP,
        message:     "an array root member faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_NESTED_SPIRV[..],
        entry_point: "main",
        message:     "a nested root member faults SHADER_INVALID",
    );
    assert_fixture_root_flag(
        REFLECT_BOOL_SPIRV[..],
        spvreflect::TypeFlags.TYPE_FLAG_BOOL,
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_BOOL_SPIRV[..],
        entry_point: "main",
        message:     "a bool root member faults SHADER_INVALID",
    );
    assert_fixture_root_flag(
        REFLECT_REF_SPIRV[..],
        spvreflect::TypeFlags.TYPE_FLAG_REF,
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_REF_SPIRV[..],
        entry_point: "main",
        message:     "a buffer-reference root member faults SHADER_INVALID",
    );
    assert_fixture_root_block_shape(
        spirv:            REFLECT_MEMBER_COUNT_SPIRV[..],
        expected_size:    8,
        expected_members: 2,
        entry_point:      root_two_members::COMP,
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_MEMBER_COUNT_SPIRV[..],
        entry_point: root_two_members::COMP,
        message:     "an exact-size two-member root faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_WRONG_OFFSET_SPIRV[..],
        entry_point: "main",
        message:     "a nonzero root block offset faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_MULTIPLE_BLOCKS_SPIRV[..],
        entry_point: "main",
        message:     "multiple root blocks fault SHADER_INVALID",
    );
}

fn void selected_entry_interfaces_are_isolated() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc good_desc = {
        .spirv       = REFLECT_MULTI_ENTRY_SPIRV[..],
        .entry_point = "good",
    };
    gpu::PipelineHandle pipeline =
        create_reflection_compute_pipeline(&device, &good_desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;

    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_MULTI_ENTRY_SPIRV[..],
        entry_point: "bad_descriptor",
        message:     "the selected entry's foreign descriptor set faults SHADER_INVALID",
    );
    assert_shader_interface_rejected(
        device:      &device,
        spirv:       REFLECT_MULTI_ENTRY_SPIRV[..],
        entry_point: "bad_push",
        message:     "the selected entry's wrong root shape faults SHADER_INVALID",
    );
}

fn void exact_compute_vertex_and_fragment_roots_accepted() @test {
    check_fixture_root_abi(
        spirv:       REFLECT_BUFFERS_SPIRV[..],
        role:        gpu::internal::ShaderRole.COMPUTE,
        entry_point: root_pointer::COMP,
    )!!;
    check_fixture_root_abi(
        spirv:       REFLECT_VERTEX_SPIRV[..],
        role:        gpu::internal::ShaderRole.VERTEX,
        entry_point: offscreen::VERT,
    )!!;
    check_fixture_root_abi(
        spirv:       REFLECT_FRAGMENT_SPIRV[..],
        role:        gpu::internal::ShaderRole.FRAGMENT,
        entry_point: offscreen::FRAG,
    )!!;
    check_fixture_root_abi(
        spirv:       REFLECT_RENAMED_SPIRV[..],
        role:        gpu::internal::ShaderRole.COMPUTE,
        entry_point: root_renamed::COMP,
    )!!;
}

fn void assert_ray_tracing_stage_fixture(
    char[]                    fixture,
    ZString                   entry_point,
    gpu::internal::ShaderRole role,
    vk::ShaderStageFlagBits   native_stage,
) {
    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module =
        (spvreflect::ShaderModule*)&module_storage;
    assert(spvreflect::create_shader_module(
        fixture.len,
        fixture.ptr,
        reflect_module,
    ) == spvreflect::ReflectResult.RESULT_SUCCESS);
    defer reflect_module.destroy();
    spvreflect::EntryPoint* entry = reflect_module.get_entry_point(entry_point);
    assert(entry != null);
    gpu::internal::ShaderRole reflected_role =
        vk::shader_role_from_spv(entry.stage())!!;
    vk::ShaderStageFlagBits reflected_native_stage =
        vk::shader_role_to_vk(role)!!;
    assert(reflected_role == role);
    assert(reflected_native_stage == native_stage);
    vk::check_root_push_abi(reflect_module, entry_point, role)!!;
}

fn void all_ray_tracing_stages_reflect_their_exact_roles_and_root() @test {
    char[][] fixtures = {
        ray_stage::RGEN_SPIRV[..],
        ray_stage::RMISS_SPIRV[..],
        ray_stage::RCHIT_SPIRV[..],
        ray_stage::RAHIT_SPIRV[..],
        ray_stage::RINT_SPIRV[..],
        ray_stage::RCALL_SPIRV[..],
    };
    ZString[] entry_points = {
        ray_stage::RGEN, ray_stage::RMISS, ray_stage::RCHIT, ray_stage::RAHIT, ray_stage::RINT, ray_stage::RCALL,
    };
    gpu::internal::ShaderRole[] roles = {
        gpu::internal::ShaderRole.RAY_GENERATION,
        gpu::internal::ShaderRole.MISS,
        gpu::internal::ShaderRole.CLOSEST_HIT,
        gpu::internal::ShaderRole.ANY_HIT,
        gpu::internal::ShaderRole.INTERSECTION,
        gpu::internal::ShaderRole.CALLABLE,
    };
    vk::ShaderStageFlagBits[] native_stages = {
        vk::ShaderStageFlagBits.RAYGEN_BIT_KHR,
        vk::ShaderStageFlagBits.MISS_BIT_KHR,
        vk::ShaderStageFlagBits.CLOSEST_HIT_BIT_KHR,
        vk::ShaderStageFlagBits.ANY_HIT_BIT_KHR,
        vk::ShaderStageFlagBits.INTERSECTION_BIT_KHR,
        vk::ShaderStageFlagBits.CALLABLE_BIT_KHR,
    };

    foreach (index, fixture : fixtures) {
        assert_ray_tracing_stage_fixture(
            fixture:      fixture,
            entry_point:  entry_points[index],
            role:         roles[index],
            native_stage: native_stages[index],
        );
    }
}

fn void ray_tracing_stage_mismatch_and_root_mismatch_are_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;
    assert_reflected_shader_rejected(
        device:      &device,
        spirv:       ray_stage::RGEN_SPIRV[..],
        role:        gpu::internal::ShaderRole.COMPUTE,
        message:     "ray generation cannot satisfy a compute field",
    );
    assert(@catch(check_fixture_root_abi(
        spirv:       ray_bad_root::RGEN_SPIRV[..],
        role:        gpu::internal::ShaderRole.RAY_GENERATION,
        entry_point: ray_bad_root::RGEN,
    )) == gpu::SHADER_INVALID);
}

fn void ray_tracing_binding_five_requires_only_shared_acceleration_structures() @test {
    check_fixture_heap_convention(ray_stage::RGEN_SPIRV[..], true, ray_stage::RGEN)!!;
    assert(@catch(check_fixture_heap_convention(
        ray_stage::RGEN_SPIRV[..],
        false,
        ray_stage::RGEN,
    )) == gpu::UNSUPPORTED_FEATURE);
}

fn void functional_ray_tracing_fixtures_pin_roles_root_heap_and_entry() @test {
    char[][] fixtures = {
        ray_trace_functional::RGEN_SPIRV[..],
        ray_trace_functional::PRIMARY_MISS_SPIRV[..],
        ray_trace_functional::SECONDARY_MISS_SPIRV[..],
        ray_trace_functional::TRIANGLE_HIT_SPIRV[..],
        ray_trace_functional::PROCEDURAL_INTERSECTION_SPIRV[..],
        ray_trace_functional::PROCEDURAL_HIT_SPIRV[..],
        ray_trace_functional::RCALL_SPIRV[..],
    };
    ZString[] entry_points = {
        ray_trace_functional::RGEN,
        ray_trace_functional::PRIMARY_MISS,
        ray_trace_functional::SECONDARY_MISS,
        ray_trace_functional::TRIANGLE_HIT,
        ray_trace_functional::PROCEDURAL_INTERSECTION,
        ray_trace_functional::PROCEDURAL_HIT,
        ray_trace_functional::RCALL,
    };
    gpu::internal::ShaderRole[] roles = {
        gpu::internal::ShaderRole.RAY_GENERATION,
        gpu::internal::ShaderRole.MISS,
        gpu::internal::ShaderRole.MISS,
        gpu::internal::ShaderRole.CLOSEST_HIT,
        gpu::internal::ShaderRole.INTERSECTION,
        gpu::internal::ShaderRole.CLOSEST_HIT,
        gpu::internal::ShaderRole.CALLABLE,
    };
    vk::ShaderStageFlagBits[] stages = {
        vk::ShaderStageFlagBits.RAYGEN_BIT_KHR,
        vk::ShaderStageFlagBits.MISS_BIT_KHR,
        vk::ShaderStageFlagBits.MISS_BIT_KHR,
        vk::ShaderStageFlagBits.CLOSEST_HIT_BIT_KHR,
        vk::ShaderStageFlagBits.INTERSECTION_BIT_KHR,
        vk::ShaderStageFlagBits.CLOSEST_HIT_BIT_KHR,
        vk::ShaderStageFlagBits.CALLABLE_BIT_KHR,
    };

    foreach (index, fixture : fixtures) {
        assert_ray_tracing_stage_fixture(
            fixture:      fixture,
            entry_point:  entry_points[index],
            role:         roles[index],
            native_stage: stages[index],
        );
        check_fixture_heap_convention(fixture, true, entry_points[index])!!;
        assert(@catch(check_fixture_root_abi(
            spirv:       fixture,
            role:        roles[index],
            entry_point: "missing",
        )) == gpu::SHADER_INVALID,
            "every functional stage rejects an absent selected entry point");
    }
}

fn void reversed_graphics_member_order_rejected() @test {
    fault order_fault = @catch(check_fixture_root_abi(
        spirv:       REFLECT_REVERSED_GRAPHICS_SPIRV[..],
        role:        gpu::internal::ShaderRole.VERTEX,
        entry_point: "main",
    ));
    assert(order_fault == gpu::SHADER_INVALID,
        "graphics root members with reversed offsets fault SHADER_INVALID");
}

fn void graphics_size_8_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    assert_reflected_shader_rejected(
        device:  &device,
        spirv:   REFLECT_GRAPHICS_SIZE_8_SPIRV[..],
        role:    gpu::internal::ShaderRole.VERTEX,
        message: "an 8-byte graphics root faults SHADER_INVALID",
    );
}

fn void graphics_second_member_offset_4_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    assert_reflected_shader_rejected(
        device:  &device,
        spirv:   REFLECT_GRAPHICS_SECOND_OFFSET_4_SPIRV[..],
        role:    gpu::internal::ShaderRole.VERTEX,
        message: "a graphics second member at offset 4 faults SHADER_INVALID",
    );
}

fn void foreign_set_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_BAD_SET_SPIRV[..], .entry_point = bad_set::COMP,
    };
    fault set_fault = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(set_fault == gpu::SHADER_INVALID, "a set-1 binding faults SHADER_INVALID");
}

fn void convention_violating_binding_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_BAD_BINDING_SPIRV[..], .entry_point = "main",
    };
    fault binding_fault = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(binding_fault == gpu::SHADER_INVALID, "a combined-image-sampler at set-0 binding 0 faults SHADER_INVALID");
}

fn void bogus_entry_point_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_BUFFERS_SPIRV[..], .entry_point = "not_main",
    };
    fault entry_fault = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(entry_fault == gpu::SHADER_INVALID,
        "a requested entry point absent from the module faults SHADER_INVALID");
}

fn void reflected_stage_mismatch_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_VERTEX_SPIRV[..], .entry_point = offscreen::VERT,
    };
    fault stage_fault = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(stage_fault == gpu::SHADER_INVALID,
        "a reflected execution model mismatch faults SHADER_INVALID");
}

fn void vertex_module_reflected_as_fragment_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    assert_reflected_shader_rejected(
        device:      &device,
        spirv:       REFLECT_VERTEX_SPIRV[..],
        role:        gpu::internal::ShaderRole.FRAGMENT,
        message:     "a vertex module declared as fragment faults SHADER_INVALID",
        entry_point: offscreen::VERT,
    );
}

fn void fragment_module_reflected_as_vertex_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    assert_reflected_shader_rejected(
        device:      &device,
        spirv:       REFLECT_FRAGMENT_SPIRV[..],
        role:        gpu::internal::ShaderRole.VERTEX,
        message:     "a fragment module declared as vertex faults SHADER_INVALID",
        entry_point: offscreen::FRAG,
    );
}

fn void oversized_push_constant_rejected() @test {
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc desc = {
        .spirv = REFLECT_OVERSIZED_PUSH_SPIRV[..], .entry_point = oversized_push::COMP,
    };
    fault push_fault = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(push_fault == gpu::SHADER_INVALID,
        "a push-constant block past the root-push ABI faults SHADER_INVALID");
}

fn void shader_contract_rejections_report_exact_context() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device device = make_diagnostic_reflection_test_device(&capture);
    defer destroy_test_device(&device)!!;

    gpu::ShaderDesc missing_entry = {
        .spirv = REFLECT_BUFFERS_SPIRV[..],
        .entry_point = "not_main", .debug_name = "missing_entry_shader",
    };
    uint before = capture.calls;
    fault entry_fault = @catch(create_reflection_compute_pipeline(&device, &missing_entry));
    assert(entry_fault == gpu::SHADER_INVALID, "missing entry faults SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      entry_fault,
        operation:     "create_compute_pipeline",
        field:         "ComputePipelineDesc.shader",
        invariant:     "entry point must exist in SPIR-V module",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );
    assert(((ZString)&capture.resource_name[0]).str_view() == "missing_entry_shader", "shader debug name is preserved");
    assert(!capture.has_public_identity, "borrowed shader input has no public identity");

    gpu::ShaderDesc wrong_role = {
        .spirv = REFLECT_VERTEX_SPIRV[..],
        .entry_point = offscreen::VERT, .debug_name = "wrong_role_shader",
    };
    before = capture.calls;
    fault role_fault = @catch(create_reflection_compute_pipeline(&device, &wrong_role));
    assert(role_fault == gpu::SHADER_INVALID, "wrong role keeps SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      role_fault,
        operation:     "create_compute_pipeline",
        field:         "ComputePipelineDesc.shader",
        invariant:     "reflected execution model must match the pipeline field",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );

    gpu::ShaderDesc bad_abi = {
        .spirv = REFLECT_OVERSIZED_PUSH_SPIRV[..],
        .entry_point = oversized_push::COMP, .debug_name = "bad_abi_shader",
    };
    before = capture.calls;
    fault abi_fault = @catch(create_reflection_compute_pipeline(&device, &bad_abi));
    assert(abi_fault == gpu::SHADER_INVALID, "oversized ABI faults SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      abi_fault,
        operation:     "create_compute_pipeline",
        field:         "ComputePipelineDesc.shader",
        invariant:     "selected-entry push member size must match the root ABI",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );
}

fn void missing_aligned_shader_storage_reports_exact_context() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device device = make_diagnostic_reflection_test_device(&capture);
    defer destroy_test_device(&device)!!;
    gpu::ShaderDesc desc = {
        .spirv       = REFLECT_HEAP_SPIRV[..],
        .entry_point = heap_write::COMP,
        .debug_name  = "missing_aligned_storage",
    };
    vk::VkDeviceState* state =
        gpu::internal::device_slots[device.index].data.state;
    vk::ShaderIdentityInput input;
    vk::normalize_shader_input(
        state:          state,
        desc:           &desc,
        role:           gpu::internal::ShaderRole.COMPUTE,
        operation:      "test_missing_aligned_storage",
        rejected_field: "ComputePipelineDesc.shader",
        out_input:      &input,
    )!!;

    uint before = capture.calls;
    fault storage_fault = @catch(vk::create_pipeline_shader_module(
        state:          state,
        code:           &input,
        operation:      "test_missing_aligned_storage",
        rejected_field: "ComputePipelineDesc.shader",
    ));

    assert(storage_fault == gpu::SHADER_INVALID,
        "missing aligned storage faults SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      storage_fault,
        operation:     "test_missing_aligned_storage",
        field:         "ComputePipelineDesc.shader",
        invariant:     "SPIR-V storage must be retained and word-aligned",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );
}

fn void root_mismatch_diagnostics_identify_properties() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device device = make_diagnostic_reflection_test_device(&capture);
    defer destroy_test_device(&device)!!;

    assert_root_mismatch_reported(
        device:    &device,
        capture:   &capture,
        spirv:     REFLECT_MULTIPLE_BLOCKS_SPIRV[..],
        role:      gpu::internal::ShaderRole.COMPUTE,
        invariant: "selected-entry push block count must be zero or one",
    );
    assert_root_mismatch_reported(
        device:    &device,
        capture:   &capture,
        spirv:     REFLECT_WRONG_OFFSET_SPIRV[..],
        role:      gpu::internal::ShaderRole.COMPUTE,
        invariant: "selected-entry push block offset must be zero",
    );
    assert_root_mismatch_reported(
        device:      &device,
        capture:     &capture,
        spirv:       REFLECT_MEMBER_COUNT_SPIRV[..],
        role:        gpu::internal::ShaderRole.COMPUTE,
        invariant:   "selected-entry push member size must match the root ABI",
        entry_point: root_two_members::COMP,
    );
    assert_root_mismatch_reported(
        device:    &device,
        capture:   &capture,
        spirv:     REFLECT_REVERSED_GRAPHICS_SPIRV[..],
        role:      gpu::internal::ShaderRole.VERTEX,
        invariant: "selected-entry push header members must match the root ABI and inline members must start at or after the root header",
    );
    assert_root_mismatch_reported(
        device:      &device,
        capture:     &capture,
        spirv:       REFLECT_SIGNED_SPIRV[..],
        role:        gpu::internal::ShaderRole.COMPUTE,
        invariant:   "selected-entry push member signedness must match the root ABI",
        entry_point: root_signed::COMP,
    );
    assert_root_mismatch_reported(
        device:      &device,
        capture:     &capture,
        spirv:       REFLECT_FLOAT64_SPIRV[..],
        role:        gpu::internal::ShaderRole.COMPUTE,
        invariant:   "selected-entry push member scalar kind must match the root ABI",
        entry_point: root_float64::COMP,
    );
    assert_root_mismatch_reported(
        device:    &device,
        capture:   &capture,
        spirv:     REFLECT_REF_SPIRV[..],
        role:      gpu::internal::ShaderRole.COMPUTE,
        invariant: "selected-entry push member must be a flat scalar",
    );
}

fn void wrong_pipeline_shader_context_reports_borrowed_input_once() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device device = make_diagnostic_reflection_test_device(&capture);
    defer destroy_test_device(&device)!!;
    gpu::ShaderDesc vertex_desc = {
        .spirv = REFLECT_VERTEX_SPIRV[..],
        .entry_point = offscreen::VERT, .debug_name = "vertex_in_compute",
    };
    gpu::ShaderDesc vertex = vertex_desc;
    gpu::ComputePipelineDesc pipeline_desc = { .shader = vertex };
    uint before = capture.calls;
    fault pipeline_fault = @catch(gpu::create_compute_pipeline(&device, &pipeline_desc));
    assert(pipeline_fault == gpu::SHADER_INVALID, "wrong compute shader context keeps SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      pipeline_fault,
        operation:     "create_compute_pipeline",
        field:         "ComputePipelineDesc.shader",
        invariant:     "reflected execution model must match the pipeline field",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );
    assert(!capture.has_public_identity, "borrowed shader input has no public identity");
    assert(capture.resource_index == 0 && capture.resource_generation == 0,
        "borrowed shader diagnostics invent no handle identity");
    assert(((ZString)&capture.resource_name[0]).str_view() == "vertex_in_compute",
        "borrowed shader diagnostics preserve the caller debug name");
}

fn void shader_diagnostic_callback_preserves_fault_parity() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device callback_device = make_diagnostic_reflection_test_device(&capture);
    gpu::ShaderDesc rejected = {
        .spirv = REFLECT_BUFFERS_SPIRV[..], .entry_point = "not_main",
    };
    uint before = capture.calls;
    fault callback_fault = @catch(create_reflection_compute_pipeline(&callback_device, &rejected));
    assert(capture.calls == before + 1, "callback shader rejection emits exactly once");
    destroy_test_device(&callback_device)!!;
    gpu::Device plain_device = make_diagnostic_reflection_test_device(null);
    fault plain_fault = @catch(create_reflection_compute_pipeline(&plain_device, &rejected));
    destroy_test_device(&plain_device)!!;
    assert(plain_fault == callback_fault, "callback presence does not change shader fault");
}

fn void header_prefixed_push_blocks_accepted() @test {
    check_fixture_root_abi(
        REFLECT_INLINE_ROOT_SPIRV[..],
        gpu::internal::ShaderRole.COMPUTE,
        root_inline::COMP,
    )!!;
    check_fixture_root_abi(
        REFLECT_TINT_FRAG_SPIRV[..],
        gpu::internal::ShaderRole.FRAGMENT,
        tint::FRAG,
    )!!;
    gpu::Device device = make_reflection_test_device();
    defer destroy_test_device(&device)!!;
    gpu::ShaderDesc desc = { .spirv = REFLECT_INLINE_ROOT_SPIRV[..], .entry_point = root_inline::COMP };
    gpu::PipelineHandle pipeline = create_reflection_compute_pipeline(&device, &desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;
}

fn void push_block_over_capacity_rejected() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device device = make_diagnostic_reflection_test_device(&capture);
    defer destroy_test_device(&device)!!;
    gpu::ShaderDesc desc = {
        .spirv = REFLECT_PUSH_OVER_CAPACITY_SPIRV[..], .entry_point = push_over_capacity::COMP,
    };
    uint before = capture.calls;
    fault push_fault = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(push_fault == gpu::SHADER_INVALID, "a push block past ROOT_PUSH_CAPACITY faults SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      push_fault,
        operation:     "create_compute_pipeline",
        field:         "ComputePipelineDesc.shader",
        invariant:     "selected-entry push block must cover the root header and fit ROOT_PUSH_CAPACITY",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );
}

fn void push_member_inside_header_rejected() @test {
    fault overlap = @catch(check_fixture_root_abi(
        REFLECT_PUSH_HEADER_OVERLAP_SPIRV[..],
        gpu::internal::ShaderRole.VERTEX,
        push_header_overlap::VERT,
    ));
    assert(overlap == gpu::SHADER_INVALID, "a member between the two graphics roots faults SHADER_INVALID");
    check_fixture_root_abi(
        REFLECT_INLINE_ROOT_SPIRV[..],
        gpu::internal::ShaderRole.COMPUTE,
        root_inline::COMP,
    )!!;
}

struct ReflectionFixture {
    char[] spirv;
    gpu::internal::ShaderRole role;
    ZString entry_point;
    c3sl::EntryReflection* reflection;
}

<* The first difference between the reflection data of a fixture and its
   SPIR-V, or null, as pipeline creation finds it. No device. *>
fn ZString fixture_reflection_mismatch(ReflectionFixture* fixture, c3sl::EntryReflection* reflection) {
    ulong[spvreflect::SHADER_MODULE_SIZE / 8] module_storage;
    spvreflect::ShaderModule* reflect_module = (spvreflect::ShaderModule*)&module_storage;
    assert(spvreflect::create_shader_module(fixture.spirv.len, fixture.spirv.ptr, reflect_module)
        == spvreflect::ReflectResult.RESULT_SUCCESS);
    defer reflect_module.destroy();
    uint push_block_size;
    RootAbiMismatch root = vk::root_push_abi_mismatch(
        reflect_module: reflect_module,
        entry_point:    fixture.entry_point,
        role:           fixture.role,
        block_size_out: &push_block_size,
    );
    assert(root == RootAbiMismatch.NONE, "%s has a valid root", fixture.entry_point);
    uint[] words = mem::talloc_array(uint, fixture.spirv.len / uint::size);
    mem::copy(words.ptr, fixture.spirv.ptr, fixture.spirv.len);
    return vk::entry_reflection_mismatch(
        reflection:      reflection,
        role:            fixture.role,
        reflect_module:  reflect_module,
        entry_point:     fixture.entry_point,
        push_block_size: push_block_size,
        words:           words,
    );
}

fn void c3sl_reflection_data_matches_the_spirv_of_every_stage() @test {
    ReflectionFixture[] fixtures = {
        { root_pointer::COMP_SPIRV[..], COMPUTE, root_pointer::COMP, &root_pointer::COMP_REFLECTION },
        { root_inline::COMP_SPIRV[..], COMPUTE, root_inline::COMP, &root_inline::COMP_REFLECTION },
        { no_push::MAIN_SPIRV[..], COMPUTE, no_push::MAIN, &no_push::MAIN_REFLECTION },
        { heap_write::COMP_SPIRV[..], COMPUTE, heap_write::COMP, &heap_write::COMP_REFLECTION },
        { heap_dimensions::COMP_SPIRV[..], COMPUTE, heap_dimensions::COMP, &heap_dimensions::COMP_REFLECTION },
        { heap_sample::COMP_SPIRV[..], COMPUTE, heap_sample::COMP, &heap_sample::COMP_REFLECTION },
        { heap_cube_sample::COMP_SPIRV[..], COMPUTE, heap_cube_sample::COMP, &heap_cube_sample::COMP_REFLECTION },
        { heap_volume_write::COMP_SPIRV[..], COMPUTE, heap_volume_write::COMP, &heap_volume_write::COMP_REFLECTION },
        { multisample_fetch::COMP_SPIRV[..], COMPUTE, multisample_fetch::COMP, &multisample_fetch::COMP_REFLECTION },
        { ray_query_triangle::COMP_SPIRV[..], COMPUTE, ray_query_triangle::COMP, &ray_query_triangle::COMP_REFLECTION },
        { optional_features::SHARED_COUNT_SPIRV[..], COMPUTE, optional_features::SHARED_COUNT,
            &optional_features::SHARED_COUNT_REFLECTION },
        { write_indices::COMP_SPIRV[..], COMPUTE, write_indices::COMP, &write_indices::COMP_REFLECTION },
        { offscreen::VERT_SPIRV[..], VERTEX, offscreen::VERT, &offscreen::VERT_REFLECTION },
        { offscreen::FRAG_SPIRV[..], FRAGMENT, offscreen::FRAG, &offscreen::FRAG_REFLECTION },
        { tint::FRAG_SPIRV[..], FRAGMENT, tint::FRAG, &tint::FRAG_REFLECTION },
        { fetch_stencil::FRAG_SPIRV[..], FRAGMENT, fetch_stencil::FRAG, &fetch_stencil::FRAG_REFLECTION },
        { sample_id::FRAG_SPIRV[..], FRAGMENT, sample_id::FRAG, &sample_id::FRAG_REFLECTION },
        { meshlet::TASK_SPIRV[..], TASK, meshlet::TASK, &meshlet::TASK_REFLECTION },
        { meshlet::MESH_SPIRV[..], MESH, meshlet::MESH, &meshlet::MESH_REFLECTION },
        { ray_stage::RGEN_SPIRV[..], RAY_GENERATION, ray_stage::RGEN, &ray_stage::RGEN_REFLECTION },
        { ray_stage::RMISS_SPIRV[..], MISS, ray_stage::RMISS, &ray_stage::RMISS_REFLECTION },
        { ray_stage::RCHIT_SPIRV[..], CLOSEST_HIT, ray_stage::RCHIT, &ray_stage::RCHIT_REFLECTION },
        { ray_stage::RAHIT_SPIRV[..], ANY_HIT, ray_stage::RAHIT, &ray_stage::RAHIT_REFLECTION },
        { ray_stage::RINT_SPIRV[..], INTERSECTION, ray_stage::RINT, &ray_stage::RINT_REFLECTION },
        { ray_stage::RCALL_SPIRV[..], CALLABLE, ray_stage::RCALL, &ray_stage::RCALL_REFLECTION },
    };
    foreach (&fixture : fixtures) {
        ZString mismatch = fixture_reflection_mismatch(fixture, fixture.reflection);
        assert(mismatch == null, "%s of role %s: %s", fixture.entry_point, fixture.role, mismatch);
    }
}

fn void c3sl_reflection_data_that_differs_from_the_spirv_is_found() @test {
    ReflectionFixture heap = {
        heap_sample::COMP_SPIRV[..], COMPUTE, heap_sample::COMP, &heap_sample::COMP_REFLECTION,
    };
    c3sl::EntryReflection changed = heap_sample::COMP_REFLECTION;
    changed.stage = 0x1;
    assert(fixture_reflection_mismatch(&heap, &changed).str_view().contains("stage"));
    changed = heap_sample::COMP_REFLECTION;
    changed.local_size[1] += 1;
    assert(fixture_reflection_mismatch(&heap, &changed).str_view().contains("workgroup size"));
    changed = heap_sample::COMP_REFLECTION;
    changed.push_size += 8;
    assert(fixture_reflection_mismatch(&heap, &changed).str_view().contains("push block size"));
    changed = heap_sample::COMP_REFLECTION;
    changed.bindings = changed.bindings[1..];
    assert(fixture_reflection_mismatch(&heap, &changed).str_view().contains("bindings"));
    c3sl::ReflectedBinding[] retyped = mem::talloc_array(c3sl::ReflectedBinding, changed.bindings.len + 1);
    retyped[..] = heap_sample::COMP_REFLECTION.bindings[..];
    retyped[0].descriptor_type = 3;
    changed.bindings = retyped;
    assert(fixture_reflection_mismatch(&heap, &changed).str_view().contains("bindings"));
}

fn void pipeline_creation_reads_the_reflection_data() @test {
    ShaderDiagnosticCapture capture;
    gpu::Device device = make_diagnostic_reflection_test_device(&capture);
    defer destroy_test_device(&device)!!;
    gpu::ShaderDesc desc = {
        .spirv       = heap_sample::COMP_SPIRV[..],
        .entry_point = heap_sample::COMP,
        .reflection  = &heap_sample::COMP_REFLECTION,
    };
    gpu::PipelineHandle pipeline = create_reflection_compute_pipeline(&device, &desc)!!;
    gpu::destroy_pipeline(&device, pipeline)!!;

    c3sl::EntryReflection changed = heap_sample::COMP_REFLECTION;
    changed.push_size = 16;
    desc.reflection = &changed;
    uint before = capture.calls;
    fault returned = @catch(create_reflection_compute_pipeline(&device, &desc));
    assert(returned == gpu::SHADER_INVALID, "reflection data that differs from the SPIR-V faults SHADER_INVALID");
    assert_shader_rejection(
        capture:       &capture,
        before:        before,
        returned:      returned,
        operation:     "create_compute_pipeline",
        field:         "ComputePipelineDesc.shader",
        invariant:     "reflection push block size must match the SPIR-V",
        resource_kind: gpu::DebugResourceKind.SHADER,
    );

    vk::VkDeviceState* state = cache_test_state(&device);
    bool scalar_block_layout = state.caps.scalar_block_layout;
    state.caps.scalar_block_layout = false;
    changed = heap_sample::COMP_REFLECTION;
    changed.needs_scalar_block_layout = true;
    assert(@catch(create_reflection_compute_pipeline(&device, &desc)) == gpu::UNSUPPORTED_FEATURE,
        "needs_scalar_block_layout of the reflection data needs DeviceCaps.scalar_block_layout");
    state.caps.scalar_block_layout = scalar_block_layout;
}

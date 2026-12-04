from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The C3 type of each GLSL member type of include/shaders/generated/shader_abi.glsl.
GLSL_TO_C3 = {
    "uint64_t": {"GpuAddress", "ulong"},
    "uint": {"uint"},
    "int": {"int"},
    "vec4": {"Vec4f"},
}


def struct_members(source: str, name: str) -> list[tuple[str, str]]:
    match = re.search(r"^struct " + name + r" \{\n(.*?)^\}", source, re.MULTILINE | re.DOTALL)
    if match is None:
        raise AssertionError(f"no struct {name}")
    members = []
    for line in match.group(1).splitlines():
        line = line.split("//")[0].strip().rstrip(";")
        if line:
            member_type, member_name = line.split()
            members.append((member_type, member_name))
    return members


class ShaderHeadersTest(unittest.TestCase):
    """The hand-written GLSL headers match the C3 records of gpu/gpu.c3i."""

    def test_ray_shader_headers_share_only_the_acceleration_structure_heap(self) -> None:
        root = Path(__file__).resolve().parent.parent
        shared = (root / "include/shaders/internal/acceleration_structure_heap.glsl").read_text()
        ray_query = (root / "include/shaders/ray_query.glsl").read_text()
        ray_tracing = (root / "include/shaders/ray_tracing.glsl").read_text()

        self.assertIn("layout(set = 0, binding = 5)", shared)
        self.assertIn("GPU_ACCELERATION_STRUCTURE_SLOT", shared)
        self.assertIn("GL_EXT_ray_query", ray_query)
        self.assertIn('internal/acceleration_structure_heap.glsl', ray_query)
        self.assertIn("GL_EXT_ray_tracing", ray_tracing)
        self.assertNotIn("GL_EXT_ray_query", ray_tracing)
        self.assertIn('internal/acceleration_structure_heap.glsl', ray_tracing)

    def test_trace_rays_indirect2_packet_matches_in_c3_and_glsl(self) -> None:
        root = Path(__file__).resolve().parent.parent
        c3 = " ".join((root / "gpu/gpu.c3i").read_text().split())
        glsl = (root / "include/shaders/generated/shader_abi.glsl").read_text()
        fields = [
            ("GpuAddress", "ray_generation_record_address", 0),
            ("ulong", "ray_generation_record_size", 8),
            ("GpuAddress", "miss_table_address", 16),
            ("ulong", "miss_table_size", 24),
            ("ulong", "miss_table_stride", 32),
            ("GpuAddress", "hit_table_address", 40),
            ("ulong", "hit_table_size", 48),
            ("ulong", "hit_table_stride", 56),
            ("GpuAddress", "callable_table_address", 64),
            ("ulong", "callable_table_size", 72),
            ("ulong", "callable_table_stride", 80),
            ("uint", "width", 88),
            ("uint", "height", 92),
            ("uint", "depth", 96),
            ("uint", "_pad0", 100),
        ]

        self.assertIn("struct TraceRaysIndirectCommand2 {", c3)
        self.assertIn("$assert TraceRaysIndirectCommand2::size == 104;", c3)
        self.assertIn("struct TraceRaysIndirectCommand2 {", glsl)
        for c3_type, name, offset in fields:
            self.assertIn(f"{c3_type} {name};", c3)
            self.assertIn(
                f"$assert $reflect(TraceRaysIndirectCommand2.{name}).offset == {offset};",
                c3,
            )
            glsl_type = "uint64_t" if c3_type in {"GpuAddress", "ulong"} else c3_type
            self.assertIn(f"{glsl_type} {name};", glsl)


    def test_every_glsl_record_matches_its_c3_record(self) -> None:
        c3 = (ROOT / "gpu/gpu.c3i").read_text()
        glsl = (ROOT / "include/shaders/generated/shader_abi.glsl").read_text()
        names = re.findall(r"^struct (\w+) \{", glsl, re.MULTILINE)
        self.assertGreater(len(names), 10)
        for name in names:
            glsl_members = struct_members(glsl, name)
            c3_members = struct_members(c3, name)
            self.assertEqual(
                [member for _, member in glsl_members],
                [member for _, member in c3_members],
                name,
            )
            for (glsl_type, member), (c3_type, _) in zip(glsl_members, c3_members):
                self.assertIn(c3_type, GLSL_TO_C3.get(glsl_type, {glsl_type}), f"{name}.{member}")


if __name__ == "__main__":
    unittest.main()

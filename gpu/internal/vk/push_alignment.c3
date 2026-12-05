module gpu::internal::vk @private;

import c3sl;

const usz PUSH_POINTER_SIZE = gpu::GpuAddress::size;
const usz PUSH_POINTER_SLOTS = gpu::ROOT_PUSH_CAPACITY / PUSH_POINTER_SIZE;

<* The alignment that each GPU pointer in the push block of a pipeline needs, from the c3sl reflection data of
   its stages (`EntryReflection.push_pointers`). `log2[i]` is the base-2 logarithm of the alignment of the
   pointer at byte offset 8 * i, and 0 when no stage reflects a pointer there. A shader without reflection data,
   such as a GLSL shader, adds nothing. Pipelines that share a cache entry share the alignments of the
   pipeline that created it. *>
struct PushPointerAlignment {
    char[PUSH_POINTER_SLOTS] log2;
}

<* Add the pointers of `reflection`. A pointer at an offset that is not a multiple of 8, or past the push
   capacity, is not checked. *>
fn void PushPointerAlignment.add(&self, c3sl::EntryReflection* reflection) {
    if (reflection == null) return;
    foreach (pointer : reflection.push_pointers) {
        if (pointer.offset % PUSH_POINTER_SIZE != 0) continue;
        usz slot = pointer.offset / PUSH_POINTER_SIZE;
        if (slot >= PUSH_POINTER_SLOTS) continue;
        char bits = 0;
        while (bits < 31 && 1u << bits < pointer.alignment) bits++;
        if (bits > self.log2[slot]) self.log2[slot] = bits;
    }
}

fn void PushPointerAlignment.merge(&self, PushPointerAlignment* other) {
    foreach (slot, bits : other.log2) {
        if (bits > self.log2[slot]) self.log2[slot] = bits;
    }
}

<* The byte offset of the first pointer in `block` that is not a multiple of its alignment, or -1. The zero
   address passes. *>
fn sz PushPointerAlignment.first_misaligned(&self, char[] block) {
    foreach (usz slot, bits : self.log2) {
        usz offset = slot * PUSH_POINTER_SIZE;
        if (bits == 0 || offset + PUSH_POINTER_SIZE > block.len) continue;
        char[8] bytes = block[offset:8];
        if (bitcast(bytes, ulong) & ((1ul << bits) - 1) != 0) return (sz)offset;
    }
    return -1;
}

fn PushPointerAlignment merged_pointer_alignment(PipelineShaderModule[] modules) {
    PushPointerAlignment merged;
    foreach (&shader : modules) merged.merge(&shader.pointer_alignment);
    return merged;
}

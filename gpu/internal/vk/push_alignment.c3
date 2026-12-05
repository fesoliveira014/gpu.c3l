module gpu::internal::vk @private;

import c3sl;

const usz PUSH_POINTER_SIZE = gpu::GpuAddress::size;
const usz PUSH_POINTER_CAPACITY = gpu::ROOT_PUSH_CAPACITY / PUSH_POINTER_SIZE;

<* Pipelines that share a cache entry share the alignments of the pipeline that created it. *>
struct PushPointerAlignment {
    c3sl::ReflectedPointer[PUSH_POINTER_CAPACITY] pointers;
    usz count;
}

fn void PushPointerAlignment.add(&self, c3sl::EntryReflection* reflection) {
    if (reflection == null) return;
    foreach (pointer : reflection.push_pointers) self.add_pointer(pointer);
}

fn void PushPointerAlignment.merge(&self, PushPointerAlignment* other) {
    foreach (pointer : other.pointers[:other.count]) self.add_pointer(pointer);
}

fn void PushPointerAlignment.add_pointer(&self, c3sl::ReflectedPointer pointer) {
    foreach (&known : self.pointers[:self.count]) {
        if (known.offset != pointer.offset) continue;
        known.alignment = max(known.alignment, pointer.alignment);
        return;
    }
    if (self.count == PUSH_POINTER_CAPACITY) return;
    self.pointers[self.count] = pointer;
    self.count++;
}

fn ulong pushed_address(char[] block, uint offset) {
    char[PUSH_POINTER_SIZE] bytes = block[offset:PUSH_POINTER_SIZE];
    return bitcast(bytes, ulong);
}

fn bool push_pointer_aligned(c3sl::ReflectedPointer pointer, char[] block) {
    if (pointer.alignment == 0 || pointer.offset + PUSH_POINTER_SIZE > block.len) return true;
    return pushed_address(block, pointer.offset) % pointer.alignment == 0;
}

fn PushPointerAlignment merged_pointer_alignment(PipelineShaderModule[] modules) {
    PushPointerAlignment merged;
    foreach (&shader : modules) merged.merge(&shader.pointer_alignment);
    return merged;
}

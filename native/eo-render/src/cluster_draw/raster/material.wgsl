// Each slot's header stores a full-width palette base, the two possible
// encodings and the fine triangle count. The global material table is not
// limited to 64 entries. An invalid local slot can never alias the next one.
fn draw_material(slot: u32, primitive: u32, count: u32) -> u32 {
    let h = 4u * slot;
    if (h + 3u >= arrayLength(&material_words)) { return 0xffffffffu; }
    let base = material_words[h];
    let fine = material_words[h + 3u];
    let encoding = select(material_words[h + 1u], material_words[h + 2u], count == fine);
    if (encoding == 0xffffffffu) { return 0xffffffffu; }
    var source_count = count;
    if ((fine & 0x80000000u) != 0u) {
        // Each adaptive patch emits one to four triangles. Resolve only
        // issued primitives against the original homogeneous palette entry.
        // Ordinary coarse/fine ranges keep the exact draw count check.
        source_count = fine & 0x7fffffffu;
        if (source_count == 0u || source_count > 128u || source_count % 4u != 0u ||
            (count < source_count / 4u) || count > source_count || primitive >= count ||
            material_words[h + 2u] != 0xffffffffu || (encoding >> 6u) != ((source_count - 1u) << 12u)) {
            return 0xffffffffu;
        }
    }
    let local = nanite_material_slot(encoding, source_count, primitive, 0u);
    if (local >= 64u || base >= arrayLength(&material_words) ||
        local >= arrayLength(&material_words) - base) { return 0xffffffffu; }
    return material_words[base + local];
}

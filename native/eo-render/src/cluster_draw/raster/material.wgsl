// Each slot's header stores a full-width palette base, the two possible
// encodings and the fine triangle count. The global material table is not
// limited to 64 entries. An invalid local slot can never alias the next one.
fn draw_material(slot: u32, primitive: u32, count: u32) -> u32 {
    let h = 4u * slot;
    if (h + 3u >= arrayLength(&material_words)) { return 0xffffffffu; }
    let base = material_words[h];
    let encoding = select(material_words[h + 1u], material_words[h + 2u],
                          count == material_words[h + 3u]);
    if (encoding == 0xffffffffu) { return 0xffffffffu; }
    let local = nanite_material_slot(encoding, count, primitive, 0u);
    if (local >= 64u || base >= arrayLength(&material_words) ||
        local >= arrayLength(&material_words) - base) { return 0xffffffffu; }
    return material_words[base + local];
}

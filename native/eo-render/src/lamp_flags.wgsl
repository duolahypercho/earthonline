// Mirrors eo_agents::feed::vehicle_lamp_flags. Portal depth occupies all
// bits above 19. Only a controlled player vehicle carries the paint tag.
fn vehicle_lamp_flags(flags: u32, color: u32) -> u32 {
    if ((flags & 0x40000u) == 0u) { return flags; }
    let base = flags & 0xfffffu;
    let tag = color >> 24u;
    if ((flags & 0x10000u) == 0u || (tag & 128u) == 0u || (tag & 7u) == 7u) {
        return base;
    }
    let switches = array(0u, 4u, 5u, 6u, 128u, 1u, 2u);
    return base | 0x100000u | (switches[tag & 7u] << 21u) | (((tag >> 3u) & 15u) << 24u);
}

// (`--car-decals`, CM9's shader pass of Docs/CAR-MATERIALS-PLAN.md section 6.3; car_decals.rs)
// The stickers and marks an SF car carries: appended to the agents' draw source only with
// the switch, which also fills agents_draw.wgsl's CAR_DECALS markers. Without it none of
// this is compiled.
//
// The art is the sticker atlas (eo-agents `automotive::decals`, `external/car-decals/`):
// `ag_decal_albedo` sRGB albedo with coverage in A, `ag_decal_aux` R ink, G edge band (0 on
// the outline, 1 at 3 mm in), B fade class, A coverage. `ag_decal_table` (car_decals.rs
// `table`) holds, in row 1 + model, a header [the slots the body has, its liveries] then
// four texels a slot [centre, flags], [across, first cell], [up, variants], [normal, scale]
// (body space, floats as bits); row 0 holds each cell's atlas rectangle (texel c), its
// size in metres (texel 64 + c), the fleet's car ages at 64 quantiles (texels 128..143),
// and [the snapshot year, the digits' pitch in metres, the first digit's and the pitch's
// share of the digits' cell] (texel 144).
//
// A car's stickers are picked from its own hash and the records' shares: no per-car data.
// Its age and model year come from CM3's per-car state (`ag_wear_state`) when `--car-wear`
// is compiled in (the marker below takes them), else a plain draw from the fleet's model
// years (CM3's car-age.json, `car/wear/fleet`).

@group(2) @binding(12) var ag_decal_albedo: texture_2d<f32>;
@group(2) @binding(13) var ag_decal_aux: texture_2d<f32>;
@group(2) @binding(14) var ag_decal_table: texture_2d<u32>;

// The records' constants (eo-agents data/car-decals.json; car_records.rs `apply_other`
// sets each from its record, the live preview's watched text inside its scope).
const AG_CAR_DECAL_ROUGH: f32 = 0.35;
const AG_CAR_DECAL_LIFE: f32 = 6.0;
const AG_CAR_DECAL_LIFE_BLUE: f32 = 3.0;
const AG_CAR_DECAL_CHROMA_AT_LIFE: f32 = 0.6;
const AG_CAR_DECAL_LIFT_RATE: f32 = 0.12;
const AG_CAR_DECAL_FLAT_LIFE: f32 = 0.5;
const AG_CAR_DECAL_GLASS_LIFE: f32 = 4.0;
const AG_CAR_DECAL_YEAR_RECT: vec4<f32> = vec4<f32>(0.806, 0.738, 0.95, 0.896);
const AG_CAR_DECAL_MONTH_RECT: vec4<f32> = vec4<f32>(0.04, 0.768, 0.182, 0.934);
const AG_CAR_DECAL_YEAR_SIZE: vec2<f32> = vec2<f32>(0.0437, 0.0241);
const AG_CAR_DECAL_YEAR_SHARE: f32 = 0.97;
const AG_CAR_DECAL_MONTH_SHARE: f32 = 0.9;
const AG_CAR_DECAL_STACK_KEEP: f32 = 0.7;
const AG_CAR_DECAL_STACK_OFFSET: f32 = 0.0015;
const AG_CAR_DECAL_PERMIT_SHARE: f32 = 0.12;
const AG_CAR_DECAL_PERMIT_BUMPER: f32 = 0.5;
const AG_CAR_DECAL_TOLL_SHARE: f32 = 0.35;
const AG_CAR_DECAL_REMINDER_SHARE: f32 = 0.15;
const AG_CAR_DECAL_BUMPER_SHARE: f32 = 0.1;
const AG_CAR_DECAL_CLEAN_AIR_SHARE: f32 = 0.4;
const AG_CAR_DECAL_PLUGIN_SHARE: f32 = 0.08;
const AG_CAR_DECAL_TRADE_SHARE: f32 = 0.5;
const AG_CAR_DECAL_DELIVERY_SHARE: f32 = 0.4;
const AG_CAR_DECAL_SLOTH_PAINT: vec3<f32> = vec3<f32>(47.0, 74.0, 104.0) / 255.0;
const AG_CAR_DECAL_WHOOPS_PAINT: vec3<f32> = vec3<f32>(90.0, 70.0, 55.0) / 255.0;
const AG_CAR_DECAL_FEDUP_PAINT: vec3<f32> = vec3<f32>(233.0, 234.0, 230.0) / 255.0;
const AG_CAR_DECAL_FEDUP_SHARE: f32 = 0.22;
const AG_CAR_DECAL_REWRAP: f32 = 4.0;
const AG_CAR_DECAL_CUT_NEAR: f32 = 60.0;
const AG_CAR_DECAL_CUT_FAR: f32 = 160.0;
const AG_CAR_DECAL_FACING: f32 = 0.5;
const AG_CAR_DECAL_DEPTH: f32 = 0.03;
const AG_CAR_DECAL_DEPTH_SHARE: f32 = 0.1;
const AG_CAR_DECAL_LIFT_ROUGH: f32 = 0.75;
const AG_CAR_DECAL_LIFT_PALE: f32 = 0.35;
const AG_CAR_DECAL_LETTER_DARK: vec3<f32> = vec3<f32>(22.0, 23.0, 26.0) / 255.0;
const AG_CAR_DECAL_LETTER_LIGHT: vec3<f32> = vec3<f32>(244.0, 241.0, 232.0) / 255.0;

// The atlas' layout (car_decals.rs writes these from data/car-decals-atlas.json).
const AG_DECAL_YEAR0: u32 = 0u;
const AG_DECAL_YEAR0_YEAR: f32 = 2015.0;
const AG_DECAL_YEARS: u32 = 13u;
const AG_DECAL_MONTH0: u32 = 13u;
const AG_DECAL_ATLAS: f32 = 4096.0;
// The table's row of cells, above the models' rows (car_decals.rs `table`).
const AG_DECAL_CELL_ROW: u32 = 0u;
// (car_decals.rs `set_show_all`) every sticker a body has room for on every car: the evidence view
const AG_DECAL_ALL: bool = false;

// The slots (car_decals.rs `Slot`): which a body has is its header's mask.
const AG_DECAL_PERMIT_WINDOW: u32 = 0u;
const AG_DECAL_PERMIT_BUMPER: u32 = 1u;
const AG_DECAL_TOLL: u32 = 2u;
const AG_DECAL_REMINDER: u32 = 3u;
const AG_DECAL_CLEAN_AIR: u32 = 4u; // 4..7
const AG_DECAL_BUMPER: u32 = 8u;
const AG_DECAL_TAXI: u32 = 9u; // 9..15: words, scheme, numbers
const AG_DECAL_TRADE: u32 = 16u; // 16, 17
const AG_DECAL_DELIVERY: u32 = 18u; // 18, 19
const AG_DECAL_BRAND: u32 = 20u; // 20..22: a parcel brand's sides and rear door
// A slot's flags (t0.w).
const AG_DECAL_INSIDE: u32 = 1u;
const AG_DECAL_FLAT: u32 = 2u;
const AG_DECAL_TINT: u32 = 4u;
// The stored across axis is longer than a unit vector: the art is condensed along the panel.
const AG_DECAL_CONDENSED: u32 = 8u;
const AG_DECAL_ON_PAINT: u32 = 16u;
const AG_DECAL_ON_TRIM: u32 = 32u;
const AG_DECAL_ON_GLASS: u32 = 64u;
const AG_DECAL_ON_OTHER: u32 = 128u;
const AG_DECAL_DIGITS_SHIFT: u32 = 8u; // bits 8..11: digits of a number (0: a picture)
// The header's liveries (head.y).
const AG_DECAL_IS_TAXI: u32 = 1u;
const AG_DECAL_IS_VAN: u32 = 2u;

fn ag_decal_texel(x: u32, y: u32) -> vec4<u32> {
    return textureLoad(ag_decal_table, vec2<u32>(x, y), 0);
}

fn ag_decal_f(x: u32, y: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(ag_decal_texel(x, y));
}

fn ag_decal_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// A car's k-th draw (0..1) from its hash `h` (`ag_car_prepare`'s).
fn ag_decal_draw(h: f32, k: u32) -> f32 {
    return st_hash(vec2<f32>(h * 131.7 + f32(k) * 1.37, f32(k) * 3.1 + 0.7));
}

// Whether a car carries what a share `share` of cars carry, by its k-th draw (every car,
// with car_decals.rs `set_show_all`'s evidence view).
fn ag_decal_has(h: f32, k: u32, share: f32) -> bool {
    return AG_DECAL_ALL || ag_decal_draw(h, k) < share;
}

// Years since the car was first sold: the fleet's ages at the draw `q` (texels 128..143).
fn ag_decal_age(q: f32) -> f32 {
    let x = clamp(q, 0.0, 1.0) * 63.0;
    let i = min(u32(x), 62u);
    let a = ag_decal_f(128u + i / 4u, AG_DECAL_CELL_ROW)[i % 4u];
    let b = ag_decal_f(128u + (i + 1u) / 4u, AG_DECAL_CELL_ROW)[(i + 1u) % 4u];
    return mix(a, b, x - f32(i));
}

// A sticker's look after `years`: its colour toward its luminance as its inks fade, the
// lifted share of its edge band rough and pale. (rgb albedo, roughness)
fn ag_decal_aged(col: vec3<f32>, aux: vec4<f32>, years: f32, exposure: f32) -> vec4<f32> {
    let life = select(AG_CAR_DECAL_LIFE, AG_CAR_DECAL_LIFE_BLUE, aux.b > 0.26) * exposure;
    let chroma = pow(AG_CAR_DECAL_CHROMA_AT_LIFE, max(years, 0.0) / life);
    let lift = clamp((years - life) * AG_CAR_DECAL_LIFT_RATE, 0.0, 1.0);
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    var c = mix(vec3<f32>(lum), col, chroma);
    // (the band's G runs 0 on the outline to 1 at 3 mm in: a lift of l lifts G < l)
    let lifted = select(0.0, clamp((lift - aux.g) * 20.0, 0.0, 1.0), lift > 0.0);
    c = mix(c, vec3<f32>(0.8), lifted * AG_CAR_DECAL_LIFT_PALE);
    return vec4<f32>(c, mix(AG_CAR_DECAL_ROUGH, AG_CAR_DECAL_LIFT_ROUGH, lifted));
}

// A cell's atlas coordinate at the sticker's own (0..1 across, 0..1 up).
fn ag_decal_at(cell: u32, st: vec2<f32>) -> vec2<f32> {
    let r = ag_decal_f(cell, AG_DECAL_CELL_ROW);
    return mix(r.xy, r.zw, vec2<f32>(st.x, 1.0 - st.y));
}

// ---- the rear plate's registration stickers (`ag_car_plate`, in place of its year box)

// One plate sticker over `c`, `r`: cell `cell` on the plate's rectangle `rect` (u0 v0 u1
// v1), `years` old; `fade` its share left by the pixel's size.
fn ag_decal_plate_one(c: ptr<function, vec3<f32>>, r: ptr<function, f32>, uv: vec2<f32>, rect: vec4<f32>, cell: u32, lod: f32, years: f32, fade: f32) {
    // (read off the sticker too and weighted 0: no branch, agents_draw.wgsl `ag_cp_settle`)
    let raw = (uv - rect.xy) / (rect.zw - rect.xy);
    let st = saturate(raw);
    let at = ag_decal_at(cell, st);
    let alb = textureSampleLevel(ag_decal_albedo, kit_sampler, at, lod);
    let aux = textureSampleLevel(ag_decal_aux, kit_sampler, at, lod);
    let look = ag_decal_aged(alb.rgb, aux, years, 1.0);
    let cover = select(0.0, alb.a * fade, all(raw == st));
    *c = mix(*c, look.rgb, cover);
    *r = mix(*r, look.a, cover);
}

// The rear plate's month and year stickers (a renewed year over last year's, or a lapsed
// car's old one alone) at their measured places, before the plate's road dirt. Returns
// false: `ag_car_plate`'s own year box is not drawn.
fn ag_decal_plate(c: ptr<function, vec3<f32>>, r: ptr<function, f32>, uv: vec2<f32>, duv: vec2<f32>, h: f32) -> bool {
    let plate = AG_CAR_DECAL_YEAR_SIZE / (AG_CAR_DECAL_YEAR_RECT.zw - AG_CAR_DECAL_YEAR_RECT.xy);
    // a pixel's size on the plate (duv sums the two screen axes' change): past a sticker's
    // width a pixel the stickers are gone, as at the 60 m tier at 1080p
    let px = 0.5 * max(duv.x * plate.x, duv.y * plate.y);
    let fade = 1.0 - smoothstep(0.75, 1.0, px / AG_CAR_DECAL_YEAR_SIZE.x);
    let cell = ag_decal_f(AG_DECAL_YEAR0, AG_DECAL_CELL_ROW);
    let texels = (cell.z - cell.x) * AG_DECAL_ATLAS * 0.5 / (AG_CAR_DECAL_YEAR_RECT.z - AG_CAR_DECAL_YEAR_RECT.x);
    let lod = log2(max(px / plate.x * texels, 1.0));
    let snapshot = ag_decal_f(144u, AG_DECAL_CELL_ROW).x;
    let current = ag_decal_has(h, 40u, AG_CAR_DECAL_YEAR_SHARE);
    let year = snapshot - select(1.0, 0.0, current);
    let year_cell = AG_DECAL_YEAR0 + u32(clamp(year - AG_DECAL_YEAR0_YEAR, 0.0, f32(AG_DECAL_YEARS - 1u)));
    // last year's beneath, its edge showing past the new one's
    let stacked = current & ag_decal_has(h, 41u, AG_CAR_DECAL_STACK_KEEP) & (year_cell > AG_DECAL_YEAR0);
    let off = vec2<f32>(-AG_CAR_DECAL_STACK_OFFSET, -AG_CAR_DECAL_STACK_OFFSET) / plate;
    ag_decal_plate_one(c, r, uv, AG_CAR_DECAL_YEAR_RECT + vec4<f32>(off, off), max(year_cell, AG_DECAL_YEAR0 + 1u) - 1u, lod, 1.0 + ag_decal_draw(h, 42u), select(0.0, fade, stacked));
    ag_decal_plate_one(c, r, uv, AG_CAR_DECAL_YEAR_RECT, year_cell, lod, ag_decal_draw(h, 42u), fade);
    let month = AG_DECAL_MONTH0 + min(u32(ag_decal_draw(h, 44u) * 12.0), 11u);
    ag_decal_plate_one(c, r, uv, AG_CAR_DECAL_MONTH_RECT, month, lod, ag_decal_draw(h, 42u), select(0.0, fade, ag_decal_has(h, 43u, AG_CAR_DECAL_MONTH_SHARE)));
    return false;
}

// ---- the body's stickers and liveries (after `ag_car_prepare`, before the light)

// A car's (years since first sold, model year) for its stickers (5 years old in the
// evidence view). car_decals.rs fills the marker with CM3's state when its layer compiles.
fn ag_decal_car_state(a: AgAgent, h: f32, snapshot: f32) -> vec2<f32> {
    if (AG_DECAL_ALL) {
        return vec2<f32>(5.0, snapshot - 5.0);
    }
    // CAR_DECAL_STATE
    return ag_decal_state_drawn(h, snapshot);
}

fn ag_decal_state_drawn(h: f32, snapshot: f32) -> vec2<f32> {
    let age = ag_decal_age(ag_decal_draw(h, 0u));
    return vec2<f32>(age, snapshot - age);
}

// The year of a car's SF permit, and of its clean-air decals: one it was on the road.
fn ag_decal_permit_year(h: f32, model_year: f32) -> f32 {
    return max(2019.0 + floor(ag_decal_draw(h, 2u) * 4.0), ceil(model_year));
}

fn ag_decal_clean_year(h: f32, model_year: f32) -> f32 {
    return max(2022.0 + floor(ag_decal_draw(h, 9u) * 4.0), ceil(model_year));
}

// The parcel brand a van painted `color` belongs to: 0 none, 1 jungle sloth, 2 Whoops, 3 Fed Up
// (car/livery/parcel-brands: the paint picks it, and a share of the white vans).
fn ag_decal_brand(h: f32, color: u32) -> u32 {
    let c = vec3<f32>(f32(color & 255u), f32((color >> 8u) & 255u), f32((color >> 16u) & 255u)) / 255.0;
    let near = vec3<f32>(0.5 / 255.0);
    let sloth = all(abs(c - AG_CAR_DECAL_SLOTH_PAINT) < near);
    let whoops = all(abs(c - AG_CAR_DECAL_WHOOPS_PAINT) < near);
    let fedup = all(abs(c - AG_CAR_DECAL_FEDUP_PAINT) < near) & (select(ag_decal_draw(h, 15u), 0.0, AG_DECAL_ALL) < AG_CAR_DECAL_FEDUP_SHARE);
    return select(0u, 1u, sloth) + select(0u, 2u, whoops) + select(0u, 3u, fedup);
}

// What a car carries in slot `s`: the cell's step from the slot's first, and its years on
// the car. Recomputed from the hash per slot (no array indexed per pixel: compiled in, one
// costs the agents' pipelines whether it runs or not).
fn ag_decal_slot(h: f32, s: u32, snapshot: f32, age: f32, model_year: f32, brand: u32) -> vec2<f32> {
    if (s >= AG_DECAL_BRAND) {
        return vec2<f32>(f32(max(brand, 1u) - 1u), min(age, AG_CAR_DECAL_REWRAP));
    }
    if (s <= AG_DECAL_PERMIT_BUMPER) {
        let year = ag_decal_permit_year(h, model_year);
        return vec2<f32>(year - 2019.0, snapshot - year + 0.5);
    }
    if (s == AG_DECAL_TOLL) {
        return vec2<f32>(0.0, age * ag_decal_draw(h, 5u));
    }
    if (s == AG_DECAL_REMINDER) {
        return vec2<f32>(0.0, 0.4 * ag_decal_draw(h, 7u));
    }
    if (s < AG_DECAL_BUMPER) {
        let year = ag_decal_clean_year(h, model_year);
        return vec2<f32>(year - 2022.0, snapshot - year + 0.5);
    }
    if (s == AG_DECAL_BUMPER) {
        return vec2<f32>(f32(min(u32(ag_decal_draw(h, 11u) * 3.0), 2u)), age * ag_decal_draw(h, 12u));
    }
    if (s >= AG_DECAL_TRADE && s < AG_DECAL_DELIVERY) {
        return vec2<f32>(f32(min(u32(ag_decal_draw(h, 14u) * 2.0), 1u)), age);
    }
    // the taxi's and the delivery van's
    return vec2<f32>(0.0, age);
}

// The slots a car carries of those its body has (`have`) (their cells and years:
// `ag_decal_slot`).
fn ag_decal_pick(h: f32, have: u32, liveries: u32, dist: f32, snapshot: f32, age: f32, model_year: f32, brand: u32) -> u32 {
    // (selects, no branch: agents_draw.wgsl `ag_cp_settle`)
    let small = dist < AG_CAR_DECAL_CUT_NEAR;
    // an SF permit (virtual since 2022-04-01): a relic of a year the car was on the road
    let permit = small & ag_decal_has(h, 1u, AG_CAR_DECAL_PERMIT_SHARE) & (ag_decal_permit_year(h, model_year) <= 2022.0);
    let bumper = (!AG_DECAL_ALL & (ag_decal_draw(h, 3u) < AG_CAR_DECAL_PERMIT_BUMPER)) | ((have & (1u << AG_DECAL_PERMIT_WINDOW)) == 0u);
    var on = select(0u, 1u << select(AG_DECAL_PERMIT_WINDOW, AG_DECAL_PERMIT_BUMPER, bumper), permit);
    on |= select(0u, 1u << AG_DECAL_TOLL, small & ag_decal_has(h, 4u, AG_CAR_DECAL_TOLL_SHARE));
    on |= select(0u, 1u << AG_DECAL_REMINDER, small & ag_decal_has(h, 6u, AG_CAR_DECAL_REMINDER_SHARE));
    // clean-air decals: a plug-in car's set of four, of a year it was on the road (to 2025)
    on |= select(0u, 15u << AG_DECAL_CLEAN_AIR, small & ag_decal_has(h, 8u, AG_CAR_DECAL_PLUGIN_SHARE * AG_CAR_DECAL_CLEAN_AIR_SHARE) & (ag_decal_clean_year(h, model_year) <= 2025.0));
    // a bumper sticker where no permit took the bumper
    on |= select(0u, 1u << AG_DECAL_BUMPER, small & ag_decal_has(h, 10u, AG_CAR_DECAL_BUMPER_SHARE) & ((on & (1u << AG_DECAL_PERMIT_BUMPER)) == 0u));
    // liveries reach further
    on |= select(0u, 127u << AG_DECAL_TAXI, (liveries & AG_DECAL_IS_TAXI) != 0u);
    let u = select(ag_decal_draw(h, 13u), 0.0, AG_DECAL_ALL);
    let van = select(select(0u, 3u << AG_DECAL_DELIVERY, u < AG_CAR_DECAL_TRADE_SHARE + AG_CAR_DECAL_DELIVERY_SHARE), 3u << AG_DECAL_TRADE, u < AG_CAR_DECAL_TRADE_SHARE);
    on |= select(0u, select(van, 7u << AG_DECAL_BRAND, brand != 0u), (liveries & AG_DECAL_IS_VAN) != 0u);
    return on & have;
}

// The body's stickers on this fragment, blended into its surface before the light: the
// base colour by the art's coverage, the film's roughness, no clear coat over it; on glass
// the film opaque where it covers (the pane's thin-glass shading gives way to the film's).
// No discard: the depth pass and `ag_holes` are as they were.
fn ag_decal_surface(g: ptr<function, AgSurf>, k: ptr<function, AgCar>, in: AgOut, d: AgCarD, car: bool) {
    if (!car) {
        return;
    }
    let a = ag_agents[in.agent];
    let dist = distance(in.world, frame.cam_pos.xyz);
    if (dist > AG_CAR_DECAL_CUT_FAR) {
        return;
    }
    let base = ag_selected;
    let role = (base.flags >> AG_ROLE_SHIFT) & 15u;
    // (`--car-split`: a kind no material of this pipeline has compiles out, the panes' stickers
    // out of the opaque list and the panels' out of the glass list)
    let glass = ((ag_fam_role(AG_ROLE_GLASS) && role == AG_ROLE_GLASS) || (ag_fam_role(AG_ROLE_GLASS_TINT) && role == AG_ROLE_GLASS_TINT)) && (*k).glass;
    let paint = (AG_FAM_PAINT && (base.flags & AG_M_PAINT) != 0u) || (ag_fam_role(AG_ROLE_LIVERY) && role == AG_ROLE_LIVERY);
    let trim = ag_fam_role(AG_ROLE_TRIM) && role == AG_ROLE_TRIM;
    let other = ag_fam_role(0u) && role == 0u && !paint && !ag_fam_glass(base.flags);
    let kind = select(0u, AG_DECAL_ON_PAINT, paint) | select(0u, AG_DECAL_ON_TRIM, trim) | select(0u, AG_DECAL_ON_GLASS, glass) | select(0u, AG_DECAL_ON_OTHER, other);
    if (kind == 0u) {
        return;
    }
    let head = ag_decal_texel(0u, a.model + 1u);
    if (head.x == 0u) {
        return;
    }
    let hs = vec2<f32>(f32(a.color & 0xfffu), f32(a.model) + f32((a.color >> 12u) & 0xfffu) * 0.37);
    let h = st_hash(hs + vec2<f32>(11.7, 4.3)); // `ag_car_prepare`'s: the plate's too
    let snapshot = ag_decal_f(144u, AG_DECAL_CELL_ROW).x;
    let state = ag_decal_car_state(a, h, snapshot);
    let age = state.x;
    let model_year = state.y;
    let brand = ag_decal_brand(h, a.color);
    var live = ag_decal_pick(h, head.x, head.y, dist, snapshot, age, model_year, brand);
    let nb = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), (*g).n);
    let lum = dot((*g).s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let letter = ag_decal_linear(select(AG_CAR_DECAL_LETTER_LIGHT, AG_CAR_DECAL_LETTER_DARK, lum > 0.18));
    let far = 1.0 - smoothstep(0.8 * AG_CAR_DECAL_CUT_FAR, AG_CAR_DECAL_CUT_FAR, dist);
    let near = 1.0 - smoothstep(0.8 * AG_CAR_DECAL_CUT_NEAR, AG_CAR_DECAL_CUT_NEAR, dist);
    let digit_geo = ag_decal_f(144u, AG_DECAL_CELL_ROW);
    while (live != 0u) {
        let s = firstTrailingBit(live);
        live = live & (live - 1u);
        let t0 = ag_decal_texel(1u + 4u * s, a.model + 1u);
        let flags = t0.w;
        if ((flags & kind) == 0u) {
            continue;
        }
        let t1 = ag_decal_texel(2u + 4u * s, a.model + 1u);
        let t3 = ag_decal_f(4u + 4u * s, a.model + 1u);
        let slot = ag_decal_slot(h, s, snapshot, age, model_year, brand);
        let cell = t1.w + u32(slot.x);
        let digits = (flags >> AG_DECAL_DIGITS_SHIFT) & 15u;
        // the cell's art at its real size times the slot's scale; a number its digits' run
        let cell_size = ag_decal_f(64u + cell, AG_DECAL_CELL_ROW).xy * t3.w;
        var size = cell_size;
        if (digits != 0u) {
            size.x = f32(digits) * digit_geo.y * t3.w;
        }
        // how far off its plane the panel still carries it: more for a long livery
        let depth = max(AG_CAR_DECAL_DEPTH, AG_CAR_DECAL_DEPTH_SHARE * max(size.x, size.y));
        let rel = in.local - bitcast<vec3<f32>>(t0.xyz);
        if (dot(rel, rel) > dot(size, size) * 0.25 + depth * depth) {
            continue;
        }
        let n = t3.xyz;
        if (abs(dot(rel, n)) > depth) {
            continue;
        }
        let across = bitcast<vec3<f32>>(t1.xyz);
        let up = ag_decal_f(3u + 4u * s, a.model + 1u).xyz;
        var st = vec2<f32>(dot(rel, across) / size.x + 0.5, dot(rel, up) / size.y + 0.5);
        if (any(st < vec2<f32>(0.0)) || any(st > vec2<f32>(1.0))) {
            continue;
        }
        // art read from the cabin shows mirrored from outside
        if ((flags & AG_DECAL_INSIDE) != 0u) {
            st.x = 1.0 - st.x;
        }
        var cell_st = st;
        if (digits != 0u) {
            // a number: each place's digit from the car's draws, at the strip's pitch
            let place = min(u32(st.x * f32(digits)), digits - 1u);
            let value = min(u32(ag_decal_draw(h, 20u + place) * 10.0), 9u);
            let f = fract(st.x * f32(digits));
            cell_st.x = digit_geo.z + (f32(value) + f) * digit_geo.w;
        }
        let face = smoothstep(AG_CAR_DECAL_FACING, min(AG_CAR_DECAL_FACING + 0.15, 1.0), dot(nb, n));
        let reach = select(near, far, s >= AG_DECAL_TAXI); // (the liveries, tinted or not)
        let rect = ag_decal_f(cell, AG_DECAL_CELL_ROW);
        // (the atlas is on the GPU from its 2048 level: half its texels)
        var texels_per_m = (rect.z - rect.x) * AG_DECAL_ATLAS * 0.5 / cell_size.x;
        if ((flags & AG_DECAL_CONDENSED) != 0u) {
            // the stored across axis is longer than a unit vector by the condensing ratio
            texels_per_m = texels_per_m * length(across);
        }
        let lod = log2(max(d.px * texels_per_m, 1.0));
        let at = ag_decal_at(cell, cell_st);
        let alb = textureSampleLevel(ag_decal_albedo, kit_sampler, at, lod);
        let aux = textureSampleLevel(ag_decal_aux, kit_sampler, at, lod);
        let cover = alb.a * face * reach;
        if (cover <= 0.0) {
            continue;
        }
        var col = alb.rgb;
        if ((flags & AG_DECAL_TINT) != 0u) {
            col = col * letter;
        }
        let inside = (flags & AG_DECAL_INSIDE) != 0u;
        let exposure = select(select(1.0, AG_CAR_DECAL_FLAT_LIFE, (flags & AG_DECAL_FLAT) != 0u), AG_CAR_DECAL_GLASS_LIFE, inside);
        let look = ag_decal_aged(col, aux, slot.y, exposure);
        if (glass) {
            // the film opaque where it covers; inside the glass, seen through its tint
            // under the glass's own reflection
            let absorb = (*g).m.thin_absorption;
            (*g).m.flags = (*g).m.flags & ~(F_GLASS | F_THIN_GLASS | F_BLEND);
            (*k).glass = false;
            (*g).s.albedo = look.rgb * select(1.0, 1.0 - absorb, inside);
            (*g).s.rough = look.a;
            (*g).s.metal = 0.0;
            (*g).s.alpha = cover;
            if (!inside) {
                sky_coat = 0.0;
                (*k).far = 0u;
            }
            (*k).fx.z = 0.0;
            continue;
        }
        (*g).s.albedo = mix((*g).s.albedo, look.rgb, cover);
        (*g).s.rough = mix((*g).s.rough, look.a, cover);
        (*g).s.metal = mix((*g).s.metal, 0.0, cover);
        // no clear coat over the film, nor the paint's flake
        sky_coat = sky_coat * (1.0 - cover);
        (*k).fx.x = (*k).fx.x * (1.0 - cover);
    }
}

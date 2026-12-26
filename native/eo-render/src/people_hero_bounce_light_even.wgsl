// `--hero-bounce-even` (people_hero/bounce_light.rs): the cells' reading of
// people_hero_bounce_light_cells.wgsl, made even. Three differences, and no ray more:
//
// - A ray brings no more than a ray of the gather does (lumen/probe_trace.wgsl, the hit cache's
//   `lh_learn`): a small bright face met by one of 64 rays no longer whitens a person.
// - Each frame takes one of HB_TURNS sets of directions, in turn, and the person keeps the last
//   HB_TURNS frames' answers: 1024 fixed directions, the same frame for frame while nothing moves.
// - The answers follow the person, found again by where the feet were a frame ago, and what
//   is shown goes a quarter of the way to their mean a frame, so one ray's change is no step.
const HB_TURNS: u32 = 16u;
// a person's record: (feet, frames held), HB_TURNS turns of 3 heights of 6 directions, and
// the 18 as shown
const HB_SHOWN: u32 = 1u + HB_TURNS * 18u;
const HB_RECORD: u32 = HB_SHOWN + 18u;
// metres a person's feet may move in a frame and still be the same person
const HB_SAME: f32 = .5;

@group(2) @binding(3) var<storage, read> hb_was: array<vec4f>;
@group(2) @binding(4) var<storage, read_write> hb_now: array<vec4f>;

var<private> hb_turn: u32 = 0u;
// x: the person's record a frame ago (or 64: none), y: the frames it holds
var<workgroup> hb_found: vec2u;

// The nearest of a frame ago's people to these feet.
fn hb_find(feet: vec3f) -> vec2u {
    var found = vec2u(64u, 0u);
    var near = HB_SAME * HB_SAME;
    for (var s = 0u; s < 64u; s++) {
        let head = hb_was[s * HB_RECORD];
        let d = head.xyz - feet;
        let at = dot(d, d);
        if (head.w > 0. && at < near) {
            near = at;
            found = vec2u(s, u32(head.w));
        }
    }
    return found;
}

// Keep this frame's six answers of one height in the person's record, and give the mean of the
// turns it holds.
fn hb_keep(slot: u32, height: u32, feet: vec3f, found: vec2u) {
    let out_base = (slot * 3u + height) * 6u;
    let turn = found.y % HB_TURNS;
    let held = min(found.y + 1u, HB_TURNS);
    for (var a = 0u; a < 6u; a++) {
        var sum = vec3f(0.);
        for (var k = 0u; k < HB_TURNS; k++) {
            let at = 1u + (k * 3u + height) * 6u + a;
            var v = vec4f(0.);
            if (k == turn) {
                v = hb_out[out_base + a];
            } else if (found.x < 64u) {
                v = hb_was[found.x * HB_RECORD + at];
            }
            hb_now[slot * HB_RECORD + at] = v;
            // the turns held: this one and those just before it
            if ((turn + HB_TURNS - k) % HB_TURNS < held) { sum += v.rgb; }
        }
        var shown = sum / f32(held);
        let at = HB_SHOWN + height * 6u + a;
        if (found.x < 64u) { shown = mix(hb_was[found.x * HB_RECORD + at].rgb, shown, .25); }
        hb_now[slot * HB_RECORD + at] = vec4f(shown, 1.);
        hb_out[out_base + a] = vec4f(shown, 1.);
    }
    if (height == 0u) {
        // past two rounds the count drops by one round: the turn and "all held" stay
        let n = found.y + 1u;
        hb_now[slot * HB_RECORD] = vec4f(feet, f32(select(n, n - HB_TURNS, n >= 2u * HB_TURNS)));
    }
}

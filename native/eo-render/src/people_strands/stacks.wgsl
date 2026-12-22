// (`--strand-stacks`, stacks.rs) The recorded strand fragments put in draw order and blended.
//
// `strand_stack_fs` left the records in 64 lists, and a count per pixel. The counts become each
// pixel's range of slots, every record takes the slot of its rank in the ordered draw, and once
// the slots are shaded each pixel is blended over what the target held.
// stacks.rs puts the SK_ constants in front.

struct Size {
    width: u32,
    height: u32,
    // Instances of the ordered draw.
    sections: u32,
    // Records one list holds.
    list: u32,
};

@group(0) @binding(0) var<uniform> size: Size;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
// Pixel, place in the ordered draw.
@group(0) @binding(2) var<storage, read> tags: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> pixels: array<atomic<u32>>;
// First slot of each pixel; the last entry is the total.
@group(0) @binding(4) var<storage, read_write> bases: array<u32>;
// Sums of 256 pixels, then sums of 256 of those.
@group(0) @binding(5) var<storage, read_write> blocks: array<u32>;
// Place and record of each slot before ranking; then a pixel's first slot holds its colour.
@group(0) @binding(6) var<storage, read_write> placed: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> sorted: array<u32>;
@group(1) @binding(0) var<storage, read_write> args: array<u32>;
@group(1) @binding(1) var shaded: texture_2d<f32>;
@group(1) @binding(2) var before: texture_2d<f32>;
@group(1) @binding(3) var after: texture_storage_2d<rgba16float, write>;

var<workgroup> lanes: array<u32, 256>;
var<workgroup> sum: atomic<u32>;

fn area() -> u32 {
    return size.width * size.height;
}

fn groups_of_256(n: u32) -> u32 {
    return (n + 255u) / 256u;
}

// lanes[] becomes the sum of the lanes before each. All 256 lanes call it, after a barrier.
fn scan_lanes(lane: u32) {
    let own = lanes[lane];
    workgroupBarrier();
    for (var step = 1u; step < 256u; step *= 2u) {
        var add = 0u;
        if (lane >= step) {
            add = lanes[lane - step];
        }
        workgroupBarrier();
        lanes[lane] += add;
        workgroupBarrier();
    }
    lanes[lane] -= own;
}

@compute @workgroup_size(256)
fn sum_pixels(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    if (i < area()) {
        let n = atomicLoad(&pixels[i]);
        if (n > 0u) {
            atomicAdd(&sum, n);
        }
    }
    workgroupBarrier();
    if (lane == 0u) {
        blocks[group.x] = atomicLoad(&sum);
    }
}

@compute @workgroup_size(256)
fn sum_blocks(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    let n = groups_of_256(area());
    if (i < n) {
        atomicAdd(&sum, blocks[i]);
    }
    workgroupBarrier();
    if (lane == 0u) {
        blocks[n + group.x] = atomicLoad(&sum);
    }
}

@compute @workgroup_size(256)
fn scan_tops(@builtin(local_invocation_index) lane: u32) {
    let top = groups_of_256(area());
    let n = groups_of_256(top);
    var own = 0u;
    if (lane < n) {
        own = blocks[top + lane];
    }
    lanes[lane] = own;
    workgroupBarrier();
    scan_lanes(lane);
    if (lane < n) {
        blocks[top + lane] = lanes[lane];
    }
    if (lane == 255u) {
        bases[area()] = lanes[lane] + own;
    }
}

@compute @workgroup_size(256)
fn scan_blocks(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    let n = groups_of_256(area());
    lanes[lane] = 0u;
    if (i < n) {
        lanes[lane] = blocks[i];
    }
    workgroupBarrier();
    scan_lanes(lane);
    if (i < n) {
        blocks[i] = blocks[n + group.x] + lanes[lane];
    }
}

@compute @workgroup_size(256)
fn scan_pixels(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    lanes[lane] = 0u;
    if (i < area()) {
        lanes[lane] = atomicLoad(&pixels[i]);
    }
    workgroupBarrier();
    scan_lanes(lane);
    if (i < area()) {
        bases[i] = blocks[group.x] + lanes[lane];
    }
}

// The arguments of what follows. When a list overflowed, nothing but the ordered draw.
@compute @workgroup_size(1)
fn plan() {
    var total = 0u;
    var most = 0u;
    for (var list = 0u; list < SK_LISTS; list++) {
        let n = atomicLoad(&counts[list * SK_COUNTER_STRIDE]);
        total += n;
        most = max(most, n);
    }
    let fits = most <= size.list;
    let work = select(0u, total, fits);
    args[SK_PLACE] = select(0u, (most + 63u) / 64u, work > 0u);
    args[SK_PLACE + 1u] = SK_LISTS;
    args[SK_PLACE + 2u] = 1u;
    args[SK_RANK] = (work + 63u) / 64u;
    args[SK_RANK + 1u] = 1u;
    args[SK_RANK + 2u] = 1u;
    args[SK_TEXELS] = select(0u, 6u, work > 0u);
    args[SK_TEXELS + 1u] = 1u;
    args[SK_BLEND] = select(0u, (size.width + 7u) / 8u, work > 0u);
    args[SK_BLEND + 1u] = (size.height + 7u) / 8u;
    args[SK_BLEND + 2u] = 1u;
    args[SK_ORDERED] = 24u;
    args[SK_ORDERED + 1u] = select(size.sections, 0u, fits);
    args[SK_TOTAL] = work;
    args[SK_FOUND] = total;
}

// Each record to a slot of its pixel, in no order yet.
@compute @workgroup_size(64)
fn place(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = group.x * 64u + lane;
    if (n >= atomicLoad(&counts[group.y * SK_COUNTER_STRIDE])) {
        return;
    }
    let i = group.y * size.list + n;
    let tag = tags[i];
    let left = atomicSub(&pixels[tag.x], 1u);
    placed[bases[tag.x] + left - 1u] = vec2<u32>(tag.y, i);
}

// A triangle covers a pixel once, so the places of a pixel's records differ and count its rank.
@compute @workgroup_size(64)
fn rank(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= bases[area()]) {
        return;
    }
    let own = placed[id.x];
    let pixel = tags[own.y].x;
    let first = bases[pixel];
    let end = bases[pixel + 1u];
    var slot = first;
    for (var i = first; i < end; i++) {
        slot += select(0u, 1u, placed[i].x < own.x);
    }
    sorted[slot] = own.y;
}

// A float as the blend unit keeps it in a 16-bit float target: cut toward zero, not rounded.
fn cut(x: vec3<f32>) -> vec3<f32> {
    let normal = bitcast<vec3<f32>>(bitcast<vec3<u32>>(x) & vec3<u32>(0xffffe000u));
    let small = trunc(x * 16777216.0) / 16777216.0;
    return select(small, normal, abs(x) >= vec3<f32>(6.103515625e-5));
}

// One source-over blend into Rgba16Float as Apple's blend unit computes it, bit for bit.
fn over(source: vec4<f32>, below: vec3<f32>) -> vec3<f32> {
    return cut(fma(below, vec3<f32>(1.0 - source.a), source.rgb * source.a));
}

fn texel(slot: u32) -> vec4<f32> {
    return textureLoad(shaded, vec2<i32>(i32(slot % SK_WIDTH), i32(slot / SK_WIDTH)), 0);
}

@compute @workgroup_size(8, 8)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= size.width || id.y >= size.height) {
        return;
    }
    let pixel = id.y * size.width + id.x;
    let first = bases[pixel];
    let end = bases[pixel + 1u];
    if (first == end) {
        return;
    }
    let held = textureLoad(before, vec2<i32>(id.xy), 0);
    var color = held.rgb;
    // Four reads wait together; the blends follow one another.
    var slot = first;
    for (; slot + 4u <= end; slot += 4u) {
        let a = texel(slot);
        let b = texel(slot + 1u);
        let c = texel(slot + 2u);
        let d = texel(slot + 3u);
        color = over(d, over(c, over(b, over(a, color))));
    }
    for (; slot < end; slot++) {
        color = over(texel(slot), color);
    }
    // The focus distance in alpha stays.
    placed[first] = vec2<u32>(pack2x16float(color.rg), pack2x16float(vec2<f32>(color.b, held.a)));
}

@compute @workgroup_size(8, 8)
fn store(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= size.width || id.y >= size.height) {
        return;
    }
    let pixel = id.y * size.width + id.x;
    let first = bases[pixel];
    if (first == bases[pixel + 1u]) {
        return;
    }
    let v = placed[first];
    textureStore(after, vec2<i32>(id.xy), vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)));
}

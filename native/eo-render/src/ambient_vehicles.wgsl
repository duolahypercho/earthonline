// AgAgent comes from the current draw buffer. Each registered road
// vehicle uses its own measured opaque mesh bounds in model space.
// Model rows precede the packed surface bits in the same binding.
struct Body { a: vec4u, b: vec4u }
struct Window { start: vec2f, plane_min: vec2f }
@group(0) @binding(0) var<storage,read> actors: array<AgAgent>;
@group(0) @binding(1) var<storage,read> bodies: array<Body>;
@group(0) @binding(2) var<uniform> win: Window;
@group(0) @binding(3) var<storage,read_write> covered: array<atomic<u32>>;
@group(0) @binding(4) var plane: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;

fn rotate(q: vec4f, v: vec3f) -> vec3f {
    let t = 2. * cross(q.xyz,v);
    return v + q.w*t + cross(q.xyz,t);
}

// Four receiver heights and eight sky sectors. Union their coverage
// before projecting to visibility, including when two vehicles overlap.
const REACH = 4.;
// The broad phase has clipped [near,far] in world metres. Walk only that
// forward segment, including rays that start inside a vehicle's bounds.
// Tied crossings advance every participating axis. A segment can enter at
// most one cell plus GRID-1 additional cells per axis.
fn mesh_hit(first: u32, origin: vec3f, v: vec3f, half_size: vec3f,
            near: f32, far: f32, parallel: vec3<bool>) -> bool {
    let scale = vec3f(0.5 * f32(GRID)) / half_size;
    let entry = (origin + v*near + half_size) * scale;
    let dir = v * scale;
    let positive = dir >= vec3f(0.);
    let delta = select(vec3i(-1), vec3i(1), positive);
    let start = select(ceil(entry) - vec3f(1.), floor(entry), positive);
    var cell = vec3i(clamp(start, vec3f(0.), vec3f(f32(GRID-1u))));
    let inverse = 1. / select(dir, vec3f(1.), parallel);
    let boundary = vec3f(cell) + select(vec3f(0.), vec3f(1.), positive);
    var crossing = select(vec3f(near) + (boundary-entry)*inverse, vec3f(far), parallel);
    for (var i=0u; i<3u*GRID; i++) {
        let index = u32(cell.x) + GRID*(u32(cell.y) + GRID*u32(cell.z));
        let row = bodies[first + (index >> 8u)];
        let words = select(row.a, row.b, (index & 128u) != 0u);
        let word = words[(index >> 5u) & 3u];
        if ((word & (1u << (index & 31u))) != 0u) { return true; }
        let next = min(crossing.x, min(crossing.y, crossing.z));
        if (next >= far) { break; }
        let shift = crossing <= vec3f(next);
        cell += select(vec3i(0), delta, shift);
        if (any(cell < vec3i(0)) || any(cell >= vec3i(i32(GRID)))) { break; }
        crossing += select(vec3f(0.), abs(inverse), shift);
    }
    return false;
}

fn sectors(origin: vec3f, q: vec4f, half_size: vec3f, first: u32) -> u32 {
    var mask = 0u;
    for (var i=0u; i<8u; i++) {
        let a = (f32(i)+.5) * .7853981634;
        let v = rotate(q,vec3f(cos(a),1.,sin(a)) * .7071067812);
        let parallel = abs(v) < vec3f(1e-6);
        if (any(parallel & (abs(origin)>half_size))) { continue; }
        let inverse = 1. / select(v,vec3f(1.),parallel);
        let l = (-half_size-origin) * inverse;
        let h = (half_size-origin) * inverse;
        let lo = select(min(l,h),vec3f(0.),parallel);
        let hi = select(max(l,h),vec3f(REACH),parallel);
        let near = max(0.,max(lo.x,max(lo.y,lo.z)));
        let far = min(REACH,min(hi.x,min(hi.y,hi.z)));
        if (far > near && (first == 0u || mesh_hit(first,origin,v,half_size,near,far,parallel))) {
            mask |= 1u << i;
        }
    }
    return mask;
}

@compute @workgroup_size(64)
fn trace(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let a = actors[group.x];
    if (a.model >= bodies[0].a.w || !(a.scale > 0.)) { return; }
    let body = bodies[a.model];
    let extent = bitcast<vec3f>(body.b.xyz) * a.scale;
    if (any(extent <= vec3f(0.))) { return; }
    let center = a.pos + rotate(a.rot,bitcast<vec3f>(body.a.xyz) * a.scale);
    let span = length(extent) + REACH;
    let local = center.xz - win.start;
    if (any(local < vec2f(-span)) || any(local > vec2f(64.+span))) { return; }
    let lo = vec2u(clamp(floor(local-vec2f(span)),vec2f(0.),vec2f(64.)));
    let hi = vec2u(clamp(ceil(local+vec2f(span)),vec2f(0.),vec2f(64.)));
    let size = hi-lo;
    let inverse = vec4f(-a.rot.xyz,a.rot.w);
    let dim = vec2f(textureDimensions(plane));
    for (var j=lane; j<size.x*size.y; j+=64u) {
        let cell = lo+vec2u(j%size.x,j/size.x);
        let xz = win.start+vec2f(cell)+vec2f(.5);
        let uv = (xz-win.plane_min)/CELL;
        // The optional lower half of the plane contains survey differences.
        if (any(uv<vec2f(.5)) || any(uv>vec2f(dim.x-.5))) { continue; }
        let ground = textureSampleLevel(plane,samp,uv/dim,0.).z;
        var mask = 0u;
        for (var y=0u; y<4u; y++) {
            let p = vec3f(xz.x,ground+f32(y)+.5,xz.y);
            if (distance(p,center)>span) { continue; }
            let relative = rotate(inverse,p-center);
            mask |= sectors(relative,inverse,extent,body.b.w) << (8u*y);
        }
        if (mask != 0u) { atomicOr(&covered[cell.y*64u+cell.x],mask); }
    }
}

@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
    let mask = atomicLoad(&covered[id.x]);
    let bins = (vec4u(mask) >> vec4u(0u,8u,16u,24u)) & vec4u(255u);
    atomicStore(&covered[id.x],pack4x8snorm(vec4f(countOneBits(bins))*.125));
}

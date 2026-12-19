// The lamp prefix and optional plant pages are unchanged. The last
// word is the size of this admitted assembly, including the trailer.
struct PrFigVertex {
    surface: PrPageVertex,
    tangent: vec4f,
}

fn pr_fig_tag(w: f32) -> bool {
    let tag = bitcast<u32>(w) & 0xff000000u;
    return PR_FIG && (tag == 0x5c000000u || tag == 0x5d000000u);
}

fn pr_fig_start() -> u32 {
    let n = arrayLength(&pr_lamps);
    return n - pr_lamps[n - 1u];
}

// Only the repeated blade stream expands its indirect instance span.
// Undo that expansion before indexing the ordinary visible word table.
fn pr_fig_visible(ii: u32, w: f32) -> u32 {
    if (PR_FIG && (bitcast<u32>(w) & 0xff000000u) == 0x5d000000u) {
        return ii / pr_lamps[pr_fig_start() + 1u];
    }
    return ii;
}

fn pr_fig_vec(at: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(pr_lamps[at], pr_lamps[at + 1u], pr_lamps[at + 2u]));
}

fn pr_fig_rows(at: u32) -> mat4x3f {
    return transpose(mat3x4f(
        vec4f(pr_fig_vec(at), bitcast<f32>(pr_lamps[at + 3u])),
        vec4f(pr_fig_vec(at + 4u), bitcast<f32>(pr_lamps[at + 7u])),
        vec4f(pr_fig_vec(at + 8u), bitcast<f32>(pr_lamps[at + 11u]))));
}

// The cooker validates every index and every shared topology before the
// draw can be selected. Both snapshots use the same source IDs and rig.
fn pr_fig_vertex(input: PrPageVertex, ii: u32, previous: bool) -> PrFigVertex {
    let root = pr_fig_start();
    let key = bitcast<u32>(input.sway);
    let index = key & 0x00ffffffu;
    let pose = root + pr_lamps[root + 6u] + select(0u, 12u * pr_lamps[root + 5u], previous);
    var p = input.pos;
    var m: mat4x3f;
    var a: u32;
    var n: vec3f;
    if ((key & 0xff000000u) == 0x5c000000u) {
        let v = root + pr_lamps[root + 7u] + index * 13u;
        let joint = pr_lamps[v];
        m = pr_fig_rows(pose + 12u * joint);
        a = v + 1u;
        n = pr_fig_vec(a + 2u);
    } else {
        let width = pr_lamps[root];
        let group = ii % pr_lamps[root + 1u];
        let columns = pr_lamps[root + 2u];
        let id = group * width + index / columns;
        let proto = pr_lamps[root + pr_lamps[root + 11u] + id];
        let base = root + pr_lamps[root + 8u] + 15u * (proto * columns + index % columns);
        p = pr_fig_vec(base);
        n = pr_fig_vec(base + 3u);
        a = base + 6u;
        let local = pr_fig_rows(root + pr_lamps[root + 9u] + 12u * id);
        let joint = pr_lamps[root + pr_lamps[root + 10u] + id] & 0x00ffffffu;
        m = pr_fig_skin(pr_fig_rows(pose + 12u * joint), local);
    }
    let wood = (key & 0xff000000u) == 0x5c000000u;
    let rgb = a + select(2u, 5u, wood);
    let uv = bitcast<vec2f>(vec2u(pr_lamps[a], pr_lamps[a + 1u]));
    let color = pr_fig_vec(rgb);
    let t = pr_fig_vec(rgb + 3u);
    let sign_t = bitcast<f32>(pr_lamps[rgb + 6u]);
    // Orthogonal columns can carry different scales. A normal follows
    // the inverse transpose. A tangent follows the forward derivative.
    let inv = vec3f(1.) / vec3f(dot(m[0], m[0]), dot(m[1], m[1]), dot(m[2], m[2]));
    let basis = mat3x3f(m[0], m[1], m[2]);
    let normal = normalize(basis * (n * inv));
    let q = PrPageVertex(m * vec4f(p, 1.), vec4f(normal, 1.), uv, vec4f(color, 1.), input.material, 0.);
    return PrFigVertex(q, vec4f(normalize(basis * t), sign_t));
}

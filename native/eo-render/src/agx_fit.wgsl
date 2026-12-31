// Scene-linear Rec.709 to display-linear sRGB. Analytic fit to Blender 5.3's
// AgX Base sRGB (Look None). Inset before the log shaper, fit the neutral
// response over -10..+6.5 EV about 18% grey, undo the 2.4 display encoding,
// then restore chroma. No creative look or second highlight shoulder.
fn agx_linear(rgb: vec3f) -> vec3f {
    let inset = mat3x3f(
        vec3f(.557302, .118294, .094532),
        vec3f(.344853, .756902, .187597),
        vec3f(.097845, .124804, .717871));
    let outset = mat3x3f(
        vec3f(1.889731, -.228642, -.197845),
        vec3f(-.739178, 1.286297, -.253891),
        vec3f(-.150553, -.057655, 1.451736));
    let ev = log2(max(inset * rgb, vec3f(1e-8)) / .18);
    let t = clamp((ev + 1.75) / 8.25, vec3f(-1.), vec3f(1.));
    let u = t * t;
    let even = ((((1.504877 * u - 4.536430) * u + 5.332276) * u - 3.176278) * u + 1.100676) * u + .276704;
    let odd = ((((1.774948 * u - 5.153290) * u + 5.458359) * u - 2.341468) * u - .036502) * u + .799621;
    return saturate(outset * pow(saturate(even + t * odd), vec3f(2.4)));
}

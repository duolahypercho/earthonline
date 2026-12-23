//! What a surface shows must not depend on how its shader was compiled: the same shader is built with
//! its settings read from a uniform and, later, with them built in (`--settled-uniforms`).

/// The clear coat's sky takes no branch: Apple's compiler lost values kept since the shader's start
/// in the pixels that took it, black specks on every car. The branch-free form is the same sum.
#[test]
fn the_clear_coat_looks_up_its_sky_without_a_branch() {
    let light = crate::wgsl!("look_light.wgsl");
    assert_eq!(light.matches("coat_sky = lk_sky_sample_flat(rc);").count(), 1);
    assert_eq!(light.matches("coat_sky = lk_sky_sample(").count(), 0);
    let common = crate::wgsl!("look_common.wgsl");
    let body = |name: &str| {
        let at = common.find(&format!("fn {name}(d: vec3<f32>) -> vec3<f32> {{")).unwrap();
        &common[at..at + common[at..].find("\n}\n").unwrap()]
    };
    assert!(!body("lk_sky_sample_flat").contains("if "));
    for name in ["lk_sky_sample", "lk_sky_sample_flat"] {
        assert!(body(name).contains("lk_smooth(0.0, 0.0157074, -d.y)"), "{name}");
    }
}

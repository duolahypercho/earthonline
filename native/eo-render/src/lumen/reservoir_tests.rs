// Evaluate the native path reservoir against the live Lumen proposal
// distribution without adding a second diffuse writer to any play pass.
#[test]
fn lumen_reservoir_matches_isolated_energy_and_rejects_temporal_bias_gpu() {
    let scene = include_str!("../rt_scene.wgsl");
    let gather = include_str!("../rt_gi.wgsl");
    let path = include_str!("../rt_path_trace.wgsl");
    let mut src = String::from("const LK_PI: f32 = 3.141592653589793;\n");
    let record = &path[path.find("struct PtGiReservoir").unwrap()..];
    src.push_str(&record[..record.find("\n};").unwrap() + 3]);
    src.push('\n');
    for (shader, name) in [
        (scene, "rt_pcg"),
        (scene, "rt_basis"),
        (scene, "rt_cosine"),
        (gather, "rt_sample_guided"),
        (include_str!("../look_common.wgsl"), "lk_luma"),
        (path, "pt_gi_target_pdf"),
    ] {
        src.push_str(function(shader, name));
        src.push('\n');
    }
    src.push_str(HELPERS);
    // The production temporal merge with an explicit random variate.
    // Reprojection is identity for this stationary receiver.
    let reuse = function(path, "pt_gi_res_temporal");
    let start = reuse.find("let p_cur =").unwrap();
    let end = reuse.find("pt_gi_res_out[lin] = out;").unwrap();
    src.push_str(
        r#"
fn combine(cur:PtGiReservoir,prev:PtGiReservoir,n:vec3f,u:f32) -> PtGiReservoir {
    let world = vec3f(0.);
"#,
    );
    for line in reuse[start..end].lines() {
        if !line.trim_start().starts_with("let u =") {
            src.push_str(&line.replace("g.xyz", "n"));
            src.push('\n');
        }
    }
    src.push_str(
        r#"
    return out;
}
fn estimate(r:PtGiReservoir,n:vec3f)->f32 {
    return r.rad_w.x * r.rad_w.w * max(dot(r.pos_sky.xyz,n),0.) / LK_PI;
}
@group(0) @binding(0) var<storage,read_write> rows:array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u) {
    let n = vec3f(0.,0.,1.);
    var held:PtGiReservoir;
    var stats = vec4f(0.);
    var transition = vec4f(0.);
    for (var frame=0u; frame<=64u; frame++) {
        let base = rt_isolated_base(id.xy,frame);
        var mean = vec4f(0.);
        var fresh:PtGiReservoir;
        let scale = select(1.,.125,frame==64u);
        for (var i=0u; i<RT_ISOLATED_RAYS; i++) {
            let u = rt_isolated_stratum(base,i);
            let d = rt_sample_guided(n,vec4f(n,0.),u.xy,u.z);
            let incoming = scale * select(1.,5.,d.x > .5);
            mean += vec4f(incoming * d.w/LK_PI);
            let single = PtGiReservoir(vec4f(d.xyz,1.),vec4f(-d.xyz,1.),
                vec4f(vec3f(incoming),d.w / max(dot(n,d.xyz),1e-4)));
            fresh = combine(single,fresh,n,u.w);
        }
        let current = rt_isolated_mean(mean).x;
        held.n_m.w = min(held.n_m.w,16.);
        let reused = combine(fresh,held,n,base.w);
        if (frame==64u) {
            // A switched light invalidates a world sample immediately.
            transition = vec4f(current,estimate(fresh,n),estimate(reused,n),fresh.n_m.w);
        } else {
            held = reused;
            let answer = estimate(held,n);
            stats += vec4f(current,answer,current*current,answer*answer);
        }
    }
    rows[2u*id.x] = stats / 64.;
    rows[2u*id.x+1u] = transition;
}
"#,
    );
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 128, 1) else {
        return;
    };
    assert!(
        rows.iter()
            .all(|r| r.iter().all(|v| v.is_finite()) && r[7] == 8.)
    );
    let mean = |i: usize| rows.iter().map(|r| f64::from(r[i])).sum::<f64>() / rows.len() as f64;
    let expected = 1. + 4. * (0.5f64.acos() - 0.5 * 0.75f64.sqrt()) / std::f64::consts::PI;
    let vars = [mean(2) - mean(0).powi(2), mean(3) - mean(1).powi(2)];
    eprintln!(
        "8 rays, isolated {:.5}, reused {:.5}, variance {vars:?}, light switch {:.5} fresh {:.5} stale {:.5}",
        mean(0),
        mean(1),
        mean(4),
        mean(5),
        mean(6)
    );
    for i in 0..2 {
        assert!((mean(i) - expected).abs() < 0.04);
    }
    assert!(vars[0] > 0. && vars[1] >= 0. && vars[1] < vars[0]);
    assert!(
        (mean(4) - mean(5)).abs() < 0.005,
        "one estimate after reset"
    );
    assert!(
        mean(6) > mean(5) * 2.,
        "reusing the changed light must expose stale bias"
    );
}

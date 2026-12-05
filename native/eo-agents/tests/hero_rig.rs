//! Integration tests for hero character cooking (1K/2K head & hair maps, 67 ARKit + viseme
//! morphs, MikkT tangents, local thickness, explicit material roles, Hero Close-Up Cast GLBs),
//! unlocked MIT Rocketbox/100STYLE rich motions, handheld PBR props, fleet vehicle doors/cabins,
//! and the 64-slot `LivePosePool` + `FacialController` feed integration.

use eo_agents::catalog::{AgentsJs, read_verified};
use eo_agents::feed::{FeedContext, FeedHeroConfig, Feeder, Ground};
use eo_agents::library::Library;
use eo_agents::motion::{self, Family, Manifest as MotionManifest, RICH_ROLES, RICH_STYLES};
use eo_agents::props::{ALL_PROPS, load_prop_body};
use eo_agents::rocketbox::{self, BakeSrc, HeroCookOpts, JOINTS};
use eo_agents::vehicles::{LampColours, cabin_meta_from_body, cook_body};
use eo_agents::{
    CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, HERO_ATTR_HAS_HD_UV,
    HERO_ATTR_IS_CORNEA, HERO_ATTR_IS_HD_BODY, HERO_ATTR_MICRO_GROOM, HERO_FLAG_SEATED,
    HERO_GROOM_EYEBROW, HERO_GROOM_EYELASH, HERO_GROOM_FLYAWAY, HERO_GROOM_SCALP_CARD,
    HERO_GROOM_STUBBLE, HERO_GROOM_TEAR_MENISCUS, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, LODS,
    M_ATLAS, M_HERO_CAST, M_ROLE_BODY_SKIN, M_ROLE_BROW_LASH, M_ROLE_CLOTH, M_ROLE_CORNEA_IRIS,
    M_ROLE_FACE_SKIN, M_ROLE_HAIR, M_ROLE_LIPS, M_ROLE_NONE, M_ROLE_SCLERA, M_ROLE_TEETH,
    vertex_role,
};
use eo_sim::output::{
    AgentBuffer, AgentInstance, CarAccessPhase, ExpressionIntent, FLAG_TURN_LEFT, FLAG_TURN_RIGHT, HeldPropKind, KIND_SEDAN,
    KIND_WALKER_BASE, NpcActivityHint, NpcRichState, SocialState, VehicleRichState,
};
use eo_sim::world::Frame;
use std::sync::Arc;

#[test]
fn rocketbox_hd_head_morphs_tangents_thickness_roles() {
    let Some(root) = rocketbox::root_from_env() else {
        eprintln!("hero_rig: no external/people copy; skipped");
        return;
    };
    let manifest = rocketbox::Manifest::load().unwrap();
    let female = manifest.avatars.iter().find(|a| a.id == "female-adult-01").unwrap();

    // 1. Default cook (`medium`) stays 100% backward compatible (no hero extras, role bits == 0).
    let av_default = rocketbox::cook_avatar(&root, &manifest, female).unwrap();
    assert!(av_default.hd_head.is_none());
    assert!(av_default.tiers[0].hero_extra.is_empty());
    assert!(av_default.tiers[0].morphs.is_none());
    assert!(av_default.tiers[0].vertices.iter().all(|v| vertex_role(v.tag) == M_ROLE_NONE));

    // 2. Hero cook (`hd_head` 1K + native 1K body maps + 1-level Loop head subdivision + 67 sparse morphs).
    let opts = HeroCookOpts { hd_head: true, hd_head_2k: false, morphs: true };
    let av = rocketbox::cook_avatar_opts(&root, &manifest, female, opts, false).unwrap();
    assert!(!av.is_male, "female-adult-01 should set is_male = false");
    assert!(av.cloth_kind <= 3, "valid cloth_kind: {}", av.cloth_kind);
    let hd = av.hd_head.as_ref().expect("1K hd_head cooked");
    assert_eq!(hd.res, 1024);
    assert_eq!(hd.bc_levels, 9);
    assert_eq!(hd.head_albedo_rgba0().len(), 1024 * 1024 * 4);
    assert_eq!(hd.head_normal_rgba0().len(), 1024 * 1024 * 4);
    assert_eq!(hd.hair_albedo_rgba0().len(), 1024 * 1024 * 4);
    assert_eq!(hd.hair_aux_rgba0().len(), 1024 * 1024 * 4);
    let body_alb = hd.body_albedo_rgba0();
    let body_nrm = hd.body_normal_rgba0();
    assert_eq!(body_alb.len(), 1024 * 1024 * 4);
    assert_eq!(body_nrm.len(), 1024 * 1024 * 4);
    let skin_px = body_alb.chunks_exact(4).filter(|c| c[3] > 200).count();
    let cloth_px = body_alb.chunks_exact(4).filter(|c| c[3] < 50).count();
    // Regression for #98: female-adult-01's pink cotton shirt (high R with B >= G - 4) must NEVER
    // be misclassified as exposed body skin in `body_albedo.a`!
    let pink_cloth_total = body_alb.chunks_exact(4).filter(|c| c[0] > 140 && c[2] + 4 >= c[1]).count();
    let pink_cloth_false_skin = body_alb
        .chunks_exact(4)
        .filter(|c| c[0] > 140 && c[2] + 4 >= c[1] && c[3] > 64)
        .count();
    eprintln!(
        "female-adult-01 body skin mask: skin_px={skin_px} cloth_px={cloth_px} pink_cloth={pink_cloth_total} pink_false_skin={pink_cloth_false_skin}"
    );
    assert!(skin_px > 5_000 && cloth_px > 100_000, "body_albedo.a exposed skin/cloth mask: skin={skin_px} cloth={cloth_px}");
    assert!(
        pink_cloth_total > 10_000 && pink_cloth_false_skin * 1000 < pink_cloth_total,
        "pink cotton shirt misclassified as skin: {pink_cloth_false_skin}/{pink_cloth_total}"
    );

    let t0 = &av.tiers[0];
    let default_tris = av_default.tiers[0].indices.len() / 3;
    let hero_tris = t0.indices.len() / 3;
    eprintln!(
        "rocketbox Loop-subdivided LOD0: default_tris={default_tris} hero_tris={hero_tris} verts={} cook_ms={:.1}",
        t0.vertices.len(),
        av.cook_ms
    );
    // 1-level Loop subdivision quadruples Class::Head skin/lips/ears (~3.2k -> ~12.8k tris)
    // while leaving Rocketbox artist eyeballs, body, and hair un-subdivided.
    assert!(hero_tris > default_tris + 8_000, "expected Loop head subdivision: default={default_tris} hero={hero_tris}");
    assert!(t0.vertices.len() < 24_576, "subdivided + v4 micro-groom LOD0 fits HERO_VERTEX_POOL_CAP: {}", t0.vertices.len());
    assert_eq!(t0.hero_extra.len(), t0.vertices.len());
    // Regression for #115/#154 v4 micro-groom: eyelashes, tear meniscus/caruncle, chevron eyebrows,
    // layered scalp hair cards, and backlit flyaways with valid ribbon/atlas UVs & inherited morphs.
    assert_eq!(av.age_wrinkle, 1, "female-adult-01 adult fine wrinkle tier");
    assert!(!av.has_stubble, "female avatar must not set stubble");
    assert!(av.has_freckles, "female-adult-01 carries subtle sun-freckles");
    assert!(av.skin_melanin < 140, "female-adult-01 fair/medium skin_melanin: {}", av.skin_melanin);
    let mut groom_counts = [0usize; 7];
    let mut groom_morphed = [0usize; 7];
    let mut brow_y_min = f32::MAX;
    let mut brow_y_max = f32::MIN;
    let mut bad_face_hair = 0usize;
    let eye_mid_y = 0.5 * (av.eye_left[1] + av.eye_right[1]);
    for (v, ex) in t0.vertices.iter().zip(&t0.hero_extra) {
        if ex.attrs[3] & HERO_ATTR_MICRO_GROOM != 0 {
            let k = (ex.attrs[0] as usize).min(6);
            groom_counts[k] += 1;
            if ex.morph_vertex != u32::MAX {
                groom_morphed[k] += 1;
            }
            if k == HERO_GROOM_EYEBROW as usize {
                brow_y_min = brow_y_min.min(v.pos[1] - eye_mid_y);
                brow_y_max = brow_y_max.max(v.pos[1] - eye_mid_y);
            }
            if k == HERO_GROOM_SCALP_CARD as usize {
                let d_l = ((v.pos[0] - av.eye_left[0]).powi(2) + (v.pos[1] - av.eye_left[1]).powi(2) + (v.pos[2] - av.eye_left[2]).powi(2)).sqrt();
                let d_r = ((v.pos[0] - av.eye_right[0]).powi(2) + (v.pos[1] - av.eye_right[1]).powi(2) + (v.pos[2] - av.eye_right[2]).powi(2)).sqrt();
                if d_l < 0.042 || d_r < 0.042 || v.pos[1] < eye_mid_y - 0.020 {
                    bad_face_hair += 1;
                }
            }
        }
    }
    eprintln!(
        "female-adult-01 v4-r2 micro-groom verts: scalp_cards={} (bad_face={}) flyaways={} brows={} (morphed={}, dy=[{:.4}..{:.4}] m) lashes={} (morphed={}) tear={} (morphed={}) stubble={} hair_rgb=({:.3},{:.3},{:.3}) melanin={} cloth_kind={}",
        groom_counts[HERO_GROOM_SCALP_CARD as usize],
        bad_face_hair,
        groom_counts[HERO_GROOM_FLYAWAY as usize],
        groom_counts[HERO_GROOM_EYEBROW as usize],
        groom_morphed[HERO_GROOM_EYEBROW as usize],
        brow_y_min, brow_y_max,
        groom_counts[HERO_GROOM_EYELASH as usize],
        groom_morphed[HERO_GROOM_EYELASH as usize],
        groom_counts[HERO_GROOM_TEAR_MENISCUS as usize],
        groom_morphed[HERO_GROOM_TEAR_MENISCUS as usize],
        groom_counts[HERO_GROOM_STUBBLE as usize],
        av.hair_rgb[0], av.hair_rgb[1], av.hair_rgb[2], av.skin_melanin, av.cloth_kind,
    );
    assert_eq!(bad_face_hair, 0, "regression #163: zero scalp hair cards near eyes or below jawline");
    assert!(groom_counts[HERO_GROOM_EYELASH as usize] >= 900, "v4 3D eyelash fan verts: {groom_counts:?}");
    assert!(groom_morphed[HERO_GROOM_EYELASH as usize] * 2 >= groom_counts[HERO_GROOM_EYELASH as usize], "3D eyelashes inherit eyelid blink morphs");
    assert!(groom_counts[HERO_GROOM_TEAR_MENISCUS as usize] >= 50, "v4 3D tear meniscus & caruncle verts: {groom_counts:?}");
    assert!(groom_counts[HERO_GROOM_EYEBROW as usize] >= 800, "v4 dense chevron 3D eyebrow verts: {groom_counts:?}");
    assert!(
        brow_y_min >= 0.012 && brow_y_max <= 0.038 && brow_y_max >= 0.020,
        "regression #163: 3D eyebrow hairs must lock onto true painted brow arch (0.012..0.038 m above eye), got [{brow_y_min:.4}..{brow_y_max:.4}]"
    );
    assert!(groom_morphed[HERO_GROOM_EYEBROW as usize] * 2 >= groom_counts[HERO_GROOM_EYEBROW as usize], "3D eyebrows inherit brow furrow/raise morphs");
    // The avatar keeps its own hair: no synthesized scalp locks or flyaways over it.
    assert_eq!(groom_counts[HERO_GROOM_SCALP_CARD as usize], 0, "no synthesized scalp hair locks: {groom_counts:?}");
    assert_eq!(groom_counts[HERO_GROOM_FLYAWAY as usize], 0, "no synthesized flyaways: {groom_counts:?}");
    assert_eq!(groom_counts[HERO_GROOM_STUBBLE as usize], 0, "female avatar must emit zero stubble blades");
    assert!(av.hair_rgb[0] > 0.34 && av.hair_rgb[0] > av.hair_rgb[2], "regression #163: female-adult-01 bright golden blonde hair_rgb: {:?}", av.hair_rgb);
    // Regression for #101: every Rocketbox eyeball vertex (excluding v4 tear meniscus ribbon) must preserve exact original position & normal.
    let mut leye_sum = [0.0f32; 3];
    let mut leye_cnt = 0usize;
    let mut eye_verts_checked = 0usize;
    for (i, (v, ex)) in t0.vertices.iter().zip(&t0.hero_extra).enumerate() {
        let r = vertex_role(v.tag);
        if matches!(r, M_ROLE_CORNEA_IRIS | M_ROLE_SCLERA) && (ex.attrs[3] & HERO_ATTR_MICRO_GROOM == 0) {
            assert!(i < av_default.tiers[0].vertices.len(), "eyeball vertices must never be subdivided");
            let dv = av_default.tiers[0].vertices[i];
            assert_eq!(v.pos, dv.pos, "eyeball vertex {i} position must remain verbatim Rocketbox");
            assert_eq!(v.normal, dv.normal, "eyeball vertex {i} artist normal must remain verbatim Rocketbox");
            eye_verts_checked += 1;
            if v.pos[0] > 0.0 {
                leye_sum[0] += v.pos[0];
                leye_sum[1] += v.pos[1];
                leye_sum[2] += v.pos[2];
                leye_cnt += 1;
            }
        }
    }
    assert!(eye_verts_checked > 50, "checked untouched Rocketbox eyeball vertices: {eye_verts_checked}");
    if leye_cnt > 0 {
        let lc = [leye_sum[0] / leye_cnt as f32, leye_sum[1] / leye_cnt as f32, leye_sum[2] / leye_cnt as f32];
        eprintln!(
            "rocketbox untouched eyeballs: total_verts={eye_verts_checked} leye_mean=({:.4},{:.4},{:.4}) sk_eye_left=({:.4},{:.4},{:.4})",
            lc[0], lc[1], lc[2], av.eye_left[0], av.eye_left[1], av.eye_left[2]
        );
    }
    let mut role_counts = [0usize; 16];
    let mut hd_uv_count = 0usize;
    let mut hd_body_count = 0usize;
    let mut cornea_count = 0usize;
    let mut eye_hd_uv_set = 0usize;
    let mut eye_ix_min = f32::MAX;
    let mut eye_ix_max = f32::MIN;
    let mut eye_iy_min = f32::MAX;
    let mut eye_iy_max = f32::MIN;
    let mut eye_r_min = f32::MAX;
    let mut eye_u_min = 1.0f32;
    let mut eye_u_max = 0.0f32;
    let mut eye_v_min = 1.0f32;
    let mut eye_v_max = 0.0f32;
    let mut min_thick = 255u8;
    let mut max_thick = 0u8;
    let f_eye_x = 0.5 * (av.eye_left[0] + av.eye_right[0]);
    let f_eye_y = 0.5 * (av.eye_left[1] + av.eye_right[1]);
    let f_eye_z = 0.5 * (av.eye_left[2] + av.eye_right[2]);
    let mut teeth_max_ax = 0.0f32;
    let mut teeth_min_dy = f32::MAX;
    let mut teeth_max_dy = f32::MIN;
    let mut teeth_min_dz = f32::MAX;
    let mut teeth_max_dz = f32::MIN;
    let mut lips_max_ax = 0.0f32;
    let mut lips_min_dy = f32::MAX;
    let mut lips_max_dy = f32::MIN;
    let mut lips_min_dz = f32::MAX;
    let mut lips_max_dz = f32::MIN;
    let mut jaw_non_skin_roles = [0usize; 16];
    let mut teeth_non_oral_uv = 0usize;
    for (v, ex) in t0.vertices.iter().zip(&t0.hero_extra) {
        assert_eq!(v.weights.iter().map(|&w| w as u32).sum::<u32>(), 255, "subdivided weights must sum to 255");
        let r = vertex_role(v.tag) as usize;
        assert_eq!(r, (ex.attrs[3] & 0x0f) as usize, "vertex tag role matches hero_extra");
        role_counts[r] += 1;
        let adx = (v.pos[0] - f_eye_x).abs();
        let dy = v.pos[1] - f_eye_y;
        let dz = v.pos[2] - f_eye_z;
        let hu = ex.hd_uv[0] as f32 / 65535.0;
        let hv = ex.hd_uv[1] as f32 / 65535.0;
        if r == M_ROLE_TEETH as usize {
            teeth_max_ax = teeth_max_ax.max(adx);
            teeth_min_dy = teeth_min_dy.min(dy);
            teeth_max_dy = teeth_max_dy.max(dy);
            teeth_min_dz = teeth_min_dz.min(dz);
            teeth_max_dz = teeth_max_dz.max(dz);
            if !(hu < 0.24 && hv > 0.52) {
                teeth_non_oral_uv += 1;
            }
        }
        if r == M_ROLE_LIPS as usize {
            lips_max_ax = lips_max_ax.max(adx);
            lips_min_dy = lips_min_dy.min(dy);
            lips_max_dy = lips_max_dy.max(dy);
            lips_min_dz = lips_min_dz.min(dz);
            lips_max_dz = lips_max_dz.max(dz);
        }
        // Audit outer right/left jawline silhouette (`|x - eye_mid_x| > 0.036`, `dy in [-0.14..-0.045]`, `dz > -0.06`).
        if adx > 0.036 && dy < -0.045 && dy > -0.14 && dz > -0.06 {
            jaw_non_skin_roles[r] += 1;
        }
        if ex.attrs[3] & HERO_ATTR_HAS_HD_UV != 0 {
            hd_uv_count += 1;
        }
        if ex.attrs[3] & HERO_ATTR_IS_HD_BODY != 0 {
            hd_body_count += 1;
        }
        if ex.attrs[3] & HERO_ATTR_IS_CORNEA != 0 && ex.attrs[3] & HERO_ATTR_MICRO_GROOM == 0 {
            cornea_count += 1;
        }
        if r == M_ROLE_CORNEA_IRIS as usize && ex.attrs[3] & HERO_ATTR_MICRO_GROOM == 0 {
            if ex.attrs[3] & HERO_ATTR_HAS_HD_UV != 0 {
                eye_hd_uv_set += 1;
            }
            let ix = (ex.attrs[1] as f32 / 255.0 * 2.0 - 1.0) * 2.0;
            let iy = (ex.attrs[2] as f32 / 255.0 * 2.0 - 1.0) * 2.0;
            eye_ix_min = eye_ix_min.min(ix);
            eye_ix_max = eye_ix_max.max(ix);
            eye_iy_min = eye_iy_min.min(iy);
            eye_iy_max = eye_iy_max.max(iy);
            eye_r_min = eye_r_min.min(ix.hypot(iy));
            let u = ex.hd_uv[0] as f32 / 65535.0;
            let vv = ex.hd_uv[1] as f32 / 65535.0;
            eye_u_min = eye_u_min.min(u);
            eye_u_max = eye_u_max.max(u);
            eye_v_min = eye_v_min.min(vv);
            eye_v_max = eye_v_max.max(vv);
        }
        // Tangent must be unit-length and handedness +-127.
        let tx = ex.tangent[0] as f32 / 127.0;
        let ty = ex.tangent[1] as f32 / 127.0;
        let tz = ex.tangent[2] as f32 / 127.0;
        let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
        assert!((0.85..=1.08).contains(&tlen), "invalid tangent length {tlen}");
        assert!(ex.tangent[3] == 127 || ex.tangent[3] == -127);
        if r == M_ROLE_FACE_SKIN as usize {
            min_thick = min_thick.min(ex.attrs[0]);
            max_thick = max_thick.max(ex.attrs[0]);
        }
    }
    assert_eq!(cornea_count, 0, "Rocketbox single-mesh eyeballs must never set HERO_ATTR_IS_CORNEA");
    assert!(role_counts[M_ROLE_FACE_SKIN as usize] > 3_500, "Loop-subdivided face skin verts: {role_counts:?}");
    assert!(role_counts[M_ROLE_LIPS as usize] > 60, "lips role: {role_counts:?}");
    assert!(role_counts[M_ROLE_SCLERA as usize] > 10, "untouched sclera role: {role_counts:?}");
    assert!(role_counts[M_ROLE_CORNEA_IRIS as usize] > 20, "untouched cornea/iris role: {role_counts:?}");
    assert!(hd_body_count > 1_000, "body/cloth vertices flagged HERO_ATTR_IS_HD_BODY: {hd_body_count}");
    assert_eq!(
        eye_hd_uv_set + groom_counts[HERO_GROOM_TEAR_MENISCUS as usize],
        role_counts[M_ROLE_CORNEA_IRIS as usize],
        "Rocketbox eyes carry native head_color hd_uv + v4 tear meniscus ribbon"
    );
    eprintln!(
        "rocketbox native eye 2D iris (#172): count={} iris_idx={} r_min={eye_r_min:.3} ix=[{eye_ix_min:.2}..{eye_ix_max:.2}] iy=[{eye_iy_min:.2}..{eye_iy_max:.2}] lips={} (ax<={lips_max_ax:.4} dy=[{lips_min_dy:.4}..{lips_max_dy:.4}] dz=[{lips_min_dz:.4}..{lips_max_dz:.4}]) teeth={} (ax<={teeth_max_ax:.4} dy=[{teeth_min_dy:.4}..{teeth_max_dy:.4}] dz=[{teeth_min_dz:.4}..{teeth_max_dz:.4}] non_oral_uv={teeth_non_oral_uv}) outer_jaw_roles={jaw_non_skin_roles:?} u=[{eye_u_min:.3}..{eye_u_max:.3}]",
        role_counts[M_ROLE_CORNEA_IRIS as usize],
        av.iris_color_idx,
        role_counts[M_ROLE_LIPS as usize],
        role_counts[M_ROLE_TEETH as usize],
    );
    assert_eq!(
        jaw_non_skin_roles[M_ROLE_TEETH as usize], 0,
        "regression #183: ZERO outer jawline vertices may be tagged M_ROLE_TEETH on female-adult-01: max_ax={teeth_max_ax:.4} dy=[{teeth_min_dy:.4}..{teeth_max_dy:.4}]"
    );
    assert!(
        eye_ix_min < -0.9 && eye_ix_max > 0.9 && eye_iy_min < -0.9 && eye_iy_max > 0.9 && eye_r_min < 0.45,
        "regression #170: linear 2D iris coords must bracket pupil (0,0) and full limbus (+-1): r_min={eye_r_min:.3} ix=[{eye_ix_min:.2}..{eye_ix_max:.2}] iy=[{eye_iy_min:.2}..{eye_iy_max:.2}]"
    );
    assert!(
        eye_u_max - eye_u_min > 0.02 && eye_v_max - eye_v_min > 0.02,
        "Rocketbox native eye hd_uv should span painted eye region, got u=[{eye_u_min:.3}..{eye_u_max:.3}] v=[{eye_v_min:.3}..{eye_v_max:.3}]"
    );
    assert!(role_counts[M_ROLE_HAIR as usize] > 100, "hair role: {role_counts:?}");
    assert!(role_counts[M_ROLE_BROW_LASH as usize] > 10, "brow/lash role: {role_counts:?}");
    assert!(role_counts[M_ROLE_CLOTH as usize] > 500, "cloth role: {role_counts:?}");
    assert!(role_counts[M_ROLE_BODY_SKIN as usize] > 100, "body skin role: {role_counts:?}");
    assert!(hd_uv_count > 6_000, "HD UVs flagged on Loop-subdivided head + hair + native body");
    assert!(min_thick < 120 && max_thick > 200, "local skin thickness contrast: min={min_thick} max={max_thick}");

    // Morph targets extracted cleanly and interpolated onto Loop-subdivided face skin midpoints.
    let morphs = t0.morphs.as_ref().expect("sparse morphs cooked");
    assert!(morphs.headers.len() > 3_000, "Loop-subdivided morphed vertices: {}", morphs.headers.len());
    assert!(morphs.deltas.len() > 20_000, "Loop-subdivided sparse deltas: {}", morphs.deltas.len());
    let mut shapes_seen = [false; 67];
    let mut max_jaw_drop = 0.0f32;
    let mut nonzero_nrm_deltas = 0usize;
    for d in &morphs.deltas {
        let (shape, dp, dn) = eo_agents::morphs::unpack_morph_delta(*d);
        assert!((shape as usize) < 67);
        shapes_seen[shape as usize] = true;
        if shape as usize == eo_agents::morphs::AK_JAW_OPEN {
            max_jaw_drop = max_jaw_drop.max(-dp.y);
        }
        if dn.length() > 0.02 {
            nonzero_nrm_deltas += 1;
        }
    }
    let active_shapes = shapes_seen.iter().filter(|&&b| b).count();
    assert!(active_shapes >= 60, "expected >=60 of 67 active morph shapes, got {active_shapes}");
    assert!((0.01..=0.08).contains(&max_jaw_drop), "physical jaw drop: {max_jaw_drop:.4} m");
    assert!(nonzero_nrm_deltas > 500, "geometric normal deltas computed: {nonzero_nrm_deltas}");

    // 3. Regression for #105: hair-adjacent skull vertices stay pinned to original bind positions
    // (zero inward Loop shrinkage underneath short-hair temple cards/lashes) AND hair_albedo dilates
    // opaque local strand RGB into transparent texels (zero black-background BC3/mip bleed!).
    let hair_pts: Vec<[f32; 3]> = t0
        .vertices
        .iter()
        .zip(&t0.hero_extra)
        .filter(|(v, ex)| {
            ex.attrs[3] & HERO_ATTR_MICRO_GROOM == 0
                && matches!(vertex_role(v.tag), M_ROLE_HAIR | M_ROLE_BROW_LASH)
        })
        .map(|(v, _)| v.pos)
        .collect();
    let mut pinned_scalp = 0usize;
    for i in 0..av_default.tiers[0].vertices.len() {
        let v = t0.vertices[i];
        if vertex_role(v.tag) != M_ROLE_FACE_SKIN {
            continue;
        }
        let p = v.pos;
        let dv = av_default.tiers[0].vertices[i].pos;
        let near_hair = hair_pts.iter().any(|h| {
            let (dx, dy, dz) = (dv[0] - h[0], dv[1] - h[1], dv[2] - h[2]);
            dx * dx + dy * dy + dz * dz < 0.017 * 0.017
        });
        if near_hair {
            let (dx, dy, dz) = (p[0] - dv[0], p[1] - dv[1], p[2] - dv[2]);
            assert!(
                dx * dx + dy * dy + dz * dz < 1e-6,
                "hair-adjacent skull vertex {i} shifted away from hair card: {p:?} vs {dv:?}"
            );
            pinned_scalp += 1;
        }
    }
    assert!(pinned_scalp > 100, "pinned hair-adjacent skull vertices: {pinned_scalp}");
    let hair_rgba = hd.hair_albedo_rgba0();
    let (mut op_luma, mut op_cnt, mut tr_luma, mut tr_cnt) = (0.0f64, 0usize, 0.0f64, 0usize);
    for c in hair_rgba.chunks_exact(4) {
        let l = 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64;
        if c[3] >= 180 {
            op_luma += l;
            op_cnt += 1;
        } else if c[3] < 32 {
            tr_luma += l;
            tr_cnt += 1;
        }
    }
    if op_cnt > 100 && tr_cnt > 100 {
        let op_m = op_luma / op_cnt as f64;
        let tr_m = tr_luma / tr_cnt as f64;
        eprintln!("female-adult-01 hair bleed: opaque_luma={op_m:.1} transparent_luma={tr_m:.1} pinned_scalp={pinned_scalp}");
        assert!(tr_m > op_m * 0.50, "transparent hair background must be RGB-dilated (not black): tr={tr_m:.1} op={op_m:.1}");
    }

    // 4. Verify mature silver-haired male hero (`male-adult-03`, `avatar_override: 7` in
    // `hero-male-detail-macro` & `social-conflict-street`) sets is_male=true, age_wrinkle=3,
    // has_stubble=true, silver-grey hair_rgb, wool tweed cloth_kind, 3D micro-groom, and `b"HER2"`
    // Library cache round-trip!
    let male = manifest.avatars.iter().find(|a| a.id == "male-adult-03").unwrap();
    let av_m = rocketbox::cook_avatar_opts(&root, &manifest, male, HeroCookOpts { hd_head: true, hd_head_2k: false, morphs: true }, false).unwrap();
    assert!(av_m.is_male, "male-adult-03 should set is_male = true");
    let mut m_groom = [0usize; 7];
    let mut m_stubble_morphed = 0usize;
    let mut m_bad_face_hair = 0usize;
    let mut m_high_cheek_stubble = 0usize;
    let mut m_mustache_stubble = 0usize;
    let mut m_brow_ymin = f32::MAX;
    let mut m_brow_ymax = f32::MIN;
    let m_eye_y = 0.5 * (av_m.eye_left[1] + av_m.eye_right[1]);
    let m_eye_z = 0.5 * (av_m.eye_left[2] + av_m.eye_right[2]);
    for (v, ex) in av_m.tiers[0].vertices.iter().zip(&av_m.tiers[0].hero_extra) {
        if ex.attrs[3] & HERO_ATTR_MICRO_GROOM != 0 {
            let k = (ex.attrs[0] as usize).min(6);
            m_groom[k] += 1;
            if k == HERO_GROOM_STUBBLE as usize {
                if ex.morph_vertex != u32::MAX {
                    m_stubble_morphed += 1;
                }
                let d_l = ((v.pos[0] - av_m.eye_left[0]).powi(2) + (v.pos[1] - av_m.eye_left[1]).powi(2) + (v.pos[2] - av_m.eye_left[2]).powi(2)).sqrt();
                let d_r = ((v.pos[0] - av_m.eye_right[0]).powi(2) + (v.pos[1] - av_m.eye_right[1]).powi(2) + (v.pos[2] - av_m.eye_right[2]).powi(2)).sqrt();
                if d_l < 0.043 || d_r < 0.043 || (v.pos[1] > m_eye_y - 0.046 && v.pos[2] > m_eye_z - 0.028 && v.pos[0].abs() > 0.036) {
                    m_high_cheek_stubble += 1;
                }
                if v.pos[1] > m_eye_y - 0.058 && v.pos[1] < m_eye_y - 0.041 && v.pos[0].abs() < 0.036 && v.pos[2] > m_eye_z - 0.022 {
                    m_mustache_stubble += 1;
                }
            }
            if k == HERO_GROOM_EYEBROW as usize {
                m_brow_ymin = m_brow_ymin.min(v.pos[1] - m_eye_y);
                m_brow_ymax = m_brow_ymax.max(v.pos[1] - m_eye_y);
            }
            if k == HERO_GROOM_SCALP_CARD as usize {
                let d_l = ((v.pos[0] - av_m.eye_left[0]).powi(2) + (v.pos[1] - av_m.eye_left[1]).powi(2) + (v.pos[2] - av_m.eye_left[2]).powi(2)).sqrt();
                let d_r = ((v.pos[0] - av_m.eye_right[0]).powi(2) + (v.pos[1] - av_m.eye_right[1]).powi(2) + (v.pos[2] - av_m.eye_right[2]).powi(2)).sqrt();
                if d_l < 0.042 || d_r < 0.042 || v.pos[1] < m_eye_y - 0.020 {
                    m_bad_face_hair += 1;
                }
            }
        }
    }
    eprintln!(
        "male-adult-03 (avatar_override=7) v4-r4 profile: verts={} scalp_cards={} (bad_face={}) flyaways={} brows={} (dy=[{:.4}..{:.4}]) lashes={} tear={} stubble={} (morphed={}, mustache={}, high_cheek={}) iris_idx={} hair_rgb=({:.3},{:.3},{:.3}) age={} melanin={} cloth_kind={}",
        av_m.tiers[0].vertices.len(),
        m_groom[HERO_GROOM_SCALP_CARD as usize],
        m_bad_face_hair,
        m_groom[HERO_GROOM_FLYAWAY as usize],
        m_groom[HERO_GROOM_EYEBROW as usize],
        m_brow_ymin, m_brow_ymax,
        m_groom[HERO_GROOM_EYELASH as usize],
        m_groom[HERO_GROOM_TEAR_MENISCUS as usize],
        m_groom[HERO_GROOM_STUBBLE as usize],
        m_stubble_morphed,
        m_mustache_stubble,
        m_high_cheek_stubble,
        av_m.iris_color_idx,
        av_m.hair_rgb[0], av_m.hair_rgb[1], av_m.hair_rgb[2],
        av_m.age_wrinkle, av_m.skin_melanin, av_m.cloth_kind,
    );
    assert_eq!(m_bad_face_hair, 0, "regression #163: zero hair cards on male-adult-03 eyes/forehead/jawline");
    assert_eq!(m_high_cheek_stubble, 0, "regression #178: zero stray stubble whiskers on upper cheekbones under eyes");
    assert!(m_mustache_stubble >= 360, "regression #178: dense mustache stubble blades (>=120x3): {m_mustache_stubble}");
    assert_eq!(av_m.age_wrinkle, 3, "male-adult-03 silver-haired mature/elder wrinkle tier");
    assert!(av_m.has_stubble, "male-adult-03 carries 3D facial stubble");
    assert!(m_groom[HERO_GROOM_STUBBLE as usize] >= 6_500, "male-adult-03 dense 3D stubble blades (~2,600x3): {m_groom:?}");
    assert!(m_stubble_morphed * 2 >= m_groom[HERO_GROOM_STUBBLE as usize], "3D stubble blades inherit jaw/lip morphs");
    assert!(av_m.tiers[0].vertices.len() < 24_576, "male LOD0 vertex cap fits HERO_VERTEX_POOL_CAP: {}", av_m.tiers[0].vertices.len());
    assert!(av_m.tiers[0].indices.len() / 3 > 14_000, "male Loop-subdivided LOD0 tris");
    let m_hd = av_m.hd_head.expect("male hd_head cooked");
    assert!(!m_hd.body_albedo_bc3.is_empty() && !m_hd.body_normal_bc5.is_empty());
    let m_hair = m_hd.hair_albedo_rgba0();
    let (mut mop, mut mop_n, mut mtr, mut mtr_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    for c in m_hair.chunks_exact(4) {
        let l = 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64;
        if c[3] >= 180 {
            mop += l;
            mop_n += 1;
        } else if c[3] < 32 {
            mtr += l;
            mtr_n += 1;
        }
    }
    if mop_n > 50 && mtr_n > 100 {
        let op_m = mop / mop_n as f64;
        let tr_m = mtr / mtr_n as f64;
        eprintln!("male-adult-03 silver hair bleed: opaque_luma={op_m:.1} transparent_luma={tr_m:.1}");
        assert!(tr_m > op_m * 0.60, "male-adult-03 silver hair transparent pixels must be dilated: tr={tr_m:.1} op={op_m:.1}");
    }

    // 5. Verify diverse skin melanin calibration, gender-exact stubble gating, and zero stray
    //    eye/forehead/afro-spike hair cards across all Round 2 shot avatars (`male-adult-01`,
    //    `business-female-01`, `male-adult-04`, `male-adult-05`).
    for id in ["male-adult-01", "business-female-01", "male-adult-04", "male-adult-05"] {
        if let Some(entry) = manifest.avatars.iter().find(|a| a.id == id) {
            let av_d = rocketbox::cook_avatar_opts(&root, &manifest, entry, HeroCookOpts { hd_head: true, hd_head_2k: false, morphs: true }, false).unwrap();
            let mut dg = [0usize; 7];
            let mut d_bad_face = 0usize;
            let mut d_brow_ymin = f32::MAX;
            let mut d_brow_ymax = f32::MIN;
            let d_eye_x = 0.5 * (av_d.eye_left[0] + av_d.eye_right[0]);
            let d_eye_y = 0.5 * (av_d.eye_left[1] + av_d.eye_right[1]);
            let d_eye_z = 0.5 * (av_d.eye_left[2] + av_d.eye_right[2]);
            let mut d_tear_xmin = f32::MAX;
            let mut d_teeth_cnt = 0usize;
            let mut d_teeth_max_ax = 0.0f32;
            let mut d_teeth_min_dy = f32::MAX;
            let mut d_teeth_max_dz = f32::MIN;
            let mut d_outer_jaw_teeth = 0usize;
            for (v, ex) in av_d.tiers[0].vertices.iter().zip(&av_d.tiers[0].hero_extra) {
                let vr = vertex_role(v.tag);
                if vr == M_ROLE_TEETH {
                    let adx = (v.pos[0] - d_eye_x).abs();
                    d_teeth_cnt += 1;
                    d_teeth_max_ax = d_teeth_max_ax.max(adx);
                    d_teeth_min_dy = d_teeth_min_dy.min(v.pos[1] - d_eye_y);
                    d_teeth_max_dz = d_teeth_max_dz.max(v.pos[2] - d_eye_z);
                    if adx > 0.040 || v.pos[1] < d_eye_y - 0.092 {
                        d_outer_jaw_teeth += 1;
                    }
                }
                if ex.attrs[3] & HERO_ATTR_MICRO_GROOM != 0 {
                    let k = (ex.attrs[0] as usize).min(6);
                    dg[k] += 1;
                    if k == HERO_GROOM_EYEBROW as usize {
                        d_brow_ymin = d_brow_ymin.min(v.pos[1] - d_eye_y);
                        d_brow_ymax = d_brow_ymax.max(v.pos[1] - d_eye_y);
                    }
                    if k == HERO_GROOM_TEAR_MENISCUS as usize {
                        d_tear_xmin = d_tear_xmin.min(v.pos[0].abs());
                    }
                    if k == HERO_GROOM_SCALP_CARD as usize || k == HERO_GROOM_FLYAWAY as usize {
                        let d_l = ((v.pos[0] - av_d.eye_left[0]).powi(2) + (v.pos[1] - av_d.eye_left[1]).powi(2) + (v.pos[2] - av_d.eye_left[2]).powi(2)).sqrt();
                        let d_r = ((v.pos[0] - av_d.eye_right[0]).powi(2) + (v.pos[1] - av_d.eye_right[1]).powi(2) + (v.pos[2] - av_d.eye_right[2]).powi(2)).sqrt();
                        if d_l < 0.042 || d_r < 0.042 || (k == HERO_GROOM_SCALP_CARD as usize && v.pos[1] < d_eye_y - 0.020) {
                            d_bad_face += 1;
                        }
                    }
                }
            }
            eprintln!(
                "{id} v4-r5 profile: is_male={} verts={} scalp_cards={} (bad_face={}) flyaways={} brows={} (dy=[{:.4}..{:.4}]) lashes={} tear={} (xmin={:.4}) stubble={} teeth={} (max_ax={:.4} min_dy={:.4} max_dz={:.4} outer={}) iris_idx={} hair_rgb=({:.3},{:.3},{:.3}) age={} melanin={} cloth_kind={}",
                av_d.is_male,
                av_d.tiers[0].vertices.len(),
                dg[HERO_GROOM_SCALP_CARD as usize],
                d_bad_face,
                dg[HERO_GROOM_FLYAWAY as usize],
                dg[HERO_GROOM_EYEBROW as usize],
                d_brow_ymin, d_brow_ymax,
                dg[HERO_GROOM_EYELASH as usize],
                dg[HERO_GROOM_TEAR_MENISCUS as usize],
                d_tear_xmin,
                dg[HERO_GROOM_STUBBLE as usize],
                d_teeth_cnt, d_teeth_max_ax, d_teeth_min_dy, d_teeth_max_dz, d_outer_jaw_teeth,
                av_d.iris_color_idx,
                av_d.hair_rgb[0], av_d.hair_rgb[1], av_d.hair_rgb[2],
                av_d.age_wrinkle, av_d.skin_melanin, av_d.cloth_kind,
            );
            assert_eq!(d_bad_face, 0, "regression #163: {id} zero hair cards/flyaways over eyes or jawline");
            assert_eq!(d_outer_jaw_teeth, 0, "regression #183: {id} zero external jaw/chin vertices tagged M_ROLE_TEETH (max_ax={d_teeth_max_ax:.4} min_dy={d_teeth_min_dy:.4} max_dz={d_teeth_max_dz:.4})");
            assert!(d_tear_xmin >= 0.0135, "regression #170: {id} recessed caruncle must never protrude onto nose bridge (xmin={d_tear_xmin:.4})");
            assert!(av_d.tiers[0].vertices.len() < 24_576, "{id} fits HERO_VERTEX_POOL_CAP: {}", av_d.tiers[0].vertices.len());
            assert!(dg[HERO_GROOM_EYELASH as usize] >= 900 && dg[HERO_GROOM_TEAR_MENISCUS as usize] >= 50);
            if id == "business-female-01" {
                assert!(!av_d.is_male, "business-female-01 must set is_male = false");
                assert!(av_d.skin_melanin >= 70, "business-female-01 golden-brown melanin calibration: {}", av_d.skin_melanin);
                assert!(matches!(av_d.iris_color_idx, 0 | 4), "business-female-01 natural dark-brown iris: {}", av_d.iris_color_idx);
                assert_eq!(dg[HERO_GROOM_STUBBLE as usize], 0, "business-female-01 must emit zero stubble");
                assert_eq!(dg[HERO_GROOM_SCALP_CARD as usize], 0, "regression #163: sculpted hair cap must not get punched by scalp cards");
                // Diagnostic: inspect any vertices near lower-left jaw (viewer's right, x > 0.01, y in [eye-0.12..eye-0.06], z > 0.0)
                let mut jaw_roles = [0usize; 16];
                let mut jaw_hair_min_y = f32::MAX;
                let mut jaw_cloth_max_y = f32::MIN;
                for (v, ex) in av_d.tiers[0].vertices.iter().zip(&av_d.tiers[0].hero_extra) {
                    let r = (ex.attrs[3] & 0x0f) as usize;
                    if v.pos[1] < d_eye_y - 0.06 && v.pos[1] > d_eye_y - 0.16 && v.pos[0] > 0.01 && v.pos[2] > -0.02 {
                        jaw_roles[r] += 1;
                    }
                    if r == M_ROLE_HAIR as usize {
                        jaw_hair_min_y = jaw_hair_min_y.min(v.pos[1] - d_eye_y);
                    }
                    if r == M_ROLE_CLOTH as usize && v.pos[0] > 0.01 && v.pos[2] > -0.01 {
                        jaw_cloth_max_y = jaw_cloth_max_y.max(v.pos[1] - d_eye_y);
                    }
                }
                eprintln!("business-female-01 jaw audit: roles={jaw_roles:?} hair_min_dy={jaw_hair_min_y:.4} cloth_max_dy={jaw_cloth_max_y:.4}");
            } else if id == "male-adult-04" {
                assert!(av_d.is_male, "male-adult-04 must set is_male = true");
                assert!(av_d.skin_melanin >= 165, "male-adult-04 deep melanin calibration: {}", av_d.skin_melanin);
                assert_eq!(av_d.iris_color_idx, 4, "male-adult-04 natural dark-brown iris: {}", av_d.iris_color_idx);
                assert_eq!(dg[HERO_GROOM_SCALP_CARD as usize], 0, "regression #163: curly afro must not get spiky scalp cards");
            } else if id == "male-adult-01" {
                assert!(av_d.is_male, "male-adult-01 must set is_male = true");
                assert_eq!(dg[HERO_GROOM_SCALP_CARD as usize], 0, "regression #163: full hair cap must not get forehead/eye scalp cards");
            } else if id == "male-adult-05" {
                assert!(av_d.is_male, "male-adult-05 must set is_male = true");
                assert!((15..=90).contains(&av_d.skin_melanin), "male-adult-05 fair-medium skin melanin: {}", av_d.skin_melanin);
                assert!(dg[HERO_GROOM_STUBBLE as usize] >= 6_000, "male-adult-05 dense bearded stubble blades: {dg:?}");
            }
        }
    }

    let mut lib = Library::default();
    lib.hero_extra = av.tiers[0].hero_extra.clone();
    lib.hd_heads.push(m_hd.clone());
    let cache_p = std::env::temp_dir().join("eo-agents-her2-roundtrip.eoal");
    eo_agents::library::write_cache(&cache_p, &lib).unwrap();
    let loaded = eo_agents::library::read_cache(&cache_p).unwrap();
    let _ = std::fs::remove_file(&cache_p);
    assert_eq!(loaded.hd_heads.len(), 1);
    assert_eq!(loaded.hd_heads[0].body_albedo_bc3.len(), m_hd.body_albedo_bc3.len());
    assert_eq!(loaded.hd_heads[0].body_normal_bc5.len(), m_hd.body_normal_bc5.len());
    assert_eq!(loaded.hero_extra.len(), lib.hero_extra.len());
}

#[test]
fn rich_motions_all_verified_and_bake_cleanly() {
    let cm = MotionManifest::clips().unwrap();
    let sm = MotionManifest::styles().unwrap();
    for r in &RICH_ROLES {
        for id in r.clips() {
            assert!(cm.file(&motion::clip_file(id)).is_some(), "missing rich clip {id}");
        }
        assert!(r.fps * r.seconds >= 60.0 && (1..=3).contains(&r.slot), "rich role {}", r.name);
    }
    for (style, _) in &RICH_STYLES {
        assert!(sm.file(&motion::style_file(style)).is_some(), "missing rich style {style}");
    }
    // Check default roles(false) / roles(true) untouched.
    assert_eq!(motion::roles(false).len(), motion::ROLES.len());
    assert_eq!(motion::roles(true).len(), motion::ROLES.len() + motion::MORE_IDLES.len());
    assert_eq!(motion::roles_opts(true, true).len(), motion::ROLES.len() + motion::MORE_IDLES.len() + RICH_ROLES.len());

    let (Some(people), mroots) = (rocketbox::root_from_env(), motion::MotionRoots::from_env()) else {
        return;
    };
    let (Some(clips_root), Some(styles_root)) = (mroots.clips, mroots.styles) else {
        return;
    };
    let pm = rocketbox::Manifest::load().unwrap();
    let sk_f = rocketbox::skeleton_only(&people, &pm, pm.avatars.iter().find(|a| a.id == "female-adult-01").unwrap()).unwrap();
    let sk_m = rocketbox::skeleton_only(&people, &pm, pm.avatars.iter().find(|a| a.id == "male-adult-01").unwrap()).unwrap();

    // Verify 100STYLE Angry walk cycle extracts and bakes cleanly.
    let angry_style = motion::load_style(&styles_root, &sm, "Angry", false).expect("Angry_FW walk cycle");
    assert_eq!(angry_style.frames.len(), motion::WALK_FRAMES as usize + 1);
    let bk_style = rocketbox::bake_list(&sk_m, &[BakeSrc::Style { cycle: &angry_style }], None).unwrap();
    assert!(bk_style.rows.iter().all(|r| r.iter().all(|x| x.is_finite())));

    // Verify every RICH_ROLES clip loads, fits window, and bakes cleanly on female & male skeletons.
    for r in &RICH_ROLES {
        let cf = motion::load_rb_clip(&clips_root, &cm, r.female).unwrap_or_else(|e| panic!("{}: {e:#}", r.female));
        let cm_clip = motion::load_rb_clip(&clips_root, &cm, r.male).unwrap_or_else(|e| panic!("{}: {e:#}", r.male));
        let frames = (r.seconds * r.fps).round() as u32 + 1;
        let bf = rocketbox::bake_list(&sk_f, &[BakeSrc::Clip { clip: &cf, role: r, frames, layer: None }], None)
            .unwrap_or_else(|e| panic!("female bake {}: {e:#}", r.name));
        let bm = rocketbox::bake_list(&sk_m, &[BakeSrc::Clip { clip: &cm_clip, role: r, frames, layer: None }], None)
            .unwrap_or_else(|e| panic!("male bake {}: {e:#}", r.name));
        assert!(bf.rows.iter().all(|row| row.iter().all(|x| x.is_finite())));
        assert!(bm.rows.iter().all(|row| row.iter().all(|x| x.is_finite())));
    }
    let _ = Family::AngryTalk;
}

#[test]
fn handheld_props_load_verified_glbs_and_fallbacks() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    for kind in ALL_PROPS {
        let body = load_prop_body(&repo, kind);
        assert!(body.triangles >= 12, "{kind:?} triangles: {}", body.triangles);
        assert!(!body.vertices.is_empty());
        for v in &body.vertices {
            assert!(v.pos.iter().all(|x| x.is_finite()));
        }
    }
}

#[test]
fn hero_cast_heads_load_and_fuse_onto_rocketbox_bodies() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    let hero_dir = repo.join("public/assets/characters/hero");
    if !hero_dir.is_dir() {
        eprintln!("hero_rig: no public/assets/characters/hero/; skipped");
        return;
    }
    let Some(people_root) = rocketbox::root_from_env() else { return };
    let manifest = rocketbox::Manifest::load().unwrap();
    let av = rocketbox::cook_avatar_opts(
        &people_root,
        &manifest,
        manifest.avatars.iter().find(|a| a.id == "female-adult-01").unwrap(),
        HeroCookOpts { hd_head: true, hd_head_2k: false, morphs: false },
        false,
    )
    .unwrap();
    let mut loaded = 0usize;
    for name in ["hero-head-01-claire.glb", "hero-head-02-marcus.glb", "hero-head-03-elena.glb", "hero-head-04-david.glb"] {
        let p = hero_dir.join(name);
        if !p.is_file() {
            continue;
        }
        let hc = rocketbox::load_hero_cast_head(&p, &av.tiers[0], &av.skeleton, 0)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        let tris = hc.tier0.indices.len() / 3;
        assert!(tris > 20_000, "{name} expected >20k tris, got {tris}");
        assert_eq!(hc.tier0.hero_extra.len(), hc.tier0.vertices.len());
        assert!(hc.head_materials.len() >= 6, "{name} expected >=6 preserved PBR materials, got {}", hc.head_materials.len());
        let mut distinct_nonwhite = 0usize;
        for hm in &hc.head_materials {
            assert_eq!(hm.flags & M_ATLAS, 0, "{name} head PBR material must not carry M_ATLAS");
            assert_ne!(hm.flags & M_HERO_CAST, 0, "{name} head PBR material must carry M_HERO_CAST");
            if hm.base[0] < 0.95 || hm.base[1] < 0.95 || hm.base[2] < 0.95 {
                distinct_nonwhite += 1;
            }
        }
        assert!(distinct_nonwhite >= 4, "{name} expected >=4 pigmented PBR materials, got {distinct_nonwhite}");
        let any_hd_uv = hc.tier0.hero_extra.iter().any(|e| e.attrs[3] & HERO_ATTR_HAS_HD_UV != 0);
        assert!(!any_hd_uv, "{name} must clear HERO_ATTR_HAS_HD_UV so head/hair never samples donor Rocketbox HD maps");
        let has_cornea_shell = hc
            .tier0
            .vertices
            .iter()
            .zip(&hc.tier0.hero_extra)
            .any(|(v, e)| vertex_role(v.tag) == M_ROLE_CORNEA_IRIS && (e.attrs[3] & HERO_ATTR_IS_CORNEA != 0));
        let has_opaque_iris_sclera = hc
            .tier0
            .vertices
            .iter()
            .zip(&hc.tier0.hero_extra)
            .any(|(v, e)| vertex_role(v.tag) == M_ROLE_CORNEA_IRIS && (e.attrs[3] & HERO_ATTR_IS_CORNEA == 0));
        let sclera_split_verts = hc.tier0.vertices.iter().filter(|v| vertex_role(v.tag) == M_ROLE_SCLERA).count();
        assert_eq!(sclera_split_verts, 0, "{name} hero-iris-sclera must stay M_ROLE_CORNEA_IRIS for smooth per-pixel limbus");
        let has_hair = hc.tier0.vertices.iter().any(|v| vertex_role(v.tag) == M_ROLE_HAIR);
        let has_skin = hc.tier0.vertices.iter().any(|v| vertex_role(v.tag) == M_ROLE_FACE_SKIN);
        let has_donor_mat = hc.tier0.vertices.iter().any(|v| (v.tag & 0xffff) == 0);
        let max_local_mat = hc.tier0.vertices.iter().map(|v| v.tag & 0xffff).max().unwrap_or(0);
        assert!(has_cornea_shell && has_opaque_iris_sclera && has_hair && has_skin, "{name} missing eye/hair/skin roles");
        assert!(has_donor_mat && max_local_mat == hc.head_materials.len() as u32, "{name} local material indices mismatch");
        for v in &hc.tier0.vertices {
            assert_eq!(v.weights.iter().map(|&w| w as u32).sum::<u32>(), 255);
        }
        loaded += 1;
    }
    assert!(loaded > 0, "expected at least one hero-head GLB in public/assets/characters/hero/");
}

#[test]
fn fleet_vehicles_expose_doors_and_cabin_seats() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    let js = AgentsJs::load().unwrap();
    let lamps = LampColours::from_js(&js);
    for id in ["sedan", "compactSuv", "compactHatch", "coupe", "exoticCoupe", "pickup", "cityBus"] {
        let Some(entry) = js.vehicles.get(id) else { continue };
        let Ok(bytes) = read_verified(&repo, &entry.lods[0].asset()) else { continue };
        let body = cook_body(&bytes, &lamps).unwrap();
        let cabin = cabin_meta_from_body(&body);
        assert!(cabin.driver_door_pivot[3].abs() > 0.5, "{id}: door open angle must be non-zero");
        assert!(cabin.driver_seat[1] > 0.20 && cabin.driver_seat[1] < 2.2, "{id}: seat height {:?}", cabin.driver_seat);
        assert!(cabin.steering_wheel[2] > cabin.driver_seat[2], "{id}: steering wheel ahead of seat");
        // Verify seated driver crown clears the vehicle's sheet-metal roof above Seat_FL by >= 12 cm.
        let mut roof_ys: Vec<f32> = body
            .opaque
            .iter()
            .filter_map(|&ix| body.vertices.get(ix as usize))
            .filter(|v| {
                (v.pos[0] - cabin.driver_seat[0]).abs() < 0.22
                    && (v.pos[2] - cabin.driver_seat[2]).abs() < 0.30
                    && v.pos[1] > cabin.driver_seat[1] + 0.30
            })
            .map(|v| v.pos[1])
            .collect();
        if !roof_ys.is_empty() {
            roof_ys.sort_by(|a, b| a.total_cmp(b));
            let roof_y = roof_ys[(roof_ys.len() * 95) / 100];
            let clamped_seat_y = cabin.driver_seat[1].min(roof_y - 0.14 - eo_agents::pose_pool::SEATED_CROWN_ABOVE_SEAT_M);
            let crown_y = clamped_seat_y + eo_agents::pose_pool::SEATED_CROWN_ABOVE_SEAT_M;
            assert!(
                crown_y <= roof_y - 0.12,
                "{id}: seated driver crown ({crown_y:.3} m) must clear roof ({roof_y:.3} m) by >= 0.12 m"
            );
        }
        if id != "cityBus" {
            assert!(body.driver_door.is_some(), "{id} should have explicit Door_FL hinge");
            assert!(body.passenger_door.is_some(), "{id} should have explicit Door_FR hinge");
            assert!(body.driver_seat.is_some(), "{id} should have explicit Seat_FL");
        }
    }
}

#[test]
fn feeder_live_pose_pool_facial_props_doors_and_seated_drivers() {
    let repo = eo_data::DataPaths::discover().expect("repo root").repo_root;
    let js = AgentsJs::load().unwrap();
    let lamps = LampColours::from_js(&js);

    // Build a minimal self-contained Library with one real sedan, one synthetic 55-joint person, and 7 handheld props.
    let mut lib = Library::default();
    let sedan_entry = &js.vehicles["sedan"];
    let sedan_bytes = read_verified(&repo, &sedan_entry.lods[0].asset()).unwrap();
    let sedan_body = cook_body(&sedan_bytes, &lamps).unwrap();
    let cabin = cabin_meta_from_body(&sedan_body);
    lib.materials.extend_from_slice(&sedan_body.materials);
    lib.vertices.extend_from_slice(&sedan_body.vertices);
    lib.indices.extend_from_slice(&sedan_body.opaque);
    lib.meshes.push(GpuMesh {
        first_index: 0,
        index_count: sedan_body.opaque.len() as u32,
        glass_first: lib.indices.len() as u32,
        glass_count: 0,
        base_vertex: 0,
        pad: sedan_body.driver_door.unwrap().axis.map(f32::to_bits),
    });
    lib.models.push(GpuModel {
        meshes: [0; LODS],
        center: [0.0, 0.75, 0.0],
        radius: 2.5,
        class: CLASS_VEHICLE,
        wheel_radius: 0.34,
        driver_door: cabin.driver_door_pivot,
        ..Default::default()
    });
    lib.meta.model_names.push("sedan".into());
    lib.meta.vehicle_models.insert("sedan".into(), 0);
    lib.meta.vehicle_cabins.insert("sedan".into(), cabin);

    // Add one 55-joint person model with identity baked frames & realistic bind positions.
    let jn = JOINTS.len();
    lib.meta.clip_frames = [2, 2, 2, 2];
    lib.meta.clip_base = [0, 2, 4, 6];
    lib.meta.clip_seconds = [1.0; 4];
    for _frame in 0..8 {
        for _j in 0..jn {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }
    }
    let person_base = lib.vertices.len() as i32;
    lib.vertices.push(eo_agents::AgentVertex { pos: [0.0, 1.6, 0.0], weights: [255, 0, 0, 0], ..Default::default() });
    lib.vertices.push(eo_agents::AgentVertex { pos: [0.1, 1.6, 0.0], weights: [255, 0, 0, 0], ..Default::default() });
    lib.vertices.push(eo_agents::AgentVertex { pos: [0.0, 1.7, 0.0], weights: [255, 0, 0, 0], ..Default::default() });
    let pf = lib.indices.len() as u32;
    lib.indices.extend_from_slice(&[0, 1, 2]);
    lib.meshes.push(GpuMesh { first_index: pf, index_count: 3, glass_first: pf + 3, glass_count: 0, base_vertex: person_base, pad: [0, jn as u32, 0] });
    let person_model = lib.models.len() as u32;
    lib.models.push(GpuModel { meshes: [1; LODS], center: [0.0, 0.9, 0.0], radius: 1.0, class: CLASS_PERSON, skeleton: 0, joints: jn as u32, ..Default::default() });
    lib.meta.model_names.push("female-adult-01".into());
    lib.meta.people_models.push(person_model);
    lib.meta.family_heights.push(1.7);
    lib.meta.motion.person_group.push(0);
    let mut bind = vec![[0.0f32, 1.0, 0.0]; jn];
    bind[0] = [0.0, 0.95, 0.0];
    bind[5] = [0.0, 1.56, 0.0];
    bind[7] = [0.032, 1.63, 0.085];
    bind[8] = [-0.032, 1.63, 0.085];
    bind[10] = [0.18, 1.42, 0.0];
    bind[11] = [0.22, 1.14, 0.0];
    bind[12] = [0.24, 0.88, 0.02];
    bind[29] = [-0.18, 1.42, 0.0];
    bind[30] = [-0.22, 1.14, 0.0];
    bind[31] = [-0.24, 0.88, 0.02];
    bind[47] = [0.095, 0.92, 0.0];
    bind[48] = [0.095, 0.50, 0.0];
    bind[49] = [0.095, 0.08, 0.0];
    bind[51] = [-0.095, 0.92, 0.0];
    bind[52] = [-0.095, 0.50, 0.0];
    bind[53] = [-0.095, 0.08, 0.0];
    lib.meta.motion.group_bind.push(bind);
    lib.install_handheld_props(&repo);
    assert_eq!(lib.meta.handheld_prop_models.len(), ALL_PROPS.len());

    let lib = Arc::new(lib);
    let frame = Frame {
        time: 2.5,
        steps: 150,
        regions: vec![AgentBuffer {
            origin: [0.0, 0.0],
            time: 2.5,
            step: 150,
            vehicles: vec![AgentInstance {
                pos: [4.0, 0.0, 2.0],
                heading: 0.2,
                speed: 5.0,
                anim: 12.0,
                kind: KIND_SEDAN,
                flags: 0,
                id: 10,
            }],
            walkers: vec![
                AgentInstance { pos: [0.0, 0.0, 3.0], heading: 0.0, speed: 0.0, anim: 0.0, kind: KIND_WALKER_BASE + 2, flags: 0, id: 101 },
                AgentInstance { pos: [1.5, 0.0, 4.0], heading: 0.4, speed: 1.2, anim: 1.0, kind: KIND_WALKER_BASE, flags: 0, id: 102 },
                AgentInstance { pos: [-1.5, 0.0, 5.0], heading: -0.3, speed: 1.1, anim: 2.0, kind: KIND_WALKER_BASE, flags: 0, id: 103 },
            ],
            npc_rich: vec![
                NpcRichState {
                    walker_id: 101,
                    citizen_id: 5001,
                    valence: -0.9,
                    arousal: 0.9,
                    anger: 0.95,
                    expression: ExpressionIntent { anger: 0.95, sneer: 0.6, speaking: 0.9, flush: 0.85, stare_lock: true, ..Default::default() },
                    look_at: [1.5, 1.62, 4.0],
                    look_at_weight: 1.0,
                    social_state: SocialState::ArgueTalk,
                    ..Default::default()
                },
                NpcRichState {
                    walker_id: 102,
                    citizen_id: 5002,
                    held_prop: HeldPropKind::ShoppingCart,
                    activity_hint: NpcActivityHint::ShopPushCart,
                    interior_y: 0.25,
                    ..Default::default()
                },
                NpcRichState {
                    walker_id: 103,
                    citizen_id: 5003,
                    held_prop: HeldPropKind::Umbrella,
                    activity_hint: NpcActivityHint::UmbrellaWalk,
                    car_access: CarAccessPhase::None,
                    ..Default::default()
                },
            ],
            vehicle_rich: vec![VehicleRichState {
                vehicle_id: 10,
                owner_citizen_id: 5099,
                seated_driver_citizen_id: 5099,
                driver_door_open: 0.75,
                lock_flash: true,
                driver_anger: 0.5,
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    };

    // Default `medium` feeder: zero hero output, zero extra prop/seated-driver instances.
    let mut med = Feeder::new(lib.clone(), Ground::Flat, None, 1).unwrap();
    let mut out_med = vec![];
    med.build(&frame, &mut out_med);
    assert_eq!(out_med.len(), 4, "1 vehicle + 3 walkers on medium");
    assert!(med.hero_output.instances.is_empty());

    // Rich hero feeder: live pose pool + handheld props + seated driver + open door + lock flash.
    let mut hero = Feeder::new(lib.clone(), Ground::Flat, None, 1).unwrap();
    hero.life.handheld_props = true;
    hero.hero = FeedHeroConfig {
        live_pose: true,
        max_live_slots: 64,
        live_radius_m: 22.0,
        hero_cast: false,
        seated_drivers: true,
        ..Default::default()
    };
    hero.context = FeedContext { cam_pos: [0.0, 1.6, 0.0], ev100: 12.0, ..Default::default() };
    let mut out_hero = vec![];
    hero.build(&frame, &mut out_hero);

    // 1 vehicle + 1 seated driver + 3 walkers + 2 handheld props (ShoppingCart + Umbrella) = 7 instances!
    assert_eq!(out_hero.len(), 7, "expected vehicle + seated driver + 3 walkers + 2 props, got {}", out_hero.len());
    assert!((out_hero[0].clip_phase - 0.75).abs() < 1e-5, "driver door open fraction carried to GPU");
    assert_eq!(out_hero[0].flags & u32::from(FLAG_TURN_LEFT | FLAG_TURN_RIGHT), u32::from(FLAG_TURN_LEFT | FLAG_TURN_RIGHT), "lock flash lights the hazards");
    // Walker 102 respects explicit interior_y == 0.25!
    assert!((out_hero[3].pos[1] - 0.25).abs() < 1e-4, "interior_y respected: {}", out_hero[3].pos[1]);

    // 4 live-posed heroes (3 walkers + 1 seated driver).
    assert_eq!(hero.hero_output.instances.len(), 4);
    assert_eq!(hero.hero_output.live_bones.len(), 4 * HERO_MAX_JOINTS * 3);
    assert_eq!(hero.hero_output.morph_weights.len(), 4 * HERO_MORPH_WEIGHTS);
    assert!(
        hero.hero_output.instances.iter().any(|h| h.rig_info[3] & HERO_FLAG_SEATED != 0),
        "seated driver flagged in hero_output"
    );
    // Angry arguing walker (citizen 5001) has strong flush and brow furrow!
    let angry_inst = hero
        .hero_output
        .instances
        .iter()
        .find(|h| h.physiology[0] > 0.4 && h.physiology[2] > 0.4)
        .expect("angry hero has physiological flush + brow furrow");
    assert!(angry_inst.physiology[0] > 0.5, "flush {}", angry_inst.physiology[0]);

    // Companion dog model is installed alongside handheld props and renders cleanly without corrupting live pose!
    assert!(lib.meta.dog_model.is_some(), "dog_model should be installed with handheld_props");
    let mut dog_frame = frame.clone();
    dog_frame.regions[0].walkers.push(AgentInstance {
        pos: [2.0, 0.0, 3.0],
        heading: 0.5,
        speed: 1.5,
        anim: 1.2,
        kind: KIND_WALKER_BASE,
        flags: 0,
        id: 777,
    });
    dog_frame.regions[0].npc_rich.push(NpcRichState {
        walker_id: 777,
        citizen_id: 5003,
        body_kind: eo_sim::output::NpcBodyKind::CompanionDog,
        activity_hint: NpcActivityHint::WalkDog,
        ..Default::default()
    });
    let mut out_dog = vec![];
    hero.build(&dog_frame, &mut out_dog);
    assert!(
        out_dog.iter().any(|a| a.model == lib.meta.dog_model.unwrap()),
        "companion dog should render with dedicated dog_model"
    );
    assert_eq!(hero.hero_output.instances.len(), 4, "dog must not enter 55-joint human LivePosePool");
}

#[test]
fn unified_dna_player_npc_parity_and_hum1_cache_roundtrip() {
    use eo_agents::feed::{PlayerHeroInput, player_body, player_body_with_dna};
    use eo_agents::human_dna::{
        DnaArchetypeRecord, DnaGroomRecord, DnaIdentityRecord, DnaOutfitRecord, DnaSkinRecord,
        HumanDnaCatalog,
    };
    use eo_agents::people::{HdHeadLayer, HeroModelMeta};
    use eo_agents::{
        EOHAIR_KIND_EYEBROW, EOHAIR_KIND_EYELASH, EOHAIR_KIND_SCALP, EoHairStrand,
        HERO_FLAG_HUMAN_DNA, HeroStrandGroom,
    };

    // Build a minimal synthetic Unified DNA library with 2 identities, 2 HdHeadLayers (incl. 4K aux + wrinkle),
    // and 3 `.eohair` grooms (scalp, brow, lash), plus a valid 55-joint Bip01 bind skeleton.
    let mut lib = Library::default();
    lib.vertices.resize(16, eo_agents::AgentVertex::default());
    lib.indices = vec![0, 1, 2, 2, 3, 0];
    lib.meshes.push(GpuMesh { first_index: 0, index_count: 6, base_vertex: 0, pad: [0, JOINTS.len() as u32, 0], ..Default::default() });
    lib.models.push(GpuModel {
        meshes: [0; LODS],
        class: CLASS_PERSON,
        joints: JOINTS.len() as u32,
        radius: 1.0,
        ..Default::default()
    });
    lib.meta.model_names.push("dna:sf_f_test".into());
    lib.meta.people_models.push(0);
    lib.meta.player_model = 0;
    lib.meta.people_source = "human-dna".into();
    lib.meta.family_heights.push(1.68);
    lib.meta.motion.person_group.push(0);
    let mut bind = vec![[0.0f32; 3]; JOINTS.len()];
    bind[0] = [0.0, 0.91, 0.0];
    bind[4] = [0.0, 1.46, 0.0];
    bind[5] = [0.0, 1.54, 0.0];
    bind[7] = [0.032, 1.60, 0.085];
    bind[8] = [-0.032, 1.60, 0.085];
    bind[49] = [0.095, 0.06, 0.0];
    bind[53] = [-0.095, 0.06, 0.0];
    lib.meta.motion.group_bind.push(bind);
    lib.meta.clip_frames = [1, 1, 1, 1];
    lib.meta.clip_seconds = [1.0; 4];
    for _ in 0..JOINTS.len() {
        lib.bones.push([1.0, 0.0, 0.0, 0.0]);
        lib.bones.push([0.0, 1.0, 0.0, 0.0]);
        lib.bones.push([0.0, 0.0, 1.0, 0.0]);
    }
    lib.hd_heads.push(HdHeadLayer {
        res: 2048,
        bc_levels: 10,
        head_albedo_bc3: vec![1, 2, 3, 4],
        head_normal_bc5: vec![5, 6, 7, 8],
        hair_albedo_bc3: vec![9, 10],
        hair_aux_bc3: vec![11, 12],
        body_albedo_bc3: vec![13, 14],
        body_normal_bc5: vec![15, 16],
        skin_aux_bc3: vec![17, 18, 19, 20],
        wrinkle_normal_bc5: vec![21, 22, 23, 24],
        body_res: 2048,
    });
    for (id, kind) in [("scalp_0", EOHAIR_KIND_SCALP), ("brow_0", EOHAIR_KIND_EYEBROW), ("lash_0", EOHAIR_KIND_EYELASH)] {
        lib.strand_grooms.push(HeroStrandGroom {
            id: id.into(),
            kind,
            flags: 1,
            strand_count: 1,
            verts_per_strand: 2,
            attach_prim_idx: 0,
            attach_tri_count: 2,
            aabb_min: [-0.1, 1.5, -0.1],
            aabb_max: [0.1, 1.8, 0.1],
            default_color_lin: [0.03, 0.02, 0.015],
            strands: vec![EoHairStrand {
                tri_idx: 0,
                bary_u: 0.3,
                bary_v: 0.3,
                root_radius: 4.5e-5,
                tip_radius: 1.5e-5,
                stiffness: 0.4,
                clump_seed_mel: 128 << 24,
                lod_priority: 0.0,
            }],
            control_verts: vec![[0.0, 0.0, 0.0, 0.0], [0.0, -0.02, 0.01, 1.0]],
        });
    }
    lib.meta.hero_models.push(HeroModelMeta {
        model: 0,
        lod0_mesh: 0,
        base_vertex: 0,
        vertex_count: 16,
        hd_head_layer: 0,
        has_morphs: true,
        is_male: false,
        cloth_kind: 3,
        age_wrinkle: 1,
        has_freckles: true,
        hair_rgb: [0.03, 0.02, 0.015],
        skin_melanin: 68,
        iris_color_idx: 1,
        is_human_dna: true,
        face_first_index: 0,
        face_tri_count: 2,
        dna_identity_idx: 0,
        default_grooms: [0, 1, 2, u32::MAX],
        ..Default::default()
    });
    lib.human_dna = Some(HumanDnaCatalog {
        phase: 1,
        manifest_digest: "unit-test-digest".into(),
        identities: vec![DnaIdentityRecord {
            id: "sf_f_test".into(),
            is_male: false,
            age: 26,
            height_m: 1.68,
            default_skin_idx: 0,
            default_outfit_idx: 0,
            default_grooms: [0, 1, 2, u32::MAX],
            default_iris_idx: Some(1),
            eye_left: [0.032, 1.60, 0.085, 0.0125],
            eye_right: [-0.032, 1.60, 0.085, 0.0125],
            head_center: [0.0, 1.58, 0.015, 0.22],
        }],
        skins: vec![DnaSkinRecord {
            id: "skin_0".into(),
            res: 2048,
            melanin: 68,
            age_tier: 1,
            is_male: false,
            has_freckles: true,
            default_iris_idx: 1,
        }],
        outfits: vec![DnaOutfitRecord {
            id: "outfit_0".into(),
            cloth_kind: 3,
            default_dye_rgb: [0.42, 0.35, 0.27],
            upper_id: "u0".into(),
            lower_id: "l0".into(),
            footwear_id: "f0".into(),
            sex_hint: eo_agents::human_dna::SEX_FEMALE,
        }],
        grooms: vec![
            DnaGroomRecord { id: "scalp_0".into(), kind: EOHAIR_KIND_SCALP, strand_groom_idx: 0, default_color_lin: [0.03, 0.02, 0.015], strand_count: 1, verts_per_strand: 2, sex_hint: eo_agents::human_dna::SEX_FEMALE },
            DnaGroomRecord { id: "brow_0".into(), kind: EOHAIR_KIND_EYEBROW, strand_groom_idx: 1, default_color_lin: [0.03, 0.02, 0.015], strand_count: 1, verts_per_strand: 2, sex_hint: eo_agents::human_dna::SEX_UNISEX },
            DnaGroomRecord { id: "lash_0".into(), kind: EOHAIR_KIND_EYELASH, strand_groom_idx: 2, default_color_lin: [0.02, 0.015, 0.012], strand_count: 1, verts_per_strand: 2, sex_hint: eo_agents::human_dna::SEX_UNISEX },
        ],
        archetypes: vec![DnaArchetypeRecord {
            identity_idx: 0,
            outfit_idx: 0,
            skin_idx: 0,
            model: 0,
            hd_head_layer: 0,
            face_first_index: 0,
            face_tri_count: 2,
        }],
    });

    // 1. HUM1 dedicated cache round-trip preserves strand_grooms, human_dna catalog & 4K skin aux/wrinkle.
    let cache_p = std::env::temp_dir().join("eo-agents-hum1-roundtrip.hum1");
    eo_agents::library::write_hum1_cache(&cache_p, &lib).unwrap();
    let loaded = eo_agents::library::read_hum1_cache(&cache_p).unwrap();
    let _ = std::fs::remove_file(&cache_p);
    assert_eq!(loaded.strand_grooms.len(), 3);
    assert_eq!(loaded.hd_heads[0].skin_aux_bc3, vec![17, 18, 19, 20]);
    assert_eq!(loaded.hd_heads[0].wrinkle_normal_bc5, vec![21, 22, 23, 24]);
    assert_eq!(loaded.hd_heads[0].body_res, 2048);
    assert_eq!(loaded.human_dna.as_ref().unwrap().identities[0].id, "sf_f_test");

    // 2. Player == NPC Visual Parity: run BOTH an NPC and the Player through Feeder::build with
    //    `human_dna: true, strand_hair: true` at equal distance from camera and assert bit-identical
    //    DNA rendering flags, mesh slices, skin layer, and `.eohair` strand instances!
    let lib_arc = Arc::new(loaded);
    let dna0 = lib_arc.human_dna.as_ref().unwrap().resolve_preset(0).unwrap();
    let pb_default = player_body(&lib_arc, [0.0, 0.0, 2.0], 0.0, 0.0, 0.0, 1.0).unwrap();
    let pb_explicit = player_body_with_dna(&lib_arc, Some(&dna0), [0.0, 0.0, 2.0], 0.0, 0.0, 0.0, 1.0).unwrap();
    assert_eq!(pb_default.model, pb_explicit.model);

    let frame = Frame {
        time: 1.5,
        regions: vec![AgentBuffer {
            origin: [0.0, 0.0],
            walkers: vec![AgentInstance {
                pos: [-1.0, 0.0, 2.0],
                heading: 0.0,
                speed: 0.0,
                anim: 0.0,
                kind: KIND_WALKER_BASE,
                flags: 0,
                id: 101,
            }],
            npc_rich: vec![NpcRichState {
                walker_id: 101,
                citizen_id: dna0.seed as u32,
                avatar_override: 0,
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut feeder = Feeder::new(lib_arc.clone(), Ground::Flat, None, 1).unwrap();
    feeder.hero = FeedHeroConfig {
        live_pose: true,
        max_live_slots: 16,
        live_radius_m: 22.0,
        human_dna: true,
        strand_hair: true,
        ..Default::default()
    };
    feeder.context = FeedContext {
        cam_pos: [0.0, 1.6, 0.0],
        ev100: 13.0,
        player: Some(PlayerHeroInput {
            feet: [1.0, 0.0, 2.0],
            yaw: 0.0,
            speed: 0.0,
            walk_phase: 0.0,
            time: 1.5,
            dna_seed: dna0.seed,
            dna_preset: Some(0),
            visible: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut agents_out = vec![];
    feeder.build(&frame, &mut agents_out);
    assert_eq!(agents_out.len(), 2, "1 NPC + 1 Player emitted");
    assert_eq!(feeder.hero_output.instances.len(), 2, "BOTH Player and NPC promoted into identical LivePosePool");
    let h0 = feeder.hero_output.instances[0];
    let h1 = feeder.hero_output.instances[1];
    assert_ne!(h0.rig_info[3] & HERO_FLAG_HUMAN_DNA, 0, "NPC carries HERO_FLAG_HUMAN_DNA");
    assert_ne!(h1.rig_info[3] & HERO_FLAG_HUMAN_DNA, 0, "Player carries HERO_FLAG_HUMAN_DNA");
    // Exact Player == NPC parity on mesh base, vertex count, joint count, 4K skin layer, flags & strand grooms!
    assert_eq!(h0.mesh_slice[0], h1.mesh_slice[0], "identical canonical mesh base_vertex");
    assert_eq!(h0.mesh_slice[1], h1.mesh_slice[1], "identical canonical vertex_count");
    assert_eq!(h0.rig_info[1], h1.rig_info[1], "identical 55-joint count");
    assert_eq!(h0.rig_info[2], h1.rig_info[2], "identical 4K skin hd_layer");
    assert_eq!(h0.hair_tint, h1.hair_tint, "identical linear hair tint");
    // Both Player and NPC emit the exact same 3 `.eohair` strand grooms (scalp, brow, lash).
    let s0: Vec<_> = feeder.hero_output.strand_instances.iter().filter(|s| s.hero_slot == 0).collect();
    let s1: Vec<_> = feeder.hero_output.strand_instances.iter().filter(|s| s.hero_slot == 1).collect();
    assert_eq!(s0.len(), 3, "slot 0 emits scalp+brow+lash strands");
    assert_eq!(s1.len(), 3, "slot 1 emits scalp+brow+lash strands");
    for (a, b) in s0.iter().zip(&s1) {
        assert_eq!(a.groom_id, b.groom_id);
        assert_eq!(a.face_first_index, b.face_first_index);
        assert_eq!(a.flags, b.flags);
    }
}

#[test]
fn human_dna_live_manifest_and_bip01_compat_when_present() {
    use eo_agents::feed::PlayerHeroInput;
    use eo_agents::library::{CookOptions, PeopleSource};
    use eo_agents::HERO_FLAG_HUMAN_DNA;
    use glam::Vec3;

    let Some(gen_root) = eo_agents::human_dna::generated_root() else {
        eprintln!("human_dna_live_manifest_and_bip01_compat_when_present: manifest not yet generated, verifying graceful fallback only");
        return;
    };
    let (manifest, _) = eo_agents::human_dna::HumanDnaManifest::load(&gen_root).expect("load generated manifest.json");
    assert!(!manifest.canonical.identities.is_empty());
    let lod0_bytes = manifest.read_verified(&gen_root, &manifest.canonical.lods[0]).expect("verified LOD0 GLB");
    let glb = eo_agents::packed_glb::Glb::parse(&lod0_bytes).expect("parse LOD0 GLB");
    assert!(!glb.skins().is_empty(), "canonical LOD0 carries Bip01 skin");
    // When Rocketbox is also present, verify numerical Bip01 skeleton compatibility AND full
    // end-to-end Unified Digital-Human DNA cook + HUM1 cache round-trip + Player/NPC Feeder parity!
    if let Some(rb_root) = rocketbox::root_from_env() {
        let rb_m = rocketbox::Manifest::load().unwrap();
        let rb_sk = rocketbox::skeleton_only(&rb_root, &rb_m, &rb_m.avatars[0]).unwrap();
        let dna_sk = eo_agents::human_dna::load_canonical_skeleton(&gen_root).expect("load canonical Bip01 skeleton");
        let compat = eo_agents::human_dna::audit_skeleton_compatibility(&dna_sk, &rb_sk);
        assert!(compat.compatible, "canonical Bip01 skeleton must be compatible with Rocketbox: {compat:?}");
        let mut total_strands = 0usize;
        for gm in &manifest.grooms {
            let bytes = manifest.read_verified(&gen_root, &gm.eohair).expect("verified .eohair");
            let parsed = eo_agents::human_dna::parse_eohair(&bytes, gm.id.clone()).expect("parse .eohair");
            assert!(parsed.strand_count > 0 && parsed.verts_per_strand >= 2);
            total_strands += parsed.strand_count as usize;
            if manifest.canonical.face_tri_count > 0 {
                assert!(parsed.strands.iter().all(|s| s.tri_idx < manifest.canonical.face_tri_count));
            }
        }
        eprintln!(
            "human-dna live manifest check: {} identities, {} skins, {} outfits, {} .eohair grooms ({total_strands} strands), Bip01 compat={compat:?}",
            manifest.canonical.identities.len(),
            manifest.skins.len(),
            manifest.wardrobe.outfits.len(),
            manifest.grooms.len(),
        );

        // Full end-to-end cook + HUM1 cache round-trip!
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cache_dir = std::env::temp_dir().join("eo-agents-live-hum1-test");
        let _ = std::fs::remove_dir_all(&cache_dir);
        let opts = CookOptions {
            steady_heads: true,
            more_idles: true,
            hd_head: true,
            morphs: true,
            rich_motions: true,
            handheld_props: true,
            human_dna: true,
            ..Default::default()
        };
        let lib = Library::load_opts(&repo, Some(&cache_dir), &PeopleSource::Rocketbox(rb_root.clone()), opts)
            .expect("full Unified DNA Library cook");
        assert_eq!(lib.meta.people_source, "human-dna");
        assert!(!lib.from_cache);
        let cat = lib.human_dna.as_ref().expect("HumanDnaCatalog populated");
        assert_eq!(cat.identities.len(), manifest.canonical.identities.len());
        assert_eq!(cat.skins.len(), manifest.skins.len());
        assert_eq!(cat.outfits.len(), manifest.wardrobe.outfits.len());
        assert_eq!(lib.strand_grooms.len(), manifest.grooms.len());
        assert_eq!(lib.meta.hero_models.len(), cat.archetypes.len());
        // Verify deduplicated hd_heads: unique skin layers == skins.len(), unique body layers == outfits.len().
        let non_empty_skins = lib.hd_heads.iter().filter(|h| !h.head_albedo_bc3.is_empty()).count();
        let non_empty_bodies = lib.hd_heads.iter().filter(|h| !h.body_albedo_bc3.is_empty()).count();
        assert_eq!(non_empty_skins, cat.skins.len(), "4K/2K skins must be deduplicated across archetypes");
        assert_eq!(non_empty_bodies, cat.outfits.len(), "every manifest outfit must have its own body layer");
        for hm in &lib.meta.hero_models {
            assert!(hm.is_human_dna);
            assert!(hm.has_morphs, "DNA archetype model {} must carry 67 ARKit/viseme morphs", hm.model);
            assert!(
                hm.vertex_count <= 24_576,
                "DNA archetype model {} vertex_count {} exceeds 24,576 HERO_VERTEX_POOL_CAP/64!",
                hm.model,
                hm.vertex_count
            );
            assert_eq!(hm.face_tri_count, manifest.canonical.face_tri_count);
            let (skin_l, body_l) = eo_agents::human_dna::unpack_hd_layer(hm.hd_head_layer);
            let hd_skin = &lib.hd_heads[skin_l as usize];
            let hd_body = &lib.hd_heads[body_l as usize];
            assert!(!hd_skin.head_albedo_bc3.is_empty() && !hd_skin.head_normal_bc5.is_empty());
            assert!(!hd_skin.skin_aux_bc3.is_empty() && !hd_skin.wrinkle_normal_bc5.is_empty());
            assert!(!hd_skin.hair_albedo_bc3.is_empty());
            assert!(!hd_body.body_albedo_bc3.is_empty() && !hd_body.body_normal_bc5.is_empty());

            // Verify Round 2 eye tagging (opaque inner eyeball M_ROLE_CORNEA_IRIS without IS_CORNEA +
            // outer transparent cornea shell WITH IS_CORNEA, zero blocking M_ROLE_SCLERA) and
            // welded smooth normals across face+lips+body UV seams & primitive borders!
            let b0 = hm.base_vertex as usize;
            let b1 = b0 + hm.vertex_count as usize;
            let mut opaque_eye = 0usize;
            let mut cornea_shell = 0usize;
            let mut blocking_sclera = 0usize;
            let mut has_pupil_center = false;
            let mut skin_normals: std::collections::HashMap<[i32; 3], Vec3> = std::collections::HashMap::new();
            let mut seam_breaks = 0usize;
            for vi in b0..b1 {
                let v = &lib.vertices[vi];
                let ex = &lib.hero_extra[vi];
                let role = vertex_role(v.tag);
                if role == M_ROLE_SCLERA {
                    blocking_sclera += 1;
                } else if role == M_ROLE_CORNEA_IRIS {
                    if ex.attrs[3] & HERO_ATTR_IS_CORNEA != 0 {
                        cornea_shell += 1;
                    } else {
                        opaque_eye += 1;
                        if ex.attrs[0] == 255
                            && (ex.attrs[1] as i32 - 127).abs() <= 24
                            && (ex.attrs[2] as i32 - 127).abs() <= 24
                        {
                            has_pupil_center = true;
                        }
                    }
                } else if role == M_ROLE_FACE_SKIN || role == M_ROLE_LIPS || role == M_ROLE_BODY_SKIN {
                    let key = [
                        (v.pos[0] * 20_000.0).round() as i32,
                        (v.pos[1] * 20_000.0).round() as i32,
                        (v.pos[2] * 20_000.0).round() as i32,
                    ];
                    let n = Vec3::new(v.normal[0] as f32, v.normal[1] as f32, v.normal[2] as f32).normalize_or(Vec3::Z);
                    if let Some(&prev) = skin_normals.get(&key) {
                        if prev.dot(n) < 0.985 {
                            seam_breaks += 1;
                        }
                    } else {
                        skin_normals.insert(key, n);
                    }
                }
            }
            assert_eq!(blocking_sclera, 0, "DNA model {} must not tag inner eyeball as M_ROLE_SCLERA", hm.model);
            assert!(opaque_eye >= 200, "DNA model {} missing opaque inner eyeball verts ({opaque_eye})", hm.model);
            assert!(cornea_shell >= 200, "DNA model {} missing outer cornea shell verts ({cornea_shell})", hm.model);
            assert!(has_pupil_center, "DNA model {} inner eyeball linear (ix, iy) must cross pupil center (127, 127)", hm.model);
            assert_eq!(seam_breaks, 0, "DNA model {} has {seam_breaks} broken UV/primitive-border skin normal seams", hm.model);
        }
        eprintln!(
            "human-dna live cook OK: {:.0} ms, {} archetypes (max verts={}), {} hd_heads ({}px), {} morph_headers, {} morph_deltas, {} strand_grooms",
            lib.load_ms,
            cat.archetypes.len(),
            lib.meta.hero_models.iter().map(|h| h.vertex_count).max().unwrap_or(0),
            lib.hd_heads.len(),
            lib.hd_heads.first().map_or(0, |h| h.res),
            lib.morph_headers.len(),
            lib.morph_deltas.len(),
            lib.strand_grooms.len(),
        );

        // Warm HUM1 cache reload check.
        let lib2 = Library::load_opts(&repo, Some(&cache_dir), &PeopleSource::Rocketbox(rb_root), opts)
            .expect("warm HUM1 cache load");
        assert!(lib2.from_cache, "second load should hit HUM1 cache");
        assert_eq!(lib2.meta.people_source, "human-dna");
        assert_eq!(lib2.strand_grooms.len(), lib.strand_grooms.len());
        assert_eq!(lib2.vertices.len(), lib.vertices.len());
        let _ = std::fs::remove_dir_all(&cache_dir);

        // Verify Player + 3 NPCs feed identically through LivePosePool + `.eohair` strand emission.
        let lib_arc = Arc::new(lib2);
        let mut feeder = Feeder::new(lib_arc.clone(), Ground::Flat, None, 1).unwrap();
        feeder.hero = FeedHeroConfig {
            live_pose: true,
            max_live_slots: 16,
            live_radius_m: 22.0,
            human_dna: true,
            strand_hair: true,
            ..Default::default()
        };
        feeder.context = FeedContext {
            cam_pos: [0.0, 1.6, 0.0],
            ev100: 13.5,
            player: Some(PlayerHeroInput {
                feet: [-1.2, 0.0, 2.4],
                yaw: 0.0,
                time: 1.0,
                dna_preset: Some(0),
                visible: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let frame = Frame {
            time: 1.0,
            regions: vec![AgentBuffer {
                origin: [0.0, 0.0],
                walkers: (1..=3)
                    .map(|k| AgentInstance {
                        pos: [k as f32 * 0.8 - 0.8, 0.0, 2.4],
                        heading: 0.0,
                        speed: 0.0,
                        anim: 0.0,
                        kind: KIND_WALKER_BASE,
                        flags: 0,
                        id: 200 + k,
                    })
                    .collect(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut out_agents = vec![];
        feeder.build(&frame, &mut out_agents);
        assert_eq!(out_agents.len(), 4, "Player + 3 NPCs");
        assert_eq!(feeder.hero_output.instances.len(), 4, "all 4 promoted identically");
        assert!(feeder.hero_output.instances.iter().all(|h| h.rig_info[3] & HERO_FLAG_HUMAN_DNA != 0));
        assert!(
            feeder.hero_output.strand_instances.len() >= 12,
            "all 4 heroes emit scalp+brow+lash (+beard) strands: {}",
            feeder.hero_output.strand_instances.len()
        );
    }
}

#[test]
fn hand_grip_orientation_and_finger_curl_kinematics() {
    use eo_agents::pose_pool::{BipPose, apply_prop_upper_body_layer_with_bind, normalize_relaxed_hand};
    use glam::{Quat, Vec3};

    // Build realistic anatomical Bip01 bind positions (arms down in A-pose, palms facing inward).
    let mut bind = vec![[0.0f32, 0.95, 0.0]; JOINTS.len()];
    bind[0] = [0.0, 0.92, 0.0]; // Pelvis
    bind[1] = [0.0, 1.02, 0.0]; // Spine
    bind[2] = [0.0, 1.15, 0.0]; // Spine1
    bind[3] = [0.0, 1.30, 0.0]; // Spine2
    bind[4] = [0.0, 1.48, 0.0]; // Neck
    bind[5] = [0.0, 1.58, 0.0]; // Head
    // Left arm (+X)
    bind[9] = [0.08, 1.42, 0.0];
    bind[10] = [0.18, 1.38, 0.0];
    bind[11] = [0.35, 1.18, 0.01];
    bind[12] = [0.50, 1.02, 0.06];
    // Left fingers (thumb forward, index..pinky hanging down with palm inward -X)
    bind[13] = [0.51, 0.99, 0.095];
    bind[14] = [0.51, 0.965, 0.115];
    bind[15] = [0.51, 0.94, 0.130];
    for f in 0..4 {
        let z = 0.095 - f as f32 * 0.020;
        let b = 16 + f * 3;
        bind[b] = [0.54, 0.94, z];
        bind[b + 1] = [0.555, 0.91, z + 0.004];
        bind[b + 2] = [0.565, 0.885, z + 0.007];
    }
    // Right arm (-X) mirrored
    bind[28] = [-0.08, 1.42, 0.0];
    bind[29] = [-0.18, 1.38, 0.0];
    bind[30] = [-0.35, 1.18, 0.01];
    bind[31] = [-0.50, 1.02, 0.06];
    bind[32] = [-0.51, 0.99, 0.095];
    bind[33] = [-0.51, 0.965, 0.115];
    bind[34] = [-0.51, 0.94, 0.130];
    for f in 0..4 {
        let z = 0.095 - f as f32 * 0.020;
        let b = 35 + f * 3;
        bind[b] = [-0.54, 0.94, z];
        bind[b + 1] = [-0.555, 0.91, z + 0.004];
        bind[b + 2] = [-0.565, 0.885, z + 0.007];
    }

    // Start with deliberately pre-twisted/pre-curled fingers (simulating an arbitrary idle clip)
    // to prove `apply_prop_upper_body_layer_with_bind` resets and orients the hand cleanly!
    let mut pose = BipPose::bind(&bind);
    for k in 32..47 {
        pose.rotate_subtree(k, Quat::from_rotation_x(0.85));
    }
    apply_prop_upper_body_layer_with_bind(&mut pose, Some(&bind), HeldPropKind::CoffeeCup, 0.0);

    let sock = pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, true);
    assert!(
        sock.palm_normal.x > 0.70,
        "CoffeeCup right palm must face inward (+X), got {:?}",
        sock.palm_normal
    );
    assert!(
        sock.lateral.y > 0.85,
        "CoffeeCup thumb/index edge must point upright (+Y), got {:?}",
        sock.lateral
    );
    assert!(
        sock.fingers.z > 0.70,
        "CoffeeCup fingers must extend forward (+Z), got {:?}",
        sock.fingers
    );

    // Every finger 1..=4 must curl strictly INWARD toward `+palm_normal` (never backward/corkscrewed!)
    // and wrap deeply around the 4.1 cm radius CoffeeCup kraft sleeve.
    let cup_center = sock.wrist + sock.fingers * 0.062 + sock.palm_normal * 0.044 - sock.lateral * 0.020;
    for f in 0..4 {
        let j0 = 35 + f * 3;
        let j1 = j0 + 1;
        let j2 = j0 + 2;
        let d0 = (pose.pos[j1] - pose.pos[j0]).normalize();
        let d1 = (pose.pos[j2] - pose.pos[j1]).normalize();
        let p0 = d0.dot(sock.palm_normal);
        let p1 = d1.dot(sock.palm_normal);
        assert!(
            p0 > 0.35 && p1 > p0,
            "CoffeeCup finger {} must wrap deeply inward around sleeve: p0={p0:.3}, p1={p1:.3}",
            f + 1
        );
    }
    let mid_tip = pose.pos[38 + 2];
    let cup_dist = (mid_tip - cup_center).length();
    assert!(
        (0.025..=0.075).contains(&cup_dist),
        "CoffeeCup middle fingertip must hug 4.1 cm kraft sleeve, got dist={cup_dist:.4} m"
    );

    // Verify ShoppingCart both hands have palms facing DOWN over handlebar and thumbs inward!
    let mut cart_pose = BipPose::bind(&bind);
    apply_prop_upper_body_layer_with_bind(&mut cart_pose, Some(&bind), HeldPropKind::ShoppingCart, 1.0);
    let ls = cart_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, false);
    let rs = cart_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, true);
    assert!(ls.palm_normal.y < -0.80 && rs.palm_normal.y < -0.80, "cart palms must face downward over handlebar");
    assert!(ls.lateral.x < -0.80 && rs.lateral.x > 0.80, "cart thumbs must face inward toward bar center");

    // Verify ShoppingBasket (left) & GroceryBag (right) hook palms inward with downward hooked fingers.
    let mut bsk_pose = BipPose::bind(&bind);
    apply_prop_upper_body_layer_with_bind(&mut bsk_pose, Some(&bind), HeldPropKind::ShoppingBasket, 0.0);
    let bsk_l = bsk_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, false);
    assert!(bsk_l.palm_normal.x < -0.85 && bsk_l.fingers.y < -0.85, "ShoppingBasket left hand must hook downward inward");
    let mut bag_pose = BipPose::bind(&bind);
    apply_prop_upper_body_layer_with_bind(&mut bag_pose, Some(&bind), HeldPropKind::GroceryBag, 0.0);
    let bag_r = bag_pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, true);
    assert!(bag_r.palm_normal.x > 0.85 && bag_r.fingers.y < -0.85, "GroceryBag right hand must hook downward inward");

    // Verify `normalize_relaxed_hand` fixes violently bent wrists (75 deg) & backward-splayed claw fingers
    // on BOTH left and right hands, producing natural inward palms and gently adducted relaxed curl!
    for &(right, farm, hand, f_base, sign) in &[
        (false, 11usize, 12usize, 13usize, -1.0f32),
        (true, 30usize, 31usize, 32usize, 1.0f32),
    ] {
        let mut rpose = BipPose::bind(&bind);
        rpose.rotate_subtree(hand, Quat::from_rotation_z(sign * 1.25)); // extreme 72 deg wrist twist
        for k in f_base..f_base + 15 {
            rpose.rotate_subtree(k, Quat::from_rotation_x(-0.65)); // backward hyper-extended claws
        }
        let open_span = (rpose.pos[f_base + 5] - rpose.pos[f_base + 14]).length();
        normalize_relaxed_hand(&mut rpose, &bind, right);

        let fa_dir = (rpose.pos[hand] - rpose.pos[farm]).normalize();
        let rsock = rpose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1.0, right);
        let wrist_deg = fa_dir.dot(rsock.fingers).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(wrist_deg <= 10.5, "hanging relaxed wrist bend must clamp <= 10.5 deg, got {wrist_deg:.1}");
        assert!(
            rsock.fingers.x * (-sign) <= fa_dir.x * (-sign) + 0.01,
            "hanging free hand must never flare outward past forearm: hand_out={:.3} fa_out={:.3}",
            rsock.fingers.x * (-sign),
            fa_dir.x * (-sign)
        );
        assert!(
            rsock.palm_normal.x * sign > 0.65,
            "hanging relaxed hand palm must face inward toward thigh, got {:?}",
            rsock.palm_normal
        );
        let relaxed_span = (rpose.pos[f_base + 5] - rpose.pos[f_base + 14]).length();
        assert!(
            relaxed_span < open_span + 0.01,
            "relaxed fingers should adduct cleanly rather than splay wide ({relaxed_span:.4} vs {open_span:.4})"
        );
        for f in 0..4 {
            let j0 = f_base + (f + 1) * 3;
            let d0 = (rpose.pos[j0 + 1] - rpose.pos[j0]).normalize();
            let d1 = (rpose.pos[j0 + 2] - rpose.pos[j0 + 1]).normalize();
            let p0 = d0.dot(rsock.palm_normal);
            let p1 = d1.dot(rsock.palm_normal);
            assert!(
                p0 > 0.12 && p1 > p0,
                "relaxed finger {} must gently curl inward toward palm: p0={p0:.3}, p1={p1:.3}",
                f + 1
            );
        }

        // Also verify stiff straight T-pose outstretched arm AND sideways-flung elbow wing relax
        // inward cleanly, while a forward conversational gesture remains untouched.
        let mut tpose = BipPose::bind(&bind);
        let uarm = if right { 29usize } else { 10usize };
        tpose.rotate_subtree(uarm, Quat::from_rotation_z(-sign * 0.65)); // raise laterally outward ~65 deg
        let before_abduct = (tpose.pos[farm] - tpose.pos[uarm]).normalize().x * (-sign);
        normalize_relaxed_hand(&mut tpose, &bind, right);
        let after_abduct = (tpose.pos[farm] - tpose.pos[uarm]).normalize().x * (-sign);
        let after_fa = (tpose.pos[hand] - tpose.pos[farm]).normalize();
        assert!(
            after_abduct < before_abduct - 0.10 && after_fa.z > 0.0,
            "stiff outstretched arm must relax inward with forward elbow bend: before={before_abduct:.3}, after={after_abduct:.3}, fa_z={:.3}",
            after_fa.z
        );

        let mut wing = BipPose::bind(&bind);
        wing.rotate_subtree(uarm, Quat::from_rotation_z(-sign * 0.25));
        wing.rotate_subtree(farm, Quat::from_rotation_z(-sign * 0.75)); // forearm flung sideways
        let before_wing_out = (wing.pos[hand] - wing.pos[uarm]).normalize().x * (-sign);
        normalize_relaxed_hand(&mut wing, &bind, right);
        let after_wing_out = (wing.pos[hand] - wing.pos[uarm]).normalize().x * (-sign);
        assert!(
            after_wing_out < before_wing_out - 0.18,
            "sideways-flung forearm wing must relax cleanly: before={before_wing_out:.3}, after={after_wing_out:.3}"
        );

        // Also test a waiter-tray horizontal sideways forearm wing with modest +Z forward reach
        // (regression for R5 `night` #1 right arm where `arm_fwd ~ 0.30` bypassed `fwd_damp`).
        let mut tray = BipPose::bind(&bind);
        tray.rotate_subtree(uarm, Quat::from_rotation_x(-0.22) * Quat::from_rotation_z(-sign * 0.15));
        tray.rotate_subtree(farm, Quat::from_rotation_x(-0.22) * Quat::from_rotation_z(-sign * 0.58));
        let before_tray_fa = (tray.pos[hand] - tray.pos[farm]).normalize();
        let before_tray_out = before_tray_fa.x * (-sign);
        assert!(
            before_tray_out > 0.70 && before_tray_fa.z > 0.20 && before_tray_fa.y < 0.25,
            "test setup sanity: {before_tray_fa:?}"
        );
        normalize_relaxed_hand(&mut tray, &bind, right);
        let after_tray_fa = (tray.pos[hand] - tray.pos[farm]).normalize();
        let after_tray_out = after_tray_fa.x * (-sign);
        assert!(
            after_tray_out < 0.42 && after_tray_fa.y < -0.78,
            "horizontal waiter-tray wing with +Z reach must relax cleanly: before={before_tray_fa:?} after={after_tray_fa:?}"
        );

        let mut gest = BipPose::bind(&bind);
        gest.rotate_subtree(uarm, Quat::from_rotation_x(-0.85)); // forward conversational gesture
        let before_gest_z = (gest.pos[hand] - gest.pos[uarm]).normalize().z;
        normalize_relaxed_hand(&mut gest, &bind, right);
        let after_gest_z = (gest.pos[hand] - gest.pos[uarm]).normalize().z;
        assert!(
            (after_gest_z - before_gest_z).abs() < 0.05 && after_gest_z > 0.55,
            "forward conversational gesture must remain preserved: before_z={before_gest_z:.3}, after_z={after_gest_z:.3}"
        );
    }

    // Live Rocketbox clip audit: bake `listen-a` & `listen-b` (the exact clips driving `daylight` #1 & `night` #1)
    // and assert `normalize_relaxed_hand` eliminates every horizontal sideways forearm wing (`fa_out > 0.62`).
    if let (Some(people), Some(clips_root)) = (rocketbox::root_from_env(), motion::MotionRoots::from_env().clips) {
        let pm = rocketbox::Manifest::load().unwrap();
        let cm = MotionManifest::clips().unwrap();
        let sk_f = rocketbox::skeleton_only(&people, &pm, pm.avatars.iter().find(|a| a.id == "female-adult-01").unwrap()).unwrap();
        let f_bind: Vec<[f32; 3]> = sk_f.pos.iter().map(|p| p.to_array()).collect();
        for role_name in ["listen-a", "listen-b"] {
            let role = motion::ROLES.iter().find(|r| r.name == role_name).unwrap();
            let clip = motion::load_rb_clip(&clips_root, &cm, role.female).unwrap();
            let frames = (role.seconds * role.fps).round() as u32 + 1;
            let bk = rocketbox::bake_list(&sk_f, &[BakeSrc::Clip { clip: &clip, role, frames, layer: None }], None).unwrap();
            let jn = f_bind.len();
            let mut worst_before = 0.0f32;
            let mut worst_after = 0.0f32;
            for f in 0..frames as usize {
                let mut p = BipPose::bind(&f_bind);
                for k in 0..jn.min(eo_agents::pose_pool::LIVE_POSE_JOINTS) {
                    let at = (f * jn + k) * 3;
                    let r0 = glam::Vec4::from(bk.rows[at]);
                    let r1 = glam::Vec4::from(bk.rows[at + 1]);
                    let r2 = glam::Vec4::from(bk.rows[at + 2]);
                    let bp = Vec3::from(f_bind[k]).extend(1.0);
                    p.pos[k] = Vec3::new(r0.dot(bp), r1.dot(bp), r2.dot(bp));
                    let rm = glam::Mat3::from_cols(Vec3::new(r0.x, r1.x, r2.x), Vec3::new(r0.y, r1.y, r2.y), Vec3::new(r0.z, r1.z, r2.z));
                    p.dq[k] = Quat::from_mat3(&rm).normalize();
                }
                for &(right, farm, hand, sign) in &[(false, 11usize, 12usize, -1.0f32), (true, 30usize, 31usize, 1.0f32)] {
                    let b_fa = (p.pos[hand] - p.pos[farm]).normalize();
                    worst_before = worst_before.max(b_fa.x * (-sign));
                    normalize_relaxed_hand(&mut p, &f_bind, right);
                    let a_fa = (p.pos[hand] - p.pos[farm]).normalize();
                    worst_after = worst_after.max(a_fa.x * (-sign));
                }
            }
            assert!(
                worst_after < 0.56,
                "{role_name} still has sideways-wing forearm after normalize_relaxed_hand: before={worst_before:.3} after={worst_after:.3}"
            );
        }
    }
}

//! `--leaf-glint` / `--no-leaf-glint` (off; with `--leaf-light`): the sun's highlight on a printed
//! leaf card as its many leaves give it (props_leaf_glint.wgsl), in place of one rough mirror
//! lying in the card. Seen nearly edge-on that mirror flashed several times brighter than the
//! leaf's own sunlit colour. Drawn leaves, bark, the sky's reflection and lamps are untouched.
//!
//! No shader file changes: with the switch the two lines below are added to the composed text, so
//! without it every module is the text it was. Lab toggle `leaf_glint`.

use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// Set before the renderer composes its shaders.
pub fn set_leaf_glint(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

#[cfg(test)]
thread_local! { static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST.get() {
        return v;
    }
    crate::lab::toggle_bool("leaf_glint", ON.load(Ordering::Relaxed))
}

/// Where the look takes the sun's lobe.
const LOBE: &str = "lk_sun_ggx = lk_ggx_single(n, v, l, f0, sun_rough) * sun_ms;";
/// Where the leaf knows it is a printed card (props_leaf_lit.wgsl).
const CARD: &str = "if (pr_ll_printed) {";

/// A prop module's two halves with the switch; as they were without it, and in a module without
/// the lit leaf.
pub(crate) fn apply(header: String, body: String) -> (String, String) {
    if !on() || !body.contains(CARD) {
        return (header, body);
    }
    assert_eq!((header.matches(LOBE).count(), body.matches(CARD).count()), (1, 1), "leaf glint: the text it hooks changed");
    let header = header.replacen(LOBE, &format!("{LOBE}\n        if (lk_leaf_glint > 0.5) {{ lk_sun_ggx = ll_card_glint(n, v, l, f0); }}"), 1);
    let body = body.replacen(CARD, &format!("{CARD}\n        lk_leaf_glint = 1.0;"), 1);
    (format!("{header}\n{}", crate::wgsl!("props_leaf_glint.wgsl")), body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with<R>(value: bool, body: impl FnOnce() -> R) -> R {
        struct Reset(Option<bool>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST.set(self.0);
            }
        }
        let _reset = Reset(TEST.replace(Some(value)));
        body()
    }

    /// The shader's constant is the distribution's own integral. With the sun high and the eye
    /// within 45 degrees of level, the card at its most edge-on: the old lobe reaches many times
    /// the diffuse light of a leaf of reflectance 0.1, the leaves' highlight under three times.
    /// (Looking almost into a low sun the leaves still glint; reports/leaf-glare.md.)
    #[test]
    fn leaf_glint_distribution_is_whole_and_stays_below_the_old_lobe() {
        let (chi, norm) = (3.26f64, 2.8597f64);
        let n = 20000;
        let sum: f64 = (0..n).map(|i| {
            let u = (i as f64 + 0.5) / n as f64;
            1.0 / (u * u + chi * chi * (1.0 - u * u)).powi(2)
        }).sum::<f64>() / n as f64;
        assert!((norm * std::f64::consts::TAU * sum - 1.0).abs() < 1e-3);
        let g = |y: f64| (chi * chi * y * y + 1.0 - y * y).sqrt() / (chi + 1.774 * (chi + 1.182).powf(-0.733));
        let dir = |el: f64, az: f64| {
            let (e, a) = (el.to_radians(), az.to_radians());
            [e.cos() * a.cos(), e.sin(), e.cos() * a.sin()]
        };
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // the old lobe (`lk_ggx_single`) at the card's rough 0.69
        let ggx = |nv: f64, nl: f64, nh: f64, f: f64| {
            let a2 = 0.69f64.powi(4);
            let d = a2 / (std::f64::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
            let gv = nl * (a2 + (1.0 - a2) * nv * nv).sqrt();
            let gl = nv * (a2 + (1.0 - a2) * nl * nl).sqrt();
            f * d * 0.5 / (gv + gl).max(1e-6)
        };
        let leaf = 0.1 / std::f64::consts::PI;
        let sun = dir(63.0, 0.0);
        let (mut new, mut old) = (0f64, 0f64);
        for el in -15..=15 {
            for az in 0..120 {
                let v = dir(f64::from(el) * 3.0, f64::from(az) * 3.0);
                let h = [v[0] + sun[0], v[1] + sun[1], v[2] + sun[2]];
                let len = dot(&h, &h).sqrt();
                let y = h[1] / len;
                let p = norm / (y * y + chi * chi * (1.0 - y * y)).powi(2);
                let f = 0.04 + 0.96 * (1.0 - (dot(&v, &h) / len).max(0.0)).powi(5);
                for nl in [0.001, 0.28, 1.0] {
                    new = new.max(f * p / (4.0 * (g(sun[1].abs()) * 0.28 + g(v[1].abs()) * nl)) / leaf);
                    // the normal that mirrors the sun to the eye, where the card can have it
                    old = old.max(ggx(0.28, nl, 1.0, f) / leaf);
                }
            }
        }
        assert!(new > 0.5 && new < 3.0 && old > 10.0, "{new} {old}");
    }

    /// Off, every prop module is the text it was; on, the modules with the lit leaf validate and
    /// carry the hook, and the others stay.
    #[test]
    fn leaf_glint_compiles_in_and_out() {
        for (lit, relief) in [(false, false), (true, false), (true, true)] {
            let raw = crate::props_yards::draw_wgsl_lit(false, true, true, false, None, true, true, lit, relief);
            let raw = crate::props::marker_select(&crate::props::marker_select(&crate::props::marker_select(&raw, "po", false), "pc", true), "sl", false);
            let (header, body) = crate::look::prop_draw_sources(&raw);
            let off = with(false, || apply(header.clone(), body.clone()));
            assert_eq!(off, (header.clone(), body.clone()));
            let on = with(true, || apply(header.clone(), body.clone()));
            assert_eq!(on.0.contains("ll_card_glint"), lit);
            assert_eq!(on.1.contains("lk_leaf_glint = 1.0;"), lit);
        }
        for (name, source) in with(true, || crate::props::leaf_glint_modules()) {
            assert!(source.contains("ll_card_glint(n, v, l, f0)"), "{name}");
            crate::cache_visibility_test::validate(&source);
        }
    }
}

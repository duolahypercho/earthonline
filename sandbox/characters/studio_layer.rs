// SPDX-License-Identifier: Apache-2.0
//! Independent clock for a registered upper-body take on the same actor.
use anyhow::{Context, Result, ensure};
use eo_agents::{
    library::Library,
    motion::MotionMeta,
    pose_pool::{LivePosePool, UpperMotion},
};
use serde_json::{Value, json};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Layer {
    clip: [usize; 2],
    weight: f32,
    /// Absolute studio ticks and dimensionless multipliers of the faded mix.
    #[serde(default, deserialize_with = "read_weight_keys")]
    weight_keys: Vec<(u32, f32)>,
    rate: f64,
    offset: f64,
    fade_in: f64,
    fade_out: f64,
    start_tick: u32,
    end_tick: u32,
    #[serde(default)]
    source_wave: bool,
}

// Range-check JSON numbers before narrowing. Values just above one
// or just below zero must not round into the permitted interval.
fn read_weight_keys<'de, D>(input: D) -> std::result::Result<Vec<(u32, f32)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::{Deserialize, de::Error};
    let keys = Vec::<(u32, f64)>::deserialize(input)?;
    if keys.iter().any(|&(_, v)| !(0. ..=1.).contains(&v)) {
        return Err(D::Error::custom("upper weight_keys value outside [0,1]"));
    }
    Ok(keys.into_iter().map(|(t, v)| (t, v as f32)).collect())
}

impl Layer {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            (0. ..=1.).contains(&self.weight)
                && (0.25..=2.).contains(&self.rate)
                && (0. ..=1.).contains(&self.offset)
                && (0. ..=2.).contains(&self.fade_in)
                && (0. ..=2.).contains(&self.fade_out)
                && self.start_tick <= self.end_tick,
            "invalid upper-body mix or time range"
        );
        if !self.weight_keys.is_empty() {
            let keys = &self.weight_keys;
            ensure!(
                (2..=16).contains(&keys.len())
                    && keys[0].0 == self.start_tick
                    && keys[keys.len() - 1].0 == self.end_tick
                    && self.end_tick <= 900
                    && keys.windows(2).all(|p| p[0].0 < p[1].0)
                    && keys.iter().all(|&(_, v)| v.is_finite() && (0. ..=1.).contains(&v)),
                "upper weight_keys need 2-16 ascending ticks spanning start to end through tick 900 and values in [0,1]"
            );
        }
        Ok(())
    }

    pub(super) fn fitted_wave(&self, lib: &Library) -> bool {
        let [slot, index] = self.clip;
        !self.source_wave && slot != 0 && lib.meta.motion.loops.get(slot)
            .and_then(|items| items.get(index))
            .is_some_and(|item| item.family == eo_agents::motion::Family::Wave)
    }

    fn envelope(&self, tick: i64) -> f32 {
        let edge = |ticks: i64, duration: f64| {
            if ticks < 0 {
                return 0.;
            }
            if duration == 0. {
                return 1.;
            }
            let t = (ticks as f64 / (60. * duration)).min(1.);
            t * t * (3. - 2. * t)
        };
        let start = edge(tick - i64::from(self.start_tick), self.fade_in);
        let end = edge(i64::from(self.end_tick) - tick, self.fade_out);
        let faded = self.weight * (start * end) as f32;
        // The fade already clips warm-up and post-roll. Never shift the
        // source clock or restart a release when the multiplier reverses.
        if self.weight_keys.is_empty() || faded == 0. {
            return faded;
        }
        for pair in self.weight_keys.windows(2) {
            let (a, lo) = pair[0];
            let (b, hi) = pair[1];
            if tick <= i64::from(b) {
                if tick == i64::from(b) {
                    return faded * hi;
                }
                let u = (tick - i64::from(a)) as f64 / f64::from(b - a);
                let s = u * u * (3. - 2. * u);
                let mix = f64::from(lo) + (f64::from(hi) - f64::from(lo)) * s;
                return faded * mix as f32;
            }
        }
        0.
    }

    fn sample(&self, motion: &MotionMeta, tick: i64) -> Result<(UpperMotion, f32)> {
        let weight = self.envelope(tick);
        let elapsed = (tick - i64::from(self.start_tick)) as f64 / 60.;
        let layer = UpperMotion::sample(
            motion,
            self.clip,
            elapsed * self.rate,
            self.offset,
            weight,
        )
        .context("unknown or invalid registered upper-body motion")?;
        let layer = if self.fade_out > 0. {
            layer.release_in((i64::from(self.end_tick) - tick) as f32 / 60.)
        } else {
            layer
        };
        Ok((layer, weight))
    }

    fn receipt(&self, source: Value, layer: UpperMotion, weight: f32, fitted: bool) -> Value {
        let mut upper = json!({
            "clip":self.clip, "source":source, "phase":layer.phase(),
            "weight":weight, "fitted_wave":fitted, "rate":self.rate, "offset":self.offset,
            "start_tick":self.start_tick, "end_tick":self.end_tick,
            "fade_in":self.fade_in, "fade_out":self.fade_out
        });
        if !self.weight_keys.is_empty() {
            upper["weight_keys"] = json!(&self.weight_keys);
        }
        upper
    }

    pub(super) fn update(
        &self,
        pool: &mut LivePosePool,
        lib: &Library,
        citizen: u64,
        tick: i64,
        receipt: Option<&mut Value>,
    ) -> Result<()> {
        let (layer, weight) = self.sample(&lib.meta.motion, tick)?;
        let fitted = if self.fitted_wave(lib) {
            pool.set_upper_wave(citizen, layer)
        } else {
            pool.set_upper_motion(citizen, Some(layer));
            false
        };
        if let Some(proof) = receipt {
            let source = super::super::baked_source(lib, self.clip[0], layer.phase())?;
            proof["upper"] = self.receipt(source, layer, weight, fitted);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> Value {
        json!({
            "clip":[2,0], "weight":0.75, "rate":1.25, "offset":0.125,
            "start_tick":10, "end_tick":70, "fade_in":0., "fade_out":0.
        })
    }

    fn keyed(keys: Value) -> Result<Layer> {
        let mut request = input();
        request["weight_keys"] = keys;
        let layer: Layer = serde_json::from_value(request)?;
        layer.validate()?;
        Ok(layer)
    }

    fn sample_clock() -> MotionMeta {
        use eo_agents::motion::{Family, LoopMeta};
        let mut motion = MotionMeta::default();
        motion.walk_frames = 60;
        motion.styles.push(Default::default());
        motion.slot_frames[2] = 61;
        motion.loops[2].push(LoopMeta {
            family: Family::Wave, frames: 60, seconds: 1., ..Default::default()
        });
        motion
    }

    #[test]
    fn empty_keys_preserve_original_samples_and_receipts() {
        let motion = sample_clock();
        let plain: Layer = serde_json::from_value(input()).unwrap();
        let empty = keyed(json!([])).unwrap();
        for tick in [-1,10,38,70,71] {
            let (a, wa) = plain.sample(&motion,tick).unwrap();
            let (b, wb) = empty.sample(&motion,tick).unwrap();
            let expected = if (10..=70).contains(&tick) { 0.75 } else { 0. };
            assert_eq!(wa,expected);
            assert_eq!(wa.to_bits(),wb.to_bits());
            let mut old = input();
            old["weight"] = json!(wa);
            old["phase"] = json!(a.phase());
            old["source"] = Value::Null;
            old["fitted_wave"] = json!(true);
            assert_eq!(plain.receipt(Value::Null,a,wa,true),old);
            assert_eq!(empty.receipt(Value::Null,b,wb,true),old);
        }
        let mut late = empty;
        late.start_tick = 913;
        late.end_tick = 913;
        assert!(late.validate().is_ok());
        assert_eq!(late.envelope(913),0.75);
    }

    #[test]
    fn upper_keys_reverse_without_retiming_the_registered_sample() {
        let motion = sample_clock();
        let keys = json!([[10,0.],[30,1.],[50,0.],[70,0.5]]);
        let mut layer = keyed(keys.clone()).unwrap();
        let mut base = keyed(json!([])).unwrap();
        for (tick,mix) in [
            (9,0.),(10,0.),(15,0.15625),(20,0.5),(30,1.),(35,0.84375),
            (40,0.5),(50,0.),(60,0.25),(70,0.5),(71,0.),
        ] {
            let (sample,w) = layer.sample(&motion,tick).unwrap();
            assert_eq!(w,0.75*mix);
            let receipt = layer.receipt(Value::Null,sample,w,true);
            assert_eq!(receipt["weight_keys"],keys);
            assert_eq!(receipt["weight"],json!(w));
        }
        layer.fade_in = 0.5;
        layer.fade_out = 0.5;
        base.fade_in = layer.fade_in;
        base.fade_out = layer.fade_out;
        for tick in -8..=83 {
            let (keyed, w) = layer.sample(&motion,tick).unwrap();
            let (ordinary, fade) = base.sample(&motion,tick).unwrap();
            let elapsed = (tick - 10) as f64 / 60.;
            let phase = motion.clip_phase(2,0,elapsed*1.25+0.125);
            assert_eq!(keyed.phase().to_bits(),ordinary.phase().to_bits());
            assert_eq!(keyed.phase().to_bits(),phase.to_bits());
            assert!(w >= 0. && w <= fade);
        }
        assert_eq!(layer.envelope(25),0.75*0.5*0.84375);
        assert_eq!(layer.envelope(55),0.75*0.5*0.5*0.15625);
        let silent = keyed(json!([[10,0],[70,0]])).unwrap();
        layer.weight = 0.;
        for tick in [10,15,30,50,60,70] {
            assert_eq!(silent.sample(&motion,tick).unwrap().1,0.);
            assert_eq!(layer.sample(&motion,tick).unwrap().1,0.);
        }
    }

    #[test]
    fn keyed_weight_contract_checks_coordinates_counts_and_values() {
        for keys in [
            json!(null), json!([[10,1]]), json!([[10,1],[10,0],[70,1]]),
            json!([[10,1],[41,1],[39,0],[70,1]]), json!([[11,1],[70,1]]),
            json!([[10,1],[69,1]]), json!([[10,1],[21.5,1],[70,0]]),
            json!([[10.0,1],[70,0]]), json!([[10,1.00000001],[70,0]]),
            json!([[10,-1e-48_f64],[70,1]]),
            json!([[-1,1],[70,0]]), json!([[10,1],[4294967296_u64,0]]),
            json!([[10,1],[70,-0.1]]), json!([[10,1.1],[70,0]]),
            json!([[10,1],[70,true]]), json!([[10,1],[70]]),
            json!([[10,1],[70,0,1]]),
        ] {
            assert!(keyed(keys).is_err());
        }
        let mut layer = keyed(json!([[10,1],[70,0]])).unwrap();
        for value in [f32::NAN,f32::INFINITY,f32::NEG_INFINITY] {
            layer.weight_keys[1].1 = value;
            assert!(layer.validate().is_err());
        }
        layer.start_tick = 0;
        layer.end_tick = 900;
        layer.weight_keys = (0..=15).map(|i| (i*60,0.5)).collect();
        assert!(layer.validate().is_ok());
        layer.weight_keys.insert(1,(10,0.));
        assert!(layer.validate().is_err());
        layer.end_tick = 901;
        layer.weight_keys = vec![(0,1.),(901,1.)];
        assert!(layer.validate().is_err());
    }

    #[test]
    fn fade_window_is_independent_of_the_base_clock() {
        let mut layer = Layer {
            clip: [2, 0],
            weight: 0.8,
            weight_keys: Vec::new(),
            rate: 0.5,
            offset: 0.2,
            start_tick: 10,
            end_tick: 70,
            source_wave: false,
            fade_in: 0.2,
            fade_out: 0.4,
        };
        assert!(layer.validate().is_ok());
        for (t, w) in [
            (-1, 0.),
            (10, 0.),
            (16, 0.4),
            (35, 0.8),
            (58, 0.4),
            (70, 0.),
            (71, 0.),
        ] {
            assert!((layer.envelope(t) - w).abs() < 1e-5);
        }
        layer.weight = f32::NAN;
        assert!(layer.validate().is_err());
    }
}

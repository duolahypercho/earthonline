//! A lab job's `response`: how late light arrives after something changes.
//!
//! A capture cuts the camera first, so every history and cache starts empty and
//! nothing says how long a change takes to show. A response capture settles the
//! view with the base side, applies the new side's toggles with no cut and
//! nothing dropped, and keeps the linear picture at the frames named; then the
//! way back. The sides may differ only in toggles.
//!
//! Job: `"response": { "frames": [1, 2, 4, 8], "settle": 300 }`.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

/// The longest wait a job may ask for, in frames.
const MOST: usize = 2000;
const SETTLE: usize = 300;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Response {
    /// Frames after the change to keep, ascending; the last is what the others are held to.
    pub frames: Vec<usize>,
    pub settle: usize,
}

impl Response {
    pub fn parse(v: Option<&Value>) -> Result<Option<Self>> {
        let Some(v) = v.filter(|v| !v.is_null()) else { return Ok(None) };
        let list = v.get("frames").and_then(Value::as_array).context("response: frames is a list of frame numbers")?;
        let mut frames = Vec::with_capacity(list.len());
        for f in list {
            let f = f.as_u64().context("response: a frame is a whole number")? as usize;
            ensure!((1..=MOST).contains(&f), "response: frames are 1 to {MOST}, not {f}");
            frames.push(f);
        }
        frames.sort_unstable();
        frames.dedup();
        ensure!(frames.len() >= 2, "response: at least two frames, the last one to hold the others to");
        let settle = match v.get("settle") {
            None => SETTLE,
            Some(s) => s.as_u64().context("response: settle is a number of frames")? as usize,
        };
        ensure!((1..=MOST).contains(&settle), "response: settle is 1 to {MOST} frames");
        Ok(Some(Self { frames, settle }))
    }
}

fn luma(p: &[f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// Each picture's relative difference to the last one, and the first frame from
/// which on it stays within 5 and 1 per cent. `shots`: (frames after the
/// change, linear pixels), ascending; frame 0 is the picture before the change.
pub(super) fn curve(shots: &[(usize, Vec<[f32; 3]>)]) -> Result<Value> {
    let Some((_, last)) = shots.last() else { bail!("response: no picture") };
    ensure!(shots.iter().all(|(_, p)| p.len() == last.len()) && !last.is_empty(), "response: pictures of different sizes");
    let mut sorted: Vec<f64> = last.iter().map(luma).filter(|v| v.is_finite()).collect();
    ensure!(!sorted.is_empty(), "response: the last picture holds no number");
    sorted.sort_by(f64::total_cmp);
    // a pixel darker than this is held to it: the noise of black is no lateness
    let floor = (0.01 * sorted[sorted.len() / 2]).max(1e-9);
    let rows: Vec<(usize, f64, f64)> = shots.iter().map(|(frame, picture)| {
        let mut off: Vec<f64> = picture.iter().zip(last).map(|(a, b)| {
            let (a, b) = (luma(a), luma(b));
            let d = (a - b).abs() / b.max(floor);
            if d.is_finite() { d } else { 1.0 }
        }).collect();
        let mean = off.iter().sum::<f64>() / off.len() as f64;
        let at = (off.len() * 99 / 100).min(off.len() - 1);
        let p99 = *off.select_nth_unstable_by(at, f64::total_cmp).1;
        (*frame, 100.0 * mean, 100.0 * p99)
    }).collect();
    // the last picture is the reference, so it cannot say that it has arrived
    let measured = &rows[..rows.len() - 1];
    let within = |pick: fn(&(usize, f64, f64)) -> f64, limit: f64| -> Option<usize> {
        let late = measured.iter().rposition(|r| pick(r) > limit);
        measured.get(late.map_or(0, |i| i + 1)).map(|r| r.0)
    };
    Ok(json!({
        "frames": rows.iter().map(|&(frame, mean, p99)| json!({ "frame": frame, "mean_pct": mean, "p99_pct": p99 })).collect::<Vec<_>>(),
        "held_to_frame": rows.last().map(|r| r.0),
        "within": {
            "mean_5": within(|r| r.1, 5.0), "mean_1": within(|r| r.1, 1.0),
            "p99_5": within(|r| r.2, 5.0), "p99_1": within(|r| r.2, 1.0),
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_job_is_parsed_and_bounded() {
        assert_eq!(Response::parse(None).unwrap(), None);
        assert_eq!(Response::parse(Some(&Value::Null)).unwrap(), None);
        let r = Response::parse(Some(&json!({ "frames": [8, 1, 2, 8] }))).unwrap().unwrap();
        assert_eq!(r, Response { frames: vec![1, 2, 8], settle: SETTLE });
        assert_eq!(Response::parse(Some(&json!({ "frames": [1, 2], "settle": 64 }))).unwrap().unwrap().settle, 64);
        for bad in [json!({}), json!({ "frames": [4] }), json!({ "frames": [0, 4] }), json!({ "frames": [1, 2001] }),
            json!({ "frames": [1.5, 4] }), json!({ "frames": [1, 4], "settle": 0 })]
        {
            assert!(Response::parse(Some(&bad)).is_err(), "{bad}");
        }
    }

    /// A light that goes from 1 to 2 and arrives by half of what is left each
    /// picture: the figures are what is left, and the frame it stays within.
    #[test]
    fn response_curve_finds_the_frame_from_which_the_light_stays_near() {
        let at = |v: f32| vec![[v; 3]; 200];
        let shots: Vec<(usize, Vec<[f32; 3]>)> = [(0, 1.0), (1, 1.5), (2, 1.75), (4, 1.9375), (8, 1.999), (16, 2.0)]
            .map(|(f, v)| (f, at(v))).to_vec();
        let c = curve(&shots).unwrap();
        assert_eq!(c["held_to_frame"], 16);
        assert_eq!(c["frames"][0]["frame"], 0);
        assert!((c["frames"][0]["mean_pct"].as_f64().unwrap() - 50.0).abs() < 1e-4);
        assert!((c["frames"][3]["p99_pct"].as_f64().unwrap() - 3.125).abs() < 1e-4);
        assert_eq!(c["within"]["mean_5"], 4);
        assert_eq!(c["within"]["p99_1"], 8);
        // one that comes near and leaves again has not arrived when it first came near
        let swing: Vec<(usize, Vec<[f32; 3]>)> = [(1, 2.0), (2, 3.0), (4, 2.0), (8, 2.0)].map(|(f, v)| (f, at(v))).to_vec();
        assert_eq!(curve(&swing).unwrap()["within"]["mean_5"], 4);
        // never near before the reference itself
        let slow: Vec<(usize, Vec<[f32; 3]>)> = [(1, 1.0), (2, 1.0), (4, 2.0)].map(|(f, v)| (f, at(v))).to_vec();
        assert!(curve(&slow).unwrap()["within"]["mean_5"].is_null());
    }

    #[test]
    fn response_curve_ignores_the_noise_of_black_and_refuses_unlike_pictures() {
        let mut a = vec![[1.0f32; 3]; 100];
        let mut b = a.clone();
        (a[0], b[0]) = ([0.0; 3], [1e-6; 3]);
        let c = curve(&[(1, b), (2, a.clone())]).unwrap();
        assert!(c["frames"][0]["mean_pct"].as_f64().unwrap() < 0.01);
        assert!(curve(&[(1, vec![[1.0; 3]; 99]), (2, a)]).is_err());
        assert!(curve(&[]).is_err());
    }
}

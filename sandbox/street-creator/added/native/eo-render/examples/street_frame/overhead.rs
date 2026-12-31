//! Shared-arm inventory plates. Placement follows the resolved beam, with
//! independent checks for the recorded signal, clamp seats and float poses.
use super::*;
use glam::DVec3;

pub(super) struct Mount {
    beam: DVec3,
    axis: DVec3,
    length: f64,
    station: f64,
    pub(super) offset: f64,
}
impl Mount {
    pub(super) fn read(patch: &Patch, post: &Value) -> Result<Self> {
        let a = &post["mast_attachment"];
        let id = a["signal_id"]
            .as_str()
            .context("missing overhead signal ID")?;
        let source = patch.furniture["props"]
            .as_array()
            .context("no supports")?
            .iter()
            .find(|p| p["id"] == id && p["kind"] == "signal_mast_arm")
            .context("no matching overhead signal")?;
        ensure!(
            source["pos_xyz"] == post["pos_xyz"],
            "overhead support is not at mast"
        );
        let [ox, oy, oz] = patch.origin;
        let [x, y, _] = serde_json::from_value::<[f64; 3]>(source["pos_xyz"].clone())?;
        let [a1, a2] = serde_json::from_value::<[f64; 2]>(a["axis_xy"].clone())?;
        let [p, q, h] = serde_json::from_value::<[f64; 3]>(a["beam_xyz"].clone())?;
        let [u, v, _] = serde_json::from_value::<[f64; 3]>(source["head_offset_xyz"].clone())?;
        let length = source["arm_length_m"]
            .as_f64()
            .context("missing arm span")?;
        let station = a["station_m"].as_f64().context("missing station")?;
        let offset = a["face_offset_m"]
            .as_f64()
            .context("missing sign standoff")?;
        ensure!(
            station > 0.
                && station < length
                && (0.1..0.5).contains(&offset)
                && (a1.hypot(a2) - 1.).abs() < 1e-5
                && (u - length * a1).hypot(v - length * a2) < 1e-5
                && (p - x - station * a1).hypot(q - y - station * a2) < 1e-5,
            "bad arm attachment {id}"
        );
        Ok(Self {
            beam: DVec3::new(ox + p, oy + h, oz - q),
            axis: DVec3::new(a1, 0., -a2),
            length,
            station,
            offset,
        })
    }
    fn yaw(&self) -> f32 {
        (-self.axis.z).atan2(self.axis.x) as f32
    }
    pub(super) fn center(&self) -> [f64; 3] {
        self.beam.to_array()
    }

    // The shaft exists in the shared signal assembly. In the furniture-only
    // diagnostic the board must also retain its structural support.
    pub(super) fn support(
        &self,
        out: &mut Vec<GpuPropInstance>,
        origin: [f64; 3],
        radius: f64,
        library: &ReadyLibrary,
    ) {
        let scale = (radius / library.source.num("signalHardware", "poleRadiusBaseM")) as f32;
        out.push(GpuPropInstance {
            model: Model::SignalPole as u32,
            pos: origin.map(|v| v as f32),
            scale: [scale, (self.beam.y - origin[1] + 0.2) as f32, scale],
            ..Default::default()
        });
        out.push(GpuPropInstance {
            model: Model::MastArm as u32,
            pos: [origin[0] as f32, self.beam.y as f32, origin[2] as f32],
            yaw: self.yaw(),
            scale: [(self.length + 0.30) as f32, 1., 1.],
            ..Default::default()
        });
    }

    /// A signed arm keeps its registered beam datum even when the optional
    /// signal GLB is absent. A smaller housing gets a longer mounting pipe.
    pub(super) fn resolve_height(
        mounts: &[Self],
        pole: DVec3,
        span: f64,
        yaw: f64,
        minimum: f64,
        pole_height: f64,
    ) -> Result<f64> {
        let direction = DVec3::new(yaw.cos(), 0., -yaw.sin());
        let mut registered: Option<f64> = None;
        for mount in mounts {
            let anchor = mount.beam - mount.station * mount.axis;
            if (anchor.x - pole.x).hypot(anchor.z - pole.z) > 1e-5 {
                continue;
            }
            ensure!(
                direction.dot(mount.axis) > 0.999999
                    && (mount.length - span).abs() < 1e-5,
                "registered pole has a different mast arm"
            );
            let height = mount.beam.y - pole.y;
            ensure!(
                height >= minimum - 0.001 && height <= pole_height,
                "registered mast cannot clear the actual signal housing"
            );
            if let Some(other) = registered {
                ensure!((height - other).abs() < 1e-5, "inconsistent shared beam heights");
            }
            registered = Some(height);
        }
        Ok(registered.unwrap_or(minimum))
    }

    pub(super) fn check(&self, instances: &[GpuPropInstance]) -> Result<()> {
        let mounted = instances
            .iter()
            .filter(|p| p.model == Model::MastArm as u32)
            .any(|arm| {
                let (s, c) = (arm.yaw as f64).sin_cos();
                let direction = DVec3::new(c, 0., -s);
                let actual = DVec3::from_array(arm.pos.map(f64::from)) + self.station * direction;
                direction.dot(self.axis) > 0.999999
                    && arm.scale[0] as f64 > self.station
                    && actual.distance(self.beam) < 0.001
            });
        ensure!(mounted, "unattached overhead sign at {:?}", self.beam);
        Ok(())
    }

    pub(super) fn install(
        &self,
        out: &mut Vec<GpuPropInstance>,
        face: GpuPropInstance,
        hardware: [u32; 4],
    ) -> Result<()> {
        let [_, bolt, band, pad] = hardware;
        let (s, c) = (face.yaw as f64).sin_cos();
        let forward = DVec3::new(s, 0., c);
        let p = DVec3::from_array(face.pos.map(f64::from));
        let width = f64::from(face.scale[0]);
        ensure!(
            (forward.dot(p - self.beam) - self.offset).abs() < 0.001
                && (p.y - self.beam.y).abs() < 0.001,
            "bad face offset"
        );
        let skew = forward.dot(self.axis);
        ensure!(
            skew.abs() < 0.15
                && self.station > 0.5 * width
                && self.station + 0.5 * width < self.length
                && self.offset - 0.5 * width * skew.abs() > 0.12,
            "board touches beam or extends beyond arm"
        );
        for lateral in [-0.28 * width, 0.28 * width] {
            let center = self.beam + self.axis * lateral;
            let depth = forward.dot(p - center);
            // Model::MastArm is a 90 to 60 mm tapered tube along local X.
            let r = 0.090 - 0.030 * (self.station + lateral) / (self.length + 0.30);
            let collar = r + 0.015;
            let pad_start = center + forward * r * 0.55;
            let pad_end = depth - 0.0015 - 0.55 * r;
            let eye = center + forward * (depth - hardware::FACE);
            ensure!(
                pad_end > 0. && (self.beam - center).length() < width * 0.46,
                "invalid clamp"
            );
            let base = pad_start.as_vec3().as_dvec3();
            let seated = base + forward * f64::from(pad_end as f32);
            ensure!(
                (base - center).length() < r
                    && (seated - p).dot(forward) > -0.003
                    && (seated - p).dot(forward) < 0.,
                "bad single precision overhead clamp seat"
            );
            out.push(GpuPropInstance {
                model: band,
                pos: center.as_vec3().to_array(),
                yaw: self.yaw(),
                scale: [0.052, collar as f32, collar as f32],
                ..Default::default()
            });
            out.push(GpuPropInstance {
                model: pad,
                pos: base.as_vec3().to_array(),
                yaw: face.yaw,
                scale: [0.052, 0.064, pad_end as f32],
                ..Default::default()
            });
            out.push(GpuPropInstance {
                model: bolt,
                pos: eye.as_vec3().to_array(),
                yaw: face.yaw,
                scale: [1.; 3],
                ..Default::default()
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_smaller_fallback_head_preserves_the_registered_beam() -> Result<()> {
        let pole = DVec3::new(-250., 30., 3388.);
        let yaw: f64 = 3.06;
        let axis = DVec3::new(yaw.cos(), 0., -yaw.sin());
        let mount = Mount {
            beam: pole + 1.55 * axis + 5.979 * DVec3::Y,
            axis,
            length: 8.1,
            station: 1.55,
            offset: 0.18,
        };
        let mounts = [mount];
        for head in [0.560, 0.617] {
            let minimum = 5.182 + head + 0.18;
            let rise = Mount::resolve_height(&mounts, pole, 8.1, yaw, minimum, 6.5)?;
            assert!((rise - 5.979).abs() < 1e-8);
            let arm = GpuPropInstance {
                model: Model::MastArm as u32,
                pos: (pole + rise * DVec3::Y).as_vec3().to_array(),
                scale: [8.4, 1., 1.],
                yaw: yaw as f32,
                ..Default::default()
            };
            mounts[0].check(&[arm])?;
        }
        assert!(Mount::resolve_height(&mounts, pole, 8.1, yaw, 6.1, 6.5).is_err());
        assert!(Mount::resolve_height(&mounts, pole, 8.1, yaw, 5.922, 5.95).is_err());
        assert!(Mount::resolve_height(&mounts, pole, 8.1, yaw + 0.05, 5.922, 6.5).is_err());
        assert_eq!(Mount::resolve_height(&mounts, pole + DVec3::X, 8.1, yaw, 5.922, 6.5)?, 5.922);
        Ok(())
    }

    #[test]
    fn a_bracket_must_reach_the_real_arm_and_its_plate() -> Result<()> {
        let m = Mount {
            beam: DVec3::new(2., 6., 3.),
            axis: DVec3::X,
            length: 7.,
            station: 2.,
            offset: 0.18,
        };
        let mut props = Vec::new();
        assert!(m.check(&props).is_err());
        props.push(GpuPropInstance {
            model: Model::MastArm as u32,
            scale: [7.3, 1., 1.],
            pos: [0., 6., 3.],
            ..Default::default()
        });
        m.check(&props)?;
        let face = GpuPropInstance {
            model: Model::SignPlate as u32,
            pos: [2., 6., 3.18],
            scale: [1.8288, 1.524, 1.],
            ..Default::default()
        };
        m.install(&mut props, face, [40, 41, 42, 43])?;
        assert_eq!(props.len(), 7);
        assert!((props[1].pos[0] + props[4].pos[0] - 4.).abs() < 1e-5);
        let mut away = face;
        away.pos[2] += 0.02;
        assert!(m.install(&mut props, away, [40, 41, 42, 43]).is_err());
        props[0].pos[1] -= 0.1;
        assert!(m.check(&props).is_err());
        Ok(())
    }
}

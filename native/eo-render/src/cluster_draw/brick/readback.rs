//! Explicit blocking diagnostic used by the native site fixture. No draw
//! schedules a readback or waits for these validation counters.
use super::{BrickView, COMMAND_BYTES, Frame, PIXELS, POINT_WORDS, Poses, Raster};
use crate::{
    GpuContext,
    cluster_geometry::{
        brick::{Hit, Intersection},
        nanite_pages::visibility,
    },
    rigid_vegetation::brick_adapter::{Active, Pages},
};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use serde_json::{Value, json};
use wgpu::Buffer;

fn words(ctx: &GpuContext, b: &Buffer, offset: u64, count: u32) -> Result<Vec<u32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let size = u64::from(count) * 4;
    ensure!(offset + size <= b.size(), "brick diagnostics out of range");
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Nanite point readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(b, offset, &staging, 0, size);
    ctx.queue.submit([enc.finish()]);
    Ok(bytemuck::pod_collect_to_vec(&crate::read_mapped(
        ctx, &staging,
    )?))
}

#[derive(Default)]
struct Seen {
    roles: [u32; 6],
    moving: u32,
    motion_max: f32,
    previous_error: f32,
    triangles: std::collections::BTreeSet<u32>,
}

fn verify(f: &Frame, view: &BrickView<'_>, raw: &[u32], sun: bool) -> Result<Seen> {
    let scene = f.scene.as_ref().context("draw without a page owner")?;
    let packet = &scene.packet;
    let resident = packet.resident_pages();
    let owner = view.bricks.at(view.placement).context("unsettled owner")?;
    let mut seen = Seen::default();
    let mut pixels = std::collections::HashSet::new();
    for p in raw.chunks_exact(POINT_WORDS as usize) {
        let (slot, brick, z) =
            visibility::unpack([p[26], p[27]]).context("empty visibility record")?;
        let entry = *f
            .entries
            .get(slot as usize)
            .context("invalid visibility slot")?;
        let role = packet.runs[slot as usize][0] as usize;
        let producer = &packet.producers[role];
        let xyz = |a: usize| {
            Vec3::new(
                f32::from_bits(p[a]),
                f32::from_bits(p[a + 1]),
                f32::from_bits(p[a + 2]),
            )
        };
        let at = xyz(0);
        let now = xyz(6);
        let prev = xyz(9);
        let tangent = xyz(15);
        let normal = xyz(12);
        ensure!(
            at.is_finite() && at.x.abs() <= 1. && at.y.abs() <= 1. && (0.0..=1.0).contains(&at.z)
        );
        ensure!(
            pixels.insert([p[0], p[1]]),
            "multiple samples for one pixel"
        );
        ensure!(
            (z - if sun { 1. - at.z } else { at.z }).abs() <= 2. * f32::EPSILON,
            "depth mismatch"
        );
        ensure!(
            now.is_finite()
                && prev.is_finite()
                && normal.is_normalized()
                && tangent.is_normalized()
        );
        ensure!(normal.dot(tangent).abs() < 1.0e-4 && f32::from_bits(p[18]).abs() == 1.);
        ensure!(
            producer.resolved_material == p[3] && producer.scene_id == p[30],
            "scene/material mismatch"
        );
        let id = p[29] as usize;
        let mapped = view.baked.mapped.get(id).context("missing UV record")?;
        ensure!(p[19..23] == mapped.tint.map(f32::to_bits));
        ensure!(p[23..25] == [mapped.uv_meta[0].to_bits(), mapped.uv_meta[1].to_bits()]);
        let a = Active::posed(f.serial, view.deformation_key, slot, view.palette);
        let hit = Hit {
            key: &producer.key,
            revision: producer.revision,
            visible_slot: slot,
            entry,
            local_brick: brick.try_into()?,
            position_m: now.to_array(),
            reversed_depth: z,
        };
        let resolved = owner
            .resolve_traced(
                slot as usize,
                a,
                &hit,
                producer,
                Pages {
                    visible: &f.entries,
                    pinned: &[],
                    resident: &resident,
                },
                Intersection {
                    voxel: p[28],
                    time: 1.,
                },
            )
            .with_context(|| format!("failed checked cell {slot}/{brick}/{}", p[28]))?;
        let sample = view.baked.surfaces.get(id).context("missing surface")?;
        ensure!(
            resolved.surface == sample && sample.cell.material as usize == role,
            "wrong source attribute"
        );
        ensure!((f32::from_bits(p[31]) - sample.coverage).abs() < 1.0e-6);
        let error = (prev - Vec3::from_array(resolved.previous)).length();
        ensure!(error < 2.0e-5, "previous pose diverged by {error} m");
        seen.previous_error = seen.previous_error.max(error);
        let distance = (now - prev).length();
        seen.motion_max = seen.motion_max.max(distance);
        seen.moving += u32::from(distance > 2.0e-5);
        seen.roles[role] += 1;
        seen.triangles.insert(view.baked.samples[id].ids[0]);
    }
    Ok(seen)
}

// One four-word receipt followed by camera and C0 draw-indirect commands.
// A nonzero candidate count alone is insufficient: classify can reject it.
fn check_commands(points: [u32; 2], calls: &[u32]) -> Result<()> {
    for i in 0..2 {
        let call = &calls[4 + i * 4..8 + i * 4];
        ensure!(points[i] <= PIXELS && calls[i] <= 2 && call[1] <= points[i]);
        if calls[i] == 2 {
            ensure!(points[i] > 0 && *call == [3, points[i], 0, 0], "bad point command");
        } else {
            ensure!(*call == [0, 0, 0, 0], "stale indirect command");
        }
    }
    Ok(())
}

fn capture(
    frame: &Frame,
    stats: &[u32],
    calls: &[u32],
    max_points: u32,
    samples: impl FnOnce([u32; 2]) -> Result<[Seen; 2]>,
) -> Result<crate::props::FigBrickCapture> {
    ensure!(stats.len() == 16 && calls.len() == 12, "missing fig command words");
    let points = [stats[12], stats[13]];
    let cuts = [calls[0], calls[1]];
    let indirect = [calls[5], calls[9]];
    let checked = check_commands(points, calls);
    let counters = json!({
        "frame":frame.serial, "pose":frame.entries.first().map_or(0, |e| e.deformation_key),
        "error":stats[15], "owner":stats[14], "points":points, "cuts":cuts, "indirect":indirect,
        "commands_valid":checked.is_ok(),
        "projected_c0_issued":checked.is_ok() && stats[15] == 0 && (1..0x8000_0000u32).contains(&stats[14])
            && points[0] > 0 && cuts[1] == 2 && indirect[1] > 0,
    });
    let payload = match checked {
        Err(e) => Some(Err(e)),
        Ok(()) if points[0] + points[1] > max_points => None,
        Ok(()) => Some(samples(points).map(|[camera, sun]| {
            let mut full = counters.clone();
            full["issued_roles"] = json!(if cuts[0] == 2 { camera.roles } else { [0; 6] });
            full["issued_sun_roles"] = json!(if cuts[1] == 2 { sun.roles } else { [0; 6] });
            full["roles"] = json!(camera.roles);
            full["moving"] = json!(camera.moving);
            full["max_motion_m"] = json!(camera.motion_max);
            full["sun_roles"] = json!(sun.roles);
            full["sun_moving"] = json!(sun.moving);
            full["triangles"] = json!(camera.triangles.len());
            full["max_previous_error_m"] = json!(camera.previous_error.max(sun.previous_error));
            full["pages"] = json!(frame.scene.as_ref().map_or(0, |s| s.packet.page_count()));
            full["runs"] = json!(frame.entries.len());
            full
        })),
    };
    Ok(crate::props::FigBrickCapture { counters, payload })
}

impl Raster {
    pub(crate) fn readback(
        &self,
        ctx: &GpuContext,
        poses: &Poses,
        cmds: &Buffer,
        stats: &Buffer,
        max_points: u32,
    ) -> Result<crate::props::FigBrickCapture> {
        let frame = self.state.lock().unwrap();
        let counters = words(ctx, stats, 0, 16)?;
        let calls = words(ctx, cmds, cmds.size() - COMMAND_BYTES, 12)?;
        capture(&frame, &counters, &calls, max_points, |points| {
            let mut data = [Seen::default(), Seen::default()];
            for i in 0..2 {
                if points[i] > 0 && counters[15] == 0 {
                    let raw = words(
                        ctx,
                        &self.output.buffer,
                        u64::from(self.output.points[i]) * 4,
                        points[i] * POINT_WORDS,
                    )?;
                    data[i] = poses
                        .with_bricks(|view| verify(&frame, &view, &raw, i == 1))
                        .context("pose retired")??;
                }
            }
            Ok(data)
        })
    }
}

#[test]
fn fig_receipt_keeps_c0_commands_above_the_shared_limit() -> Result<()> {
    let mut stats = [0; 16];
    stats[12..].copy_from_slice(&[4096, 4097, 8, 0]);
    let mut calls = [2, 2, 0, 0, 3, 4096, 0, 0, 3, 4097, 0, 0];
    let frame = Frame::default();
    let large = capture(&frame, &stats, &calls, 8192, |_| panic!("oversized payload"))?;
    assert!(large.payload.is_none());
    assert_eq!(large.counters["indirect"], json!([4096, 4097]));
    assert_eq!(large.counters["cuts"], json!([2, 2]));
    assert_eq!(large.counters["projected_c0_issued"], true);
    // The two views can switch independently. A generated but culled C0
    // population must not inherit the previous frame's projected draw.
    calls[1] = 0;
    calls[8..].fill(0);
    let culled = capture(&frame, &stats, &calls, 8192, |_| panic!("oversized payload"))?;
    assert_eq!(culled.counters["points"], json!([4096, 4097]));
    assert_eq!(culled.counters["indirect"], json!([4096, 0]));
    assert_eq!(culled.counters["projected_c0_issued"], false);
    stats[13] = 4096;
    let exact = capture(&frame, &stats, &calls, 8192, |_| Ok(Default::default()))?;
    assert_eq!(exact.payload.unwrap()?["sun_roles"], json!([0, 0, 0, 0, 0, 0]));
    Ok(())
}

#[test]
fn fig_receipt_rejects_stale_c0_commands_even_when_payload_is_capped() -> Result<()> {
    let mut stats = [0; 16];
    stats[12..].copy_from_slice(&[9000, 10, 8, 0]);
    let mut calls = [0, 1, 0, 0, 0, 0, 0, 0, 3, 10, 0, 0];
    let read = |stats: &[u32], calls: &[u32]| {
        capture(&Frame::default(), stats, calls, 8192, |_| panic!("unexpected payload"))
    };
    let stale = read(&stats, &calls)?;
    assert!(stale.payload.unwrap().is_err());
    assert_eq!(stale.counters["commands_valid"], false);
    assert_eq!(stale.counters["projected_c0_issued"], false);
    calls[1] = 2;
    stats[15] = 1;
    let failed = read(&stats, &calls)?;
    assert_eq!(failed.counters["error"], 1);
    assert_eq!(failed.counters["projected_c0_issued"], false);
    Ok(())
}

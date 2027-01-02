//! Saved clips and requested private editor frames. Append the current ordered prefix and sparse
//! shadow cells to the existing light-sample map. Only the private editor
//! series also reports unselected eligible points. No extra transfer.
use super::*;
use crate::restir_di::{INVALID_LIGHT, ORDER_BUFFER_BYTES, ORDER_RANK_RECORD_BYTES};

// Reuse the fixed shot prefix and include the GPU's rank validity records.
// One cell holds a fresh pick, geometry, raw, resolved, carried and kept.
// Give each texture copy its own aligned row, as in the parent sample map.
// Packed, zero-pitch blits on Metal let a half-float tap overwrite the
// first two channels of the preceding full-float surface.
const PITCH: usize = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
const CELLS: usize = (STRIDE + ORDER_BUFFER_BYTES as usize).next_multiple_of(PITCH);
const SURFACE: usize = PICK.next_multiple_of(PITCH);
const RAW: usize = SURFACE + PITCH;
const RESOLVED: usize = RAW + PITCH;
const CARRIED: usize = RESOLVED + PITCH;
const KEPT: usize = CARRIED + PITCH;
const CELL: usize = KEPT + PITCH;

pub(crate) fn bytes(points: usize) -> u64 {
    (CELLS + points * CELL) as u64
}

fn requested(args: &[String]) -> bool {
    requested_for(args, false)
}

fn requested_for(args: &[String], private_series: bool) -> bool {
    args.iter().any(|a| a == "--clip" || (private_series && a == "--play"))
        && crate::scene_light::in_args(args)
        && ["light-samples", "restir-di", "lamp-pick-fresh"].iter().all(|key| {
            let on = format!("--{key}");
            let off = format!("--no-{key}");
            args.iter().rev().find(|a| **a == on || **a == off) == Some(&on)
        })
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args = crate::rt_gi::process_args();
        requested(args) || (std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1")
            && std::env::var("EO_LAMP_SERIES").as_deref() == Ok("1")
            && requested_for(args, true))
    })
}

pub(crate) enum Capture {
    Unavailable(&'static str),
    Recorded {
        dispatch: u32,
        size: [u32; 4],
        parity: usize,
        history: bool,
        top: bool,
        history_input: bool,
        merged: bool,
        lamp_interior: Option<bool>,
    },
}

fn copy_texel(enc: &mut wgpu::CommandEncoder, dst: &Buffer, offset: u64, [x, y]: [u32; 2], src: &wgpu::TextureView) {
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: src.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d { x, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: dst,
            layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(PITCH as u32), rows_per_image: None },
        },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
}

pub(crate) fn capture(
    renderer: &Renderer,
    enc: &mut wgpu::CommandEncoder,
    dst: &Buffer,
    base: u64,
    uv: &[[f32; 2]],
) -> Capture {
    use Capture::Unavailable;
    let Some(scene) = renderer.view_rt_scene().filter(|s| s.live()) else {
        return Unavailable("no_live_scene");
    };
    let Some(state) = &renderer.restir_di else {
        return Unavailable("no_standalone_di");
    };
    let locked = state.lock().unwrap();
    let pass = &locked.pass;
    let mode = pass.encoded_mode;
    if !pass.has_history || pass.receivers.is_none() {
        return Unavailable("no_current_submission");
    }
    if !mode.fresh || !pass.split_direct {
        return Unavailable("no_fresh_split");
    }
    let Some(order) = pass.ordered_indices() else {
        return Unavailable("no_rank_table");
    };
    let t = &pass.targets;
    if pass.history_view.active != Some(t.full_size) {
        return Unavailable("subrect");
    }
    // encode has already advanced the ping-pong index.
    let parity = 1 - pass.parity;
    let history = if mode.history {
        let Some(pair) = pass.penumbra.as_ref().and_then(|p| p.history_views(parity)) else {
            return Unavailable("no_history_views");
        };
        Some(pair)
    } else {
        None
    };
    let (water, lights, count, merged) = scene.di_inputs();
    let size = [t.half_size.0, t.half_size.1, t.full_size.0, t.full_size.1];
    let sources = [
        (&pass.uniform_buf, 0, 0, UNIFORM),
        (water, 32, UNIFORM, 16),
        (count, 0, PREFIX - 4, 4),
        (lights, 0, TABLE, LIMIT * ROW),
        (order, 0, STRIDE, ORDER_BUFFER_BYTES as usize),
    ];
    if !t._res_init.usage().contains(U::COPY_SRC)
        || sources
            .iter()
            .any(|(src, from, _, len)| !src.usage().contains(U::COPY_SRC) || src.size() < (*from + *len) as u64)
    {
        return Unavailable("source_not_readable");
    }
    for (src, from, to, len) in sources {
        enc.copy_buffer_to_buffer(src, from as u64, dst, base + to as u64, len as u64);
    }
    for (i, &point) in uv.iter().enumerate() {
        let at = base + (CELLS + i * CELL) as u64;
        let xy = half_pixel(point, size);
        let src = u64::from(xy[1] * size[0] + xy[0]) * PICK as u64;
        enc.copy_buffer_to_buffer(&t._res_init, src, dst, at, PICK as u64);
        copy_texel(enc, dst, at + SURFACE as u64, xy, &t._surf[parity]);
        copy_texel(enc, dst, at + RAW as u64, xy, &t._rad_raw);
        copy_texel(enc, dst, at + RESOLVED as u64, xy, &t.rad_out);
        if let Some((carried, kept)) = history {
            copy_texel(enc, dst, at + CARRIED as u64, xy, carried);
            copy_texel(enc, dst, at + KEPT as u64, xy, kept);
        }
    }
    Capture::Recorded {
        dispatch: locked.frame_idx.wrapping_sub(1),
        size,
        parity,
        history: mode.history,
        top: mode.top,
        history_input: pass.shadow_history_input,
        merged,
        lamp_interior: (std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1")
            && std::env::var("EO_LAMP_SERIES").as_deref() == Ok("1"))
            .then(|| renderer.look.compiled_features().rt_interior_emitters_active()),
    }
}

fn source(data: &[u8], rank: u32) -> Result<Value> {
    let pos = STRIDE + rank as usize * 4;
    let raw = bytemuck::pod_read_unaligned::<u32>(&data[pos..pos + 4]);
    let at = TABLE + raw as usize * ROW;
    let words = bytemuck::pod_read_unaligned::<[u32; 16]>(&data[at..at + ROW]);
    let offset = STRIDE + ORDER + rank as usize * ORDER_RANK_RECORD_BYTES as usize;
    let witness = bytemuck::pod_read_unaligned::<[u32; 17]>(&data[offset..offset + 68]);
    let domain = if f32::from_bits(words[15]) < -500. { words[15] } else { 1 };
    ensure!(witness[..15] == words[..15] && witness[15] == domain && witness[16] <= 1, "stale DI clip light payload");
    Ok(json!({"raw":raw, "words":words, "matches_previous":witness[16] == 1}))
}

// The selected ranks alone cannot count a dense set of staged lights.
// Read the same bounded prefix as the shader. Keep the census and all
// eligible point slots separate from the sparse selected-rank evidence.
fn point_table(data: &[u8], attempted: u32, interior: bool) -> Result<Value> {
    let count = (attempted as usize).min(LIMIT);
    let rows = bytemuck::pod_collect_to_vec::<_, GpuLight>(&data[TABLE..TABLE + count * ROW]);
    let census = source_census(&rows, attempted, interior, None)?;
    let mut points = std::collections::BTreeMap::new();
    for rank in 0..count {
        let pos = STRIDE + rank * 4;
        let raw = bytemuck::pod_read_unaligned::<u32>(&data[pos..pos + 4]) as usize;
        let bits = census["eligible_words"][raw / 32].as_u64().ok_or_else(|| anyhow!("DI point mask"))?;
        if rows[raw].kind == 2 && bits & (1 << (raw % 32)) != 0 {
            points.insert(rank, source(data, rank as u32)?);
        }
    }
    Ok(json!({"census":census, "points":points}))
}

impl Capture {
    pub(crate) fn read(&self, frame: u64, uv: &[[f32; 2]], data: &[u8]) -> Result<Value> {
        let (dispatch, size, parity, history, top, history_input, merged, lamp_interior) = match *self {
            Self::Unavailable(reason) => return Ok(json!({"state":"unavailable","reason":reason,"frame":frame})),
            Self::Recorded { dispatch, size, parity, history, top, history_input, merged, lamp_interior } => {
                (dispatch, size, parity, history, top, history_input, merged, lamp_interior)
            }
        };
        ensure!(data.len() as u64 == bytes(uv.len()), "DI clip size");
        let u = bytemuck::pod_read_unaligned::<RestirUniform>(&data[..UNIFORM]);
        let capacity = bytemuck::pod_read_unaligned::<f32>(&data[UNIFORM + 8..UNIFORM + 12]);
        ensure!(u.size == size && u.params[0] == dispatch && capacity == LIMIT as f32, "DI clip dispatch");
        ensure!(
            (u.params[1] >> 16) == u32::from(top)
                && (!history || u.params[3] == u32::from(history_input))
                && (!history_input || (history && u.cam_pos_valid[3] == 1.)),
            "DI clip history input"
        );
        let attempted = bytemuck::pod_read_unaligned::<u32>(&data[PREFIX - 4..PREFIX]);
        let count = (attempted as usize).min(LIMIT);
        validate_ranks(data, 0, count)?;
        let mut sources = std::collections::BTreeMap::new();
        let mut taps = Vec::with_capacity(uv.len());
        for (&point, bytes) in uv.iter().zip(data[CELLS..].chunks_exact(CELL)) {
            let pick = bytemuck::pod_read_unaligned::<DiReservoir>(&bytes[..PICK]);
            validate_pick(pick, count, top)?;
            let mut ranks = vec![];
            if pick.m != 0 {
                ranks.push(pick.w as u32);
                if top {
                    ranks.extend([pick.m & 2047, (pick.m >> 11) & 2047].into_iter().filter(|&r| r != 2047));
                }
                if pick.light_idx != INVALID_LIGHT {
                    ranks.push(pick.light_idx);
                }
                for &rank in &ranks {
                    sources.insert(rank, source(data, rank)?);
                }
            }
            let surface = bytemuck::pod_read_unaligned::<[f32; 4]>(&bytes[SURFACE..SURFACE + 16]);
            ensure!(surface.iter().all(|v| v.is_finite()), "DI clip surface");
            let texel = |offset: usize| -> Result<[f32; 4]> {
                let values = bytemuck::pod_read_unaligned::<[u16; 4]>(&bytes[offset..offset + 8])
                    .map(crate::scene_light::f16_to_f32);
                ensure!(values.iter().all(|v| v.is_finite()), "DI clip tap");
                Ok(values)
            };
            let raw = texel(RAW)?;
            if history {
                source::history_share(raw[3])?;
            }
            let mut tap = json!({
                "cell": half_pixel(point, size), "surface":surface, "ranks":ranks,
                "free":[pick.light_pos_x,pick.light_pos_y,pick.light_pos_z],
                "raw":raw, "resolved":texel(RESOLVED)?,
            });
            if history {
                tap["carried"] = json!(texel(CARRIED)?);
                tap["kept"] = json!(texel(KEPT)?);
            }
            taps.push(tap);
        }
        let mut result = json!({
            "state":"measured", "frame":frame, "dispatch":dispatch, "size":size, "parity":parity,
            "merged":merged, "history":history, "history_input":history_input, "top":top,
            "attempted":attempted, "capacity":LIMIT, "sources":sources, "taps":taps,
            "scope":"Sampled ranks in shader order and their raw record words, without persistent emitter IDs. With history, raw stores free RGB and a visibility share. A moving hit uses a negative share or 2 for fully blocked. Without history, raw stores shaded RGB."
        });
        if history {
            result["mover_encoding"] = json!(source::MOVER_ENCODING);
        }
        if let Some(interior) = lamp_interior {
            result["point_table"] = point_table(data, attempted, interior)?;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn payload() -> (Capture, Vec<u8>) {
        let size = [3, 2, 7, 4];
        let mut data = vec![0; bytes(1) as usize];
        let u = RestirUniform {
            params: [3, crate::restir_di::M_INIT, 20, 1],
            size,
            cam_pos_valid: [0., 0., 0., 1.],
            ..bytemuck::Zeroable::zeroed()
        };
        data[..UNIFORM].copy_from_slice(bytemuck::bytes_of(&u));
        data[UNIFORM + 8..UNIFORM + 12].copy_from_slice(&1024f32.to_ne_bytes());
        data[PREFIX - 4..PREFIX].copy_from_slice(&2u32.to_ne_bytes());
        for (rank, raw) in [1u32, 0].into_iter().enumerate() {
            let light = GpuLight {
                pos: [rank as f32, 4., 0.],
                intensity: 128.,
                color: [1., 0., 0.],
                range: 6.,
                kind: 2,
                pad: -994.,
                ..Default::default()
            };
            let a = TABLE + raw as usize * ROW;
            data[a..a + ROW].copy_from_slice(bytemuck::bytes_of(&light));
            data[STRIDE + rank * 4..STRIDE + rank * 4 + 4].copy_from_slice(&raw.to_ne_bytes());
            let b = STRIDE + ORDER + rank * ORDER_RANK_RECORD_BYTES as usize;
            data[b..b + ROW].copy_from_slice(bytemuck::bytes_of(&light));
            data[b + ROW..b + ROW + 4].copy_from_slice(&1u32.to_ne_bytes());
        }
        let pick = DiReservoir { m: crate::restir_di::M_INIT, light_pos_x: 1., ..Default::default() };
        data[CELLS..CELLS + PICK].copy_from_slice(bytemuck::bytes_of(&pick));
        let tap = Capture::Recorded {
            dispatch: 3,
            size,
            parity: 0,
            history: true,
            top: false,
            history_input: true,
            merged: true,
            lamp_interior: None,
        };
        (tap, data)
    }

    #[test]
    fn clip_di_lamp_table_uses_all_eligible_point_ranks_and_checks_unsampled_payloads() {
        let (mut tap, mut data) = payload();
        let uv = [[0.43, 0.25]];
        assert!(tap.read(17, &uv, &data).unwrap().get("point_table").is_none());
        if let Capture::Recorded { lamp_interior, .. } = &mut tap {
            *lamp_interior = Some(false);
        }
        let out = tap.read(17, &uv, &data).unwrap();
        assert_eq!(out["sources"].as_object().unwrap().len(), 1);
        let table = &out["point_table"];
        assert_eq!(table["census"]["eligible_by_kind"]["2"], 2);
        assert_eq!(table["points"]["0"], out["sources"]["0"]);
        assert_eq!(table["points"]["1"]["raw"], 0);
        // Raw slot zero is rank one, absent from all sampled picks.
        let intensity = TABLE + 12;
        data[intensity..intensity + 4].copy_from_slice(&64f32.to_ne_bytes());
        assert!(tap.read(17, &uv, &data).is_err());
        data[intensity..intensity + 4].fill(0);
        let witness = STRIDE + ORDER + ORDER_RANK_RECORD_BYTES as usize + 12;
        data[witness..witness + 4].fill(0);
        let off = tap.read(17, &uv, &data).unwrap();
        assert_eq!(off["point_table"]["census"]["eligible_words"], json!([2]));
        assert_eq!(off["point_table"]["points"], off["sources"]);
    }

    #[test]
    fn clip_di_requires_a_sampled_fresh_scene_clip() {
        let mut args = ["--clip", "--restir-di", "--scene-light-capture", "--light-samples", "--lamp-pick-fresh"]
            .map(String::from);
        assert!(requested(&args));
        for i in 0..args.len() {
            let mut missing = args.clone();
            missing[i] = "--unused".into();
            assert!(!requested(&missing));
        }
        args[0] = "--shots".into();
        assert!(!requested(&args));
        assert!(!requested_for(&args, true));
        args[0] = "--play".into();
        assert!(!requested(&args));
        assert!(requested_for(&args, true));
        args[4] = "--no-lamp-pick-fresh".into();
        assert!(!requested_for(&args, true));
    }

    #[test]
    fn clip_di_decodes_only_current_selected_ranks_and_rejects_stale_tails() {
        let (tap, data) = payload();
        let uv = [[0.43, 0.25]];
        let read = |data: &[u8]| tap.read(17, &uv, data);
        let out = read(&data).unwrap();
        assert_eq!(out["mover_encoding"], "signed");
        let mut corrupt = data.clone();
        let at = CELLS + RAW + 6;
        corrupt[at..at + 2].copy_from_slice(&0x4080u16.to_ne_bytes()); // old offset share 2.25
        assert!(read(&corrupt).is_err());
        assert_eq!(out["sources"].as_object().unwrap().len(), 1);
        assert_eq!(out["sources"]["0"]["raw"], 1);
        assert_eq!(out["sources"]["0"]["matches_previous"], true);
        assert_eq!(out["taps"][0]["cell"], json!([1, 0]));
        assert_eq!(out["taps"][0]["ranks"], json!([0]));
        assert!(read(&data[..data.len() - 1]).is_err());
        for offset in [128 + 16 + 16, STRIDE, STRIDE + ORDER, STRIDE + ORDER + 60, CELLS + 8] {
            let mut bad = data.clone();
            bad[offset] ^= 1;
            assert!(read(&bad).is_err(), "accepted altered byte {offset}");
        }
        let unavailable = Capture::Unavailable("subrect").read(17, &uv, &[]).unwrap();
        assert!(unavailable.get("taps").is_none());
        assert_eq!(unavailable["frame"], 17);
    }

    #[test]
    fn clip_di_copy_reads_selected_texels_in_the_existing_map_gpu() {
        let options = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).unwrap();
        let d = &ctx.device;
        let (tap, data) = payload();
        let offset = PITCH;
        let dst = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (offset + data.len()) as u64,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&dst, offset as u64, &data);
        let mut enc = d.create_command_encoder(&Default::default());
        let size = wgpu::Extent3d { width: 3, height: 2, depth_or_array_layers: 1 };
        for (loc, format) in [
            (SURFACE, wgpu::TextureFormat::Rgba32Float),
            (RAW, wgpu::TextureFormat::Rgba16Float),
            (RESOLVED, wgpu::TextureFormat::Rgba16Float),
            (CARRIED, wgpu::TextureFormat::Rgba16Float),
            (KEPT, wgpu::TextureFormat::Rgba16Float),
        ] {
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let mut dst_texel = tex.as_image_copy();
            dst_texel.origin.x = 1;
            let color = [0., 1., 0., 4f32];
            let half = [0x3c00u16, 0, 0, 0x3c00];
            let contents: &[u8] = if loc == SURFACE { bytemuck::cast_slice(&color) } else { bytemuck::cast_slice(&half) };
            ctx.queue.write_texture(
                dst_texel,
                contents,
                Default::default(),
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            copy_texel(&mut enc, &dst, (offset + CELLS + loc) as u64, [1, 0], &tex.create_view(&Default::default()));
        }
        ctx.queue.submit([enc.finish()]);
        let mapped = crate::read_mapped(&ctx, &dst).unwrap();
        let out = tap.read(27, &[[0.43, 0.25]], &mapped[offset..]).unwrap();
        let sample = &out["taps"][0];
        assert_eq!(sample["surface"], json!([0., 1., 0., 4.]));
        for name in ["raw", "resolved", "carried", "kept"] {
            assert_eq!(sample[name], json!([1., 0., 0., 1.]));
        }
    }
}

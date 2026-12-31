//! Surveyed wheel stops use the resident street material and its physical curb
//! surface tags. The separate object range is a solid to the pedestrian probe.
use super::{Geometry, GpuObject, ObjectKind, StreetPalette, StreetVertexSemantics, Vertex, street};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde_json::Value;
use std::collections::BTreeSet;

fn geometry(row: &Value, origin: [f64;3]) -> Result<[[DVec3;4];3]> {
    let base: [[f64;3];4] = serde_json::from_value(row["base_en_xyz"].clone())?;
    let size: [f64;2] = serde_json::from_value(row["size_m"].clone())?;
    let point: [f64;2] = serde_json::from_value(row["source_xz"].clone())?;
    let inset: [f64;2] = serde_json::from_value(row["inset_m"].clone())?;
    let shoulder = row["shoulder_m"].as_f64().context("wheel stop shoulder")?;
    let height = row["height_m"].as_f64().context("wheel stop height")?;
    ensure!(height>shoulder && shoulder>0.0 && height<0.3 && inset.iter().zip(size)
        .all(|(i,s)| *i>0. && 2.0*i<s), "invalid stop section");
    let bottom = base.map(|[x,y,z]|DVec3::new(origin[0]+x,origin[1]+z,origin[2]-y));
    let center = bottom.iter().sum::<DVec3>() * 0.25;
    let width = bottom[1]-bottom[0];
    let depth = bottom[3]-bottom[0];
    let plan = |q: DVec3| q.x.hypot(q.z);
    ensure!(bottom.iter().all(|v| v.is_finite()) && (center.x-point[0]).hypot(center.z-point[1])<1e-7
        && (plan(width)-size[0]).abs()<1e-7 && (plan(depth)-size[1]).abs()<1e-7
        && width.cross(depth).y > 0.0, "wheel stop dimensions or base pose");
    let shoulder_ring = bottom.map(|p|p+DVec3::Y*shoulder);
    let top = std::array::from_fn(|i| {
        let u = if i==0 || i==3 {1.0} else {-1.0};
        let v = if i<2 {1.0} else {-1.0};
        bottom[i]+width*(u*inset[0]/size[0])+depth*(v*inset[1]/size[1])+DVec3::Y*height
    });
    Ok([bottom,shoulder_ring,top])
}

fn face(geometry: &mut Geometry, points: [DVec3;4], top: bool, seed: u32) -> Result<()> {
    let edge = points[1]-points[0];
    let rise = points[3]-points[0];
    let normal = edge.cross(rise).normalize();
    ensure!(normal.is_finite() && edge.length()>0. && rise.length()>0., "degenerate stop face");
    let u = edge.normalize();
    let v = normal.cross(u);
    let kind = if top { street::sem_kind::CURB_TOP } else { street::sem_kind::CURB_FACE };
    let class = if top { street::class::KERB_TOP } else { street::class::KERB_FACE };
    let start = u32::try_from(geometry.vertices.len())?;
    for p in points {
        let r = p-points[0];
        geometry.vertices.push(Vertex {
            pos:p.as_vec3().to_array(),
            normal:eo_assets::glb::pack_normal(normal.as_vec3()),
            color:eo_render::scene::rgba(176,173,165)&0x00ff_ffff | (u32::from(class)<<24),
        });
        geometry.semantics.push(StreetVertexSemantics {
            surface_kind:kind, uv:[r.dot(u) as f32,r.dot(v) as f32], wear_seed:seed,
            wheel_path_coord:-2.,stop_line_dist_m:-1.,gutter_dist_m:-1.,
            flags:street::sem_flags::VALID,
            ..Default::default()
        });
    }
    geometry.indices.extend([start,start+1,start+2,start,start+2,start+3]);
    Ok(())
}

pub(super) fn add(geo: &mut Geometry, furniture: &Value, origin: [f64;3], palette: StreetPalette) -> Result<()> {
    let Some(rows) = furniture.get("wheel_stops") else { return Ok(()) };
    let mut seen = BTreeSet::new();
    for row in rows.as_array().context("expected wheel stop rows")? {
        let id = row["id"].as_str().context("wheel stop id")?;
        ensure!(seen.insert(id), "duplicate wheel stop {id}");
        let fixture = geometry(row, origin).with_context(||format!("wheel stop {id}"))?;
        let seed = id.bytes().fold(0u32, |h,c| h.wrapping_mul(33).wrapping_add(c as u32));
        let start = u32::try_from(geo.indices.len())?;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in fixture.iter().flatten() {
            lo=lo.min(p.as_vec3());
            hi=hi.max(p.as_vec3());
        }
        let [a,b,c,d] = fixture[0];
        face(geo,[d,c,b,a],false,seed)?;
        for pair in fixture.windows(2) {
            for i in 0..4 {
                let j=(i+1)%4;
                face(geo,[pair[0][i],pair[0][j],pair[1][j],pair[1][i]],false,seed)?;
            }
        }
        face(geo,fixture[2],true,seed)?;
        let mut object=GpuObject::new(ObjectKind::Street,lo.to_array(),hi.to_array(),start,
            u32::try_from(geo.indices.len())?-start,0);
        object.material=palette.base;
        geo.solid_furniture.insert(start);
        geo.objects.push(object);
    }
    println!("wheel stops: {} surveyed concrete fixtures",seen.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn surveyed_stops_register_as_solid_street_furniture() -> Result<()> {
        let mut mesh=Geometry::default();
        let record=json!({"id":"a","source_xz":[1.,2.],"size_m":[0.9144,0.2032],
            "base_en_xyz":[[-0.4572,-0.1016,0.],[0.4572,-0.1016,0.],
                [0.4572,0.1016,0.],[-0.4572,0.1016,0.]],
            "inset_m":[0.04,0.027],"shoulder_m":0.065,"height_m":0.110});
        let origin=[1.,4.,2.];
        add(&mut mesh,&json!({}),origin,StreetPalette::new(1))?;
        assert!(mesh.vertices.is_empty());
        add(&mut mesh,&json!({"wheel_stops":[record]}),origin,StreetPalette::new(1))?;
        assert_eq!(mesh.objects.len(),1);
        assert_eq!(mesh.indices.len(),60);
        assert_eq!(mesh.vertices.len(),mesh.semantics.len());
        assert!(mesh.solid_furniture.contains(&mesh.objects[0].first_index));
        assert!((mesh.objects[0].max[1]-4.11).abs()<1e-6);
        assert!(mesh.semantics.iter().all(|s| s.flags & street::sem_flags::VALID != 0));
        Ok(())
    }
}

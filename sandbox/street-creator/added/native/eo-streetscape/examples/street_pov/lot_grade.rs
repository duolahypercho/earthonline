//! Preserve street grades at exterior lot boundaries without raising terrain through paving.
use super::*;
use eo_streetscape::geom2d::{bbox,bboxes_overlap,poly_difference,project_point_to_segment};

/// A public right-of-way cut can split a single straight facade into
/// sub-metre chords. Restore planar runs (maximum change 6 mm, below the
/// facade mesher's 8 mm tolerance). Retain every real turn and recess.
pub(super) fn planar_runs(poly:&[P2])->Vec<P2> {
    if poly.len()<5 {return poly.to_vec();}
    fn chord(v:&[P2],out:&mut Vec<P2>){
        let n=v.len()-1;
        let mut err=0.006;
        let mut split=0;
        for i in 1..n {
            let d=project_point_to_segment(v[i],v[0],v[n]).2;
            if d>err {split=i;err=d;}
        }
        if split==0 {out.push(v[0]);}
        else {chord(&v[..=split],out);chord(&v[split..],out);}
    }
    // Start at an extreme vertex, not half way along a possible door jamb.
    let first=(0..poly.len()).min_by(|&a,&b|poly[a][0].total_cmp(&poly[b][0])
        .then(poly[a][1].total_cmp(&poly[b][1]))).unwrap();
    let work:Vec<_>=(0..=poly.len()).map(|i|poly[(first+i)%poly.len()]).collect();
    let mut out=Vec::new();
    chord(&work,&mut out);
    if out.len()<3 || out.len()==poly.len() {return poly.to_vec();}
    for i in 0..out.len(){
        for j in i+2..out.len(){
            if i==0 && j+1==out.len(){continue;}
            if eo_streetscape::geom2d::intersect_segments(out[i],out[i+1],out[j],out[(j+1)%out.len()],1e-8).is_some(){
                return poly.to_vec();
            }
        }
    }
    out
}

/// A very acute wedge left by a right-of-way cut can be thinner than the
/// facade itself. Cut it across the angle bisector, always inside the lot.
pub(super) fn trim_noses(poly:&[P2]) -> Vec<P2> {
    let mut cutters = Vec::new();
    let n=poly.len();
    for i in 0..n {
        let p=poly[i];
        let left=sub(poly[(i+n-1)%n],p);
        let right=sub(poly[(i+1)%n],p);
        let a=normalize(left);
        let b=normalize(right);
        if a[0]*b[1]-a[1]*b[0]>=0.0 {continue;}
        let cos=a[0]*b[0]+a[1]*b[1];
        if cos<0.77 {continue;}
        let axis=normalize(add(a,b));
        let unit=right_normal(axis);
        // Leave room for a 28 cm wall on either side of the cut.
        let length=(0.295*((1.0+cos)/(1.000001-cos)).sqrt()).min(1.9);
        let point=|u:f64,v:f64| add(add(p,scale(axis,u)),scale(unit,v));
        cutters.push(vec![point(-0.04,-0.37),point(length,-0.37),point(length,0.37),point(-0.04,0.37)]);
    }
    if cutters.is_empty(){return poly.to_vec();}
    let mut pieces=poly_difference(poly,&cutters).into_iter().filter(|s|s.holes.is_empty());
    if let Some(s)=pieces.next(){
        if pieces.next().is_none() && polygon_area(&s.outer)>0.90*polygon_area(poly) {
            return s.outer;
        }
    }
    poly.to_vec()
}

/// Clip the *terrain*, never the street. Exact curb/footway intersections
/// become new vertices in the two grid triangles. An exposed pavement edge
/// sits 12 mm above the adjoining soil. Preserve the terrain below bridges.
pub(super) fn cut_cell(
    grid:&SpatialTriGrid, corners:[[f32;3];4], elevation: impl Fn(P2)->f64, sink:&mut GlbMeshBucket,
    tint:[u8;4]
)->bool {
    let pts=corners.map(|v|[v[0] as f64, -(v[2] as f64)]);
    let bb=bbox(&pts);
    let cell=|v:f64| (v/grid.cell_m).floor() as i32;
    let mut ids=Vec::new();
    for x in cell(bb.0[0]-0.02)..=cell(bb.1[0]+0.02){
        for y in cell(bb.0[1]-0.02)..=cell(bb.1[1]+0.02){
            if let Some(list)=grid.cells.get(&(x,y)){ids.extend_from_slice(list);}
        }
    }
    if ids.is_empty(){return false;}
    ids.sort_unstable();
    ids.dedup();
    let mut clips=Vec::new();
    let mut faces=Vec::new();
    for i in ids{
        let tri=&grid.tris[i];
        if !bboxes_overlap(bb,(tri.min_xy,tri.max_xy),0.002){continue;}
        let foot=tri.v.map(|v|[v[0],v[1]]);
        if polygon_area(&foot)<1e-6 {continue;}
        let closest=[(bb.0[0]+bb.1[0])*0.5,(bb.0[1]+bb.1[1])*0.5];
        let z=elevation(closest);
        if tri.v.iter().all(|v|v[2]>z+2.15) || tri.v.iter().all(|v|v[2]<z-1.4){continue;}
        clips.push(foot.to_vec());
        faces.push(tri);
    }
    if faces.is_empty() {return false;}
    let vertex=|p:P2| {
        let base=elevation(p);
        let mut height=base;
        let mut found=false;
        for tri in &faces{
            for k in 0..3{
                let a=tri.v[k];
                let b=tri.v[(k+1)%3];
                let (_,t,d)=project_point_to_segment(p,[a[0],a[1]],[b[0],b[1]]);
                if d>0.0003 {continue;}
                let z=a[2]+(b[2]-a[2])*t-0.012;
                if (base-z).abs()<1.7 && (!found || z>height){
                    height=z;
                    found=true;
                }
            }
        }
        [p[0] as f32,height as f32,-p[1] as f32]
    };
    for idx in [[0,1,2],[0,2,3]]{
        let subject=idx.map(|k|pts[k]);
        for part in poly_difference(&subject,&clips){
            let (vs,ts)=triangulate_polygon(&part.outer,&part.holes);
            let positions=vs.into_iter().map(vertex).collect::<Vec<_>>();
            for tr in ts {
                let mut xyz=tr.map(|k|positions[k]);
                let [a,b,c]=xyz.map(Vec3::from_array);
                let mut norm=(b-a).cross(c-a);
                if norm.y.abs()<1e-8 {continue;}
                if norm.y<0.0{xyz.swap(1,2);norm=-norm;}
                let uv=xyz.map(|v|[v[0],v[2]]);
                sink.push_tri(xyz,[norm.normalize().to_array();3],uv,[tint;3],None);
            }
        }
    }
    true
}

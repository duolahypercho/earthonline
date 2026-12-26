//! Carry registered median wheel stops through one surface fit for both viewers.
//! The survey measures plan size and position. The section and alignment
//! along the sequence of fixtures are reconstructed, never stall markings.
use super::{game_xz_to_blender_xy, observations::Observations, P2, SpatialTriGrid, SurfaceTag};
use anyhow::{Context, Result, ensure};
use eo_streetscape::ingest::{MedianStall, ParkingFixture};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const HEIGHT: f64 = 0.110;
const SHOULDER: f64 = 0.065;
const END_INSET: f64 = 0.040;
const SIDE_INSET: f64 = 0.027;

fn stall_number(row: &Value) -> Option<u32> {
    let note = row["loc_spec"].as_str()?.to_ascii_uppercase();
    let (before, _) = note.split_once(" H/C STALL")?;
    let at = before.split_whitespace().last()?.trim_start_matches('#');
    let number = at.trim_end_matches(['S','T','N','D','R','H']).parse().ok()?;
    (number > 0).then_some(number)
}

fn matches(row: &Value, fixture: &ParkingFixture) -> bool {
    let Some(size) = row["sign_size"].as_str().and_then(|s| s.split_once('X')) else { return false };
    let measured = [size.0, size.1].map(|s| s.parse::<f64>().ok().map(|v| v * 0.0254));
    row["asset_id"] == fixture.asset
        && row["status_code"] == "IS"
        && serde_json::from_value::<P2>(row["point"].clone()).ok() == Some(fixture.point)
        && measured.into_iter().zip(fixture.size_m).all(|(m, s)| m.is_some_and(|v| (v-s).abs()<1e-7))
}

fn paired(stall: &MedianStall, pole: &Value, stop: &Value) -> bool {
    let island = |row: &Value| {
        row["corner_side_facing"].as_str().is_some_and(|s| s.starts_with("CENTER ISLAND"))
            || row["loc_spec"].as_str().is_some_and(|s| s.split_whitespace().any(|w| w == "CI"))
    };
    let distance = (stall.post.point[0]-stall.stop.point[0]).hypot(stall.post.point[1]-stall.stop.point[1]);
    matches(pole, &stall.post) && matches(stop, &stall.stop)
        && pole["cnn"].as_str().is_some_and(|s| !s.is_empty()) && pole["cnn"] == stop["cnn"]
        && pole["streetname"] == stop["streetname"] && island(pole) && island(stop)
        && pole["sign_code"] == "R99C(CA).0001" && stop["legend"] == "WHEEL STOP"
        && stall_number(pole) == Some(stall.number) && stall_number(stop) == Some(stall.number)
        && (0.1..=2.0).contains(&distance)
        && stall.stop.size_m[0] > 2.0 * END_INSET && stall.stop.size_m[1] > 2.0 * SIDE_INSET
}

pub(super) struct Survey<'a> {
    pub(super) stall: &'a MedianStall,
    zone: u64,
    axis: P2,
}

pub(super) fn registered(source: &Observations) -> Result<Vec<Survey<'_>>> {
    let mut fixtures = Vec::new();
    let mut ids = BTreeSet::new();
    for profile in source.curb_profiles.values() {
        let Some(parking) = profile.divider.as_ref().and_then(|d| d.median_parking.as_ref()) else { continue };
        let mut numbers = BTreeSet::new();
        let mut stalls: Vec<_> = parking.fixtures.iter().collect();
        stalls.sort_by_key(|s| s.number);
        ensure!(stalls.len() >= 2 && parking.zone > 0, "missing measured parking row");
        let a = stalls.first().unwrap().stop.point;
        let b = stalls.last().unwrap().stop.point;
        let len = (b[0]-a[0]).hypot(b[1]-a[1]);
        ensure!(len > 0.0, "degenerate wheel stop alignment");
        let axis = [(b[0]-a[0])/len, (a[1]-b[1])/len];
        for stall in stalls {
            ensure!(numbers.insert(stall.number) && ids.insert(&stall.stop.asset)
                && ids.insert(&stall.post.asset), "duplicate parking fixture");
            let row = |id: &str| source.survey_signs.iter().find(|v| v["asset_id"] == id)
                .with_context(|| format!("missing parking inventory {id}"));
            ensure!(paired(stall, row(&stall.post.asset)?, row(&stall.stop.asset)?),
                "unverified stall {}", stall.number);
            ensure!(source.hardware.iter().any(|v| v["id"] == stall.stop.asset
                && v["label"] == "WHEEL STOP"
                && serde_json::from_value::<P2>(v["point"].clone()).ok() == Some(stall.stop.point)),
                "wheel stop {} missing from hardware ledger", stall.stop.asset);
            fixtures.push(Survey { stall, zone: parking.zone, axis });
        }
    }
    fixtures.sort_by_key(|f| (f.zone, f.stall.number));
    Ok(fixtures)
}

pub(super) fn is_registered_post(plates: &[Value], survey: &[Survey<'_>]) -> bool {
    let [p] = plates else { return false };
    p["record"] == "SFMTA" && p["code"] == "R99C(CA).0001"
        && survey.iter().any(|s| p["id"] == s.stall.post.asset
            && serde_json::from_value::<P2>(p["point"].clone()).ok() == Some(s.stall.post.point))
}

// A four-corner bed follows the road crossfall. Reject a seat that spans a
// curb or a grade break, and keep the top parallel to the mean ground plane.
fn seat(center: P2, axis: P2, size: P2, sample: impl Fn(P2) -> Option<f64>) -> Result<[[f64; 3]; 4]> {
    let [w, d] = size;
    let point = |u: f64, v: f64| [center[0]+u*w*axis[0]-v*d*axis[1], center[1]+u*w*axis[1]+v*d*axis[0]];
    let mut corners = [[0.; 3]; 4];
    for (i, (u, v)) in [(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)].into_iter().enumerate() {
        let p = point(u, v);
        corners[i] = [p[0],p[1],sample(p).context("wheel stop off parking surface")?];
    }
    for u in [-0.5, 0., 0.5] {
        for v in [-0.5, 0., 0.5] {
            let p = point(u,v);
            let z = sample(p).context("unsupported wheel stop")?;
            let bed = (0.5-v)*((0.5-u)*corners[0][2]+(0.5+u)*corners[1][2])
                + (0.5+v)*((0.5-u)*corners[3][2]+(0.5+u)*corners[2][2]);
            ensure!((z-bed).abs() < 0.003, "wheel stop spans a grade break");
        }
    }
    Ok(corners)
}

pub(super) fn place(survey: &[Survey<'_>], grid: &SpatialTriGrid, origin: [f64; 3]) -> Result<Vec<Value>> {
    survey.iter().map(|s| {
        let f = &s.stall.stop;
        let center = game_xz_to_blender_xy(f.point,origin);
        let base = seat(center, s.axis, f.size_m, |p| {
            let (z, tag) = grid.raycast_down(p[0], p[1], 80.)?;
            matches!(tag, SurfaceTag::Asphalt | SurfaceTag::ParkingLot | SurfaceTag::Gutter).then_some(z)
        }).with_context(|| format!("wheel stop {} on stall {}", f.asset, s.stall.number))?;
        Ok(json!({"id":f.asset,"post_id":s.stall.post.asset,"number":s.stall.number,
            "zone":s.zone,"source_xz":f.point,"size_m":f.size_m,"base_en_xyz":base,
            "shoulder_m":SHOULDER,"height_m":HEIGHT,"inset_m":[END_INSET,SIDE_INSET],
            "measurement_status":"recorded_plan_inferred_profile_and_axis"}))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input() -> (MedianStall, Value, Value) {
        let stall = MedianStall {
            number: 9,
            post: ParkingFixture { asset:"a".into(),point:[3.,4.],size_m:[0.3048,0.6096] },
            stop: ParkingFixture { asset:"b".into(),point:[3.6,4.],size_m:[0.9144,0.2032] },
        };
        let pole = json!({"asset_id":"a","status_code":"IS","cnn":"2","streetname":"A",
            "corner_side_facing":"SOUTH SIDE","loc_spec":"CI 9TH H/C STALL E OF CROSSING",
            "point":[3.,4.],"sign_size":"12X24","sign_code":"R99C(CA).0001"});
        let stop = json!({"asset_id":"b","status_code":"IS","cnn":"2","streetname":"A",
            "corner_side_facing":"CENTER ISLAND","loc_spec":"#9 H/C STALL CI E OF CROSSING",
            "point":[3.6,4.],"sign_size":"36X08","legend":"WHEEL STOP"});
        (stall,pole,stop)
    }
    #[test]
    fn island_note_requires_matching_official_pair() {
        let (stall,mut pole,mut stop)=input();
        assert!(paired(&stall,&pole,&stop));
        stop["loc_spec"]=json!("#8 H/C STALL CI E OF CROSSING");
        assert!(!paired(&stall,&pole,&stop));
        stop["loc_spec"]=json!("#9 H/C STALL CI E OF CROSSING");
        pole["loc_spec"]=json!("9TH H/C STALL E OF CROSSING");
        assert!(!paired(&stall,&pole,&stop));
        pole["loc_spec"]=json!("CI 9TH H/C STALL E OF CROSSING");
        stop["point"]=json!([3.7,4.]);
        assert!(!paired(&stall,&pole,&stop));
    }
    #[test]
    fn wheel_stop_requires_a_continuous_bed() {
        let base=seat([0.,0.],[1.,0.],[0.9144,0.2032],|p|Some(0.02*p[0]+0.01*p[1])).unwrap();
        assert_eq!(base[1][0]-base[0][0],0.9144);
        assert!(seat([0.,0.],[1.,0.],[0.9144,0.2032],|p|(p[1]>0.).then_some(0.)).is_err());
        assert!(seat([0.,0.],[1.,0.],[0.9144,0.2032],|p|Some(p[0].abs()*0.05)).is_err());
    }
}

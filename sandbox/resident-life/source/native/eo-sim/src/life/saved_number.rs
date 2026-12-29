//! Exact reads for resident JSON. Fixture matching and household clocks can
//! depend on the last bit of an f64. Read only these fields from the saved
//! decimal text, leaving the shared world and geometry loaders unchanged.
use serde::{Deserialize, Deserializer, de::Error};
use serde_json::value::RawValue;

fn read<E: Error>(raw: &RawValue) -> Result<f64, E> {
    let value = raw.get().parse::<f64>().map_err(E::custom)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(E::custom("nonfinite resident number"))
    }
}

pub(super) fn scalar<'de, D: Deserializer<'de>>(input: D) -> Result<f64, D::Error> {
    let raw = Box::<RawValue>::deserialize(input)?;
    read(&raw)
}

pub(super) fn optional<'de, D: Deserializer<'de>>(input: D) -> Result<Option<f64>, D::Error> {
    Option::<Box<RawValue>>::deserialize(input)?
        .as_deref()
        .map(read)
        .transpose()
}

pub(super) fn point<'de, D: Deserializer<'de>>(input: D) -> Result<[f64; 2], D::Error> {
    let [x, z] = <[Box<RawValue>; 2]>::deserialize(input)?;
    Ok([read(&x)?, read(&z)?])
}

pub(super) fn point3<'de, D: Deserializer<'de>>(input: D) -> Result<[f64; 3], D::Error> {
    let [x, y, z] = <[Box<RawValue>; 3]>::deserialize(input)?;
    Ok([read(&x)?, read(&y)?, read(&z)?])
}

pub(super) fn points<'de, D: Deserializer<'de>>(input: D) -> Result<[[f64; 2]; 2], D::Error> {
    let [[x, z], [u, v]] = <[[Box<RawValue>; 2]; 2]>::deserialize(input)?;
    Ok([[read(&x)?, read(&z)?], [read(&u)?, read(&v)?]])
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};

    #[derive(Deserialize, Serialize, PartialEq, Debug)]
    struct Saved {
        #[serde(deserialize_with = "super::scalar")]
        hour: f64,
        #[serde(default, deserialize_with = "super::optional")]
        age: Option<f64>,
        #[serde(deserialize_with = "super::point")]
        notice: [f64; 2],
        #[serde(deserialize_with = "super::points")]
        doors: [[f64; 2]; 2],
    }

    #[test]
    fn clocks_and_door_coordinates_survive_every_read() {
        let record = Saved {
            hour: 12.645351851851851,
            age: Some(94495.68333333335),
            notice: [-1940.3233336, 884.8085272],
            doors: [[1. / 60., -1870.86349101103], [-0., f64::MIN_POSITIVE]],
        };
        let bytes = serde_json::to_vec(&record).unwrap();
        let mut copy = bytes.clone();
        for _ in 0..32 {
            let saved = serde_json::from_slice::<Saved>(&copy).unwrap();
            assert_eq!(saved, record);
            copy = serde_json::to_vec(&saved).unwrap();
            assert_eq!(bytes, copy);
        }
    }

    #[test]
    fn district29am_bed_feet_round_trip_exactly() {
        use crate::life::rest::BedResume;

        // Read the original decimals directly. Parsing a JSON Value first
        // would lose the low bit before the archive decoder sees the foot.
        for (resident, walker, home, x) in [
            (8, 1073741832, 45738, "99976.95000000001"),
            (385, 1073742209, 125450, "99919.95000000001"),
            (118, 1073741942, 53571, "99964.15000000001"),
            (548, 1073742372, 132420, "99939.15000000001"),
        ] {
            let bytes = format!(concat!(
                r#"{{"resident":{},"walker":{},"home":{},"slot":0,"foot":[{},0.5,-4.5200000000000005],"#,
                r#""yaw":0.0,"width_m":1.65,"length_m":2.0,"hour":23.99999537037037,"progress":1.0}}"#
            ), resident, walker, home, x).into_bytes();
            let mut copy = bytes.clone();
            for cycle in 0..32 {
                let saved = serde_json::from_slice::<BedResume>(&copy).unwrap();
                copy = serde_json::to_vec(&saved).unwrap();
                assert_eq!(copy, bytes, "resident {resident}, cycle {cycle}");
            }
        }
    }

    #[test]
    fn archive_numbers_reject_non_numeric_or_nonfinite_data() {
        let base = r#"{"hour":17,"age":null,"notice":[0,1],"doors":[[2,3],[4,5]]}"#;
        assert!(serde_json::from_str::<Saved>(base).unwrap().age.is_none());
        assert!(serde_json::from_str::<Saved>(&base.replace("\"age\":null,", "")).is_ok());
        for replacement in ["null", "1e999", "true", "\"17\"", "\"NaN\"", "[]"] {
            assert!(serde_json::from_str::<Saved>(&base.replace("17", replacement)).is_err());
        }
        assert!(serde_json::from_str::<Saved>(&base.replace("[0,1]", "[0,1,2]")).is_err());
        assert!(serde_json::from_str::<Saved>(&base.replace("[4,5]", "[4,false]")).is_err());
    }
}

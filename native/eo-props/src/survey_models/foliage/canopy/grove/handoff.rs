//! A single choice feeds both draws. The landmark group owns its existing
//! near/far hysteresis and floor. Receipts are valid for one pinned frame.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Source {
    kind: &'static str,
    site: &'static str,
    ordinal: usize,
    seed: u32,
    at: [u64; 3],
    height: u64,
    radius: u64,
}

impl Source {
    fn new(site: &'static str, ordinal: usize, t: &Tree) -> Self {
        Self {
            kind: t.species.name,
            site,
            ordinal,
            seed: t.seed,
            at: t.at.map(f64::to_bits),
            height: t.height.to_bits(),
            radius: t.radius.to_bits(),
        }
    }
}

struct Candidate {
    source: Source,
    mesh: EzMesh,
}

impl Candidate {
    fn cook(site: &'static str, ordinal: usize, tree: &Tree, tea: &TeaSprigs) -> Result<Self> {
        Ok(Self {
            source: Source::new(site, ordinal, tree),
            mesh: low_tea(tree, tea)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame {
    serial: u64,
    pose: u64,
    // Both the eye and the full C0 projection, including resolution.
    views: u64,
    residency_epoch: u64,
}

#[derive(Clone, Copy)]
enum View {
    Camera,
    CurrentC0,
}

#[derive(Clone, Copy)]
struct Receipt<'a> {
    candidate: &'a Candidate,
    frame: Frame,
    view: View,
    resident_indices: usize,
    material_ready: bool,
}

#[derive(Clone, Copy)]
enum Sun<'a> {
    Required(Option<Receipt<'a>>),
    // Only after the same bounds / physical caster policy as ordinary shrubs.
    Culled(Source, Frame),
}

enum Owner<'a> {
    LandmarkFar,
    LandmarkNear,
    Paged {
        camera: Receipt<'a>,
        c0: Option<Receipt<'a>>,
    },
}

fn choose<'a>(
    source: Source,
    frame: Frame,
    enabled: bool,
    detailed: bool,
    in_range: bool,
    camera: Option<Receipt<'a>>,
    sun: Sun<'a>,
) -> Owner<'a> {
    if !detailed {
        return Owner::LandmarkFar;
    }
    let ready = |r: &Receipt| {
        r.frame == frame
            && r.candidate.source == source
            && r.material_ready
            && r.resident_indices > 0
            && r.resident_indices == r.candidate.mesh.indices.len()
    };
    let culled = matches!(sun, Sun::Culled(id, stamp) if id == source && stamp == frame);
    if enabled
        && in_range
        && let Some(eye) = camera
        && matches!(eye.view, View::Camera)
        && ready(&eye)
    {
        match sun {
            Sun::Culled(_, _) if culled => {
                return Owner::Paged {
                    camera: eye,
                    c0: None,
                };
            }
            Sun::Required(Some(c0))
                if matches!(c0.view, View::CurrentC0)
                    && ready(&c0)
                    && std::ptr::eq(eye.candidate, c0.candidate) =>
            {
                return Owner::Paged {
                    camera: eye,
                    c0: Some(c0),
                };
            }
            _ => {}
        }
    }
    // Native caster eligibility never suppresses the original owner's shadow.
    Owner::LandmarkNear
}

#[test]
fn paired_ownership() -> Result<()> {
    let tree = Tree {
        at: [8., 52., -21.],
        height: 4.5,
        radius: 2.6,
        species: grove::TEA_TREE,
        seed: 232,
    };
    let tea = tea_sprigs()?;
    let cook = || Candidate::cook("grove-pioneer-park", 7, &tree, &tea);
    for invalid in [
        Tree {
            height: f64::NAN,
            ..tree
        },
        Tree { radius: 0., ..tree },
        Tree {
            at: [0., f64::INFINITY, 0.],
            ..tree
        },
        Tree {
            species: grove::UNDERSTORY,
            ..tree
        },
        Tree {
            species: grove::MONTEREY_PINE,
            ..tree
        },
    ] {
        assert!(Candidate::cook("grove-pioneer-park", 7, &invalid, &tea).is_err());
    }
    let plant = cook()?;
    let reloaded = cook()?;
    let frame = Frame {
        serial: 10,
        pose: 27,
        views: 18,
        residency_epoch: 9,
    };
    let source = plant.source;
    let eye = Receipt {
        candidate: &plant,
        frame,
        view: View::Camera,
        resident_indices: plant.mesh.indices.len(),
        material_ready: true,
    };
    let c0 = Receipt {
        view: View::CurrentC0,
        ..eye
    };
    let sun = Sun::Required(Some(c0));
    let select = |camera, sun| choose(source, frame, true, true, true, camera, sun);
    let original = |owner| assert!(matches!(owner, Owner::LandmarkNear));
    original(choose(source, frame, false, true, true, Some(eye), sun));
    original(choose(source, frame, true, true, false, Some(eye), sun));
    original(choose(
        Source {
            ordinal: 8,
            ..source
        },
        frame,
        true,
        true,
        true,
        Some(eye),
        sun,
    ));
    original(select(None, sun));
    original(select(Some(eye), Sun::Required(None)));
    original(select(Some(c0), Sun::Required(Some(eye))));
    original(select(
        Some(eye),
        Sun::Required(Some(Receipt {
            candidate: &reloaded,
            ..c0
        })),
    ));
    for bad in [
        Receipt {
            frame: Frame { views: 17, ..frame },
            ..eye
        },
        Receipt {
            resident_indices: 0,
            ..eye
        },
        Receipt {
            resident_indices: eye.resident_indices - 3,
            ..eye
        },
        Receipt {
            material_ready: false,
            ..eye
        },
        Receipt {
            frame: Frame { serial: 9, ..frame },
            ..eye
        },
        Receipt {
            frame: Frame { pose: 26, ..frame },
            ..eye
        },
        Receipt {
            frame: Frame {
                residency_epoch: 8,
                ..frame
            },
            ..eye
        },
    ] {
        original(select(Some(bad), sun));
        original(select(
            Some(eye),
            Sun::Required(Some(Receipt {
                view: View::CurrentC0,
                ..bad
            })),
        ));
    }
    let cut = Sun::Culled(source, frame);
    original(select(
        Some(eye),
        Sun::Culled(source, Frame { serial: 9, ..frame }),
    ));
    original(select(None, cut));
    original(choose(source, frame, true, true, false, Some(eye), cut));
    assert!(matches!(
        select(Some(eye), cut),
        Owner::Paged { c0: None, .. }
    ));
    assert!(matches!(
        choose(source, frame, true, false, true, Some(eye), sun),
        Owner::LandmarkFar
    ));
    let Owner::Paged {
        camera,
        c0: Some(shadow),
    } = select(Some(eye), sun)
    else {
        panic!("missing pair")
    };
    assert!(std::ptr::eq(camera.candidate, shadow.candidate));
    assert_eq!(camera.frame, shadow.frame);
    Ok(())
}

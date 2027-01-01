//! Explicit device validation for non-Metal native backends. No lighting
//! feature is enabled here. The requesting passes retain their own switches.
use wgpu::{Backend, DeviceType, Features};

pub const SWITCHES: [&str; 2] = ["--ray-query-preview", "--no-ray-query-preview"];

fn requested(raw: &[String]) -> bool {
    raw.iter()
        .rev()
        .find(|arg| SWITCHES.contains(&arg.as_str()))
        .is_some_and(|arg| *arg == SWITCHES[0])
}

pub fn preview() -> bool {
    requested(crate::rt_gi::process_args())
}

pub(crate) fn eligible(
    backend: Backend,
    kind: DeviceType,
    features: Features,
    wanted: bool,
    preview: bool,
) -> bool {
    if !wanted || !features.contains(Features::EXPERIMENTAL_RAY_QUERY) {
        return false;
    }
    match backend {
        Backend::Metal => true,
        Backend::Dx12 | Backend::Vulkan => {
            preview && matches!(kind, DeviceType::DiscreteGpu | DeviceType::IntegratedGpu)
        }
        #[cfg(test)]
        Backend::Noop => true,
        _ => false,
    }
}

#[test]
fn lumen_query_device_never_implies_a_pass_or_enables_a_software_adapter() {
    let query = Features::EXPERIMENTAL_RAY_QUERY;
    let [on, off] = SWITCHES.map(String::from);
    assert!(!requested(&[]));
    assert!(!requested(&[on.clone(), off.clone()]));
    assert!(requested(&[off, on]));
    for backend in [Backend::Dx12, Backend::Vulkan] {
        for kind in [DeviceType::IntegratedGpu, DeviceType::DiscreteGpu] {
            assert!(!eligible(backend, kind, query, true, false));
            assert!(!eligible(backend, kind, query, false, true));
            assert!(!eligible(backend, kind, Features::empty(), true, true));
            assert!(eligible(backend, kind, query, true, true));
        }
        for kind in [DeviceType::Cpu, DeviceType::VirtualGpu, DeviceType::Other] {
            assert!(!eligible(backend, kind, query, true, true));
        }
    }
    assert!(eligible(
        Backend::Metal,
        DeviceType::IntegratedGpu,
        query,
        true,
        false
    ));
    assert!(!eligible(
        Backend::Gl,
        DeviceType::DiscreteGpu,
        query,
        true,
        true
    ));
}

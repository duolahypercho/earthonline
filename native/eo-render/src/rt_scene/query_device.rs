//! Explicit device validation for non-Metal native backends. No lighting
//! feature is enabled here. The requesting passes retain their own switches.
use wgpu::{Backend, DeviceType, Features};

pub const SWITCHES: [&str; 2] = ["--ray-query-preview", "--no-ray-query-preview"];

pub const SOFTWARE: [&str; 2] = ["--software-rays-only", "--no-software-rays-only"];

fn selected(raw: &[String], pair: [&str; 2]) -> bool {
    raw.iter()
        .rev()
        .find(|arg| pair.contains(&arg.as_str()))
        .is_some_and(|arg| *arg == pair[0])
}

fn requested(raw: &[String]) -> bool {
    selected(raw, SWITCHES)
}

/// Keep the original scene requests so they can resolve to software lighting.
/// This permission applies to device creation, including preview backends.
pub fn software_only() -> bool {
    selected(crate::rt_gi::process_args(), SOFTWARE)
}

pub fn preview() -> bool {
    requested(crate::rt_gi::process_args())
}

/// Respect a specific native driver during a preview. Explicit test masks
/// and regular launches keep their existing selection.
pub(crate) fn backends(default: wgpu::Backends) -> wgpu::Backends {
    if default == wgpu::Backends::PRIMARY && preview() {
        if let Some(mask) = wgpu::Backends::from_env() {
            if (cfg!(any(target_os = "windows", target_os = "linux"))
                && mask == wgpu::Backends::VULKAN)
                || (cfg!(target_os = "windows") && mask == wgpu::Backends::DX12)
            {
                return mask;
            }
        }
    }
    default
}

pub(crate) fn eligible(
    backend: Backend,
    kind: DeviceType,
    features: Features,
    wanted: bool,
    preview: bool,
) -> bool {
    if !wanted || software_only() || !features.contains(Features::EXPERIMENTAL_RAY_QUERY) {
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

/// The native scene reserves these resources before the first play frame.
/// An advertised ray-query bit alone says nothing about those limits.
pub(crate) fn scene_limit(limits: &wgpu::Limits) -> Option<&'static str> {
    // Use the buffer budget exercised by the full native pipeline tests
    // (lumen/layout_tests.rs). Some layouts include extra compute buffers
    // for surface cards, interiors and the active gather.
    if limits.max_storage_buffers_per_shader_stage < 29
        || limits.max_buffers_and_acceleration_structures_per_shader_stage < 29
    {
        Some("native ray layouts require the validated 29-buffer stage budget")
    } else if limits.max_tlas_instance_count < super::MAX_INSTANCES {
        Some("TLAS instance capacity is smaller than the scene table")
    } else if limits.max_acceleration_structures_per_shader_stage == 0 {
        Some("no acceleration structure binding available")
    } else if u64::from(limits.max_blas_primitive_count) < super::STATIC_MODEL_MAX_TRIS
        || (limits.max_blas_geometry_count as usize) < super::STATIC_MODEL_MAX_GEOMS
    {
        Some("BLAS capacity is smaller than a static geometry batch")
    } else if (limits.max_storage_buffer_binding_size as usize) < super::LEAF_TOTAL_WORDS * 4 {
        Some("storage binding is smaller than the scene and foliage buffer")
    } else {
        None
    }
}

#[test]
fn lumen_query_device_checks_the_scene_capacity_before_enabling_queries() {
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 29,
        max_buffers_and_acceleration_structures_per_shader_stage: 29,
        max_tlas_instance_count: super::MAX_INSTANCES,
        max_acceleration_structures_per_shader_stage: 1,
        max_blas_primitive_count: super::STATIC_MODEL_MAX_TRIS as u32,
        max_blas_geometry_count: super::STATIC_MODEL_MAX_GEOMS as u32,
        max_storage_buffer_binding_size: (super::LEAF_TOTAL_WORDS * 4) as _,
        ..Default::default()
    };
    assert_eq!(scene_limit(&limits), None);
    for index in 0..7 {
        let mut small = limits.clone();
        match index {
            0 => small.max_tlas_instance_count -= 1,
            1 => small.max_acceleration_structures_per_shader_stage -= 1,
            2 => small.max_blas_primitive_count -= 1,
            3 => small.max_blas_geometry_count -= 1,
            4 => small.max_storage_buffer_binding_size -= 1,
            5 => small.max_storage_buffers_per_shader_stage -= 1,
            _ => small.max_buffers_and_acceleration_structures_per_shader_stage -= 1,
        }
        assert!(scene_limit(&small).is_some());
    }
}

#[test]
fn lumen_query_device_never_implies_a_pass_or_enables_a_software_adapter() {
    let query = Features::EXPERIMENTAL_RAY_QUERY;
    let [force, normal] = SOFTWARE.map(String::from);
    assert!(!selected(&[], SOFTWARE));
    assert!(!selected(&[force.clone(), normal.clone()], SOFTWARE));
    assert!(selected(&[normal, force, SWITCHES[0].into()], SOFTWARE));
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

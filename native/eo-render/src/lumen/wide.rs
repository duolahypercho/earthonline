//! Indirect dispatches of more than 65,535 groups. The ray waves' kernels take
//! eight listed receivers to a group, so one row of groups holds 524,280
//! receivers, a window of about 1920x1092. Above that the same kernels run over
//! two dimensions of groups: their text is rewritten so that a group's place is
//! `y * 65535 + x` and whoever counts the groups counts both dimensions. The
//! workgroup sizes, the buffers and what each item does stay; at or below the
//! limit nothing is rewritten and no pipeline is added.

/// The kernels over a list, as their modules name them. A module holds some of
/// them.
const KERNELS: [&str; 8] = ["lo_prepare", "rt_wave_rays", "rt_wave_shade_rays", "lh_find_rays", "lh_pick_rays", "lh_light_rays",
    "la_place", "la_resolve"];

/// The places that add a group: (the counter of x, of y, items to a group).
const COUNTERS: [(&str, &str, u32); 3] = [
    ("lp_groups.x", "lp_groups.y", 8),
    ("lh_groups[0]", "lh_groups[1]", 64),
    ("lh_groups[3]", "lh_groups[4]", 64),
];

const ITEM: &str = "@builtin(global_invocation_id) ";

/// The most groups of one dimension.
pub(crate) fn width() -> u32 {
    #[cfg(test)]
    if let Some(width) = TEST_WIDTH.with(std::cell::Cell::get) { return width; }
    65_535
}

/// Whether `items`, `per_group` to a group, need a second dimension.
pub(crate) fn needed(items: u64, per_group: u32) -> bool {
    items.div_ceil(u64::from(per_group)) > u64::from(width())
}

/// `source` for groups in two dimensions, `width` to a row.
pub(crate) fn source(source: &str, width: u32) -> String {
    let mut s = source.to_owned();
    for name in KERNELS {
        let header = format!("fn {name}({ITEM}");
        let Some(at) = s.find(&header) else { continue };
        assert_eq!(s.matches(&header).count(), 1, "wide kernel: {name}");
        let from = at + header.len();
        let item = s[from..from + s[from..].find(':').expect("item type")].to_owned();
        let size_at = s[..at].rfind("@workgroup_size(").expect("workgroup size") + "@workgroup_size(".len();
        let size: u32 = s[size_at..size_at + s[size_at..].find(')').expect("size end")].parse().expect("one dimension");
        let body = at + s[at..].find(") {\n").expect("body") + ") {\n".len();
        s.insert_str(body, &format!("    let {item} = vec3u(la_wg.x + la_wg.y * {}u, 0u, 0u);\n", width * size));
        s.replace_range(from..from + item.len(), "la_wg");
    }
    for (x, y, per_group) in COUNTERS {
        let one = format!("if (i % {per_group}u == 0u) {{ atomicAdd(&{x}, 1u); }}");
        let two = format!("if (i % {per_group}u == 0u) {{ let la_g = i / {per_group}u; \
            atomicMax(&{x}, min(la_g + 1u, {width}u)); atomicMax(&{y}, la_g / {width}u + 1u); }}");
        s = s.replace(&one, &two);
    }
    s.replace("struct LpWaveGroups { x: atomic<u32>, y: u32, z: u32 }",
        "struct LpWaveGroups { x: atomic<u32>, y: atomic<u32>, z: u32 }")
}

#[cfg(test)]
thread_local! { static TEST_WIDTH: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) }; }

/// (tests) Rows of `width` groups inside `body`, so that a small picture takes
/// two dimensions.
#[cfg(test)]
pub(crate) fn with_test_width<R>(width: u32, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_WIDTH.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(TEST_WIDTH.with(|s| s.replace(Some(width))));
    body()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The group counts at 1080p, 1440p and 4K, as the kernels count them and
    /// as their items come out again.
    #[test]
    fn lumen_wide_groups_at_1080p_1440p_and_4k() {
        for (full, wide) in [((1920u32, 1080u32), false), ((2560, 1440), true), ((3840, 2160), true)] {
            let receivers = u64::from(full.0 / 2) * u64::from(full.1 / 2);
            assert_eq!(needed(receivers, 8), wide, "{full:?}");
            // Eight receivers a group, their eight rays the group's 64 items.
            let groups = receivers.div_ceil(8);
            let (x, y) = (groups.min(65_535), (groups - 1) / 65_535 + 1);
            assert!(x <= 65_535 && y <= 65_535 && x * y >= groups, "{full:?}: {x} x {y}");
            assert!(!wide || x == 65_535, "every row but the last is whole");
            // The last ray's group and place give its index back.
            let ray = 8 * receivers - 1;
            let group = ray / 64;
            let (gx, gy) = (group % 65_535, group / 65_535);
            assert!(gx < x && gy < y);
            let global_x = gx * 64 + ray % 64;
            assert_eq!(global_x + gy * 65_535 * 64, ray);
        }
        // Where one row holds them the rows are one: the dispatch is what it was.
        assert_eq!((960u64 * 540).div_ceil(8), 64_800);
        assert!(!needed(524_280, 8) && needed(524_281, 8));
    }

    #[test]
    fn lumen_wide_rewrite_names_the_item_and_both_counters() {
        let text = "struct LpWaveGroups { x: atomic<u32>, y: u32, z: u32 }\n\
            fn a() { if (i % 8u == 0u) { atomicAdd(&lp_groups.x, 1u); } }\n\
            @compute @workgroup_size(64)\nfn rt_wave_rays(@builtin(global_invocation_id) item: vec3<u32>) {\n    use_it(item.x);\n}\n";
        let wide = source(text, 7);
        assert!(wide.contains("fn rt_wave_rays(@builtin(global_invocation_id) la_wg: vec3<u32>) {\n    let item = vec3u(la_wg.x + la_wg.y * 448u, 0u, 0u);\n"), "{wide}");
        assert!(wide.contains("atomicMax(&lp_groups.x, min(la_g + 1u, 7u)); atomicMax(&lp_groups.y, la_g / 7u + 1u)"), "{wide}");
        assert!(wide.contains("y: atomic<u32>") && !wide.contains("atomicAdd(&lp_groups"));
    }
}

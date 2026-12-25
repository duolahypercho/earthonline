//! `--probe-class-turns` without a card: the text without it, every composed form with it through
//! naga and its Metal writer, and the turning's arithmetic.
use super::*;

#[test]
fn without_the_switch_the_probe_shaders_keep_their_class() {
    with(false, || {
        for text in [PARITY, "anything"] {
            assert_eq!(specialize(text.to_owned()), text);
        }
        assert_eq!(code(), 0.0);
        let now = crate::rt_gi::lumen::jitter::with(true, || crate::rt_gi::lumen_source(true, false));
        assert!(!now.contains("lp_turn") && now.contains(PARITY));
    });
    with(true, || assert_eq!(code(), 8.0, "the switch gives the turn every fourth frame"));
}

#[test]
fn class_turns_probe_shaders_validate_and_write_metal_in_every_form() {
    use wgpu::naga;
    for (jitter, even, trace) in [(false, false, false), (true, false, false), (true, false, true), (true, true, false), (true, true, true)] {
        let now = crate::rt_gi::lumen::jitter::with(jitter, || {
            crate::even_classes::with(even, || with(true, || crate::rt_gi::lumen_source(trace, false)))
        });
        assert_eq!(now.contains("fn lp_turn()"), jitter, "jitter {jitter} even {even} trace {trace}");
        assert!(!now.contains(PARITY), "a class that does not turn: jitter {jitter}");
        let module = naga::front::wgsl::parse_str(&now).unwrap_or_else(|e| panic!("{jitter} {even} {trace}: {}", e.emit_to_string(&now)));
        let _info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("sound");
        #[cfg(target_os = "macos")]
        {
            let options = naga::back::msl::Options { lang_version: (3, 1), ..Default::default() };
            naga::back::msl::write_string(&module, &_info, &options, &Default::default()).expect("Metal text");
        }
    }
}

/// The shader's decode of the second coordinate and the turn, in Rust: with the point's part,
/// the even classes' 2 and the value's 4 or 8 added, each is read back; and within the history's
/// 16 frames every tile holds every class for the same number of frames.
#[test]
fn a_tile_holds_every_class_within_the_history() {
    for point in [0.5f32, 1.0 / 32.0, 31.0 / 32.0] {
        for even in [0.0f32, 2.0] {
            for value in 0..3u32 {
                let y = point + even + 4.0 * value as f32;
                assert_eq!((y as u32) >> 2, value);
                assert_eq!((y as u32) & 2 != 0, even > 0.0);
                assert_eq!(y.fract(), point);
            }
        }
    }
    for value in [1u32, 2] {
        for parity in 0..4u32 {
            for first in [0u32, 1, 7, 1000] {
                let mut held = [0u32; 4];
                for frame in first..first + 16 {
                    let turn = if value == 1 { frame } else { frame >> 2 } & 3;
                    held[((parity + turn) & 3) as usize] += 1;
                }
                assert_eq!(held, [4; 4], "value {value} parity {parity} from {first}");
            }
        }
    }
}

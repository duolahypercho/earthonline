// Earth Online change. A disconnected Metal compiler can fail several builds
// in flight. Allow ordinary builds to overlap, then retry each affected build
// once, at once, with the other pipeline builds in this process excluded.
//
// A build the caller cannot do without (`must`) is retried after a pause too: a
// cold start asks for hundreds of large shaders, and the compiler process then
// needs seconds to come back. The pauses hold no lock: every other build, and
// the thread that draws, go on.
use std::{sync::RwLock, time::Duration};

static BUILDS: RwLock<()> = RwLock::new(());

/// Seconds before each further retry of a build that must succeed.
const PAUSES_S: [u64; 3] = [2, 5, 15];

pub(super) fn compile<T, E>(
    must: bool,
    build: impl FnMut() -> Result<T, E>,
    message: impl Fn(&E) -> Option<&str>,
) -> Result<T, E> {
    let pauses: &[u64] = if must { &PAUSES_S } else { &[] };
    compile_after(build, message, pauses, |s| {
        std::thread::sleep(Duration::from_secs(s));
    })
}

fn interrupted<T, E>(result: &Result<T, E>, message: &impl Fn(&E) -> Option<&str>) -> bool {
    result.as_ref().err().and_then(message).is_some_and(|s| {
        s.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || s.contains("interrupted connection")
    })
}

fn compile_after<T, E>(
    mut build: impl FnMut() -> Result<T, E>,
    message: impl Fn(&E) -> Option<&str>,
    pauses: &[u64],
    mut pause: impl FnMut(u64),
) -> Result<T, E> {
    let mut result = {
        let _shared = BUILDS.read().unwrap_or_else(|err| err.into_inner());
        build()
    };
    for &s in [0].iter().chain(pauses) {
        if !interrupted(&result, &message) {
            break;
        }
        if s > 0 {
            pause(s);
        }
        let _alone = BUILDS.write().unwrap_or_else(|err| err.into_inner());
        result = build();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disconnected_compiler_gets_one_exclusive_retry() {
        let mut attempts = 0;
        let result = compile(
            false,
            || {
                attempts += 1;
                if attempts == 1 {
                    Err("XPC_ERROR_CONNECTION_INTERRUPTED")
                } else {
                    assert!(BUILDS.try_read().is_err());
                    Ok(42)
                }
            },
            |e| Some(*e),
        );
        assert_eq!(result, Ok(42));
        assert_eq!(attempts, 2);
    }

    #[test]
    fn a_second_interruption_returns_the_last_error() {
        let mut errors = ["interrupted connection", "interrupted connection again"].into_iter();
        let result = compile(false, || Err::<(), _>(errors.next().unwrap()), |e| Some(*e));
        assert_eq!(result, Err("interrupted connection again"));
    }

    /// The pauses get longer, hold no lock, and end with the last error, the compiler's
    /// return or an error of another kind.
    #[test]
    fn a_build_that_must_succeed_waits_for_the_compiler_and_blocks_nobody() {
        let (mut attempts, mut pauses) = (0, vec![]);
        let result = compile_after(
            || {
                attempts += 1;
                Err::<(), _>(format!("interrupted connection {attempts}"))
            },
            |e| Some(e.as_str()),
            &PAUSES_S,
            |s| {
                drop(
                    BUILDS
                        .try_read()
                        .expect("another build waits for the pause"),
                );
                pauses.push(s);
            },
        );
        assert_eq!(result, Err("interrupted connection 5".into()));
        assert_eq!(pauses, PAUSES_S);
        for then in [Ok(42), Err("invalid texture binding")] {
            let mut answers = [
                Err("interrupted connection"),
                Err("interrupted connection"),
                then,
            ]
            .into_iter();
            let mut waited = 0;
            let result = compile_after(
                || answers.next().unwrap(),
                |e| Some(*e),
                &PAUSES_S,
                |s| waited += s,
            );
            assert_eq!((result, waited), (then, PAUSES_S[0]));
        }
    }

    #[test]
    fn ordinary_errors_and_successes_are_final() {
        for (first, must) in [
            (Ok(42), false),
            (Err("invalid texture binding"), false),
            (Err("invalid texture binding"), true),
        ] {
            let mut result = Some(first);
            assert_eq!(
                compile(must, || result.take().unwrap(), |e| Some(*e)),
                first
            );
        }
    }
}

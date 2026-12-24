// Earth Online change. A disconnected Metal compiler can fail several builds
// in flight. Allow ordinary builds to overlap, then retry each affected build
// with the other pipeline builds in this process excluded: at once, and while
// it still fails that way after a pause. A cold start asks for hundreds of large
// shaders; the compiler process then needs seconds to come back.
use std::{sync::RwLock, time::Duration};

static BUILDS: RwLock<()> = RwLock::new(());

/// Seconds before each retry.
const PAUSES_S: [u64; 4] = [0, 2, 5, 15];

pub(super) fn compile<T, E>(
    build: impl FnMut() -> Result<T, E>,
    message: impl Fn(&E) -> Option<&str>,
) -> Result<T, E> {
    compile_after(build, message, |s| {
        std::thread::sleep(Duration::from_secs(s))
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
    mut pause: impl FnMut(u64),
) -> Result<T, E> {
    let mut result = {
        let _shared = BUILDS.read().unwrap_or_else(|err| err.into_inner());
        build()
    };
    if interrupted(&result, &message) {
        let _alone = BUILDS.write().unwrap_or_else(|err| err.into_inner());
        for s in PAUSES_S {
            pause(s);
            result = build();
            if !interrupted(&result, &message) {
                break;
            }
        }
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
    fn a_compiler_that_stays_away_gets_longer_pauses_and_then_the_last_error() {
        let (mut attempts, mut pauses) = (0, vec![]);
        let result = compile_after(
            || {
                attempts += 1;
                Err::<(), _>(format!("interrupted connection {attempts}"))
            },
            |e| Some(e.as_str()),
            |s| pauses.push(s),
        );
        assert_eq!(result, Err("interrupted connection 5".into()));
        assert_eq!(pauses, PAUSES_S);
        // back after the second pause; another error is final at once
        for (then, want) in [
            (Ok(42), Ok(42)),
            (
                Err("invalid texture binding"),
                Err("invalid texture binding"),
            ),
        ] {
            let mut answers = [
                Err("interrupted connection"),
                Err("interrupted connection"),
                then,
            ]
            .into_iter();
            let mut waited = 0;
            assert_eq!(
                compile_after(|| answers.next().unwrap(), |e| Some(*e), |s| waited += s),
                want
            );
            assert_eq!(waited, PAUSES_S[0] + PAUSES_S[1]);
        }
    }

    #[test]
    fn ordinary_errors_and_successes_are_final() {
        for first in [Ok(42), Err("invalid texture binding")] {
            let mut result = Some(first);
            assert_eq!(compile(|| result.take().unwrap(), |e| Some(*e)), first);
        }
    }
}

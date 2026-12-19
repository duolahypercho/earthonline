// Earth Online change. A disconnected Metal compiler can fail several builds
// in flight. Allow ordinary builds to overlap, then retry each affected build
// once with the other pipeline builds in this process excluded.
use std::sync::RwLock;

static BUILDS: RwLock<()> = RwLock::new(());

pub(super) fn compile<T, E>(
    mut build: impl FnMut() -> Result<T, E>,
    message: impl Fn(&E) -> Option<&str>,
) -> Result<T, E> {
    let first = {
        let _shared = BUILDS.read().unwrap_or_else(|err| err.into_inner());
        build()
    };
    if let Err(error) = &first {
        if message(error).is_some_and(|s| {
            s.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || s.contains("interrupted connection")
        }) {
            let _alone = BUILDS.write().unwrap_or_else(|err| err.into_inner());
            return build();
        }
    }
    first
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
    fn a_second_interruption_returns_the_last_error() {
        let mut errors = ["interrupted connection", "interrupted connection again"].into_iter();
        let result = compile(|| Err::<(), _>(errors.next().unwrap()), |e| Some(*e));
        assert_eq!(result, Err("interrupted connection again"));
    }

    #[test]
    fn ordinary_errors_and_successes_are_final() {
        for first in [Ok(42), Err("invalid texture binding")] {
            let mut result = Some(first);
            assert_eq!(compile(|| result.take().unwrap(), |e| Some(*e)), first);
        }
    }
}

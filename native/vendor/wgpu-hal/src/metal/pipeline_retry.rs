// Earth Online change. Apple's compiler runs in a process of its own. It aborts
// on some large fragment shaders (macOS 27.2: a fatal error while it writes the
// machine code; which ones hangs on chance, most of them discard), and then
// every other build in flight fails with the same "interrupted connection".
//
// Ordinary builds overlap. One that was interrupted is built again with the
// other builds in this process kept out: it was a bystander if that works. If
// not, the compiler refuses this very shader: it is built once more, optimised
// for size, which takes another way through the same compiler. The pipeline's
// label is remembered, so that later builds of it start there.
use core::cell::Cell;
use std::{
    collections::HashSet,
    string::{String, ToString as _},
    sync::{Mutex, RwLock},
};

static BUILDS: RwLock<()> = RwLock::new(());
static REFUSED: Mutex<Option<HashSet<String>>> = Mutex::new(None);

std::thread_local! {
    static FOR_SIZE: Cell<bool> = const { Cell::new(false) };
}

/// Whether the build on this thread asks for small code (its fragment or
/// compute stage; vertex stages stay as they are, for equal positions).
pub(super) fn for_size() -> bool {
    FOR_SIZE.get()
}

fn sized<T>(build: &mut impl FnMut() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FOR_SIZE.set(self.0);
        }
    }
    let _restore = Restore(FOR_SIZE.replace(true));
    build()
}

pub(super) fn compile<T, E>(
    label: &str,
    mut build: impl FnMut() -> Result<T, E>,
    message: impl Fn(&E) -> Option<&str>,
) -> Result<T, E> {
    let interrupted = |result: &Result<T, E>| {
        result.as_ref().err().and_then(&message).is_some_and(|s| {
            s.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || s.contains("interrupted connection")
        })
    };
    let known = || {
        let refused = REFUSED.lock().unwrap_or_else(|err| err.into_inner());
        !label.is_empty() && refused.as_ref().is_some_and(|r| r.contains(label))
    };
    let small = known();
    let first = {
        let _shared = BUILDS.read().unwrap_or_else(|err| err.into_inner());
        if small {
            sized(&mut build)
        } else {
            build()
        }
    };
    if !interrupted(&first) {
        return first;
    }

    let _alone = BUILDS.write().unwrap_or_else(|err| err.into_inner());
    if !small {
        let second = build();
        if !interrupted(&second) {
            return second;
        }
    }
    let last = sized(&mut build);
    if last.is_ok() && !small {
        std::eprintln!("shader {label:?}: Apple's compiler refuses it, built for size instead");
        let mut refused = REFUSED.lock().unwrap_or_else(|err| err.into_inner());
        refused.get_or_insert_default().insert(label.to_string());
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    const GONE: &str = "XPC_ERROR_CONNECTION_INTERRUPTED";

    /// What a build that answers `answers` in turn ends with, and how each attempt was made.
    fn run(label: &str, answers: &[Result<i32, &'static str>]) -> (Result<i32, &'static str>, Vec<bool>) {
        let mut sizes = vec![];
        let result = compile(
            label,
            || {
                assert_eq!(BUILDS.try_read().is_err(), !sizes.is_empty(), "the first build shares, others are alone");
                sizes.push(for_size());
                answers[sizes.len() - 1]
            },
            |e| Some(*e),
        );
        assert!(!for_size());
        (result, sizes)
    }

    #[test]
    fn a_bystander_is_built_again_as_it_is() {
        assert_eq!(run("bystander", &[Err(GONE), Ok(1)]), (Ok(1), vec![false, false]));
        assert_eq!(run("bystander", &[Ok(2)]), (Ok(2), vec![false]));
    }

    #[test]
    fn a_refused_shader_is_built_for_size_and_starts_there_the_next_time() {
        assert_eq!(run("refused", &[Err(GONE), Err(GONE), Ok(1)]), (Ok(1), vec![false, false, true]));
        assert_eq!(run("refused", &[Ok(2)]), (Ok(2), vec![true]));
        // (then a bystander itself: again for size, alone)
        assert_eq!(run("refused", &[Err(GONE), Ok(3)]), (Ok(3), vec![true, true]));
        assert_eq!(run("another", &[Ok(4)]), (Ok(4), vec![false]));
    }

    #[test]
    fn refused_every_way_is_the_last_error_and_not_remembered() {
        let all = [Err(GONE), Err(GONE), Err("interrupted connection, for size")];
        assert_eq!(run("hopeless", &all), (all[2], vec![false, false, true]));
        assert_eq!(run("hopeless", &[Ok(1)]), (Ok(1), vec![false]));
        // no label: nothing to remember it by
        assert_eq!(run("", &[Err(GONE), Err(GONE), Ok(1)]).1, vec![false, false, true]);
        assert_eq!(run("", &[Ok(1)]).1, vec![false]);
    }

    #[test]
    fn ordinary_errors_and_successes_are_final() {
        for answer in [Ok(42), Err("invalid texture binding")] {
            assert_eq!(run("ordinary", &[answer]), (answer, vec![false]));
        }
        assert_eq!(run("ordinary", &[Err(GONE), Err("invalid")]), (Err("invalid"), vec![false, false]));
    }
}

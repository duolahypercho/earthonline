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
//
// Metal remembers the failure with the function object and answers the same
// one again without compiling, so each further attempt needs libraries of its
// own (`fresh`): a kept one would make every bystander look refused.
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
    static FRESH: Cell<bool> = const { Cell::new(false) };
}

/// Whether the build on this thread asks for small code (its fragment or
/// compute stage; vertex stages stay as they are, for equal positions).
pub(super) fn for_size() -> bool {
    FOR_SIZE.get()
}

/// The labels built for size because the compiler refused them, in order.
pub fn built_for_size() -> std::vec::Vec<String> {
    let refused = REFUSED.lock().unwrap_or_else(|err| err.into_inner());
    let mut labels: std::vec::Vec<_> = refused.iter().flatten().cloned().collect();
    labels.sort();
    labels
}

/// Whether the build on this thread follows an interrupted one: no library
/// kept from before may serve it.
pub(super) fn fresh() -> bool {
    FRESH.get()
}

fn with<T>(flag: &'static std::thread::LocalKey<Cell<bool>>, build: impl FnOnce() -> T) -> T {
    struct Restore(&'static std::thread::LocalKey<Cell<bool>>, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _restore = Restore(flag, flag.replace(true));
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
            with(&FOR_SIZE, &mut build)
        } else {
            build()
        }
    };
    if !interrupted(&first) {
        return first;
    }

    let _alone = BUILDS.write().unwrap_or_else(|err| err.into_inner());
    if !small {
        let second = with(&FRESH, &mut build);
        if !interrupted(&second) {
            return second;
        }
    }
    let last = with(&FRESH, || with(&FOR_SIZE, &mut build));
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
                assert_eq!(fresh(), !sizes.is_empty(), "only the first build may use kept libraries");
                sizes.push(for_size());
                answers[sizes.len() - 1]
            },
            |e| Some(*e),
        );
        assert!(!for_size() && !fresh());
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
        let listed = built_for_size();
        assert!(listed.contains(&"refused".to_string()) && !listed.contains(&"another".to_string()));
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

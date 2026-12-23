//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): the words that variants in use had
//! built in, kept from one run to the next.
//!
//! A new run knows nothing of a buffer's values before they have held for a while, and then has
//! two variants built of every pipeline, each for up to a minute and more. With a few hundred
//! large shaders that outlasts most runs. So the list of a variant that was in use for a while
//! goes into a file under its pipeline's label, and the next run has the variant built as soon as
//! the buffers hold its words, before any other. It is the same code as the last time, so the
//! system's shader cache has it already.
//!
//! A list is a suggestion and no more. The variant relies on its words like any other, a word that
//! the shader no longer reads is left out, and a list that never fits is never used. Some values
//! hold for a run and are others in the next, so what two lists have in common is kept as well.

use super::Slot;
// (of std, not alloc: eo-render compiles this file once more to run its tests)
use core::fmt::Write as _;
use std::{
    collections::HashMap,
    path::PathBuf,
    string::{String, ToString},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex, MutexGuard,
    },
    vec::Vec,
};

/// The words a variant has built in, by binding: index and value.
pub(super) type Words = Vec<(Slot, Vec<(u32, u32)>)>;

/// Lists kept for one label, the one that was in use last first.
const LISTS: usize = 4;
/// The file's first line.
const HEAD: &str = "settled words 1";

struct Memory {
    file: PathBuf,
    lists: HashMap<String, Vec<Arc<Words>>>,
}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);
/// Uses after which a variant's list is kept (0: none is).
static WORTH: AtomicU32 = AtomicU32::new(0);

/// Keep the lists of the variants that were used `uses` times in `file`, and begin with those of
/// earlier runs there. `None`: neither.
pub fn remember_settled_uniforms(file: Option<PathBuf>, uses: u32) {
    WORTH.store(
        if file.is_some() { uses.max(1) } else { 0 },
        Ordering::Relaxed,
    );
    *memory() = file.map(|file| {
        let lists = std::fs::read_to_string(&file)
            .map(|t| parse(&t))
            .unwrap_or_default();
        Memory { file, lists }
    });
}

fn memory() -> MutexGuard<'static, Option<Memory>> {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn worth() -> u32 {
    WORTH.load(Ordering::Relaxed)
}

/// What variants of pipelines with this label had built in.
pub(super) fn lists(label: &str) -> Vec<Arc<Words>> {
    memory()
        .as_ref()
        .and_then(|m| m.lists.get(label))
        .cloned()
        .unwrap_or_default()
}

/// A variant of a pipeline with this label is in use: whether the file has to be written.
pub(super) fn keep(label: &str, words: Words) -> bool {
    let mut memory = memory();
    let Some(memory) = memory.as_mut().filter(|_| !label.contains(['\n', '\r'])) else {
        return false;
    };
    let lists = memory.lists.entry(label.to_string()).or_default();
    if lists.first().is_some_and(|first| **first == words) {
        return false;
    }
    lists.retain(|l| **l != words);
    let shared = lists
        .iter()
        .map(|l| common(l, &words))
        .max_by_key(|c| count(c));
    let shared = shared.filter(|c| count(c) * 4 >= count(&words) * 3);
    if let Some(shared) = shared.filter(|c| !lists.iter().any(|l| **l == *c)) {
        lists.insert(0, Arc::new(shared));
    }
    lists.insert(0, Arc::new(words));
    lists.truncate(LISTS);
    true
}

fn count(words: &Words) -> usize {
    words.iter().map(|(_, list)| list.len()).sum()
}

/// The words with the same value in both.
fn common(a: &Words, b: &Words) -> Words {
    let of = |slot: &Slot| b.iter().find(|(s, _)| s == slot).map(|(_, list)| list);
    a.iter()
        .filter_map(|(slot, list)| {
            let other = of(slot)?;
            let both: Vec<_> = list.iter().filter(|w| other.contains(w)).copied().collect();
            (!both.is_empty()).then_some((*slot, both))
        })
        .collect()
}

/// Write the file, if there is one.
pub(super) fn write() -> Result<(), String> {
    // (one writer at a time in this process, and a file of its own beside other processes')
    static WRITING: Mutex<()> = Mutex::new(());
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    // (the text is made under the lock, the file written without it)
    let Some((file, text)) = memory().as_ref().map(|m| (m.file.clone(), text(&m.lists))) else {
        return Ok(());
    };
    let new = file.with_extension(std::format!("{}.new", std::process::id()));
    file.parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&new, text))
        .and_then(|()| std::fs::rename(&new, &file))
        .map_err(|e| std::format!("{} is not written: {e}", file.display()))
}

/// `=label`, then for each list a line `-` and a line for each binding: `group.binding`, then
/// `index:value` with the value's bits in hexadecimal.
fn text(lists: &HashMap<String, Vec<Arc<Words>>>) -> String {
    let mut labels: Vec<_> = lists.iter().collect();
    labels.sort_by_key(|(label, _)| *label);
    let mut out = String::from(HEAD);
    for (label, lists) in labels {
        let _ = write!(out, "\n={label}");
        for words in lists {
            out.push_str("\n-");
            for ((group, binding), list) in &**words {
                let _ = write!(out, "\n{group}.{binding}");
                for (at, bits) in list {
                    let _ = write!(out, " {at}:{bits:x}");
                }
            }
        }
    }
    out.push('\n');
    out
}

fn parse(text: &str) -> HashMap<String, Vec<Arc<Words>>> {
    let mut all: HashMap<String, Vec<Words>> = HashMap::new();
    let mut lines = text.lines();
    if lines.next() != Some(HEAD) {
        return HashMap::new();
    }
    let mut label = "";
    for line in lines {
        if let Some(name) = line.strip_prefix('=') {
            label = name;
        } else if line == "-" {
            all.entry(label.to_string()).or_default().push(Vec::new());
        } else if let Some(list) = all.get_mut(label).and_then(|lists| lists.last_mut()) {
            list.extend(binding(line));
        }
    }
    all.into_iter()
        .map(|(label, lists)| {
            (
                label,
                lists
                    .into_iter()
                    .filter(|l| !l.is_empty())
                    .map(Arc::new)
                    .collect(),
            )
        })
        .collect()
}

fn binding(line: &str) -> Option<(Slot, Vec<(u32, u32)>)> {
    let mut parts = line.split(' ');
    let (group, binding) = parts.next()?.split_once('.')?;
    let slot = (group.parse().ok()?, binding.parse().ok()?);
    let word = |part: &str| {
        let (at, bits) = part.split_once(':')?;
        // (no uniform buffer that is followed has more words)
        let at = at.parse().ok().filter(|at| *at < 64 << 8)?;
        Some((at, u32::from_str_radix(bits, 16).ok()?))
    };
    let words: Option<Vec<_>> = parts.map(word).collect();
    words.filter(|w| !w.is_empty()).map(|w| (slot, w))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some() -> HashMap<String, Vec<Arc<Words>>> {
        let first = std::vec![
            ((0, 0), std::vec![(3, 0), (4, 0x3f80_0000)]),
            ((1, 6), std::vec![(200, u32::MAX)])
        ];
        let second = std::vec![((3, 2), std::vec![(0, 7)])];
        HashMap::from([
            (
                "city general, 5.1 = x".to_string(),
                std::vec![Arc::new(first), Arc::new(second.clone())],
            ),
            (String::new(), std::vec![Arc::new(second)]),
        ])
    }

    #[test]
    fn a_file_gives_back_its_lists() {
        assert_eq!(parse(&text(&some())), some());
        assert_eq!(text(&parse(&text(&some()))), text(&some()));
    }

    /// One value of a list is another in each run: the third run has a list without it.
    #[test]
    fn what_two_runs_have_in_common_is_kept() {
        let file =
            std::env::temp_dir().join(std::format!("settled-common-{}.txt", std::process::id()));
        let run = |own: u32| -> Words {
            std::vec![
                (
                    (0, 0),
                    (0..9).map(|at| (at, at * 7)).chain([(9, own)]).collect()
                ),
                ((2, 1), std::vec![(4, own)])
            ]
        };
        let steady: Words = std::vec![((0, 0), (0..9).map(|at| (at, at * 7)).collect())];
        remember_settled_uniforms(Some(file.clone()), 1);
        assert!(keep("a", run(100)));
        assert!(!keep("a", run(100)));
        write().unwrap();
        remember_settled_uniforms(Some(file.clone()), 1);
        assert_eq!(
            lists("a").iter().map(|l| (**l).clone()).collect::<Vec<_>>(),
            [run(100)]
        );
        assert!(keep("a", run(200)));
        assert!(keep("a", run(300)));
        assert!(!keep("b\n=a", run(300)));
        let have: Vec<_> = lists("a").iter().map(|l| (**l).clone()).collect();
        assert_eq!(have, [run(300), run(200), steady, run(100)]);
        remember_settled_uniforms(None, 0);
        assert_eq!((worth(), lists("a").len()), (0, 0));
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn a_damaged_file_gives_what_is_left_of_it() {
        assert!(parse("").is_empty());
        assert!(parse("settled words 9\n=a\n-\n0.0 1:1\n").is_empty());
        let got = parse("settled words 1\n0.0 1:1\n=a\n0.0 1:1\n-\n0.0 1:1 2\n0.1 4:zz\n0.2 9999999:1\n1.0 5:ff\n-\n=b\n-\n");
        let left: Vec<_> = got["a"].iter().map(|l| (**l).clone()).collect();
        assert_eq!(left, [std::vec![((1, 0), std::vec![(5, 255)])]]);
        assert!(got["b"].is_empty());
    }
}

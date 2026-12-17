//! Changed Rust code swapped into the running shared engine, without a restart.
//!
//! `eo-hot` (the tool, feature `tool`) compares the object files of the program that runs with a
//! new build's, and lays out the functions that changed for the addresses the running process
//! reserved ([`link`]). The game loads them between two frames ([`runtime`]): new code in new
//! memory, then one branch at the start of each old function. Statics and everything on the heap
//! stay as they are, so a change of a type's layout is refused ([`guard`]) and needs a restart.
//!
//! Apple silicon and macOS only.

#[cfg(feature = "tool")]
pub mod guard;
#[cfg(feature = "tool")]
pub mod link;
#[cfg(feature = "tool")]
pub mod names;
#[cfg(feature = "tool")]
pub mod macho;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod runtime;
#[cfg(feature = "tool")]
pub mod unwind;

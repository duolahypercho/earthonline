//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): an encoding goes on in the Metal
//! command buffer of the one before it (`set_merge_command_buffers`).
//!
//! wgpu-core encodes a pass's barrier buffer ("Pre Pass") after the pass and commits it before,
//! so a pass may only join when that buffer is certain to stay empty. Only encodings of one
//! recording (one wgpu command encoder) join: with split finish, a part's work stays in it.

/// What an encoding's first command is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    /// Copies, clears, resolves and structure builds between passes.
    Run,
    Compute,
    Render,
    /// Never joined: the caller's own encoding into the buffer, a debug group.
    Own,
}

/// What an encoding's label says of its place in the submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Place {
    /// Committed where it was encoded.
    #[default]
    InOrder,
    /// Encoded after its pass and committed before it.
    PrePass,
    /// Committed somewhere else, or not known.
    Internal,
}

impl Place {
    pub fn of(label: Option<&str>) -> Self {
        match label {
            Some("(wgpu internal) Pre Pass") => Self::PrePass,
            Some(l) if l.starts_with("(wgpu internal)") => Self::Internal,
            _ => Self::InOrder,
        }
    }
}

/// What the device and this recording have that could put work before a pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct Before {
    /// An attachment was discarded earlier: a later pass may get a clear in its Pre Pass.
    pub discarded: bool,
    /// wgpu-core checks indirect arguments: a render pass' Pre Pass dispatches the check.
    pub indirect_checked: bool,
    /// Multi-draws may go through indirect command buffers, filled before the pass' buffer.
    pub indirect_commands: bool,
}

/// Why an encoding that the level asks to join does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Discarded = 0,
    IndirectChecked = 1,
    IndirectCommands = 2,
    /// Nothing before it to join: the first of its recording, or after an internal buffer.
    First = 3,
}

/// Whether an encoding may go on in the buffer of the last one committed in order.
/// `level`: 0 none, 1 runs, 2 compute passes too, 3 render passes too. `None`: the level does
/// not ask for it.
pub fn may_join(level: u8, work: Work, place: Place, before: Before) -> Option<Result<(), Refusal>> {
    let asked = match work {
        Work::Run => level >= 1,
        Work::Compute => level >= 2,
        Work::Render => level >= 3,
        Work::Own => false,
    };
    if !asked || place != Place::InOrder {
        return None;
    }
    let render = work == Work::Render;
    Some(if work != Work::Run && before.discarded {
        Err(Refusal::Discarded)
    } else if render && before.indirect_checked {
        Err(Refusal::IndirectChecked)
    } else if render && before.indirect_commands {
        Err(Refusal::IndirectCommands)
    } else {
        Ok(())
    })
}

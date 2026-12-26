//! Load a local street patch without starting the game.
fn main() -> anyhow::Result<()> {
    eo_street::sandbox::run(std::env::args_os().skip(1).map(Into::into).collect(), |_,_,_,_| Ok(()))
}

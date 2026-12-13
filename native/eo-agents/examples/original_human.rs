//! Write the editable source mesh for scripts/blender-humans/original.py.
//! With `--shared-skeleton` (needs `--motion`), the motion file carries the
//! crowd's clips on the crowd bind of the character's sex, and `refit.json`
//! beside it the cook's maps onto that bind (original.py `--shared-skeleton`);
//! `--people-gait` takes the foot-grounded walk bake instead of play's default.
fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("output JSON path required");
    use eo_agents::humans::BodyStyle;
    let mut style = BodyStyle::Fitted;
    let mut index = 0;
    let mut sculpt = false;
    let mut closeup = false;
    let mut motion = None;
    let mut shared = false;
    let mut gait = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--motion" => motion = Some(args.next().expect("motion JSON path required")),
            "--training" => style = BodyStyle::Training,
            "--human-closeup" => closeup = true,
            "--no-human-closeup" => closeup = false,
            "--human-sculpt" => sculpt = true,
            "--no-human-sculpt" => sculpt = false,
            "--no-human-body" => style = BodyStyle::Original,
            "--shared-skeleton" => shared = true,
            "--no-shared-skeleton" => shared = false,
            "--people-gait" => gait = true,
            "--no-people-gait" => gait = false,
            _ => index = arg.parse()?,
        }
    }
    let style = style.with_sculpt(sculpt).with_closeup(closeup);
    match (motion, shared) {
        (Some(file), true) => {
            let file = std::path::Path::new(&file);
            eo_agents::library::export_shared_skeleton(
                index,
                style,
                &file.with_file_name("refit.json"),
                file,
                gait,
            )?;
        }
        (Some(file), false) => {
            eo_agents::humans::export_motion(std::path::Path::new(&file), style)?
        }
        (None, true) => anyhow::bail!("--shared-skeleton writes its maps beside --motion FILE"),
        (None, false) => {}
    }
    eo_agents::humans::export(index, std::path::Path::new(&path), style)
}

//! Write the editable source mesh for scripts/blender-humans/original.py.
//! With `--shared-skeleton` (needs `--motion`), the motion file carries the
//! crowd's clips on the crowd bind of the character's sex, and `refit.json`
//! beside it the cook's maps onto that bind (original.py `--shared-skeleton`);
//! `--people-gait` takes the foot-grounded walk bake instead of play's default.
//! The positional cast index supplies defaults for --face, --body and
//! --outfit. --hair uses the same style names as npc/portrait.hair.
//! --build FILE reads a Build JSON and writes the profile into the appearance sidecar.
fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("output JSON path required");
    use eo_agents::humans::BodyStyle;
    let mut style = BodyStyle::Fitted;
    let mut index = 0;
    let (mut face, mut body, mut outfit, mut hair) = (None, None, None, None);
    let mut build = None;
    let mut sculpt = false;
    let mut closeup = false;
    let mut motion = None;
    let mut shared = false;
    let mut gait = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--face" | "--body" | "--outfit" | "--hair" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("{arg} requires a value"))?;
                match arg.as_str() {
                    "--face" => face = Some(value.parse()?),
                    "--body" => body = Some(value.parse()?),
                    "--outfit" => outfit = Some(value.parse()?),
                    _ => hair = Some(value.parse()?),
                }
            }
            "--build" => {
                let file = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--build requires a JSON path"))?;
                let profile: eo_agents::humans::Build =
                    serde_json::from_slice(&std::fs::read(file)?)?;
                build = Some(profile.checked()?);
            }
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
    let recipe = if build.is_some()
        || face.is_some()
        || body.is_some()
        || outfit.is_some()
        || hair.is_some()
    {
        Some(eo_agents::humans::CharacterRecipe::new(
            face.unwrap_or(index),
            body.unwrap_or(index),
            outfit.unwrap_or(index),
            hair.unwrap_or_default(),
        )?)
    } else {
        None
    };
    match (motion, shared) {
        (Some(file), true) => {
            let file = std::path::Path::new(&file);
            eo_agents::library::export_shared_skeleton(
                recipe.map_or(index, |r| r.body()),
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
    let path = std::path::Path::new(&path);
    match (recipe, build) {
        (Some(recipe), Some(build)) => recipe.export_profile(path, style, build),
        (Some(recipe), None) => recipe.export(path, style),
        (None, _) => eo_agents::humans::export(index, path, style),
    }
}

//! Export Earth Online's existing surveyed frontage plans for an isolated patch.
fn main()->anyhow::Result<()> {
    let mut args=std::env::args_os().skip(1);
    let out=std::path::PathBuf::from(args.next().expect("output folder"));
    eo_street::sandbox::cook_fronts(args.map(Into::into).collect(), &out)
}

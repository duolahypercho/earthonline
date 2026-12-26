//! The standalone cook can use surveyed centre stations fitted jointly on
//! a single level-section grid. Reject patches from a different DEM or site.
use anyhow::{Context, Result, ensure};
use eo_streetscape::heights::SmoothStreetElevation;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Fit {
    x0: f64,
    z0: f64,
    step_m: f64,
    dim: usize,
    positions: Vec<usize>,
    prior: Vec<f64>,
    fitted: Vec<f64>,
    proof: serde_json::Value,
}

pub(super) fn apply(
    observations: Option<&Path>,
    terrain: &mut SmoothStreetElevation,
    dir: &Path,
) -> Result<()> {
    let Some(input) = observations.map(|p| p.with_extension("level.json")) else {
        return Ok(());
    };
    if !input.try_exists()? {
        return Ok(());
    }
    let fit: Fit = serde_json::from_slice(&std::fs::read(&input)?)?;
    ensure!(
        fit.proof["method"].is_string() && fit.proof["inputs"]["elevation"].is_string(),
        "missing station survey"
    );
    ensure!(
        fit.dim > 1 && fit.step_m > 0. && !fit.positions.is_empty(),
        "empty station fit"
    );
    ensure!(
        fit.prior.len() == fit.positions.len() && fit.fitted.len() == fit.positions.len(),
        "truncated station fit"
    );
    let measured = fit
        .positions
        .into_iter()
        .zip(fit.prior)
        .zip(fit.fitted)
        .map(|((i, before), after)| (i, before, after));
    terrain
        .replace_profile([fit.x0, fit.z0], fit.step_m, fit.dim, measured)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("incompatible street profile at {}", input.display()))?;
    std::fs::write(
        dir.join("profile_evidence.json"),
        serde_json::to_vec_pretty(&fit.proof)?,
    )?;
    Ok(())
}

//! One wind for every plant (spec 5.9): the pivot-table format and each
//! plant's sway frequency (from its trunk's diameter over its height squared),
//! read by eo-render's vegetation wind. Only the frequency is here; W2 builds
//! the rest.

/// A tree's first sway frequency, Hz, from its diameter at breast height (cm)
/// and height (m): Moore & Maguire 2004 (Trees 18:195, doi 10.1007/s00468-003-0295-6),
/// `0.0948 + 3.4317 D/H² - 0.7765 Ip D/H²`, Ip 1 for Pinus, as quoted in Forests 11:915
/// (2020, CC BY 4.0). Fitted on conifers; broadleaves follow it only weakly
/// (Jackson et al. 2019, doi 10.1098/rsif.2019.0116).
pub fn sway_hz(dbh_cm: f32, height_m: f32, pine: bool) -> Option<f32> {
    let slope = if pine { 3.4317 - 0.7765 } else { 3.4317 };
    (dbh_cm > 0.0 && height_m > 0.0).then(|| 0.0948 + slope * dbh_cm / (height_m * height_m))
}

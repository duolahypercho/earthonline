//! Priority 8 (`--trim-sheets`): Shared 4K Architectural Trim Sheet shader hook.

/// Return the WGSL module implementing beveled 4K trim-sheet cornices, roof copings,
/// base plinths, and chamfered granite kerbs (`// sf:TRIM_SHEETS+`).
pub fn wgsl() -> &'static str {
    crate::wgsl!("trim_sheet.wgsl")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_sheet_wgsl_is_gated_on_trim_sheets_feature() {
        let src = wgsl();
        assert!(src.contains("// sf:TRIM_SHEETS+"));
        assert!(src.contains("fn trim_sheet_apply_wall("));
        assert!(src.contains("fn trim_sheet_apply_kerb("));
    }
}

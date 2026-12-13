//! Gate G9 (design 11): every dimension the planner uses comes through the
//! `Rulebook`, the survey or the named tolerances of `tolerances.rs` (design
//! 8.4). This scan fails on any decimal literal in the crate's code other than
//! the geometric halves and units (0, 0.5, 1, 2) and numerical guards written
//! in exponent form (1e-9 and smaller), which are not dimensions.

#[test]
fn frontage_no_literals() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let allowed = ["0.0", "0.5", "1.0", "2.0"];
    let mut bad = vec![];
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if name == "tolerances.rs" || !name.ends_with(".rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for (i, line) in text.lines().enumerate() {
            let code = strip_strings(line.split("//").next().unwrap_or(""));
            for tok in decimal_literals(&code) {
                let guard = tok.contains('e') && tok.split('e').nth(1).and_then(|e| e.parse::<i32>().ok()).is_some_and(|e| e <= -9);
                if !allowed.contains(&tok.as_str()) && !guard {
                    bad.push(format!("{name}:{}: {tok}", i + 1));
                }
            }
        }
    }
    assert!(bad.is_empty(), "literal dimensions (read them from the rulebook, the survey or tolerances.rs):\n{}", bad.join("\n"));
}

fn strip_strings(code: &str) -> String {
    let mut out = String::new();
    let mut in_str = false;
    let mut prev = ' ';
    for c in code.chars() {
        if c == '"' && prev != '\\' {
            in_str = !in_str;
            prev = c;
            continue;
        }
        if !in_str {
            out.push(c);
        }
        prev = c;
    }
    out
}

/// Decimal literals (`1.25`, `3e-4`, `1.5e2`) not part of an identifier or a field access.
fn decimal_literals(code: &str) -> Vec<String> {
    let b = code.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let starts = b[i].is_ascii_digit() && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.'));
        if !starts {
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
            i += 1;
        }
        let mut dec = false;
        if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
            dec = true;
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < b.len() && b[i] == b'e' && i + 1 < b.len() && (b[i + 1].is_ascii_digit() || b[i + 1] == b'-') {
            dec = true;
            i += 2;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        if dec {
            out.push(code[s..i].to_string());
        }
    }
    out
}

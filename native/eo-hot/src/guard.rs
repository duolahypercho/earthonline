//! What a swap cannot do: the running program holds values of its types, so a type whose
//! definition changed needs a restart. Read from the source, before and after.

use anyhow::{Context, Result};
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::ToTokens;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use syn::visit::Visit;

/// The tokens without attributes, but for those that decide a layout.
fn bare(t: TokenStream) -> String {
    let mut out = String::new();
    let mut it = t.into_iter().peekable();
    while let Some(x) = it.next() {
        match x {
            TokenTree::Punct(p) if p.as_char() == '#' => {
                if let Some(TokenTree::Group(g)) = it.peek() {
                    if g.delimiter() == Delimiter::Bracket {
                        let text = g.stream().to_string();
                        it.next();
                        if text.starts_with("repr") || text.starts_with("cfg") {
                            out += &format!("#[{text}] ");
                        }
                        continue;
                    }
                }
                out += "# ";
            }
            TokenTree::Group(g) => {
                let (a, b) = match g.delimiter() {
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::None => ("", ""),
                };
                out += &format!("{a} {}{b} ", bare(g.stream()));
            }
            x => out += &format!("{x} "),
        }
    }
    out
}

// Access and the last comma of a field list do not affect its layout.
// Normalize just those AST nodes. In a nested type, (T,) and (T) differ.
fn field_list(fields: &mut syn::punctuated::Punctuated<syn::Field, syn::Token![,]>) {
    fields.pop_punct();
    for f in fields {
        f.vis = syn::Visibility::Inherited;
    }
}

fn fields(fields: &mut syn::Fields) {
    match fields {
        syn::Fields::Named(f) => field_list(&mut f.named),
        syn::Fields::Unnamed(f) => field_list(&mut f.unnamed),
        syn::Fields::Unit => {}
    }
}

#[derive(Default)]
struct Items {
    /// what, name and which one of that name: its definition
    types: BTreeMap<(&'static str, String, usize), String>,
    consts: BTreeMap<(String, usize), String>,
    seen: BTreeMap<(&'static str, String), usize>,
    /// names used as a length inside a type
    lengths: BTreeSet<String>,
    in_type: bool,
}

fn test_only(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| {
        let t = a.meta.to_token_stream().to_string();
        t.starts_with("cfg") && t.contains("test") && !t.contains("not") && !t.contains("any") || t == "test"
    })
}

fn names(t: TokenStream, out: &mut BTreeSet<String>) {
    for x in t {
        match x {
            TokenTree::Ident(i) => {
                out.insert(i.to_string());
            }
            TokenTree::Group(g) => names(g.stream(), out),
            _ => {}
        }
    }
}

impl Items {
    fn put(&mut self, what: &'static str, name: String, def: String) {
        let n = self.seen.entry((what, name.clone())).or_default();
        self.types.insert((what, name, *n), def);
        *n += 1;
    }
    fn constant(&mut self, name: String, def: String) {
        let n = self.seen.entry(("const", name.clone())).or_default();
        self.consts.insert((name, *n), def);
        *n += 1;
    }
    fn typed(&mut self, f: impl FnOnce(&mut Self)) {
        let was = std::mem::replace(&mut self.in_type, true);
        f(self);
        self.in_type = was;
    }
}

impl<'a> Visit<'a> for Items {
    fn visit_item(&mut self, i: &'a syn::Item) {
        let attrs: &[syn::Attribute] = match i {
            syn::Item::Mod(x) => &x.attrs,
            syn::Item::Fn(x) => &x.attrs,
            syn::Item::Struct(x) => &x.attrs,
            syn::Item::Enum(x) => &x.attrs,
            syn::Item::Impl(x) => &x.attrs,
            syn::Item::Const(x) => &x.attrs,
            syn::Item::Static(x) => &x.attrs,
            syn::Item::Type(x) => &x.attrs,
            syn::Item::Trait(x) => &x.attrs,
            _ => &[],
        };
        if !test_only(attrs) {
            syn::visit::visit_item(self, i);
        }
    }
    fn visit_item_struct(&mut self, i: &'a syn::ItemStruct) {
        let mut t = i.clone();
        t.vis = syn::Visibility::Inherited;
        fields(&mut t.fields);
        self.put("struct", i.ident.to_string(), bare(t.to_token_stream()));
        self.typed(|s| syn::visit::visit_item_struct(s, i));
    }
    fn visit_item_enum(&mut self, i: &'a syn::ItemEnum) {
        let mut t = i.clone();
        t.vis = syn::Visibility::Inherited;
        t.variants.pop_punct();
        for v in &mut t.variants {
            fields(&mut v.fields);
        }
        self.put("enum", i.ident.to_string(), bare(t.to_token_stream()));
        self.typed(|s| syn::visit::visit_item_enum(s, i));
    }
    fn visit_item_union(&mut self, i: &'a syn::ItemUnion) {
        let mut t = i.clone();
        t.vis = syn::Visibility::Inherited;
        field_list(&mut t.fields.named);
        self.put("union", i.ident.to_string(), bare(t.to_token_stream()));
        self.typed(|s| syn::visit::visit_item_union(s, i));
    }
    fn visit_item_type(&mut self, i: &'a syn::ItemType) {
        let mut t = i.clone();
        t.vis = syn::Visibility::Inherited;
        self.put("type", i.ident.to_string(), bare(t.to_token_stream()));
        self.typed(|s| syn::visit::visit_item_type(s, i));
    }
    fn visit_item_trait(&mut self, i: &'a syn::ItemTrait) {
        let mut t = i.clone();
        t.vis = syn::Visibility::Inherited;
        for x in &mut t.items {
            if let syn::TraitItem::Fn(f) = x {
                f.default = None;
            }
        }
        self.put("trait", i.ident.to_string(), bare(t.to_token_stream()));
        syn::visit::visit_item_trait(self, i);
    }
    fn visit_item_static(&mut self, i: &'a syn::ItemStatic) {
        self.put("static", i.ident.to_string(), bare(i.ty.to_token_stream()));
        self.typed(|s| s.visit_type(&i.ty));
    }
    fn visit_item_macro(&mut self, i: &'a syn::ItemMacro) {
        // (a macro that writes types; one that writes only code changes the functions it is used in)
        let t = bare(i.mac.tokens.clone());
        if let Some(n) = &i.ident {
            if ["struct ", "enum ", "union ", "static "].iter().any(|k| t.contains(k)) {
                self.put("macro", n.to_string(), t);
            }
        }
    }
    fn visit_item_const(&mut self, i: &'a syn::ItemConst) {
        self.constant(i.ident.to_string(), i.expr.to_token_stream().to_string());
        syn::visit::visit_item_const(self, i);
    }
    fn visit_impl_item_const(&mut self, i: &'a syn::ImplItemConst) {
        self.constant(i.ident.to_string(), i.expr.to_token_stream().to_string());
        syn::visit::visit_impl_item_const(self, i);
    }
    fn visit_type_array(&mut self, i: &'a syn::TypeArray) {
        if self.in_type {
            names(i.len.to_token_stream(), &mut self.lengths);
        }
        syn::visit::visit_type_array(self, i);
    }
    fn visit_generic_argument(&mut self, i: &'a syn::GenericArgument) {
        if self.in_type && matches!(i, syn::GenericArgument::Const(_)) {
            names(i.to_token_stream(), &mut self.lengths);
        }
        syn::visit::visit_generic_argument(self, i);
    }
}

fn items(text: &str, file: &Path) -> Result<Items> {
    let mut i = Items::default();
    i.visit_file(&syn::parse_file(text).with_context(|| file.display().to_string())?);
    Ok(i)
}

/// Every `.rs` file of the workspace's crates, relative to it (but not this tool's own: the program has none of it).
pub fn sources(native: &Path) -> Result<Vec<PathBuf>> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        for e in std::fs::read_dir(dir)?.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, root, out)?;
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p.strip_prefix(root)?.to_path_buf());
            }
        }
        Ok(())
    }
    let mut out = vec![];
    for e in std::fs::read_dir(native)?.flatten() {
        let src = e.path().join("src");
        if src.is_dir() {
            walk(&src, native, &mut out)?;
        }
        if e.path().join("build.rs").is_file() {
            out.push(Path::new(&e.file_name()).join("build.rs"));
        }
    }
    let tool = Path::new("eo-hot/src");
    out.retain(|p| !p.starts_with(tool) || p.ends_with("runtime.rs") || p.ends_with("lib.rs"));
    for dir in ["vendor"] {
        if native.join(dir).is_dir() {
            walk(&native.join(dir), native, &mut out)?;
        }
    }
    out.sort();
    Ok(out)
}

/// What says which libraries and features the crates are built with.
pub fn manifests(native: &Path) -> Result<Vec<PathBuf>> {
    let mut out = vec!["Cargo.lock".into(), "Cargo.toml".into()];
    for e in std::fs::read_dir(native)?.flatten() {
        out.push(Path::new(&e.file_name()).join("Cargo.toml"));
    }
    out.retain(|p: &PathBuf| native.join(p).is_file());
    out.sort();
    Ok(out)
}

/// Why the change from `before` to `after` (two workspaces) needs a restart; empty when it does not.
pub fn reasons(before: &Path, after: &Path) -> Result<Vec<String>> {
    host_reasons(before, after, false)
}

pub fn host_reasons(before: &Path, after: &Path, resident: bool) -> Result<Vec<String>> {
    // Only these compilation units live exclusively in the separate library.
    // A change to the host/ABI itself must never rewrite a loaded dispatcher.
    let host_file = |p: &PathBuf| !resident || !matches!(p.to_str(),
        Some("eo-app/src/play/resident/kernel.rs" | "eo-app/src/play/resident/camera.rs" |
             "eo-app/src/play/resident/gameplay.rs" | "eo-app/src/play/resident/world.rs" |
             "eo-player/src/momentum/physics.rs" | "eo-render/src/view_detail/predict.rs"));
    let mut why = vec![];
    for f in manifests(after)? {
        if std::fs::read(after.join(&f))? != std::fs::read(before.join(&f)).unwrap_or_default() {
            why.push(format!("{} changed", f.display()));
        }
    }
    let mut consts: BTreeSet<String> = BTreeSet::new();
    for file in sources(after)?.into_iter().filter(host_file) {
        let new = std::fs::read_to_string(after.join(&file))?;
        let Ok(old) = std::fs::read_to_string(before.join(&file)) else { continue };
        if old == new {
            continue;
        }
        if resident && ((file.starts_with("eo-app/src/play/resident") && !file.ends_with("tests.rs")) ||
            matches!(file.to_str(), Some("eo-player/src/momentum/abi.rs" | "eo-render/src/view_detail/abi.rs"))) {
            why.push(format!("{} belongs to the persistent host", file.display()));
            continue;
        }
        if file.ends_with("build.rs") {
            why.push(format!("{} changed", file.display()));
            continue;
        }
        if file.components().any(|c| c.as_os_str() == "tests" || c.as_os_str() == "examples") {
            continue;
        }
        let (a, b) = (items(&old, &file)?, items(&new, &file)?);
        for ((what, name, n), def) in &b.types {
            if a.types.get(&(*what, name.clone(), *n)).is_some_and(|d| d != def) {
                why.push(format!("{what} {name} changed ({})", file.display()));
            }
        }
        for (k, def) in &b.consts {
            if a.consts.get(k).is_some_and(|d| d != def) {
                consts.insert(k.0.clone());
            }
        }
    }
    if !consts.is_empty() {
        // (a constant that is the length of an array in a type, also through another constant)
        let mut all = vec![];
        for file in sources(after)?.into_iter().filter(host_file) {
            all.push(items(&std::fs::read_to_string(after.join(&file))?, &file)?);
        }
        let mut lengths: BTreeSet<String> = all.iter().flat_map(|i| i.lengths.iter().cloned()).collect();
        loop {
            let mut more = BTreeSet::new();
            for ((name, _), def) in all.iter().flat_map(|i| &i.consts) {
                if lengths.contains(name) {
                    if let Ok(t) = def.parse::<TokenStream>() {
                        names(t, &mut more);
                    }
                }
            }
            let n = lengths.len();
            lengths.extend(more);
            if lengths.len() == n {
                break;
            }
        }
        why.extend(consts.iter().filter(|c| lengths.contains(*c)).map(|c| format!("const {c} changed and is a length in a type")));
    }
    Ok(why)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn why(old: &str, new: &str) -> Vec<String> {
        let dir = std::env::temp_dir().join(format!("eo-hot-guard-{}-{:x}", std::process::id(), old.len() * 7919 + new.len()));
        for (d, t) in [("a", old), ("b", new)] {
            std::fs::create_dir_all(dir.join(d).join("x/src")).unwrap();
            std::fs::write(dir.join(d).join("x/src/lib.rs"), t).unwrap();
        }
        let r = reasons(&dir.join("a"), &dir.join("b")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        r
    }

    #[test]
    fn only_changes_of_layout_need_a_restart() {
        let base = "/// a\n#[derive(Clone)] pub struct S { pub a: [f32; N], b: u8 }\nconst N: usize = M * 2; const M: usize = 2; const K: f32 = 1.0;\nstatic T: u32 = 1;\ntrait Q { fn q(&self) -> u32 { 1 } }\nfn f() -> f32 { K }\n";
        assert!(why(base, &base.replace("/// a", "/// other words").replace("derive(Clone)", "derive(Clone, Debug)")).is_empty());
        assert!(why(base, &base.replace("{ K }", "{ K * 2.0 }").replace("K: f32 = 1.0", "K: f32 = 3.0")).is_empty());
        assert!(why(base, &base.replace("{ 1 }", "{ 2 }")).is_empty(), "a default method's body");
        assert!(why(base, &format!("{base} struct New {{ x: u8 }} fn g(n: New) {{}}")).is_empty());
        assert_eq!(why(base, &base.replace("b: u8", "b: u16")), ["struct S changed (x/src/lib.rs)"]);
        assert_eq!(why(base, &base.replace("M: usize = 2", "M: usize = 3")), ["const M changed and is a length in a type"]);
        assert_eq!(why(base, &base.replace("T: u32", "T: u64")), ["static T changed (x/src/lib.rs)"]);
        assert_eq!(why(base, &base.replace("fn q(&self)", "fn p(&self); fn q(&self)")), ["trait Q changed (x/src/lib.rs)"]);
    }

    #[test]
    fn visibility_and_optional_field_commas_work_in_both_directions() {
        let a = "pub struct S { a: u32 } struct T(pub u8); pub enum E { X(u8), Y { z: u32 } }
                 union U { x: u32 } pub type A = (u32,); trait Q { fn f(&self); }";
        let b = "struct S { pub(crate) a: u32, } pub struct T(u8,); enum E { X(u8,), Y { z: u32, }, }
                 pub union U { pub x: u32, } type A = (u32,); pub trait Q { fn f(&self); }";
        assert!(why(a, b).is_empty());
        assert!(why(b, a).is_empty());
    }

    #[test]
    fn visibility_edits_do_not_hide_layout_changes() {
        for (old, new) in [
            ("struct S { a: u8, b: u8 }", "pub struct S { b: u8, a: u8, }"),
            ("struct S(u8);", "struct S(pub u16,);"),
            ("#[repr(C)] struct S(u32);", "#[repr(packed)] pub struct S(u32,);"),
            ("struct S(u32);", r#"pub struct S(#[cfg(feature = "x")] u32,);"#),
            ("enum E { A = 1 }", "pub enum E { A = 2, }"),
            ("enum E { A((u8,)) }", "pub enum E { A((u8),), }"),
            ("union U { x: u8 }", "union U { pub x: u32, }"),
            ("union U { x: [u8; N] } const N: usize = 1;", "pub union U { x: [u8; N], } const N: usize = 2;"),
            ("type A = (u8,);", "pub type A = (u8);"),
            ("trait Q { fn f(&self); }", "pub trait Q { fn f(&mut self); }"),
        ] {
            assert!(!why(old, new).is_empty(), "{old} -> {new}");
        }
    }
}

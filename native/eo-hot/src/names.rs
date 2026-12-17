//! Compiler names ("v0 mangling") read back. Two uses: a short name for messages, and a key that does
//! not change when an `impl` block is added or removed further up in a module: the compiler numbers
//! those blocks, so every name after it moves by one though nothing in it changed.

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
    /// for a message: no generic arguments, no crate hashes
    short: bool,
    depth: usize,
    out: String,
}

/// `eo_render::look::LookGpu::encode`, or the name as it is when it is not one of the compiler's.
pub fn short(name: &str) -> String {
    read(name, true).unwrap_or_else(|| name.to_string())
}

/// The whole name with the numbers of the `impl` blocks left out.
pub fn key(name: &str) -> Option<String> {
    read(name, false)
}

fn read(name: &str, short: bool) -> Option<String> {
    let start = name.find("_R")? + 2;
    if start > 4 {
        return None;
    }
    let mut r = Reader { b: &name.as_bytes()[start..], at: 0, short, depth: 0, out: String::new() };
    r.path()?;
    if !short && r.at < r.b.len() {
        // (the crate it was made for, a suffix)
        r.out.push('@');
        if r.path().is_none() {
            let rest = String::from_utf8_lossy(&r.b[r.at..]).into_owned();
            r.out.push_str(&rest);
        }
    }
    Some(r.out)
}

impl Reader<'_> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.at).copied()
    }
    fn eat(&mut self, c: u8) -> bool {
        let yes = self.peek() == Some(c);
        self.at += yes as usize;
        yes
    }
    fn next(&mut self) -> Option<u8> {
        self.at += 1;
        self.b.get(self.at - 1).copied()
    }
    /// `_` is 0, `0_` is 1 …
    fn base62(&mut self) -> Option<u64> {
        if self.eat(b'_') {
            return Some(0);
        }
        let mut n = 0u64;
        loop {
            let d = match self.next()? {
                b'_' => return n.checked_add(1),
                c @ b'0'..=b'9' => c - b'0',
                c @ b'a'..=b'z' => c - b'a' + 10,
                c @ b'A'..=b'Z' => c - b'A' + 36,
                _ => return None,
            };
            n = n.checked_mul(62)?.checked_add(d as u64)?;
        }
    }
    fn disambiguator(&mut self) -> Option<u64> {
        if self.eat(b's') { self.base62()?.checked_add(1) } else { Some(0) }
    }
    fn word(&mut self) -> Option<String> {
        let puny = self.eat(b'u');
        let from = self.at;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) && !(self.at == from + 1 && self.b[from] == b'0') {
            self.at += 1;
        }
        let n: usize = std::str::from_utf8(&self.b[from..self.at]).ok()?.parse().ok()?;
        self.eat(b'_');
        let w = std::str::from_utf8(self.b.get(self.at..self.at + n)?).ok()?;
        self.at += n;
        Some(if puny { format!("u:{w}") } else { w.to_string() })
    }
    /// Read what an earlier part of the name says, here.
    fn back(&mut self, f: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        let from = self.at - 1;
        let to = self.base62()? as usize;
        if to >= from {
            return None;
        }
        let here = std::mem::replace(&mut self.at, to);
        f(self)?;
        self.at = here;
        Some(())
    }
    fn deeper(&mut self, f: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        self.depth += 1;
        let r = if self.depth > 200 || self.out.len() > 1 << 16 { None } else { f(self) };
        self.depth -= 1;
        r
    }
    /// Read without keeping the text.
    fn silent(&mut self, f: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        let n = self.out.len();
        f(self)?;
        self.out.truncate(n);
        Some(())
    }
    fn path(&mut self) -> Option<()> {
        self.deeper(|r| match r.next()? {
            b'C' => {
                let d = r.disambiguator()?;
                let w = r.word()?;
                r.out.push_str(&w);
                if !r.short {
                    r.out.push_str(&format!("[{d:x}]"));
                }
                Some(())
            }
            c @ (b'M' | b'X') => {
                // (the number of the block, and where it is written)
                r.disambiguator()?;
                if r.short {
                    r.silent(Self::path)?;
                } else {
                    r.out.push_str("<in ");
                    r.path()?;
                    r.out.push(' ');
                }
                r.ty()?;
                if c == b'X' {
                    if r.short {
                        r.silent(Self::path)?;
                    } else {
                        r.out.push_str(" as ");
                        r.path()?;
                    }
                }
                if !r.short {
                    r.out.push('>');
                }
                Some(())
            }
            b'Y' => {
                if r.short {
                    r.silent(Self::ty)?;
                    return r.path();
                }
                r.out.push('<');
                r.ty()?;
                r.out.push_str(" as ");
                r.path()?;
                r.out.push('>');
                Some(())
            }
            b'N' => {
                let ns = r.next()?;
                r.path()?;
                let d = r.disambiguator()?;
                let w = r.word()?;
                r.out.push_str("::");
                match ns {
                    b'C' if r.short => r.out.push_str("{closure}"),
                    b'C' => r.out.push_str(&format!("{{closure#{d}}}")),
                    _ if d == 0 || r.short => r.out.push_str(&w),
                    _ => r.out.push_str(&format!("{w}#{d}")),
                }
                if ns.is_ascii_uppercase() && ns != b'C' {
                    r.out.push_str(&format!("{{{}}}", ns as char));
                }
                Some(())
            }
            b'I' => {
                r.path()?;
                let n = r.out.len();
                r.out.push('<');
                while !r.eat(b'E') {
                    match r.peek()? {
                        b'L' => {
                            r.at += 1;
                            r.base62()?;
                            r.out.push('\'');
                        }
                        b'K' => {
                            r.at += 1;
                            r.constant()?;
                        }
                        _ => r.ty()?,
                    }
                    r.out.push(',');
                }
                r.out.push('>');
                if r.short {
                    r.out.truncate(n);
                }
                Some(())
            }
            b'B' => r.back(Self::path),
            _ => None,
        })
    }
    fn ty(&mut self) -> Option<()> {
        self.deeper(|r| {
            let c = r.peek()?;
            if c.is_ascii_lowercase() {
                r.at += 1;
                r.out.push_str(match c {
                    b'f' => "f32",
                    b'd' => "f64",
                    b'h' => "u8",
                    b'm' => "u32",
                    b'l' => "i32",
                    b'j' => "usize",
                    b'y' => "u64",
                    b'e' => "str",
                    b'b' => "bool",
                    b'u' => "()",
                    _ => return Some(r.out.push(c as char)),
                });
                return Some(());
            }
            match c {
                b'A' | b'S' => {
                    r.at += 1;
                    r.out.push('[');
                    r.ty()?;
                    if c == b'A' {
                        r.out.push(';');
                        r.constant()?;
                    }
                    r.out.push(']');
                }
                b'T' => {
                    r.at += 1;
                    r.out.push('(');
                    while !r.eat(b'E') {
                        r.ty()?;
                        r.out.push(',');
                    }
                    r.out.push(')');
                }
                b'R' | b'Q' | b'P' | b'O' => {
                    r.at += 1;
                    if matches!(c, b'R' | b'Q') && r.eat(b'L') {
                        r.base62()?;
                    }
                    r.out.push_str(match c {
                        b'R' => "&",
                        b'Q' => "&mut ",
                        b'P' => "*const ",
                        _ => "*mut ",
                    });
                    r.ty()?;
                }
                b'F' => {
                    r.at += 1;
                    if r.eat(b'G') {
                        r.base62()?;
                    }
                    if r.eat(b'U') {
                        r.out.push_str("unsafe ");
                    }
                    if r.eat(b'K') {
                        let abi = if r.eat(b'C') { "C".to_string() } else { r.word()? };
                        r.out.push_str(&abi);
                    }
                    r.out.push_str("fn(");
                    while !r.eat(b'E') {
                        r.ty()?;
                        r.out.push(',');
                    }
                    r.out.push_str(")->");
                    r.ty()?;
                }
                b'D' => {
                    r.at += 1;
                    if r.eat(b'G') {
                        r.base62()?;
                    }
                    r.out.push_str("dyn ");
                    while !r.eat(b'E') {
                        r.path()?;
                        while r.eat(b'p') {
                            let w = r.word()?;
                            r.out.push_str(&format!(" {w}="));
                            r.ty()?;
                        }
                        r.out.push('+');
                    }
                    if r.eat(b'L') {
                        r.base62()?;
                    }
                }
                b'B' => {
                    r.at += 1;
                    r.back(Self::ty)?;
                }
                _ => r.path()?,
            }
            Some(())
        })
    }
    fn constant(&mut self) -> Option<()> {
        self.deeper(|r| {
            let c = r.next()?;
            match c {
                b'B' => return r.back(Self::constant),
                b'p' => r.out.push('_'),
                b'R' | b'Q' => {
                    r.out.push('&');
                    r.constant()?;
                }
                b'A' | b'T' => {
                    r.out.push(c as char);
                    while !r.eat(b'E') {
                        r.constant()?;
                        r.out.push(',');
                    }
                }
                b'V' => {
                    r.path()?;
                    match r.next()? {
                        b'U' => {}
                        b'T' => {
                            while !r.eat(b'E') {
                                r.constant()?;
                                r.out.push(',');
                            }
                        }
                        b'S' => {
                            while !r.eat(b'E') {
                                r.disambiguator()?;
                                let w = r.word()?;
                                r.out.push_str(&format!("{w}:"));
                                r.constant()?;
                                r.out.push(',');
                            }
                        }
                        _ => return None,
                    }
                }
                c if c.is_ascii_lowercase() => {
                    r.out.push(c as char);
                    loop {
                        match r.next()? {
                            b'_' => break,
                            x => r.out.push(x as char),
                        }
                    }
                }
                _ => return None,
            }
            Some(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_of_an_impl_block_is_not_part_of_the_key() {
        let a = "__RINvMs7_NtCscb3NEts2Vmr_9eo_render4lookNtB6_7LookGpu21with_active_interiorsAmj4_NCNCNvMs7_B8_NtB8_8Renderer20encode_with_previewssh_00EB8_";
        assert_eq!(short(a), "eo_render::look::LookGpu::with_active_interiors");
        let b = a.replace("Ms7_", "Ms8_");
        assert_ne!(key(a), None);
        assert_eq!(key(a), key(&b));
        // (another closure is another thing)
        assert_ne!(key(a), key(&a.replace("sh_00", "sg_00")));
        assert_eq!(short("_main"), "_main");
    }
}

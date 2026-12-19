// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code. See ../../LICENSE.md for sources.

//! UE 5.9 PCG shape grammar for one oriented span, in metres. Compile once,
//! then fit multiple edges. The caller maps the intervals onto its own basis.
//! No implicit resizing of rigid modules or dropping unknown symbols.

#[derive(Clone, Copy, Debug)]
pub struct Module<'a> {
    pub symbol: &'a str,
    pub size: f64,
    pub scalable: bool,
}

#[derive(Debug, PartialEq)]
pub struct Span<'a> {
    pub symbol: &'a str,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, PartialEq)]
pub struct Fit<'a> {
    pub spans: Vec<Span<'a>>,
    pub remaining: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Syntax,
    UnknownSymbol,
    InvalidModule,
    InvalidLength,
    TooShort,
    Limit,
}

// Bound author input, nested expansion and work, including repeats whose
// minimum is zero. A short expression can otherwise emit billions of bays.
const MAX_MODULES: usize = 4096;
const MAX_DEPTH: usize = 32;

#[derive(PartialEq, Eq)]
enum Kind {
    Sequence,
    Priority,
    Weighted,
    Literal,
}

struct Node<'a> {
    kind: Kind,
    children: Vec<Node<'a>>,
    literal: Option<Module<'a>>,
    count: usize,
    repeat: bool,
    weight: u32,
    unit: f64,
    concrete: f64,
}

impl Node<'_> {
    fn minimum(&self) -> f64 {
        self.unit * self.count as f64
    }
}

pub struct Grammar<'a>(Node<'a>);

struct Parser<'input, 'a> {
    tokens: std::iter::Peekable<std::str::SplitWhitespace<'input>>,
    modules: &'input [Module<'a>],
}

impl<'a> Parser<'_, 'a> {
    fn node(&mut self, open: &str, depth: usize) -> Result<Node<'a>, Error> {
        if depth > MAX_DEPTH {
            return Err(Error::Limit);
        }
        let (kind, close) = match open {
            "" => (Kind::Sequence, None),
            "[" => (Kind::Sequence, Some("]")),
            "{" => (Kind::Weighted, Some("}")),
            "<" => (Kind::Priority, Some(">")),
            "]" | "}" | ">" | "," | ":" | "*" | "+" => return Err(Error::Syntax),
            symbol => {
                let m = self
                    .modules
                    .iter()
                    .find(|m| m.symbol.eq_ignore_ascii_case(symbol))
                    .ok_or(Error::UnknownSymbol)?;
                return Ok(Node {
                    kind: Kind::Literal,
                    children: vec![],
                    literal: Some(*m),
                    unit: m.size,
                    concrete: m.size,
                    count: 1,
                    repeat: false,
                    weight: 1,
                });
            }
        };
        let mut children = vec![];
        let mut unit = if kind == Kind::Sequence {
            0.0
        } else {
            f64::INFINITY
        };
        let mut concrete = f64::INFINITY;
        loop {
            let token = self.tokens.next().ok_or(Error::Syntax)?;
            let mut child = self.node(token, depth + 1)?;
            match self.tokens.peek().copied() {
                Some(t @ ("*" | "+")) => {
                    self.tokens.next();
                    child.count = usize::from(t == "+");
                    child.repeat = true;
                }
                Some(t) if t.as_bytes()[0].is_ascii_digit() => {
                    self.tokens.next();
                    child.count = t.parse().map_err(|_| Error::Syntax)?;
                    if child.count == 0 || child.count > MAX_MODULES {
                        return Err(Error::Limit);
                    }
                }
                _ => {}
            }
            if self.tokens.next_if_eq(&":").is_some() {
                child.weight = self
                    .tokens
                    .next()
                    .ok_or(Error::Syntax)?
                    .parse()
                    .map_err(|_| Error::Syntax)?;
                if kind != Kind::Weighted || !(1..=127).contains(&child.weight) {
                    return Err(Error::Syntax);
                }
            }
            if kind == Kind::Sequence {
                unit += child.minimum();
            } else {
                unit = unit.min(child.minimum());
            }
            concrete = concrete.min(child.concrete * child.count.max(1) as f64);
            children.push(child);
            match self.tokens.next() {
                Some(",") => continue,
                t if t == close => break,
                _ => return Err(Error::Syntax),
            }
        }
        if !unit.is_finite() || !concrete.is_finite() {
            return Err(Error::InvalidModule);
        }
        Ok(Node {
            kind,
            children,
            literal: None,
            unit,
            concrete: unit.max(concrete),
            count: 1,
            repeat: false,
            weight: 1,
        })
    }
}

struct Stream(u32);
impl Stream {
    fn pick(&mut self, total: u32) -> u32 {
        self.0 = self.0.wrapping_mul(196314165).wrapping_add(907633515);
        let fraction = f32::from_bits(0x3f800000 | (self.0 >> 9)) - 1.0;
        (fraction * total as f32) as u32
    }
}

#[derive(Clone, Copy)]
enum Instance<'n, 'a> {
    Fixed(&'n Node<'a>),
    Repeat(&'n Node<'a>),
}

fn expand<'n, 'a>(out: &mut Vec<Instance<'n, 'a>>, node: &'n Node<'a>) -> Result<(), Error> {
    if out.len() + node.count + usize::from(node.repeat) > MAX_MODULES {
        return Err(Error::Limit);
    }
    out.extend(std::iter::repeat_n(Instance::Fixed(node), node.count));
    if node.repeat {
        out.push(Instance::Repeat(node));
    }
    Ok(())
}

impl<'a> Grammar<'a> {
    pub fn compile(rule: &str, modules: &[Module<'a>]) -> Result<Self, Error> {
        if rule.len() > 16384 || modules.len() > MAX_MODULES {
            return Err(Error::Limit);
        }
        for (i, m) in modules.iter().enumerate() {
            if m.symbol.is_empty()
                || !m.size.is_finite()
                || m.size <= 0.0
                || modules[..i]
                    .iter()
                    .any(|prev| prev.symbol.eq_ignore_ascii_case(m.symbol))
            {
                return Err(Error::InvalidModule);
            }
        }
        let mut tokens = String::new();
        for c in rule.chars() {
            if "[]<>{},:*+".contains(c) {
                tokens.extend([' ', c, ' ']);
            } else if !matches!(c, '\r' | '\n') {
                tokens.push(c);
            }
        }
        let mut parser = Parser {
            tokens: tokens.split_whitespace().peekable(),
            modules,
        };
        Ok(Self(parser.node("", 0)?))
    }

    /// The seed is the PCG context seed plus the segment seed (wrapping u32).
    pub fn fit(&self, length: f64, seed: u32) -> Result<Fit<'a>, Error> {
        use Instance::*;
        if !length.is_finite() || length < 0.0 {
            return Err(Error::InvalidLength);
        }
        if length <= 1e-8 {
            return Ok(Fit {
                spans: vec![],
                remaining: length,
            });
        }
        let mut remaining = length - self.0.minimum();
        if remaining < 0.0 {
            return Err(Error::TooShort);
        }
        let mut stream = Stream(seed);
        let mut current = vec![Fixed(&self.0)];
        let mut expanded = vec![];
        let mut work = 0usize;
        loop {
            // Reserve the entire minimum first. One breadth-first expansion
            // precedes each left-to-right repetition pass, including the first.
            work += current.len();
            if work > MAX_MODULES * MAX_MODULES {
                return Err(Error::Limit);
            }
            let mut changed = false;
            for item in current.drain(..) {
                let Fixed(node) = item else {
                    expanded.push(item);
                    continue;
                };
                match node.kind {
                    Kind::Literal => {
                        expanded.push(item);
                        continue;
                    }
                    Kind::Sequence => {
                        for child in &node.children {
                            expand(&mut expanded, child)?;
                        }
                    }
                    Kind::Priority | Kind::Weighted => {
                        let mut valid = node
                            .children
                            .iter()
                            .filter(|c| c.minimum() - node.unit <= remaining);
                        let mut pick = if node.kind == Kind::Weighted {
                            stream.pick(valid.clone().map(|c| c.weight).sum())
                        } else {
                            0
                        };
                        let choice = valid
                            .find(|c| {
                                if pick < c.weight {
                                    true
                                } else {
                                    pick -= c.weight;
                                    false
                                }
                            })
                            .ok_or(Error::TooShort)?;
                        remaining -= choice.minimum() - node.unit;
                        expand(&mut expanded, choice)?;
                    }
                }
                changed = true;
            }
            for item in expanded.drain(..) {
                if let Repeat(node) = item {
                    if node.concrete > remaining {
                        continue;
                    }
                    remaining -= node.unit;
                    current.push(Fixed(node));
                    changed = true;
                }
                current.push(item);
                if current.len() > MAX_MODULES {
                    return Err(Error::Limit);
                }
            }
            if !changed {
                break;
            }
        }

        let literals = current.iter().filter_map(|i| match i {
            Fixed(node) => node.literal,
            Repeat(_) => None,
        });
        let scalable: f64 = literals
            .clone()
            .filter(|m| m.scalable)
            .map(|m| m.size)
            .sum();
        let extra = if scalable > 0.0 && remaining > 1e-8 {
            let scale = remaining / scalable;
            remaining = 0.0;
            scale
        } else {
            0.0
        };
        let mut cursor = 0.0;
        let mut spans = vec![];
        for m in literals {
            let start = cursor;
            cursor += m.size * if m.scalable { 1.0 + extra } else { 1.0 };
            if !cursor.is_finite() || cursor <= start {
                return Err(Error::InvalidLength);
            }
            spans.push(Span {
                symbol: m.symbol,
                start,
                end: cursor,
            });
        }
        Ok(Fit { spans, remaining })
    }
}

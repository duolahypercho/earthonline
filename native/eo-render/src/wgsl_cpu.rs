//! (tests) Runs one function of an assembled shader on the CPU, from naga's own reading of it,
//! so a test checks the numbers the shader's text gives with no graphics card. Scalars, vectors,
//! structs, arrays, matrices times vectors, `if`, `switch`, loops, calls, private and buffer variables,
//! and whole-pixel reads and writes of a picture (`Shader::picture`); no samplers or derivatives: a
//! function that needs one of those is given a value instead (`Shader::stub`).

use std::cell::RefCell;
use std::collections::HashMap;

use wgpu::naga::{self, BinaryOperator as Bin, Expression as Ex, Function, Handle, Literal, MathFunction as Math, ScalarKind, Statement, TypeInner, UnaryOperator};

#[derive(Clone, Debug, PartialEq)]
pub enum V {
    F(f32),
    U(u32),
    I(i32),
    B(bool),
    /// A vector, struct or array.
    L(Vec<V>),
    /// Memory: which variable, and the members taken into it.
    Ptr(usize, Vec<usize>),
}

impl V {
    pub fn f(&self) -> f32 {
        let V::F(x) = self else { panic!("not a float: {self:?}") };
        *x
    }
    pub fn u(&self) -> u32 {
        let V::U(x) = self else { panic!("not a u32: {self:?}") };
        *x
    }
    fn b(&self) -> bool {
        let V::B(x) = self else { panic!("not a bool: {self:?}") };
        *x
    }
    pub fn list(&self) -> &[V] {
        let V::L(x) = self else { panic!("not a list: {self:?}") };
        x
    }
    pub fn floats(&self) -> Vec<f32> {
        self.list().iter().map(V::f).collect()
    }
    pub fn vec(x: &[f32]) -> V {
        V::L(x.iter().map(|x| V::F(*x)).collect())
    }
    fn index(&self) -> usize {
        match self {
            V::U(x) => *x as usize,
            V::I(x) => *x as usize,
            v => panic!("not an index: {v:?}"),
        }
    }
}

pub struct Shader {
    m: naga::Module,
    memory: RefCell<Vec<V>>,
    globals: RefCell<HashMap<Handle<naga::GlobalVariable>, usize>>,
    stubs: HashMap<String, V>,
    pictures: RefCell<HashMap<Handle<naga::GlobalVariable>, Picture>>,
}

/// A texture without mips: its width, and what a read of each pixel gives, row by row.
struct Picture {
    width: usize,
    px: Vec<V>,
}

struct Frame<'a> {
    f: &'a Function,
    args: Vec<V>,
    done: Vec<Option<V>>,
    locals: HashMap<Handle<naga::LocalVariable>, usize>,
    /// A `break` or `continue` on its way to its loop or switch.
    jump: Option<Jump>,
}

#[derive(Clone, Copy, PartialEq)]
enum Jump {
    Break,
    Continue,
}

/// `f` over the lanes of its operands, a scalar given to every lane.
fn lanes(of: &[&V], f: &impl Fn(&[&V]) -> V) -> V {
    let Some(n) = of.iter().find_map(|v| if let V::L(l) = v { Some(l.len()) } else { None }) else { return f(of) };
    V::L((0..n).map(|k| f(&of.iter().map(|v| if let V::L(l) = v { &l[k] } else { *v }).collect::<Vec<_>>())).collect())
}

impl Shader {
    pub fn new(m: naga::Module) -> Self {
        Self { m, memory: RefCell::default(), globals: RefCell::default(), stubs: HashMap::new(), pictures: RefCell::default() }
    }

    /// The texture `name` holds `px`, `width` to a row: a vec4 each, or a float in a depth texture.
    pub fn picture(&self, name: &str, width: usize, px: Vec<V>) {
        self.pictures.borrow_mut().insert(self.variable(name), Picture { width, px });
    }

    /// What `picture` or the shader wrote there.
    pub fn picture_px(&self, name: &str) -> Vec<V> {
        self.pictures.borrow()[&self.variable(name)].px.clone()
    }

    fn variable(&self, name: &str) -> Handle<naga::GlobalVariable> {
        self.m.global_variables.iter().find(|(_, g)| g.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("no variable {name}")).0
    }

    fn picture_of(&self, fr: &Frame, image: Handle<Ex>) -> Handle<naga::GlobalVariable> {
        let Ex::GlobalVariable(g) = fr.f.expressions[image] else { panic!("a texture handed to a function is not read here") };
        g
    }

    /// The pixel's place in the picture; None outside it.
    fn pixel(of: &Picture, at: &V) -> Option<usize> {
        let [x, y] = [0, 1].map(|k| match at.list()[k] {
            V::I(x) => i64::from(x),
            V::U(x) => i64::from(x),
            ref v => panic!("not a pixel: {v:?}"),
        });
        (x >= 0 && y >= 0 && x < of.width as i64 && y < (of.px.len() / of.width) as i64).then(|| y as usize * of.width + x as usize)
    }

    /// Every call of `name` gives `v`.
    pub fn stub(&mut self, name: &str, v: V) {
        assert!(self.m.functions.iter().any(|(_, f)| f.name.as_deref() == Some(name)), "no {name} in the shader");
        self.stubs.insert(name.into(), v);
    }

    /// A struct's member by its name.
    pub fn member(&self, of: &str, name: &str) -> usize {
        let (_, t) = self.m.types.iter().find(|(_, t)| t.name.as_deref() == Some(of)).unwrap_or_else(|| panic!("no struct {of}"));
        let TypeInner::Struct { members, .. } = &t.inner else { panic!("{of} is no struct") };
        members.iter().position(|m| m.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("{of} has no {name}"))
    }

    /// The shader's constant `name`.
    pub fn named(&self, name: &str) -> V {
        let (_, c) = self.m.constants.iter().find(|(_, c)| c.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("no constant {name}"));
        self.constant(c.init)
    }

    /// A struct of zeros.
    pub fn zeros(&self, of: &str) -> V {
        let (h, _) = self.m.types.iter().find(|(_, t)| t.name.as_deref() == Some(of)).unwrap_or_else(|| panic!("no struct {of}"));
        self.zero(h)
    }

    /// The memory held now: `forget` it back to this after calls whose locals are done with.
    pub fn mark(&self) -> usize {
        self.memory.borrow().len()
    }

    pub fn forget(&self, mark: usize) {
        self.memory.borrow_mut().truncate(mark);
        self.globals.borrow_mut().retain(|_, slot| *slot < mark);
    }

    /// New memory holding `v`: a pointer to give a function, or to read after it.
    pub fn alloc(&self, v: V) -> V {
        self.memory.borrow_mut().push(v);
        V::Ptr(self.memory.borrow().len() - 1, vec![])
    }

    /// The shader's own variable `name`, zero until it is written.
    pub fn global(&self, name: &str) -> V {
        V::Ptr(self.global_slot(self.variable(name)), vec![])
    }

    pub fn load(&self, p: &V) -> V {
        let V::Ptr(slot, path) = p else { panic!("not a pointer: {p:?}") };
        let memory = self.memory.borrow();
        path.iter().fold(&memory[*slot], |v, k| &v.list()[(*k).min(v.list().len() - 1)]).clone()
    }

    pub fn store(&self, p: &V, v: V) {
        let V::Ptr(slot, path) = p else { panic!("not a pointer: {p:?}") };
        let mut memory = self.memory.borrow_mut();
        let mut at = &mut memory[*slot];
        for k in path {
            let V::L(l) = at else { panic!("no member {k}") };
            let last = l.len() - 1;
            at = &mut l[(*k).min(last)];
        }
        *at = v;
    }

    pub fn call(&self, name: &str, args: Vec<V>) -> Option<V> {
        let (h, _) = self.m.functions.iter().find(|(_, f)| f.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("no {name} in the shader"));
        self.run(h, args)
    }

    /// One turn of the compute shader `name`; `args` are its built-in inputs.
    pub fn enter(&self, name: &str, args: Vec<V>) {
        let e = self.m.entry_points.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("no {name} in the shader"));
        self.body(&e.function, args);
    }

    fn run(&self, h: Handle<Function>, args: Vec<V>) -> Option<V> {
        self.body(&self.m.functions[h], args)
    }

    fn body(&self, f: &Function, args: Vec<V>) -> Option<V> {
        if let Some(v) = self.stubs.get(f.name.as_deref().unwrap_or("")) {
            return Some(v.clone());
        }
        let mut frame = Frame { f, args, done: vec![None; f.expressions.len()], locals: HashMap::new(), jump: None };
        for (l, var) in f.local_variables.iter() {
            let v = var.init.map_or_else(|| self.zero(var.ty), |e| self.value(&mut frame, e));
            let V::Ptr(slot, _) = self.alloc(v) else { unreachable!() };
            frame.locals.insert(l, slot);
        }
        self.block(&mut frame, &f.body).flatten()
    }

    /// Some once the function has returned.
    fn block(&self, fr: &mut Frame, b: &naga::Block) -> Option<Option<V>> {
        for s in b.iter() {
            if fr.jump.is_some() {
                break;
            }
            match s {
                Statement::Break => fr.jump = Some(Jump::Break),
                Statement::Continue => fr.jump = Some(Jump::Continue),
                Statement::Switch { selector, cases } => {
                    let k = self.value(fr, *selector);
                    let hit = |v: &naga::SwitchValue| match (v, &k) {
                        (naga::SwitchValue::I32(a), V::I(b)) => a == b,
                        (naga::SwitchValue::U32(a), V::U(b)) => a == b,
                        _ => false,
                    };
                    let from = cases.iter().position(|c| hit(&c.value)).or_else(|| cases.iter().position(|c| c.value == naga::SwitchValue::Default));
                    for case in cases.iter().skip(from.unwrap_or(cases.len())) {
                        if let Some(out) = self.block(fr, &case.body) {
                            return Some(out);
                        }
                        if !case.fall_through {
                            break;
                        }
                    }
                    if fr.jump == Some(Jump::Break) {
                        fr.jump = None;
                    }
                }
                Statement::Loop { body, continuing, break_if } => {
                    let mut turns = 0;
                    loop {
                        turns += 1;
                        assert!(turns <= 10_000, "a loop that does not end");
                        if let Some(out) = self.block(fr, body) {
                            return Some(out);
                        }
                        if fr.jump.take() == Some(Jump::Break) {
                            break;
                        }
                        if let Some(out) = self.block(fr, continuing) {
                            return Some(out);
                        }
                        if let Some(c) = break_if {
                            if self.value(fr, *c).b() {
                                break;
                            }
                        }
                    }
                }
                Statement::Emit(range) => {
                    for e in range.clone() {
                        fr.done[e.index()] = None;
                        self.value(fr, e);
                    }
                }
                Statement::Block(b) => {
                    if let Some(out) = self.block(fr, b) {
                        return Some(out);
                    }
                }
                Statement::If { condition, accept, reject } => {
                    let side = if self.value(fr, *condition).b() { accept } else { reject };
                    if let Some(out) = self.block(fr, side) {
                        return Some(out);
                    }
                }
                Statement::Return { value } => return Some(value.map(|e| self.value(fr, e))),
                Statement::Store { pointer, value } => {
                    let (p, v) = (self.value(fr, *pointer), self.value(fr, *value));
                    self.store(&p, v);
                }
                Statement::ImageStore { image, coordinate, value, .. } => {
                    let (at, v, g) = (self.value(fr, *coordinate), self.value(fr, *value), self.picture_of(fr, *image));
                    let mut all = self.pictures.borrow_mut();
                    let to = all.get_mut(&g).expect("a picture to write");
                    if let Some(k) = Self::pixel(to, &at) {
                        to.px[k] = v;
                    }
                }
                Statement::Call { function, arguments, result } => {
                    let args = arguments.iter().map(|a| self.value(fr, *a)).collect();
                    let v = self.run(*function, args);
                    if let Some(r) = result {
                        fr.done[r.index()] = v;
                    }
                }
                s => panic!("{}: not run here: {s:?}", fr.f.name.as_deref().unwrap_or("")),
            }
        }
        None
    }

    fn value(&self, fr: &mut Frame, e: Handle<Ex>) -> V {
        if let Some(v) = &fr.done[e.index()] {
            return v.clone();
        }
        let f = fr.f;
        let v = match &f.expressions[e] {
            Ex::FunctionArgument(k) => fr.args[*k as usize].clone(),
            Ex::LocalVariable(l) => V::Ptr(fr.locals[l], vec![]),
            Ex::GlobalVariable(g) => match self.m.global_variables[*g].space {
                naga::AddressSpace::Handle => V::U(0), // a texture: only a stub reads one
                _ => V::Ptr(self.global_slot(*g), vec![]),
            },
            Ex::Load { pointer } => {
                let p = self.value(fr, *pointer);
                self.load(&p)
            }
            Ex::ImageLoad { image, coordinate, .. } => {
                let (at, g) = (self.value(fr, *coordinate), self.picture_of(fr, *image));
                let all = self.pictures.borrow();
                let of = all.get(&g).unwrap_or_else(|| panic!("no picture in {:?}", self.m.global_variables[g].name));
                Self::pixel(of, &at).map_or_else(|| Self::nothing(&of.px[0]), |k| of.px[k].clone())
            }
            Ex::ImageQuery { image, query: naga::ImageQuery::Size { .. } } => {
                let all = self.pictures.borrow();
                let of = &all[&self.picture_of(fr, *image)];
                V::L(vec![V::U(of.width as u32), V::U((of.px.len() / of.width) as u32)])
            }
            Ex::ArrayLength(p) => {
                let p = self.value(fr, *p);
                V::U(self.load(&p).list().len() as u32)
            }
            x => self.pure(x, &mut |e| self.value(fr, e)),
        };
        fr.done[e.index()] = Some(v.clone());
        v
    }

    fn constant(&self, e: Handle<Ex>) -> V {
        self.pure(&self.m.global_expressions[e], &mut |e| self.constant(e))
    }

    fn global_slot(&self, h: Handle<naga::GlobalVariable>) -> usize {
        if let Some(slot) = self.globals.borrow().get(&h) {
            return *slot;
        }
        let g = &self.m.global_variables[h];
        let v = g.init.map_or_else(|| self.zero(g.ty), |e| self.constant(e));
        let V::Ptr(slot, _) = self.alloc(v) else { unreachable!() };
        self.globals.borrow_mut().insert(h, slot);
        slot
    }

    /// A read outside a picture.
    fn nothing(like: &V) -> V {
        match like {
            V::F(_) => V::F(0.0),
            V::U(_) => V::U(0),
            V::I(_) => V::I(0),
            V::L(l) => V::L(l.iter().map(Self::nothing).collect()),
            v => panic!("no pixel is {v:?}"),
        }
    }

    fn scalar_zero(kind: ScalarKind) -> V {
        match kind {
            ScalarKind::Float | ScalarKind::AbstractFloat => V::F(0.0),
            ScalarKind::Uint => V::U(0),
            ScalarKind::Sint | ScalarKind::AbstractInt => V::I(0),
            ScalarKind::Bool => V::B(false),
        }
    }

    fn zero(&self, t: Handle<naga::Type>) -> V {
        match &self.m.types[t].inner {
            TypeInner::Scalar(s) | TypeInner::Atomic(s) => Self::scalar_zero(s.kind),
            TypeInner::Vector { size, scalar } => V::L(vec![Self::scalar_zero(scalar.kind); *size as usize]),
            TypeInner::Matrix { columns, rows, .. } => V::L(vec![V::vec(&vec![0.0; *rows as usize]); *columns as usize]),
            TypeInner::Array { base, size, .. } => {
                // a buffer's open-ended list is one entry long here
                let n = if let naga::ArraySize::Constant(n) = size { n.get() as usize } else { 1 };
                V::L(vec![self.zero(*base); n])
            }
            TypeInner::Struct { members, .. } => V::L(members.iter().map(|m| self.zero(m.ty)).collect()),
            t => panic!("no zero of {t:?}"),
        }
    }

    /// What an expression that reads no memory gives.
    fn pure(&self, x: &Ex, get: &mut dyn FnMut(Handle<Ex>) -> V) -> V {
        match x {
            Ex::Literal(l) => match l {
                Literal::F32(x) => V::F(*x),
                Literal::AbstractFloat(x) => V::F(*x as f32),
                Literal::U32(x) => V::U(*x),
                Literal::I32(x) => V::I(*x),
                Literal::AbstractInt(x) => V::I(*x as i32),
                Literal::Bool(x) => V::B(*x),
                l => panic!("literal {l:?}"),
            },
            Ex::Constant(c) => self.constant(self.m.constants[*c].init),
            Ex::ZeroValue(t) => self.zero(*t),
            Ex::Compose { ty, components } => {
                let parts: Vec<V> = components.iter().map(|c| get(*c)).collect();
                // a vector takes its parts' lanes
                if matches!(self.m.types[*ty].inner, TypeInner::Vector { .. }) {
                    V::L(parts.into_iter().flat_map(|p| if let V::L(l) = p { l } else { vec![p] }).collect())
                } else {
                    V::L(parts)
                }
            }
            Ex::Splat { size, value } => V::L(vec![get(*value); *size as usize]),
            Ex::Swizzle { size, vector, pattern } => {
                let v = get(*vector);
                V::L(pattern[..*size as usize].iter().map(|c| v.list()[*c as usize].clone()).collect())
            }
            Ex::Access { base, index } => {
                let k = get(*index).index();
                Self::part(get(*base), k)
            }
            Ex::AccessIndex { base, index } => Self::part(get(*base), *index as usize),
            Ex::Unary { op, expr } => lanes(&[&get(*expr)], &|v| match (op, v[0]) {
                (UnaryOperator::Negate, V::F(x)) => V::F(-x),
                (UnaryOperator::Negate, V::I(x)) => V::I(-x),
                (UnaryOperator::LogicalNot, V::B(x)) => V::B(!x),
                (UnaryOperator::BitwiseNot, V::U(x)) => V::U(!x),
                (op, v) => panic!("{op:?} of {v:?}"),
            }),
            Ex::Binary { op: Bin::Multiply, left, right } if matches!(get(*left), V::L(l) if matches!(l[0], V::L(_))) => {
                let (m, v) = (get(*left), get(*right).floats());
                let columns: Vec<Vec<f32>> = m.list().iter().map(V::floats).collect();
                V::vec(&(0..columns[0].len()).map(|r| columns.iter().zip(&v).map(|(c, x)| c[r] * x).sum()).collect::<Vec<f32>>())
            }
            Ex::Binary { op, left, right } => lanes(&[&get(*left), &get(*right)], &|v| Self::binary(*op, v[0], v[1])),
            Ex::Select { condition, accept, reject } => {
                let (c, a, r) = (get(*condition), get(*accept), get(*reject));
                match &c {
                    V::B(c) => if *c { a } else { r },
                    c => lanes(&[c, &a, &r], &|v| if v[0].b() { v[1].clone() } else { v[2].clone() }),
                }
            }
            Ex::Relational { fun, argument } => {
                let v = get(*argument);
                match fun {
                    naga::RelationalFunction::All => V::B(v.list().iter().all(V::b)),
                    naga::RelationalFunction::Any => V::B(v.list().iter().any(V::b)),
                    f => panic!("{f:?}"),
                }
            }
            Ex::As { expr, kind, convert } => lanes(&[&get(*expr)], &|v| match (kind, convert.is_some(), v[0]) {
                (ScalarKind::Float, true, V::U(x)) => V::F(*x as f32),
                (ScalarKind::Float, true, V::I(x)) => V::F(*x as f32),
                (ScalarKind::Float, true, V::F(x)) => V::F(*x),
                (ScalarKind::Uint, true, V::F(x)) => V::U(*x as u32),
                (ScalarKind::Uint, true, V::I(x)) => V::U(*x as u32),
                (ScalarKind::Uint, true, V::B(x)) => V::U(*x as u32),
                (ScalarKind::Uint, _, V::U(x)) => V::U(*x),
                (ScalarKind::Uint, false, V::I(x)) => V::U(*x as u32),
                (ScalarKind::Sint, true, V::F(x)) => V::I(*x as i32),
                (ScalarKind::Sint, true, V::U(x)) => V::I(*x as i32),
                (ScalarKind::Bool, true, V::U(x)) => V::B(*x != 0),
                (ScalarKind::Uint, false, V::F(x)) => V::U(x.to_bits()),
                (ScalarKind::Float, false, V::U(x)) => V::F(f32::from_bits(*x)),
                (k, c, v) => panic!("{v:?} as {k:?} ({c})"),
            }),
            Ex::Math { fun, arg, arg1, arg2, .. } => {
                let mut of = vec![get(*arg)];
                of.extend([arg1, arg2].into_iter().flatten().map(|e| get(*e)));
                Self::math(*fun, &of)
            }
            x => panic!("not run here: {x:?}"),
        }
    }

    fn part(v: V, k: usize) -> V {
        match v {
            V::Ptr(slot, mut path) => {
                path.push(k);
                V::Ptr(slot, path)
            }
            V::L(l) => l[k].clone(),
            v => panic!("no part {k} of {v:?}"),
        }
    }

    fn binary(op: Bin, a: &V, b: &V) -> V {
        match (op, a, b) {
            (Bin::Add, V::F(a), V::F(b)) => V::F(a + b),
            (Bin::Subtract, V::F(a), V::F(b)) => V::F(a - b),
            (Bin::Multiply, V::F(a), V::F(b)) => V::F(a * b),
            (Bin::Divide, V::F(a), V::F(b)) => V::F(a / b),
            (Bin::Add, V::I(a), V::I(b)) => V::I(a.wrapping_add(*b)),
            (Bin::Subtract, V::I(a), V::I(b)) => V::I(a.wrapping_sub(*b)),
            (Bin::Multiply, V::I(a), V::I(b)) => V::I(a.wrapping_mul(*b)),
            (Bin::Divide, V::I(a), V::I(b)) => V::I(a / b),
            (Bin::Modulo, V::I(a), V::I(b)) => V::I(a % b),
            (Bin::And, V::I(a), V::I(b)) => V::I(a & b),
            (Bin::Add, V::U(a), V::U(b)) => V::U(a.wrapping_add(*b)),
            (Bin::Subtract, V::U(a), V::U(b)) => V::U(a.wrapping_sub(*b)),
            (Bin::Multiply, V::U(a), V::U(b)) => V::U(a.wrapping_mul(*b)),
            (Bin::Divide, V::U(a), V::U(b)) => V::U(a / b),
            (Bin::Modulo, V::U(a), V::U(b)) => V::U(a % b),
            (Bin::ShiftLeft, V::U(a), V::U(b)) => V::U(a << b),
            (Bin::ShiftRight, V::U(a), V::U(b)) => V::U(a >> b),
            (Bin::And, V::U(a), V::U(b)) => V::U(a & b),
            (Bin::InclusiveOr, V::U(a), V::U(b)) => V::U(a | b),
            (Bin::ExclusiveOr, V::U(a), V::U(b)) => V::U(a ^ b),
            (Bin::And | Bin::LogicalAnd, V::B(a), V::B(b)) => V::B(a & b),
            (Bin::InclusiveOr | Bin::LogicalOr, V::B(a), V::B(b)) => V::B(a | b),
            (Bin::Equal, a, b) => V::B(a == b),
            (Bin::NotEqual, a, b) => V::B(a != b),
            (op, a, b) => {
                let order = match (a, b) {
                    (V::F(a), V::F(b)) => a.partial_cmp(b),
                    (V::U(a), V::U(b)) => a.partial_cmp(b),
                    (V::I(a), V::I(b)) => a.partial_cmp(b),
                    _ => panic!("{op:?} of {a:?} and {b:?}"),
                };
                V::B(order.is_some_and(|o| match op {
                    Bin::Less => o.is_lt(),
                    Bin::LessEqual => o.is_le(),
                    Bin::Greater => o.is_gt(),
                    Bin::GreaterEqual => o.is_ge(),
                    op => panic!("{op:?} of {a:?} and {b:?}"),
                }))
            }
        }
    }

    fn math(fun: Math, of: &[V]) -> V {
        let dot = |a: &V, b: &V| a.floats().iter().zip(b.floats()).map(|(a, b)| a * b).sum::<f32>();
        match fun {
            Math::Dot => return V::F(dot(&of[0], &of[1])),
            Math::Length => {
                return V::F(match &of[0] {
                    V::F(x) => x.abs(),
                    v => dot(v, v).sqrt(),
                });
            }
            Math::Distance => {
                let d: Vec<f32> = of[0].floats().iter().zip(of[1].floats()).map(|(a, b)| a - b).collect();
                return V::F(d.iter().map(|d| d * d).sum::<f32>().sqrt());
            }
            Math::Refract => {
                let (i, n, eta) = (of[0].floats(), of[1].floats(), of[2].f());
                let d = dot(&of[0], &of[1]);
                let k = 1.0 - eta * eta * (1.0 - d * d);
                let bent = |(i, n): (&f32, &f32)| if k < 0.0 { 0.0 } else { eta * i - (eta * d + k.sqrt()) * n };
                return V::vec(&i.iter().zip(&n).map(bent).collect::<Vec<_>>());
            }
            Math::Cross => {
                let (a, b) = (of[0].floats(), of[1].floats());
                return V::vec(&[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]);
            }
            Math::Unpack4x8snorm => return V::vec(&[0, 8, 16, 24].map(|k| (((of[0].u() >> k) as u8 as i8) as f32 / 127.0).max(-1.0))),
            Math::Unpack2x16unorm => return V::vec(&[0, 16].map(|k| ((of[0].u() >> k) as u16) as f32 / 65535.0)),
            Math::Unpack2x16snorm => return V::vec(&[0, 16].map(|k| (((of[0].u() >> k) as u16 as i16) as f32 / 32767.0).max(-1.0))),
            Math::Unpack4x8unorm => return V::vec(&[0, 8, 16, 24].map(|k| f32::from((of[0].u() >> k) as u8) / 255.0)),
            Math::Unpack2x16unorm => return V::vec(&[0, 16].map(|k| f32::from((of[0].u() >> k) as u16) / 65535.0)),
            Math::Unpack2x16float => return V::vec(&[0, 16].map(|k| crate::scene_light::f16_to_f32((of[0].u() >> k) as u16))),
            Math::Pack2x16float => {
                let v = of[0].floats();
                return V::U(u32::from(crate::ambient_bake::f16_bits(v[0])) | u32::from(crate::ambient_bake::f16_bits(v[1])) << 16);
            }
            Math::Reflect => {
                let twice = 2.0 * dot(&of[1], &of[0]);
                return V::vec(&of[0].floats().iter().zip(of[1].floats()).map(|(i, n)| i - twice * n).collect::<Vec<_>>());
            }
            Math::Normalize => {
                let l = dot(&of[0], &of[0]).sqrt();
                return V::vec(&of[0].floats().iter().map(|x| x / l).collect::<Vec<_>>());
            }
            _ => {}
        }
        lanes(&of.iter().collect::<Vec<_>>(), &|v| {
            if let (Math::Max | Math::Min, V::U(a), V::U(b)) = (fun, v[0], *v.get(1).unwrap_or(&v[0])) {
                return V::U(if fun == Math::Max { *a.max(b) } else { *a.min(b) });
            }
            if let V::I(a) = v[0] {
                let of: Vec<i32> = v.iter().map(|v| if let V::I(x) = v { *x } else { panic!("{fun:?} of {v:?}") }).collect();
                return V::I(match fun {
                    Math::Max => *a.max(&of[1]),
                    Math::Min => *a.min(&of[1]),
                    Math::Clamp => *a.max(&of[1]).min(&of[2]),
                    Math::Abs => a.abs(),
                    f => panic!("not run here: {f:?}"),
                });
            }
            let x: Vec<f32> = v.iter().map(|v| v.f()).collect();
            V::F(match fun {
                Math::Abs => x[0].abs(),
                Math::Min => x[0].min(x[1]),
                Math::Max => x[0].max(x[1]),
                Math::Clamp => x[0].max(x[1]).min(x[2]),
                Math::Saturate => x[0].clamp(0.0, 1.0),
                Math::Floor => x[0].floor(),
                Math::Ceil => x[0].ceil(),
                Math::Round => x[0].round_ties_even(),
                Math::Fract => x[0] - x[0].floor(),
                Math::Exp => x[0].exp(),
                Math::Exp2 => x[0].exp2(),
                Math::Log => x[0].ln(),
                Math::Log2 => x[0].log2(),
                Math::Pow => x[0].powf(x[1]),
                Math::Sqrt => x[0].sqrt(),
                Math::InverseSqrt => 1.0 / x[0].sqrt(),
                Math::Sin => x[0].sin(),
                Math::Cos => x[0].cos(),
                Math::Atan2 => x[0].atan2(x[1]),
                Math::Sign => if x[0] == 0.0 { 0.0 } else { x[0].signum() },
                Math::Step => if x[1] >= x[0] { 1.0 } else { 0.0 },
                Math::Mix => x[0] * (1.0 - x[2]) + x[1] * x[2],
                Math::SmoothStep => {
                    let t = ((x[2] - x[0]) / (x[1] - x[0])).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                }
                f => panic!("not run here: {f:?}"),
            })
        })
    }
}

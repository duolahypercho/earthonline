//! A process-wide on/off switch which a test sets for its own thread alone: tests run side by
//! side, and several of them compose the city's shader twice and compare the texts. Outside
//! this crate's tests it is the atomic it wraps.
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct Switch(AtomicBool);

#[cfg(test)]
thread_local! {
    static OWN: std::cell::RefCell<std::collections::HashMap<usize, bool>> = Default::default();
}

impl Switch {
    pub(crate) const fn new(on: bool) -> Self {
        Self(AtomicBool::new(on))
    }

    pub(crate) fn store(&self, on: bool, order: Ordering) {
        #[cfg(test)]
        {
            let _ = order;
            OWN.with(|own| own.borrow_mut().insert(std::ptr::from_ref(self) as usize, on));
        }
        #[cfg(not(test))]
        self.0.store(on, order);
    }

    pub(crate) fn load(&self, order: Ordering) -> bool {
        #[cfg(test)]
        if let Some(on) = OWN.with(|own| own.borrow().get(&(std::ptr::from_ref(self) as usize)).copied()) {
            return on;
        }
        self.0.load(order)
    }
}

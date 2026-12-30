//! Live observer input for the CPU café study. The input thread never
//! reads the simulation. A request is evaluated once by the tick that
//! receives it, even if nobody is available to greet at that moment.
use anyhow::Result;
use eo_sim::life::LifeSim;
use serde_json::json;
use std::sync::mpsc::{Receiver, TrySendError, sync_channel};

pub(super) struct Observer {
    receiver: Option<Receiver<()>>,
    last: Option<(&'static str, Option<u32>, usize, bool)>,
    pub history: Vec<serde_json::Value>,
    pub attempts: Vec<serde_json::Value>,
}

impl Observer {
    pub fn new(interactive: bool) -> Result<Self> {
        let receiver = if interactive {
            let (tx, rx) = sync_channel(1);
            std::thread::Builder::new()
                .name("observer-input".to_owned())
                .spawn(move || {
                    for line in std::io::stdin().lines().map_while(|line| line.ok()) {
                        if !line.trim().eq_ignore_ascii_case("wave") {
                            eprintln!("Type wave followed by Enter to greet the observed resident.");
                            continue;
                        }
                        match tx.try_send(()) {
                            Ok(()) => {}
                            Err(TrySendError::Full(_)) => eprintln!("A wave is already pending this tick."),
                            Err(TrySendError::Disconnected(_)) => break,
                        }
                    }
                })?;
            eprintln!("Type wave followed by Enter at any time. There is no automatic greeting.");
            Some(rx)
        } else {
            None
        };
        Ok(Self {
            receiver,
            last: None,
            history: Vec::new(),
            attempts: Vec::new(),
        })
    }

    pub fn sample(&mut self, life: &mut LifeSim, tick: usize, time: f64) -> bool {
        if let Some(state) = life.followed_activity() {
            let key = (
                state.purpose,
                state.destination,
                state.active_block,
                state.indoors,
            );
            if self.last != Some(key) {
                self.last = Some(key);
                self.history
                    .push(json!({"tick":tick, "time":time, "activity":state}));
                if self.receiver.is_some() {
                    eprintln!(
                        "{time:.2}s resident {} is {} at ({:.1},{:.1})",
                        state.cid, state.purpose, state.position[0], state.position[2]
                    );
                }
            }
        }
        if !self.receiver.as_ref().is_some_and(|rx| rx.try_recv().is_ok()) {
            return false;
        }
        let cid = life.followed_citizen();
        let accepted = cid.is_some_and(|id| life.wave_at_followed(id, time));
        self.attempts
            .push(json!({"tick":tick, "time":time, "cid":cid, "accepted":accepted}));
        eprintln!("{time:.3}s wave to {cid:?} accepted={accepted}");
        accepted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greeting_without_a_listener_is_consumed_once() {
        let (tx, rx) = sync_channel(1);
        let mut observer = Observer::new(false).unwrap();
        observer.receiver = Some(rx);
        let mut life = LifeSim::new(
            13,
            std::sync::Arc::new(eo_data::places::PlaceIndex::from_places(vec![])),
            eo_sim::StallRegistry::new(eo_sim::ParkingDims::bundled().unwrap()),
            eo_sim::venues::VenueRegistry::new(),
        );
        tx.try_send(()).unwrap();
        assert!(!observer.sample(&mut life, 0, 0.));
        assert!(!observer.sample(&mut life, 1, 1. / 60.));
        assert_eq!(observer.attempts.len(), 1);
        assert_eq!(observer.attempts[0]["accepted"], false);
        assert_eq!(observer.attempts[0]["tick"], 0);
        assert!(observer.history.is_empty());
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Opt-outs for private comparisons. Save the effective input so the
//! native replay and its film cannot silently use different switches.
use anyhow::{Result, ensure};
use serde_json::Value;
use std::ffi::OsStr;

#[derive(Default)]
pub(crate) struct Controls {
    suit: bool,
    plant: bool,
    aim: bool,
}

impl Controls {
    pub(crate) fn option(&mut self, arg: &OsStr) -> bool {
        match arg.to_str() {
            Some("--no-studio-suit") => self.suit = true,
            Some("--no-planned-walk") => self.plant = true,
            Some("--no-greeting-aim") => self.aim = true,
            _ => return false,
        };
        true
    }

    pub(crate) fn apply(&self, raw: Vec<u8>) -> Result<Vec<u8>> {
        if !self.suit && !self.plant && !self.aim {
            return Ok(raw);
        }
        let mut card: Value = serde_json::from_slice(&raw)?;
        ensure!(
            card["studio"] == true,
            "studio switches need a studio session"
        );
        if self.suit {
            for name in ["studio_suit", "studio_markers"] {
                if let Some(value) = card.get_mut(name) {
                    *value = Value::Bool(false);
                }
            }
        }
        if let Some(group) = card.get_mut("studio_group").and_then(Value::as_object_mut) {
            for (name, off) in [("planned_walk", self.plant), ("greet_partner", self.aim)] {
                if off && let Some(value) = group.get_mut(name) {
                    *value = Value::Bool(false);
                }
            }
        }
        Ok(serde_json::to_vec_pretty(&card)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opt_out_keeps_route_and_other_controls() {
        let mut controls = Controls::default();
        let input=br#"{"studio":true,"studio_group":{"planned_walk":true,"greet_partner":true,"routes":[2,7]}}"#.to_vec();
        assert_eq!(controls.apply(input.clone()).unwrap(), input);
        assert!(!controls.option(OsStr::new("--clip")));
        assert!(controls.option(OsStr::new("--no-planned-walk")));
        let card: Value = serde_json::from_slice(&controls.apply(input.clone()).unwrap()).unwrap();
        let group = &card["studio_group"];
        assert!(group["planned_walk"] == false && group["greet_partner"] == true);
        assert!(group["routes"][1] == 7);
        assert!(controls.option(OsStr::new("--no-greeting-aim")));
        let card: Value = serde_json::from_slice(&controls.apply(input).unwrap()).unwrap();
        assert!(card["studio_group"]["greet_partner"] == false);
    }
    #[test]
    fn suit_switch_disables_paint_and_tracking() {
        let mut controls = Controls::default();
        assert!(controls.option(OsStr::new("--no-studio-suit")));
        let input = br#"{"studio":true,"studio_markers":true,"studio_suit":true}"#.to_vec();
        let card: Value = serde_json::from_slice(&controls.apply(input).unwrap()).unwrap();
        assert!(card["studio_markers"] == false && card["studio_suit"] == false);
        assert!(controls.apply(br#"{"studio":false}"#.to_vec()).is_err());
    }
}

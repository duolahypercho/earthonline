//! Map original kit placements to retained records. A filtered chair
//! changes the ordinal of every later seat but never its furniture key.
use super::{KitEntry, SmartSlotKind, VenueLayout};
use crate::house_items::chair_key;
use eo_sim::{interaction::SeatSupport, venues::SlotSpec};

/// Original authored seat ordinal -> compacted record ordinal, or None
/// when the placement has no usable seat after the furniture pass.
pub(super) fn retained(
    entry: &KitEntry, layout: &VenueLayout,
) -> Result<Vec<Option<usize>>, &'static str> {
    let original = crate::shops::venue(entry).ok_or("missing original seat kit")?;
    match_slots(&original, layout)
}

fn match_slots(
    original: &VenueLayout, layout: &VenueLayout,
) -> Result<Vec<Option<usize>>, &'static str> {
    let kit = original.cafe.as_ref().ok_or("missing original seat record")?;
    let record = layout.cafe.as_ref().ok_or("missing compacted seat record")?;
    fn stations(room: &VenueLayout) -> Vec<&SlotSpec> {
        room.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).collect()
    }
    let authored = stations(original);
    let live = stations(layout);
    if original.building_id != layout.building_id || original.floor_y != layout.floor_y
        || kit.id != record.id || authored.len() != kit.seats.len()
        || live.len() != record.seats.len() || live.len() != record.seat_support.len()
    {
        return Err("unmatched seat kit");
    }
    let mut retained = vec![None; authored.len()];
    let mut prior = None;
    for (i, slot) in live.iter().enumerate() {
        let mut matches = authored.iter().enumerate().filter(|(j, candidate)| {
            kit.seats[*j] == record.seats[i] && candidate.pos == slot.pos
                && candidate.heading == slot.heading && candidate.group == slot.group
        });
        let (source, _) = matches.next().ok_or("unmatched retained seat")?;
        if matches.next().is_some() || prior.is_some_and(|j| j >= source)
            || authored.iter().enumerate().any(|(j, s)| j != source && s.pos == slot.pos)
        {
            return Err("ambiguous retained seat");
        }
        if let SeatSupport::Chair(key) = record.seat_support[i]
            && (key == 0 || key != chair_key(&layout.building_id, source))
        {
            return Err("changed retained chair key");
        }
        retained[source] = Some(i);
        prior = Some(source);
    }
    Ok(retained)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::cafe::{CafeRecord, Placing};
    use std::sync::Arc;

    fn rooms() -> (VenueLayout, VenueLayout) {
        let kit = CafeRecord::parse(include_str!("../../../../../public/data/interiors/cafe-01.json"))
            .unwrap();
        let original = kit.layout("cafe", &kit.id, &Placing {
            origin: [120., 6., 85.], into: [0., 1.], mirrored: true,
        });
        let mut layout = original.clone();
        let mut index = 0;
        layout.slots.retain(|s| {
            if s.kind != SmartSlotKind::CafeSeat { return true; }
            index += 1;
            matches!(index, 2 | 6 | 7 | 10)
        });
        let record = Arc::make_mut(layout.cafe.as_mut().unwrap());
        record.seats = [1, 5, 6, 9].map(|i| kit.seats[i]).to_vec();
        record.seat_support = vec![
            SeatSupport::Chair(chair_key("cafe", 1)), SeatSupport::Fixed,
            SeatSupport::Chair(chair_key("cafe", 6)),
            SeatSupport::Footrest { height_m: 6.3, radius_m: 0.15 },
        ];
        (original, layout)
    }

    #[test]
    fn retained_seats_preserve_original_placement_keys_after_gaps() {
        let (kit, layout) = rooms();
        assert_eq!(match_slots(&kit, &layout).unwrap(),
            [None, Some(0), None, None, None, Some(1), Some(2), None, None, Some(3)]);
    }

    #[test]
    fn retained_seats_refuse_recomputed_or_ambiguous_bindings() {
        let (mut kit, mut layout) = rooms();
        let record = Arc::make_mut(layout.cafe.as_mut().unwrap());
        record.seat_support[2] = SeatSupport::Chair(chair_key("cafe", 2));
        assert_eq!(match_slots(&kit, &layout), Err("changed retained chair key"));
        let record = Arc::make_mut(layout.cafe.as_mut().unwrap());
        record.seat_support[2] = SeatSupport::Chair(chair_key("cafe", 6));
        let mut seats = kit.slots.iter_mut().filter(|s| s.kind == SmartSlotKind::CafeSeat);
        let anchor = seats.next().unwrap();
        anchor.pos = seats.next().unwrap().pos;
        assert_eq!(match_slots(&kit, &layout), Err("ambiguous retained seat"));
    }
}

//! A pair accumulates quiet, mutually available time toward an invitation.
//! A suggestion alone never starts dialogue. The director must admit both
//! turns, and only a delivered line can count toward a completed exchange.
use super::super::{Citizen, CitizenId, Day, LifeSim, distance};
use crate::rng::{Key, Mulberry32};

// Keep enough time to finish an exchange before the scheduled departure.
const MIN_REMAINING: f64 = 12.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Quiet,
    Proposed(usize),
    Talking(u8),
}

/// One exchange, from accepted offer to completed playback or interruption.
#[derive(Clone, Copy, Debug)]
pub(super) struct Report {
    pub first: usize,
    pub lines: [u16; 2],
    pub cut: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Cadence {
    ids: [CitizenId; 2],
    random: Mulberry32,
    phase: Phase,
    last_time: Option<f64>,
    last_initiator: Option<usize>,
    report: Option<Report>,
    quiet: f64,
    target: f64,
    // Revalidated by the visit owner each tick. A question is addressed
    // to someone, unlike choosing who might open a new subject.
    answer_side: Option<usize>,
}

fn willingness(social: f32, energy: f32, stress: f32) -> f64 {
    if !social.is_finite()
        || !energy.is_finite()
        || !stress.is_finite()
        || energy <= 0.10
        || stress >= 0.90
    {
        return 0.;
    }
    let social = f64::from(social.clamp(0., 1.));
    let energy = f64::from(energy.clamp(0., 1.));
    let stress = f64::from(stress.clamp(0., 1.));
    (0.15 + 0.85 * social) * (0.2 + 0.8 * energy) * (1. - 0.85 * stress)
}

impl Cadence {
    pub(super) fn new(seed: u32, day: Day, ids: [CitizenId; 2]) -> Self {
        let mut sorted = ids;
        sorted.sort_unstable();
        let key = Key::new()
            .str("lounge")
            .sep()
            .int(u64::from(seed))
            .sep()
            .int(day as u64)
            .sep()
            .int(u64::from(sorted[0]))
            .sep()
            .int(u64::from(sorted[1]));
        let mut random = Mulberry32::new((key.draw() * 4_294_967_296.) as u32);
        let target = 2.5 + 3. * random.next_f64();
        Self {
            ids,
            random,
            phase: Phase::Quiet,
            last_time: None,
            last_initiator: None,
            report: None,
            quiet: 0.,
            target,
            answer_side: None,
        }
    }

    /// True only for a conversation admitted by this pair's scheduler.
    pub(super) fn active(&self) -> bool {
        matches!(self.phase, Phase::Talking(_))
    }

    /// A lost seat, interrupted turn or missing counterpart invalidates
    /// the old offer. Don't bank the interrupted contact as future consent.
    pub(super) fn pause(&mut self) {
        self.answer_side = None;
        self.quiet = 0.;
        match self.phase {
            Phase::Quiet => {}
            Phase::Talking(_) => self.close(true),
            Phase::Proposed(_) => {
                self.phase = Phase::Quiet;
                self.target = 4. + 7. * self.random.next_f64();
            }
        }
    }

    fn close(&mut self, cut: bool) {
        let Phase::Talking(mask) = self.phase else {
            return;
        };
        self.report = Some(Report {
            first: self.last_initiator.unwrap(),
            lines: [u16::from(mask & 1), u16::from(mask >> 1)],
            cut,
        });
        self.phase = Phase::Quiet;
        self.quiet = 0.;
        self.target = if cut {
            4. + 7. * self.random.next_f64()
        } else {
            28. + 42. * self.random.next_f64()
        };
    }

    pub(super) fn take_report(&mut self) -> Option<Report> {
        self.report.take()
    }

    /// Feed new, non-preview, nonempty dialogue lines in the order delivered.
    /// Side 0 is the first member, regardless of which one initiated.
    pub(super) fn line(&mut self, side: usize) -> bool {
        if let Phase::Talking(mask) = &mut self.phase
            && side < 2
            && *mask & (1 << side) == 0
        {
            *mask |= 1 << side;
            return true;
        }
        false
    }

    /// Call once immediately after attempting the suggested directed chat.
    /// A rejected proposal needs another period of mutual availability.
    pub(super) fn admit(&mut self, accepted: bool) {
        let Phase::Proposed(first) = self.phase else {
            return;
        };
        if accepted {
            self.last_initiator = Some(first);
            self.phase = Phase::Talking(0);
        } else {
            self.pause();
        }
    }

    fn inputs(
        &self,
        life: &LifeSim,
        members: [&Citizen; 2],
        time: f64,
    ) -> Option<(bool, [bool; 2], [f64; 2])> {
        let ids = members.map(|c| c.id);
        if ids != self.ids || ids[0] == ids[1] || !members.iter().all(|c| c.materialized) {
            return None;
        }
        let director = &life.dialogue;
        let partner = ids.map(|id| director.exchange_partner(id));
        let ours = partner == [Some(ids[1]), Some(ids[0])];
        let free = partner == [None, None]
            && ids
                .iter()
                .all(|&id| !director.is_citizen_speaking(id, time));
        let available = if free {
            [
                director.reserved_pair_available(ids[0], ids[1], time),
                director.reserved_pair_available(ids[1], ids[0], time),
            ]
        } else {
            [false; 2]
        };
        let interest = members.map(|c| {
            let drives = life
                .daily_drives(c.id)
                .or_else(|| life.citizen_drives(c.id));
            let stress = life.social.emotion(c.id).stress;
            let (energy, stress) =
                drives.map_or((0.65, stress), |d| (d.energy, stress.max(d.stress)));
            willingness(c.personality.sociability, energy, stress)
        });
        Some((ours, available, interest))
    }

    // Near departure a farewell can take less quiet time than opening
    // another topic. The usual interest and availability checks still apply.
    pub(super) fn approaching_end(&mut self) {
        if self.phase == Phase::Quiet {
            self.target = self.target.min(3.5);
        }
    }

    pub(super) fn directed_answer(&mut self, side: Option<usize>) {
        self.answer_side = side.filter(|&i| i < 2 && self.phase == Phase::Quiet);
    }

    /// A question and its independent reply need two sequential choices.
    /// This is preparation only. The physical start and interest draw are unchanged.
    pub(super) fn question_window(&self, remaining: f64) -> bool {
        self.phase == Phase::Quiet && remaining > 60. && self.target - self.quiet <= 12.
    }

    pub(super) fn writing_window(&self, remaining: f64) -> bool {
        self.phase == Phase::Quiet && remaining >= MIN_REMAINING && self.target - self.quiet <= 6.
    }

    /// Speculative wording only. The caller still owns sight and attendance
    /// checks. A changed mood, another conversation or a new draw can make
    /// the draft obsolete. No quiet time, consent or random state is spent.
    pub(super) fn possible_opener(
        &self,
        life: &LifeSim,
        members: [&Citizen; 2],
        time: f64,
    ) -> Option<usize> {
        if self.phase != Phase::Quiet
            || !life.enable_cafe_life
            || !time.is_finite()
            || time < life.last_time
            || self.last_time.is_some_and(|last| time < last)
            || !(0. ..3.).contains(&distance(members[0].pos, members[1].pos))
        {
            return None;
        }
        let (ours, available, interest) = self.inputs(life, members, time)?;
        if ours || !eligible(interest, available) {
            return None;
        }
        let (room, place, first) = super::talk::seat(life, members[0])?;
        let (other, destination, second) = super::talk::seat(life, members[1])?;
        if room != other || place != destination || first == second {
            return None;
        }
        Some(self.initiator(interest, available, self.random.clone().next_f64()))
    }

    /// Step on physically valid, unobstructed pair frames, after processing
    /// dialogue events. Call pause on invalid frames. The return value indexes
    /// members, so pass that resident first to talk::chat. An omitted or
    /// declined admission cannot advance this pair's transcript.
    pub(super) fn step(
        &mut self,
        life: &LifeSim,
        members: [&Citizen; 2],
        time: f64,
        dt: f64,
        remaining: f64,
    ) -> Option<usize> {
        let Some((ours, available, interest)) = self.inputs(life, members, time) else {
            self.pause();
            return None;
        };
        self.observe(
            time,
            dt,
            remaining,
            distance(members[0].pos, members[1].pos),
            interest,
            ours,
            available,
        )
    }

    fn observe(
        &mut self,
        time: f64,
        dt: f64,
        remaining: f64,
        meters: f64,
        interest: [f64; 2],
        ours: bool,
        available: [bool; 2],
    ) -> Option<usize> {
        if !time.is_finite()
            || !dt.is_finite()
            || dt <= 0.
            || !remaining.is_finite()
            || !(0. ..3.).contains(&meters)
        {
            self.pause();
            return None;
        }
        if self.last_time == Some(time) {
            return None;
        }
        let elapsed = self.last_time.map_or(dt, |last| time - last);
        self.last_time = Some(time);
        if elapsed < 0. || elapsed > 1.000001 {
            self.pause();
            return None;
        }
        match self.phase {
            Phase::Talking(_) if ours => return None,
            Phase::Talking(mask) => {
                self.close(mask != 3);
                return None;
            }
            Phase::Proposed(_) => {
                self.pause();
                return None;
            }
            Phase::Quiet => {}
        }
        let answer = self.answer_side.take();
        if ours || remaining < MIN_REMAINING || !eligible(interest, available)
            || answer.is_some_and(|i| !available[i])
        {
            self.quiet = 0.;
            return None;
        }
        // Either person's hesitation slows the exchange. Busy frames never
        // spend the quiet budget. The only random draws are on transitions.
        let proximity = (1. - 0.25 * (meters - 1.).max(0.)).max(0.5);
        self.quiet += dt.min(elapsed).min(1.) * proximity * (interest[0] * interest[1]).sqrt();
        // A completed question needs a normal turn-taking pause, not a
        // minute of quiet before a new topic. A tired, busy or unwilling
        // diner still needs time and can lose the opportunity entirely.
        let delay = if answer.is_some() { 0.42 } else { self.target };
        if self.quiet < delay {
            return None;
        }
        let first = if let Some(side) = answer {
            side
        } else {
            let draw = self.random.next_f64();
            self.initiator(interest, available, draw)
        };
        self.phase = Phase::Proposed(first);
        self.quiet = 0.;
        Some(first)
    }

    fn initiator(&self, mut weights: [f64; 2], available: [bool; 2], draw: f64) -> usize {
        if let Some(previous) = self.last_initiator {
            weights[previous] *= 0.35;
        }
        for i in 0..2 {
            if !available[i] {
                weights[i] = 0.;
            }
        }
        // Draw against stable citizen order so swapping the two slots does
        // not alter the identity of the person taking the initiative.
        let left = usize::from(self.ids[0] > self.ids[1]);
        if draw * (weights[0] + weights[1]) < weights[left] {
            left
        } else {
            1 - left
        }
    }
}

fn eligible(interest: [f64; 2], available: [bool; 2]) -> bool {
    available != [false; 2] && interest.iter().all(|&w| w.is_finite() && w > 0.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::{AgeGroup, CitizenLeg, VenueStage};
    use crate::output::HeldPropKind;
    use crate::venues::SmartSlotKind;
    use eo_data::places::{PlaceIndex, PlaceKind};
    use std::sync::Arc;

    #[test]
    fn previews_leave_timing_and_actual_initiative_unchanged() {
        let (_, mut life, venue, _) = crate::cafe::tests::town(0.);
        life.enable_cafe_life = true;
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Bar;
        life.places = Arc::new(PlaceIndex::from_places(places));
        let room = life.venues.get_mut(venue).unwrap();
        room.counter = None;
        let mut seats = room
            .slots
            .iter_mut()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat);
        for (i, c) in life.citizens[..2].iter_mut().enumerate() {
            let seat = seats.next().unwrap();
            seat.pos = [1.2 * i as f64, 0., -3.];
            seat.occupant = c.id;
            c.materialized = true;
            c.speed = 0.;
            c.y = 0.;
            c.pos = [seat.pos[0], seat.pos[2]];
            c.held_prop = HeldPropKind::None;
            c.profile.age_group = AgeGroup::Adult;
            c.personality.sociability = 0.8;
            c.leg = CitizenLeg::InVenue {
                venue_id: venue,
                place_id: 0,
                stage: VenueStage::CafeSeated,
                nav_path: Vec::new(),
                nav_idx: 0,
                slot_id: Some(seat.id),
                dwell_s: 60.,
                shelves_left: 0,
                checkout_lane: None,
            };
        }
        life.interactions.sync_venue(room);
        let members = [&life.citizens[0], &life.citizens[1]];
        let mut tested = Cadence::new(5, 1, members.map(|c| c.id));
        let mut control = tested.clone();
        let expected = tested.possible_opener(&life, members, 1.).unwrap();
        for t in 1..=100 {
            let time = f64::from(t);
            assert_eq!(tested.possible_opener(&life, members, time), Some(expected));
            let actual = tested.step(&life, members, time, 1., 900.);
            assert_eq!(actual, control.step(&life, members, time, 1., 900.));
            assert_eq!(tested.quiet, control.quiet);
            if actual.is_some() {
                assert_eq!(actual, Some(expected));
                assert_eq!(tested.possible_opener(&life, members, time), None);
                tested.admit(true);
                assert_eq!(tested.possible_opener(&life, members, time), None);
                assert_eq!(tested.random.next_f64(), control.random.next_f64());
                return;
            }
        }
        panic!("eligible pair never proposed an exchange");
    }

    fn tick(c: &mut Cadence, t: u32, interest: [f64; 2], free: bool) -> Option<usize> {
        c.observe(f64::from(t), 1., 900., 1.2, interest, false, [free; 2])
    }

    fn propose(c: &mut Cadence, t: &mut u32, interest: [f64; 2]) -> usize {
        for _ in 0..400 {
            *t += 1;
            if let Some(side) = tick(c, *t, interest, true) {
                return side;
            }
        }
        panic!("no opportunity during a long, mutually available visit");
    }

    #[test]
    fn a_heard_question_shortens_only_the_addressed_turn() {
        for side in 0..2 {
            let mut c = Cadence::new(11, 4, [38, 25]);
            let mut ordinary = c.clone();
            for n in 1..=120 {
                c.directed_answer(Some(side));
                let t = f64::from(n) / 60.;
                let mut available = [true;2];
                available[side] = n > 60;
                assert_eq!(ordinary.observe(t,1./60.,180.,1.,[0.7;2],false,available),None);
                let proposed = c.observe(t,1./60.,180.,1.,[0.7;2],false,available);
                if let Some(s) = proposed {
                    assert!(n > 90);
                    assert_eq!(s,side);
                    c.admit(true);
                    break;
                }
            }
            assert!(c.active());
            let mut c = ordinary;
            c.directed_answer(Some(side));
            c.pause();
            assert_eq!(c.observe(2.5,0.5,180.,1.,[1.;2],false,[true;2]),None);
            c.directed_answer(Some(side));
            assert_eq!(c.observe(3.,0.5,180.,1.,[0.,1.],false,[true;2]),None);
            c.directed_answer(Some(side));
            assert_eq!(c.observe(3.5,0.5,180.,1.,[1.;2],true,[false;2]),None);
        }
    }

    fn sequence(ids: [u32; 2]) -> Vec<(u32, u32)> {
        let mut c = Cadence::new(72, 5, ids);
        let mut result = Vec::new();
        for t in 1..900 {
            if let Some(side) = tick(&mut c, t, [0.68; 2], true) {
                result.push((t, ids[side]));
                c.admit(true);
                c.line(side);
                c.line(1 - side);
            }
        }
        result
    }

    #[test]
    fn seeded_initiative_and_spacing_are_stable_under_pair_reordering() {
        let seq = sequence([91, 47]);
        assert_eq!(seq, sequence([47, 91]));
        assert_eq!(seq, sequence([91, 47]));
        assert!(seq.iter().any(|&(_, id)| id == 47));
        assert!(seq.iter().any(|&(_, id)| id == 91));
        let gaps: Vec<_> = seq
            .windows(2)
            .map(|times| times[1].0 - times[0].0)
            .collect();
        assert!(gaps.windows(2).any(|g| g[0] != g[1]));
    }

    #[test]
    fn no_credit_while_unavailable_or_unwilling() {
        let mut c = Cadence::new(1, 1, [2, 3]);
        for t in 1..120 {
            assert_eq!(tick(&mut c, t, [0.85; 2], false), None);
        }
        for t in 120..240 {
            assert_eq!(
                tick(&mut c, t, [0.85, willingness(1., 0.08, 0.)], true),
                None
            );
        }
        for t in 240..360 {
            assert_eq!(
                tick(&mut c, t, [willingness(1., 1., 0.92), 0.85], true),
                None
            );
        }
        assert!(c.quiet == 0. && !c.active());
        for t in 360..390 {
            assert_eq!(
                c.observe(f64::from(t), 1., 10., 1.2, [1.; 2], false, [true; 2]),
                None
            );
        }
        assert_eq!(c.quiet, 0.);
    }

    #[test]
    fn proximity_and_current_needs_affect_pace_without_per_frame_draws() {
        let mut c = Cadence::new(42, 1, [11, 21]);
        let mut distant = c.clone();
        let mut tired = c.clone();
        let eager = willingness(0.9, 0.9, 0.1);
        let hesitant = willingness(0.35, 0.45, 0.55);
        for t in 1..=2 {
            c.observe(f64::from(t), 1., 100., 1., [eager; 2], false, [true; 2]);
            distant.observe(f64::from(t), 1., 100., 2.9, [eager; 2], false, [true; 2]);
            tired.observe(
                f64::from(t),
                1.,
                100.,
                1.,
                [eager, hesitant],
                false,
                [true; 2],
            );
        }
        assert!(c.quiet > distant.quiet && c.quiet > tired.quiet);
        assert_eq!(c.random.next_f64(), distant.random.next_f64());
        assert_eq!(c.quiet, 2. * eager);
        assert_eq!(tick(&mut c, 2, [eager; 2], true), None);
        assert_eq!(c.quiet, 2. * eager);
    }

    #[test]
    fn interrupted_exchange_requires_renewed_contact_and_admission() {
        let mut c = Cadence::new(16, 3, [9, 27]);
        let mut t = 0;
        let first = propose(&mut c, &mut t, [0.9; 2]);
        c.admit(true);
        c.line(first);
        for _ in 0..8 {
            t += 1;
            assert_eq!(
                c.observe(f64::from(t), 1., 100., 2., [0.9; 2], true, [false; 2]),
                None
            );
        }
        assert!(c.active());
        c.pause();
        assert!(!c.active());
        let cut = c.take_report().unwrap();
        assert!(cut.cut && cut.lines[first] == 1 && cut.lines[1 - first] == 0);
        assert!(c.take_report().is_none());
        c.line(1 - first);
        assert_eq!(c.phase, Phase::Quiet);
        for _ in 0..15 {
            t += 1;
            assert_eq!(tick(&mut c, t, [0.9; 2], false), None);
        }
        let second = propose(&mut c, &mut t, [0.9; 2]);
        c.admit(false);
        assert!(!c.active());
        assert_eq!(c.quiet, 0.);
        let third = propose(&mut c, &mut t, [0.9; 2]);
        c.admit(true);
        assert!(c.line(third));
        assert!(!c.line(third));
        t += 1;
        assert_eq!(tick(&mut c, t, [0.9; 2], true), None);
        assert!(!c.active() && c.target < 12.);
        assert!(c.take_report().unwrap().cut);
        assert!(second < 2);
    }

    #[test]
    fn a_completed_exchange_needs_both_sides_and_a_longer_rest() {
        let mut c = Cadence::new(7, 1, [8, 42]);
        let mut t = 0;
        let first = propose(&mut c, &mut t, [0.7; 2]);
        c.admit(true);
        c.line(first);
        c.line(1 - first);
        t += 1;
        assert_eq!(tick(&mut c, t, [0.7; 2], true), None);
        assert!(c.target >= 28.);
        assert!(!c.active());
        let completed = c.take_report().unwrap();
        assert!(!completed.cut && completed.lines == [1, 1]);
        assert!(c.take_report().is_none());
        for _ in 0..12 {
            t += 1;
            assert_eq!(tick(&mut c, t, [0.7; 2], true), None);
        }
        let before = c.quiet;
        assert!(before > 0.);
        assert_eq!(tick(&mut c, t + 99, [0.7; 2], true), None);
        assert_eq!(c.quiet, 0.);
    }
}

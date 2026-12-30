//! Check fast travel at the server's command and landing boundaries.
use super::{ARRIVAL_SLOTS, Server, ServerConfig, Session};
use eo_net::{
    bits::ByteReader,
    conn::Connection,
    proto::{self, Resume, TravelReply, TravelResult},
};
use eo_player::Mode;
use glam::DVec3;

pub(super) fn arrival_group(count: usize, offset: f64) -> (Server, Vec<std::net::UdpSocket>) {
    use crate::npc_contact::tests::join;
    let (game, source) = crate::crash_tests::game();
    let cfg = ServerConfig {
        bind: "127.0.0.1:0".into(),
        player_threads: 1,
        sim_threads: 1,
        tile_threads: 1,
        ..Default::default()
    };
    let mut server = Server::start(cfg, game, source).unwrap();
    let [x, z, _] = server.viewpoints[0].arrival(&server.gf, 0);
    let mut sockets = Vec::new();
    for id in 0..count {
        let spawn = [x + offset + 6. * id as f64, z, 0.];
        sockets.push(join(&mut server, id as u64 + 1, spawn));
        server.sessions[id].player.mode = Mode::OnFoot;
    }
    (server, sockets)
}

#[test]
fn a_walker_entering_the_destination_during_loading_stops_the_trip_before_acceptance() {
    let (mut server, _clients) = arrival_group(2, 12.);
    let [x, z, _] = server.viewpoints[0].arrival(&server.gf, 0);
    let start = server.sessions[0].player.character.feet();
    let mut peer = Connection::new();
    let mut replies = Vec::new();
    let mut read = |s: &mut Session| {
        let mut data = Vec::new();
        s.conn.begin_packet(&mut data);
        let (_, messages) = peer.receive(&mut ByteReader::new(&data)).unwrap().unwrap();
        replies.extend(
            messages
                .iter()
                .filter_map(|m| TravelReply::read(m))
                .map(|r| r.result),
        );
    };
    server.sessions[0]
        .inbox
        .push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let (_, at, due) = server.sessions[0]
        .travel
        .expect("warm trip has a landing tick");
    assert_eq!([at[0], at[1]], [x, z]);
    read(&mut server.sessions[0]);
    server.sessions[1]
        .player
        .character
        .teleport_feet(DVec3::new(x, 0., z));
    server.tick = due;
    server.land_trips();
    read(&mut server.sessions[0]);
    let traveller = &server.sessions[0];
    assert_eq!(
        traveller.player.character.feet(),
        start,
        "landing on a walker"
    );
    assert_eq!(replies, [TravelResult::Busy]);
    assert!(!traveller.travelling() && traveller.last_travel.is_none());
    assert_eq!(traveller.stats.arrivals, 0);
    assert_eq!(traveller.stats.travel_refused, 1);
}

#[test]
fn resuming_during_a_warm_trip_releases_the_old_destination() {
    let (mut server, clients) = arrival_group(1, 12.);
    server.sessions[0]
        .inbox
        .push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let s = &server.sessions[0];
    let (_, _, due) = s.travel.expect("warm trip has a landing tick");
    let origin = s.player.character.feet();
    let account = s.account.clone();
    let resume = Resume {
        player_id: s.player_id,
        key: s.resume_key,
    };
    assert!(server.resume(resume, &account, 100, clients[0].local_addr().unwrap()));
    server.tick = due;
    server.land_trips();
    let s = &server.sessions[0];
    assert_eq!(
        s.player.character.feet(),
        origin,
        "the old trip survived a new connection"
    );
    assert!(s.online && !s.travelling() && s.last_travel.is_none());
    assert_eq!(s.stats.arrivals, 0);
}

#[test]
fn a_full_viewpoint_refuses_until_a_walking_space_is_released() {
    let (mut server, _clients) = arrival_group(ARRIVAL_SLOTS as usize + 1, 100.);
    let positions: Vec<_> = (0..ARRIVAL_SLOTS)
        .map(|k| server.viewpoints[0].arrival(&server.gf, k))
        .collect();
    let count = positions.len();
    let target = |s: &Session| {
        s.travel
            .map(|(_, at, _)| at)
            .or_else(|| s.preparing.map(|d| d.at))
    };
    let request = || vec![proto::msg::TRAVEL, 0, 0];
    for s in &mut server.sessions {
        s.inbox.push(request());
    }
    server.commands();
    for (id, &at) in positions.iter().enumerate() {
        assert_eq!(
            target(&server.sessions[id]),
            Some(at),
            "original group member {id}"
        );
    }
    let check_full = |server: &Server, refusals| {
        let waiting = &server.sessions[count];
        assert_eq!(
            target(waiting),
            None,
            "a second traveller would occupy a reserved space"
        );
        assert_eq!(waiting.stats.travel_refused, refusals);
        assert!(waiting.online && waiting.last_travel.is_none());
    };
    check_full(&server, 1);

    // A person still standing at the first arrival keeps that space.
    let s = &mut server.sessions[0];
    s.travel = None;
    s.preparing = None;
    let [x, z, _] = positions[0];
    s.player.character.teleport_feet(DVec3::new(x, 0., z));
    server.sessions[count].inbox.push(request());
    server.commands();
    check_full(&server, 2);

    // Only the newly vacated position may be offered to the waiting player.
    server.sessions[0]
        .player
        .character
        .teleport_feet(DVec3::new(x + 50., 0., z));
    server.sessions[count].inbox.push(request());
    server.commands();
    assert_eq!(target(&server.sessions[count]), Some(positions[0]));
    assert_eq!(server.sessions[count].stats.travel_refused, 2);
}

#[test]
fn warm_travel_uses_one_preview_and_one_acceptance_even_if_the_first_reply_is_lost() {
    let (mut server, _clients) = arrival_group(1, 12.);
    let mut peer = Connection::new();
    let write = |server: &mut Server| {
        let mut message = Vec::new();
        server.sessions[0].conn.begin_packet(&mut message);
        message
    };
    let mut read = |data: &[u8]| peer.receive(&mut ByteReader::new(data)).unwrap().unwrap().1;
    let s = &mut server.sessions[0];
    let start = s.player.character.feet();
    s.inbox.push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let (viewpoint, at, due) = server.sessions[0].travel.unwrap();
    assert_eq!(due, server.tick.wrapping_add(proto::TICK_HZ / 2));
    let preview = read(&write(&mut server));
    let hints = preview
        .iter()
        .filter_map(|m| proto::TravelTarget::read(m))
        .collect::<Vec<_>>();
    let arrival = at.map(|v| v as f32);
    assert_eq!(hints, [proto::TravelTarget { viewpoint, arrival }]);
    assert!(preview.iter().all(|m| TravelReply::read(m).is_none()));
    server.tick = due.wrapping_sub(1);
    server.land_trips();
    assert_eq!(server.sessions[0].player.character.feet(), start);
    assert_eq!(server.sessions[0].stats.arrivals, 0);
    server.tick = due;
    server.land_trips();

    let delayed = write(&mut server);
    let next = read(&write(&mut server));
    let replies = next
        .iter()
        .filter_map(|m| TravelReply::read(m))
        .collect::<Vec<_>>();
    assert_eq!(
        replies,
        [TravelReply {
            viewpoint,
            arrival,
            result: TravelResult::Accepted,
            tick: due
        }]
    );
    assert!(read(&delayed).is_empty());
    server.land_trips();
    let s = &server.sessions[0];
    let feet = s.player.character.feet();
    assert!((feet.x - at[0]).hypot(feet.z - at[1]) < 1e-6);
    assert_eq!(s.stats.arrivals, 1);
    assert_eq!(s.stats.travel_refused, 0);
    assert!(s.online && !s.travelling() && s.last_travel == Some(due));
    assert!(s.correction.is_some());
}

#[test]
fn boarding_a_car_during_a_warm_trip_keeps_the_driver_at_the_origin() {
    let (mut server, _clients) = arrival_group(1, 12.);
    server.sessions[0]
        .inbox
        .push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let s = &mut server.sessions[0];
    let (_, _, due) = s.travel.expect("warm trip has a landing tick");
    s.player.mode = Mode::Driving(0);
    let start = s.player.position(&s.cw);
    server.tick = due;
    server.land_trips();
    let s = &server.sessions[0];
    assert!(matches!(s.player.mode, Mode::Driving(0)));
    assert_eq!(s.player.position(&s.cw), start);
    assert!(s.online && !s.travelling() && s.last_travel.is_none());
    assert_eq!(s.stats.travel_refused, 1);
    assert_eq!(s.stats.arrivals, 0);
}

#[test]
fn a_parked_vehicle_diverts_the_request_and_a_late_car_prevents_landing() {
    let (mut server, _clients) = arrival_group(2, 12.);
    let spots: Vec<_> = (0..ARRIVAL_SLOTS)
        .map(|k| server.viewpoints[0].arrival(&server.gf, k))
        .collect();
    let [x, z, yaw] = spots[0];
    let other = &mut server.sessions[1];
    let index = other.player.spawn_vehicle(&mut other.cw, x, z, yaw);
    let car = &other.player.vehicles[index];
    let at = car.datum(&other.cw);
    let gap = 0.5 * car.spec.length.hypot(car.spec.width) + eo_player::tuning::capsule::RADIUS_M;
    let expected = spots
        .iter()
        .find(|p| (at.x - p[0]).hypot(at.z - p[1]) > gap)
        .unwrap();
    assert_ne!(expected, &spots[0]);
    let origin = server.sessions[0].player.character.feet();
    server.sessions[0]
        .inbox
        .push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let (_, assigned, due) = server.sessions[0].travel.unwrap();
    assert_eq!(&assigned, expected);
    let other = &mut server.sessions[1];
    other
        .player
        .spawn_vehicle(&mut other.cw, assigned[0], assigned[1], assigned[2]);
    server.tick = due;
    server.land_trips();
    let s = &server.sessions[0];
    assert_eq!(s.player.character.feet(), origin);
    assert_eq!(s.stats.travel_refused, 1);
    assert_eq!(s.stats.arrivals, 0);
    assert!(s.online && !s.travelling() && s.last_travel.is_none());
}

fn travel_packet(server: &mut Server) -> Vec<u8> {
    let mut packet = Vec::new();
    server.sessions[0].conn.begin_packet(&mut packet);
    packet
}

fn ack_reliable(server: &mut Server, peer: &mut Connection) {
    let mut packet = Vec::new();
    peer.begin_packet(&mut packet);
    server.sessions[0].conn.receive(&mut ByteReader::new(&packet)).unwrap().unwrap();
}

// Read the actual snapshot and its ordered messages even if the car state
// spans several packets. This client does not acknowledge snapshot baselines.
fn travel_snapshot(server: &mut Server, socket: &std::net::UdpSocket, peer: &mut Connection)
    -> (Vec<Vec<u8>>, Option<eo_net::snapshot::Correction>)
{
    server.replicate(true);
    let mut body = Vec::new();
    let mut messages = Vec::new();
    let mut buffer = [0; 2048];
    let mut next = 0;
    loop {
        let (n, _) = socket.recv_from(&mut buffer).unwrap();
        let (kind, mut packet) = proto::peek(&buffer[..n]).unwrap();
        if kind != proto::Kind::Snapshot { continue; }
        assert_eq!(packet.u64().unwrap(), server.sessions[0].connection);
        let (_, mut batch) = peer.receive(&mut packet).unwrap().unwrap();
        messages.append(&mut batch);
        let seq = packet.u32().unwrap();
        assert_eq!(packet.u8().unwrap(), next);
        let total = packet.u8().unwrap();
        body.extend_from_slice(packet.rest());
        next += 1;
        if next == total {
            let decoded = eo_net::snapshot::Store::default().decode(&body).unwrap();
            assert_eq!(decoded.header.seq, seq);
            return (messages, decoded.header.correction.clone());
        }
    }
}

#[test]
fn a_lost_destination_cannot_let_the_position_overtake_travel_confirmation() {
    let (mut server, sockets) = arrival_group(1, 12.);
    let mut peer = Connection::new();
    server.sessions[0].inbox.push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let (_, at, due) = server.sessions[0].travel.unwrap();
    let first = travel_packet(&mut server);
    let _missing = travel_packet(&mut server);
    server.tick = due;
    server.land_trips();
    let (mut messages, early) = travel_snapshot(&mut server, &sockets[0], &mut peer);
    assert!(early.is_none(), "the destination has not been acknowledged");
    assert!(server.sessions[0].correction.is_some());
    messages.extend(peer.receive(&mut ByteReader::new(&first)).unwrap().unwrap().1);
    ack_reliable(&mut server, &mut peer);
    server.tick += 1;
    let (later, landed) = travel_snapshot(&mut server, &sockets[0], &mut peer);
    messages.extend(later);
    let events: Vec<_> = messages.iter().filter_map(|m| {
        if let Some(target) = proto::TravelTarget::read(m) {
            assert_eq!(target.arrival, at.map(|v| v as f32));
            return Some("preview");
        }
        let reply = TravelReply::read(m)?;
        assert_eq!(reply.result, TravelResult::Accepted);
        assert_eq!(reply.arrival, at.map(|v| v as f32));
        Some("accepted")
    }).collect();
    assert_eq!(events, ["preview", "accepted"]);
    assert_eq!(landed.unwrap().id, server.sessions[0].corr_id);
}

#[test]
fn a_landing_still_includes_its_reply_after_two_packets_are_lost() {
    let (mut server, sockets) = arrival_group(1, 12.);
    let mut peer = Connection::new();
    server.sessions[0].inbox.push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let (_, at, due) = server.sessions[0].travel.unwrap();
    let first = travel_packet(&mut server);
    peer.receive(&mut ByteReader::new(&first)).unwrap().unwrap();
    ack_reliable(&mut server, &mut peer);
    assert_eq!(server.sessions[0].conn.reliable_pending(), 0);
    server.tick = due;
    server.land_trips();
    let lost = [travel_packet(&mut server), travel_packet(&mut server)];
    let (messages, landed) = travel_snapshot(&mut server, &sockets[0], &mut peer);
    assert_eq!(landed.unwrap().id, server.sessions[0].corr_id);
    let replies: Vec<_> = messages.iter().filter_map(|m| TravelReply::read(m)).collect();
    assert_eq!(replies, [TravelReply {
        viewpoint: 0, arrival: at.map(|v| v as f32), result: TravelResult::Accepted, tick: due,
    }]);
    for data in lost.iter().rev() {
        assert!(peer.receive(&mut ByteReader::new(data)).unwrap().unwrap().1.is_empty());
    }
    ack_reliable(&mut server, &mut peer);
    assert_eq!(server.sessions[0].conn.reliable_pending(), 0);
}

#[test]
fn an_unmapped_trip_keeps_the_car_at_home_and_sends_the_braked_pose() {
    let (mut server, _clients) = arrival_group(1, 100.);
    let s = &mut server.sessions[0];
    let start = s.player.vehicles[0].state(&s.cw);
    s.inbox.push(vec![proto::msg::TRAVEL, 0, 0]);
    server.commands();
    let (_, at, tick) = server.sessions[0].travel.unwrap();
    server.tick = tick;
    server.land_trips();
    let s = &server.sessions[0];
    let feet = s.player.character.feet();
    assert!((feet.x - at[0]).hypot(feet.z - at[1]) < 1e-6);
    let sent = eo_net::wire::read_player_state(&s.correction.as_ref().unwrap().state).unwrap();
    let car = sent.vehicles[0];
    assert_eq!((car.translation, car.rotation), (start.translation, start.rotation));
    assert!(car.handbrake && car.linvel == [0.; 3] && car.angvel == [0.; 3]);
    assert_eq!(sent, s.player.state(&s.cw));
}

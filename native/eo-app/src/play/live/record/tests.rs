use super::*;

#[test]
fn recording_that_cannot_complete_releases_its_turn() -> Result<()> {
    let mut recorder = Recorder::new(PathBuf::new(), true);
    for actor in ["first", "next"] {
        recorder.command(actor, Operation::Start, Some(Source::Window), None, None, None, None)?;
    }
    recorder.advance_queue();
    let active = recorder.active.as_mut().unwrap();
    active.admitted = Instant::now() - TURN_LIMIT;
    assert!(active.done());
    recorder.retire("error");
    recorder.advance_queue();
    assert_eq!(recorder.status("first")?["state"], "error");
    assert_eq!(recorder.status("next")?["state"], "recording");
    Ok(())
}

#[test]
fn cancel_waits_for_encoder_cleanup_before_another_session_starts() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), true);
    for actor in ["a", "b"] {
        r.command(
            actor,
            Operation::Start,
            Some(Source::Window),
            None,
            None,
            None,
            None,
        )?;
    }
    r.advance_queue();
    let (input, frames) = mpsc::channel();
    let (done, result) = mpsc::channel();
    r.active.as_mut().unwrap().encoder = Some(Encoder {
        input,
        recycled: mpsc::channel().1,
        result,
        process: Arc::default(),
    });
    r.command("a", Operation::Cancel, None, None, None, None, None)?;
    assert!(matches!(
        frames.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
    r.advance_queue();
    assert_eq!(r.status("b")?["state"], "queued");
    done.send(Err(anyhow::anyhow!("cancelled"))).unwrap();
    r.advance_queue();
    assert_eq!(r.status("b")?["state"], "recording");
    Ok(())
}

#[test]
fn live_uses_elapsed_time_and_step_requires_every_frame() {
    let ms = Duration::from_millis;
    assert_eq!(due(Mode::Live, 0, ms(0), 60), Some(0));
    assert_eq!(due(Mode::Live, 1, ms(3), 60), None);
    assert_eq!(due(Mode::Live, 1, ms(16), 60), Some(1));
    assert_eq!(due(Mode::Live, 2, ms(100), 60), Some(6));
    assert_eq!(due(Mode::Live, 25, ms(1250), 60), Some(60));
    for n in 0..180 {
        assert_eq!(due(Mode::Step, n, ms(53 * n as u64), 180), Some(n));
    }
    assert_eq!(due(Mode::Step, 180, ms(12500), 180), None);
    let mut frame = 0;
    for i in 0..120 {
        if let Some(slot) = due(
            Mode::Live,
            frame,
            Duration::from_secs_f64(i as f64 / 120.),
            60,
        ) {
            assert_eq!(slot, frame);
            frame += 1;
        }
    }
    assert_eq!(frame, 60);
}

#[test]
fn only_host_can_enable_time_steps_and_preview_never_falls_back_to_window() {
    let mut r = Recorder::new(PathBuf::new(), false);
    let window = Some(Source::Window);
    for (source, mode, seconds, generation) in [
        (window, Some(Mode::Step), 1, None),
        (window, None, 0, None),
        (window, None, 31, None),
        (window, None, 1, Some(1)),
        (None, None, 1, None),
        (Some(Source::Preview), None, 1, None),
    ] {
        assert!(
            r.command(
                "a",
                Operation::Start,
                source,
                mode,
                Some(seconds),
                generation,
                None
            )
            .is_err()
        );
    }
    assert!(r.status("a").is_err());
    assert!(
        r.command(
            "a",
            Operation::Start,
            None,
            None,
            None,
            None,
            Some(&hot::Previews::default())
        )
        .is_err()
    );
    assert!(
        r.command("a", Operation::Start, window, None, Some(1), None, None)
            .is_ok()
    );
}

#[test]
fn agents_can_only_see_and_withdraw_their_own_recordings() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), true);
    let call = |r: &mut Recorder, actor: &str, op| {
        r.command(actor, op, Some(Source::Window), None, Some(2), None, None)
    };
    let first = call(&mut r, "a", Operation::Start)?;
    assert_eq!(first["ahead"], 0);
    assert!(call(&mut r, "b", Operation::Stop).is_err());
    assert!(call(&mut r, "a", Operation::Start).is_err());
    let second = call(&mut r, "b", Operation::Start)?;
    assert_ne!(first["id"], second["id"]);
    assert_eq!(second["ahead"], 1);
    let active = r.queue.pop_front().unwrap();
    r.active = Some(Capture::new(active));
    assert_eq!(r.status("a")?["state"], "recording");
    assert_eq!(call(&mut r, "b", Operation::Cancel)?["state"], "cancelled");
    assert_eq!(r.status("a")?["state"], "recording");
    call(&mut r, "b", Operation::Start)?;
    assert_eq!(call(&mut r, "a", Operation::Cancel)?["state"], "cancelled");
    assert_eq!(r.status("b")?["ahead"], 0);
    assert_eq!(call(&mut r, "b", Operation::Stop)?["state"], "cancelled");
    Ok(())
}

#[test]
fn step_recording_fails_when_prepared_slot_is_not_captured() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), true);
    r.command(
        "step",
        Operation::Start,
        Some(Source::Window),
        Some(Mode::Step),
        Some(1),
        None,
        None,
    )?;
    r.advance_queue();
    {
        let c = r.active.as_mut().unwrap();
        c.slot = Some(0);
        assert!(c.check_unconsumed_slot());
        assert!(c.slot.is_none());
    }
    let status = r.status("step")?;
    assert_eq!(status["state"], "error");
    assert!(
        status["error"]
            .as_str()
            .is_some_and(|e| e.contains("missed a frame"))
    );

    let mut live_r = Recorder::new(PathBuf::new(), true);
    live_r.command(
        "live",
        Operation::Start,
        Some(Source::Window),
        Some(Mode::Live),
        Some(1),
        None,
        None,
    )?;
    live_r.advance_queue();
    {
        let c = live_r.active.as_mut().unwrap();
        c.slot = Some(0);
        assert!(!c.check_unconsumed_slot());
        assert!(c.slot.is_none());
    }
    assert_eq!(live_r.status("live")?["state"], "recording");
    Ok(())
}

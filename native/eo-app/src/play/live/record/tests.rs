use super::*;

#[test]
fn long_take_observes_published_comparisons_without_claiming_them() -> Result<()> {
    let root = std::env::temp_dir().join(format!("eo-live-yield-{}-{}",
        std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
    assert!(!comparison_waiting(&root));
    let dir = root.join("ab");
    for stage in ["queue", "running", "done"] {
        std::fs::create_dir_all(dir.join(stage))?;
    }
    let draft = dir.join("queue/test.tmp");
    let queued = dir.join("queue/test.json");
    let active = dir.join("running/test.json");
    std::fs::write(&draft, "{}")?;
    assert!(!comparison_waiting(&root));
    std::fs::rename(draft, &queued)?;
    assert!(comparison_waiting(&root));
    std::fs::rename(queued, &active)?;
    assert!(comparison_waiting(&root));
    std::fs::rename(active, dir.join("done/test.json"))?;
    assert!(!comparison_waiting(&root));
    std::fs::remove_dir_all(root)?;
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
            false,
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
        speech: None,
    });
    r.command(
        "a",
        Operation::Cancel,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )?;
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
                false,
                None,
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
            false,
            None,
            Some(&hot::Previews::default())
        )
        .is_err()
    );
    assert!(
        r.command(
            "a",
            Operation::Start,
            window,
            None,
            Some(1),
            None,
            false,
            None,
            None
        )
        .is_ok()
    );
}

#[test]
fn agents_can_only_see_and_withdraw_their_own_recordings() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), true);
    let call = |r: &mut Recorder, actor: &str, op| {
        r.command(
            actor,
            op,
            Some(Source::Window),
            None,
            Some(2),
            None,
            false,
            None,
            None,
        )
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
        false,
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
        false,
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

#[test]
fn observation_is_explicit_window_only_and_never_stacks() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), false);
    let start = |r: &mut Recorder, actor: &str, source, seconds, generation| {
        r.command(
            actor,
            Operation::Start,
            source,
            Some(Mode::Observe),
            Some(seconds),
            generation,
            false,
            None,
            None,
        )
    };
    let window = Some(Source::Window);
    for (source, seconds, generation) in [
        (None, 120, None),
        (Some(Source::Preview), 120, None),
        (window, 0, None),
        (window, 601, None),
        (window, 120, Some(9)),
    ] {
        assert!(start(&mut r, "observer", source, seconds, generation).is_err());
    }
    let data = start(&mut r, "observer", window, 600, None)?;
    assert_eq!(data["mode"], "observe");
    assert_eq!(data["requested_frames"], 36_000);
    assert!(start(&mut r, "other", window, 60, None).is_err());
    r.advance_queue();
    assert!(start(&mut r, "other", window, 60, None).is_err());
    assert_eq!(r.status("observer")?["max_bytes"], OBSERVE_BYTES);
    assert_eq!(
        due(Mode::Observe, 1799, Duration::from_secs(30), 36000),
        Some(1800)
    );
    assert_eq!(
        due(Mode::Observe, 35999, Duration::from_secs(600), 36000),
        Some(36000)
    );
    assert!(
        r.command(
            "other",
            Operation::Start,
            window,
            Some(Mode::Live),
            Some(31),
            None,
            false,
            None,
            None
        )
        .is_err()
    );
    assert!(
        r.command(
            "other",
            Operation::Start,
            window,
            Some(Mode::Step),
            Some(31),
            None,
            false,
            None,
            None
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn window_speech_is_opt_in_and_never_leaks_to_the_following_clip() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), true);
    let window = Some(Source::Window);
    for (source, mode) in [
        (None, Some(Mode::Observe)),
        (Some(Source::Preview), Some(Mode::Observe)),
        (window, None),
        (window, Some(Mode::Live)),
        (window, Some(Mode::Step)),
    ] {
        assert!(
            r.command(
                "a",
                Operation::Start,
                source,
                mode,
                Some(5),
                None,
                true,
                None,
                None
            )
            .is_err()
        );
    }
    let start = r.command(
        "a",
        Operation::Start,
        window,
        Some(Mode::Observe),
        Some(600),
        None,
        true,
        None,
        None,
    )?;
    assert_eq!(start["speech"], true);
    assert!(!r.speech_requested());
    r.advance_queue();
    assert!(r.speech_requested());
    r.active.as_mut().unwrap().slot = Some(0);
    r.speech_frame(Some(SpeechFrame::default()));
    assert!(r.active.as_ref().unwrap().speech_frame.is_some());
    r.command(
        "a",
        Operation::Cancel,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )?;
    assert!(!r.speech_requested());
    r.command(
        "b",
        Operation::Start,
        window,
        Some(Mode::Live),
        Some(1),
        None,
        false,
        None,
        None,
    )?;
    r.advance_queue();
    assert!(!r.speech_requested());
    r.active.as_mut().unwrap().slot = Some(0);
    r.speech_frame(Some(SpeechFrame::default()));
    assert!(r.active.as_ref().unwrap().speech_frame.is_none());
    assert!(r.status("b")?.get("audio").is_none());
    Ok(())
}

#[test]
fn competing_recording_finishes_the_observation_at_the_next_clip_boundary() -> Result<()> {
    let mut r = Recorder::new(PathBuf::new(), false);
    let window = Some(Source::Window);
    r.command(
        "observer",
        Operation::Start,
        window,
        Some(Mode::Observe),
        Some(600),
        None,
        true,
        None,
        None,
    )?;
    r.advance_queue();
    let (input, packets) = mpsc::channel();
    let (done, result) = mpsc::channel();
    let capture = r.active.as_mut().unwrap();
    capture.frames = 37 * FPS;
    capture.copied = 100;
    capture.encoder = Some(Encoder {
        input,
        recycled: mpsc::channel().1,
        result,
        speech: Some(Arc::default()),
    });
    r.command(
        "next",
        Operation::Start,
        window,
        None,
        Some(5),
        None,
        false,
        None,
        None,
    )?;
    r.advance_queue();
    assert_eq!(r.status("observer")?["yield_at_frame"], 60 * FPS);
    assert_eq!(r.status("observer")?["requested_frames"], 600 * FPS);
    assert_eq!(r.status("next")?["state"], "queued");
    let capture = r.active.as_mut().unwrap();
    assert_eq!(
        due(
            Mode::Observe,
            capture.frames,
            Duration::from_secs(60),
            capture.limit()
        ),
        Some(60 * FPS)
    );
    capture.finish(capture.limit());
    assert!(matches!(packets.try_recv(), Ok(Packet::Finish(n)) if n == 60 * FPS));
    assert_eq!(r.status("observer")?["state"], "encoding");
    assert_eq!(r.status("observer")?["audio"]["sample_rate"], 48_000);
    assert!(!r.speech_requested());
    done.send(Ok(())).unwrap();
    assert!(r.active.as_mut().unwrap().done());
    r.retire("ready");
    r.advance_queue();
    assert_eq!(r.status("observer")?["frames"], 60 * FPS);
    assert_eq!(r.status("next")?["state"], "recording");
    assert_eq!(r.status("next")?["requested_frames"], 5 * FPS);
    assert!(!r.speech_requested());
    Ok(())
}

#[test]
fn extended_observation_tracks_one_subject_and_yields_to_shared_jobs() -> Result<()> {
    let begin = |r: &mut Recorder, seconds, resident| {
        r.command(
            "observer",
            Operation::Start,
            Some(Source::Window),
            Some(Mode::Observe),
            Some(seconds),
            None,
            true,
            resident,
            None,
        )
    };
    let mut r = Recorder::new(PathBuf::new(), false);
    assert!(begin(&mut r, 601, None).is_err());
    assert!(begin(&mut r, FOLLOW_SECONDS + 1, Some(38)).is_err());
    assert!(begin(&mut r, FOLLOW_SECONDS, Some(u32::MAX)).is_err());
    let data = begin(&mut r, FOLLOW_SECONDS, Some(38))?;
    assert_eq!(data["requested_frames"], FPS * FOLLOW_SECONDS);
    assert_eq!(data["resident"], 38);
    r.advance_queue();
    r.keep_subject(Some(38), "pending");
    r.keep_subject(Some(38), "obstructed");
    r.keep_subject(Some(38), "engaged");
    assert!(r.active.as_ref().unwrap().end.is_none());
    assert_eq!(r.status("observer")?["camera_hold_updates"], 2);
    assert!(r.status("observer")?.get("stop_reason").is_none());
    r.active.as_mut().unwrap().frames = FPS * CLIP_SECONDS + 12;
    r.yield_long_take(|| true);
    assert_eq!(
        r.active.as_ref().unwrap().yield_at,
        Some(2 * FPS * CLIP_SECONDS)
    );
    r.keep_subject(Some(39), "engaged");
    assert!(r.active.as_ref().unwrap().end.is_some());
    assert_eq!(r.status("observer")?["stop_reason"], "resident_changed");
    Ok(())
}

#[test]
fn resident_recordings_preserve_the_reason_for_a_shortened_take() -> Result<()> {
    for (id, reason) in [(Some(38), "blocked"), (Some(38), "stalled"), (None, "missing_resident")] {
        let mut r = Recorder::new(PathBuf::new(), false);
        r.command(
            "observer",
            Operation::Start,
            Some(Source::Window),
            Some(Mode::Observe),
            Some(60),
            None,
            false,
            Some(38),
            None,
        )?;
        r.advance_queue();
        let (input, packets) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let capture = r.active.as_mut().unwrap();
        capture.frames = 2 * FPS;
        capture.encoder = Some(Encoder {
            input,
            recycled: mpsc::channel().1,
            result,
            speech: None,
        });
        r.keep_subject(id, reason);
        assert!(matches!(packets.try_recv(), Ok(Packet::Finish(n)) if n == 2 * FPS));
        r.keep_subject(Some(38), "engaged");
        done.send(Ok(())).unwrap();
        assert!(r.active.as_mut().unwrap().done());
        r.retire("ready");
        let report = r.status("observer")?;
        assert_eq!(report["frames"], 2 * FPS);
        assert_eq!(report["stop_reason"], reason);
    }
    Ok(())
}

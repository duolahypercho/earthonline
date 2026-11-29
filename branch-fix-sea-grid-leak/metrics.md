### A 6-shot --play-look capture no longer grows to 94 GiB

Measured on Mac Studio (Mac17,15), 256 GB unified memory, macOS 27.2, release build; one run per side, other sessions' runs queued behind a one-at-a-time guard.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Peak memory footprint | 93.6 GiB | 13.3 GiB | -85.8% | better | 1 / 1 | 93.6–93.6 → 13.3–13.3 |
| Peak resident memory | 92.8 GiB | 10.9 GiB | -88.3% | better | 1 / 1 | 92.8–92.8 → 10.9–10.9 |

How each number was measured:

- Peak memory footprint: `target/release/eo-app --shots <6 poses>.json --play-look --settle-timeout 60 --width 640 --height 360, sampled every 0.5 s with proc_pid_rusage (lifetime max footprint)`
- Peak resident memory: `/usr/bin/time -l target/release/eo-app --shots <6 poses>.json --play-look --settle-timeout 60 --width 640 --height 360 (maximum resident set size)`

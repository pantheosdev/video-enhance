# Overlapped part encoding, 18 December 2026

A trial of the standard GPU engine that encodes each finished part while the next one is cleaned up. **Installed on 18 December** with the 2.5.5 label kept, so unfinished jobs can resume. The pictures do not change. Previous engine: saved-work/2026-12-18/pre-overlap.

## Results on the MacBook (M6)

| Check | Result |
|---|---|
| 200-second benchmark | 2317.6 s. MP4 byte-identical to the installed engine's |
| Installed engine, same job, earlier that night | 2451.2 s, with another export overlapping its first two minutes |
| Clean parts 2 to 19, mean | 113.4 s against 118.6 s |
| Time spent waiting for encoding | 4.9 s against 97 s |
| Peak sampled memory | 3374 MiB against 2938 MiB |
| 8-second export, two alternating runs each | 104.5 and 103.2 s against 109.0 and 107.0 s, identical |
| Two other settings, 4 seconds each | Identical. 43 against 46 s, and 19 against 19 s |
| Existing 94 tests and 7 new ones | Passed |

The raw gap of 133.6 s includes the disturbed first part. The fair saving is about 90 to 105 s, or roughly 4%. One long run per version.

## Behaviour

- Only one part encodes at a time. The main thread records it after checking its frame count and digest, always before the next part's face repair.
- Cancelling saves the part being encoded, waiting 20 s at most. The test stopped in 1.3 s.
- After a crash or power loss, the part being encoded may need redoing as well as the current one. The installed engine would usually have saved it.
- Two parts' frames can share the disk. With too little room, the trial encodes one part at a time as before.
- Evidence mode, single-part jobs and jobs with no AI clean-up or upscaling keep the old route.
- The disk estimate shown before a job does not include the extra frames.

Not tested: 4K output, external drives, feature-length jobs, and a click on Stop at the exact moment a part is being saved. The app's Stop action and resume were tested at another point, and the same signal was tested during saving.

## Repeat

~~~sh
v="$HOME/video-enhance/venv/bin/python"
"$v" "$HOME/video-enhance/experiments/overlap/build.py" "$scratch/trial"
cd "$scratch/trial" && PATH="$PWD/bin:$PATH" "$v" -m unittest discover -s tests -p '*.py'
~~~

Then run stress.py from an empty folder. build.py only accepts the earlier engine, so point it at that backup to rebuild the trial. Logs are in previews/hd/1.6/overlap.

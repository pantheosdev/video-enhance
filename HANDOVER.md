# Video enhancer handover for Claude, 17 December 2026

## Start here

The requested fixes, substitute preview comparison and regression pass are complete. Read IMPLEMENTATION-LIST.md for timings, test cases and limitations. The personal source clip is unavailable. Keep media local. The native graphical interface is installed at ~/Applications/Video Enhance.app. Publishing was not requested. See mac/README.md for controls, build and smoke tests. The mac folder is at the root of both the installation and Git checkout.

The active installation is ~/video-enhance. The Homebrew enhance-video link runs enhance.sh here. Edits take effect immediately. The separate local Git checkout is ~/video-enhance-git. Source files are in its video-enhance subdirectory, tests and handover notes at its root. Changes are uncommitted, including untracked tests. Check git status before editing. Compare both copies before synchronizing. Preserve existing work and never replace the installation with a clean checkout. The installer and CI configuration live in the Git checkout. Keep tools, model weights, venv and test media out of commits.

## What changed

- enhance.py owns probing, job locks, resume state, chunk hashes, source track selection, timing, audio handling and verification before publishing. Preserve output collision and staged export checks. Retry interrupted jobs with the same command. Changing VERSION affects resume keys. The active label is 2.5.5, including subsequent recovery and speed patches.
- ffmpeg-full supplies zscale for colour conversion. Standard FFmpeg is also installed. Current export is 8-bit H.264 even for high bit-depth inputs. See README.md for options and evidence mode.
- restore.py handles SCUNet cleanup and selective shadow lifting. restore_arch.py caches fixed inference bias. See NIGHT-CAMERA-REVIEW.md and DARK-GRAIN-REVIEW.md in the installation for real and simulated low-light cases.
- upscale_esr.py and restore.py share a per-video worker for smaller inputs. Preserve the watchdog, CPU fallback, original precision and fidelity protection in faithful.py. Larger sources use separate processes. Speed gains vary with part size. An unexplained timing outlier is recorded in the list.
- face_repair.py uses a separate worker, motion prediction, appearance and landmarks. Committed state excludes lookahead. Do not repair blocked frames by guessing. Face repair remains opt-in. See FACE-TEST-PARIS.md in the installation.

## Verification

From the installed directory run

    venv/bin/python -m unittest discover -s tests -p '*.py'

All 80 installed tests passed in 54.4 seconds on 17 December. Integration tests invoke the installed enhance-video command. Use the local venv and Mac GPU for model tests. GPU access may require running outside the sandbox. The suite alone does not benchmark GPU output. Compare decoded stream hashes for performance-only changes and inspect motion and shadows visually when settings differ. The local previews/paris folder contains the substitute 720p and 1080p exports, reports and matched crops. Temporary fixtures under /private/tmp may disappear.

The stability pass used three minutes at 4 fps with face repair and Lanczos resizing. A 200-second 720p to 1080p run with full cleanup, upscaling, faces and interpolation passed. Feature-length jobs and fresh installs on another Mac remain unverified. Before any separately approved release, review the entire working tree, including untracked files, and verify an isolated installation.

## Latest follow-up

The installed app is version 1.4 build 5. The engine version key remains at 2.5.5 for checkpoint compatibility. Backups are under saved-work/2026-12-16/before-1.4 and before-metal in the installation. The stored candidates from that date have been installed. The engine streams Lanczos reference pixels for face repair and stages changed frames for retry. Keep the two scripts synchronized. Additional changes preserve high frame rates, copy compatible audio directly from the source, trim packet padding and compare matching frame times for the quality report.

See mac/VERIFICATION.md for the new tests. The installed app test uses a separate history file. Do not use personal export history for tests. Reopen the app after installation if an older version was running. No active follow-up automation is required.

The 1.3 engine also uses per-block channel reuse in esr_arch.py on Apple GPU half-precision single-image inference. Preserve the full-precision fallback and tests/esr_buffer.py. The 200-second retest took 51m 37s and matched the baseline MP4 byte for byte. Reports and sample logs are under previews/hd/1.3/buffered locally.

The latest SCUNet change in restore_arch.py reuses temporary storage only for single-frame FP16 inference on MPS. Preserve the fallback paths and tests/cleanup_buffers.py. The full benchmark now takes 48m 06s, with identical MP4 bytes. Logs are under previews/hd/1.3/denoise.

The installed face_repair.py now defers grayscale checks to eligible repair frames and skips ParseNet’s unused auxiliary reconstruction on MPS. Preserve mask output zero and the grayscale handling in facelib. See tests/face_stream.py and mac/VERIFICATION.md. The 200-second benchmark took 45m 53s with identical MP4 bytes.

## Version 1.4

The Mac interface now separates output and enhancement settings, marks the selected movie and shows overall and current stage progress together. The ETA uses updated Mac timings and saved frame work on resume. Runtime Metal kernels in esr_arch.py and restore_arch.py require single-frame half-precision inference and successful numerical checks. Preserve the ordinary paths and tests/metal_inference.py. The full test took 44m 37s and matched the reference MP4 exactly. See mac/VERIFICATION.md to repeat it using tests/hd_benchmark.py. The local fixtures and output records belong outside Git. A future performance investigation could profile RIFE computation and temporary file overhead separately.

The 1.4 follow-up moves the final crop to encoding across eligible scene cuts. Keep the mixed-frame guard in can_defer_motion_crop and the tests in tests/motion_timing.py. See the last section of mac/VERIFICATION.md for separate multi-scene results. Most remaining continuous-shot motion time was inside the bundled RIFE process.

## 1.5 overnight update

Version 1.5 build 6 introduced the comparison viewer and presets. Reopen any earlier running copy when convenient. Comparison.swift and Presets.swift are required by build.sh and the control/player checks. The comparison uses native macOS frame decoding. Preserve the preview offset and round within the constant-rate result frame before seeking the source. Saved presets exclude personal file paths and preview ranges. The 1.4 app and engine backup are in saved-work/2026-12-16/pre-preview. Keep the engine resume key 2.5.5 for this output-equivalent change. The suite at that point had 75 passing tests. See OVERNIGHT.md and the latest WORK-SESSION.md in the installation for active tests.

December 16 at 23:48. Installed 1.5.1 build 7. This adds direct comparison of consecutive previews of the same segment, New Name and protection for unfinished destinations. It fixes 29.97 fps frame stepping. Use mac/README.md for instructions. The older open window was left running. Quit and reopen when idle to load the new build.


December 17. The app remains 1.5.1 build 7. The installed engine now clocks cleaned audio by sample count to prevent a 40 ms gap at loudness filter flush, checks decoded duration as well as track boundaries and timestamps brightness and colour advisories. Keep the unchanged engine key to allow reassembly from previously verified video parts. Existing published movies are never automatically replaced. A guarded Metal conversion in esr_arch.py and upscale_esr.py checks finite half values and packs BGR bytes. Preserve the ordinary conversion and full precision retry. See tests/audio_continuity.py, tests/pack_check.py and mac/VERIFICATION.md. The real-time-rate mixed-light and resume test used a derived Paris sample. The restored video is available locally in previews/hd/1.5/stress/verified.mp4. The saved original and result are test fixtures only.

## December 17, 05:00 scheduled continuation

Installed 1.5.2 build 8. Quit and reopen an older running copy when idle. The Review menu reads warnings from the last successful job's output. Keep the warning prefixes in enhance.py and ReviewNote in mac/Studio.swift aligned. Review positions use seconds relative to the result, while switching back to Original adds the preview offset. Video Enhance retains local processing. See mac/README.md for usage and mac/VERIFICATION.md for evidence. The three-view sampler falls back to independent reads for missing planes and large inputs. The fitted MPS upscaler preloads one eligible frame. Preserve the synchronous path and retry checks. All 84 installed tests passed. The 200-second benchmark took 41m 51s with identical output. The 99-frame low-light preview was 3.2% slower in the latest run despite the isolated stage gain. Backups under saved-work/2026-12-17 include pre-audio, pre-pack, pre-sampling, pre-review and pre-read. No external comparison or publishing was performed.

## December 17, 08:13

Installed and verified the signature of 1.5.3 build 9, retaining the previous running window. Quit and reopen when convenient. The new Estimate guidance is advisory. Rendering and job keys are unchanged. All 88 tests passed on the staged source. Backups under saved-work/2026-12-17/pre-suggestions. For 1.6 experiments see experiments/coreml/RESULTS.md, ROADMAP-1.6.md and the latest WORK-SESSION.md. The parallel Neural Engine backend is separate from the installed GPU app because the two outputs differ. No app dependencies were replaced.

Installed 1.5.4 build 10 with moving split comparison. Reopen the app to use the new controls. The GPU backend remains the default. RIFE can amplify small backend differences during fast motion. See mac/VERIFICATION.md. Backup in saved-work/2026-12-17/pre-split.

## 1.6.0 build 11 installed

Queue, recent exports, split playback and the H.264 color metadata fix are installed. Quit and reopen when idle. No changes to engine resume keys. The previous bundle and engine are under saved-work/2026-12-17/pre-queue. Keep the GPU default. See mac/README.md and mac/VERIFICATION.md. Use the newest WORK-SESSION.md entries to check for benchmarks. The experimental Neural Engine pipeline and high bit-depth encoder tests remain separate from production.

New face jobs use the distance between both eyes. Older saved plans keep their original detector rule, tested with identical worker PNGs. The app remains version 1.6.0 build 11. Use previews/hd/1.6/eyes/long/hd.mp4 as the current GPU comparison reference. Source tests in experiments/review identify potential brightness excursions and are not enabled in the app.

December 17, 12:50. Full corrected comparison complete. The Neural Engine lab saved 21.8% but changed pixels and had one fewer face repair in part 10. Keep the installed GPU. See experiments/coreml/RESULTS.md and WORK-SESSION.md. No scheduled exports are running. Regional selection, flicker checking and high bit-depth formats are separate experiments.

## December 17 afternoon · installed 1.6.1 build 12

The MacBook now has optional Main 10 HEVC in Evidence mode under Advanced. See mac/README.md and mac/VERIFICATION.md. The engine version remains 2.5.5 for existing resume keys. Default H.264 jobs omit the new argument. Previous app and engine are in saved-work/2026-12-17/pre-hevc. Quit and reopen an older running window when idle. Do not interrupt exports.

The single face discrepancy at 92.75 s is a threshold crossing. See experiments/coreml/threshold for the candidate tested on part 10. Keep the GPU default. The accelerated backend still changes synthesized frames. The offline experiments/review/local_changes.py ranks short local changes between aligned exports. Next research should examine frame 1239 as well as previously identified synthesis differences and validate with independent footage before any model switch. Fixed rectangles cannot guarantee identity across occlusion. ProRes and automatic quality review remain experimental.

## December 17 evening · split Neural Engine work

The installed app remains 1.6.1 on Metal. Read experiments/coreml/split/RESULTS.md and README.md. The separate experimental path improved agreement with the full-precision upscaler on normal and dark stills. The timed 200-second export saved 19.5% (33m50s vs 42m02s). Large localized differences in synthesized frames remain, including frame 1778. Do not promote the split implementation. An optional detector recheck subsequently resolved the two tested borderline repair-count differences, with no long benchmark of that guard. Next priority is interpolation stability, including testing on independent footage. Lab evidence is in previews/hd/1.6/precision and the working directory was /private/tmp/enhance-coreml.bAZqUgUk/hybrid.

## Fast movement retries · 17 December, 21:04

See experiments/coreml/split/motion/retry/README.md. Retrying entire independent tracking windows matched 50 of 50 generated frames inside the two flagged windows. Endpoint-only retries made the worst peak larger. The full export screen flagged 19 of 20 parts while missing nine of 17 high-error intervals. No automatic retry was enabled. Keep the installed GPU and pursue motion estimation stability directly before synthesis. No new full-length speed measurement.

## 17 December evening, motion workers installed

The live 2.5.5 engine now uses 2:2:6 RIFE workers for eligible 1080p GPU jobs. All 94 tests passed. On standard GPU inputs all 144 output PNGs were byte-identical, with 8.155 s spent versus 11.747 s. No model or resume key change. Backup in saved-work/2026-12-17/pre-flow. The experimental split run reached 31m34s and exactly matched its previous 33m50s export. It still differs from the standard GPU export. Leave split inference and all seven alternate flow graphs off. See [motion tests](experiments/coreml/split/motion/direct/README.md) and local previews/hd/1.6/direct.

## Independent motion guides, 17 December evening

The [MacBook guide trial](experiments/coreml/split/motion/guide/README.md) reduced the peak difference on 100 stress frames from 93 to 8 when both paths used the adaptive guide. Motion still changed relative to the installed GPU path. Against 40 withheld dark frames, large errors increased and two windows regressed. Keep 1.6.1 on standard GPU. Local logs in previews/hd/1.6/guide. No new full export or speed claim.

## Night footage check, 18 December

Result: mixed. Keep 1.6.1 and the standard GPU path. No app or engine change. Nine paths were scored on 28 night windows (four original, 12 further, and the same 12 darkened) against withheld real frames and the installed path. Split upscaling with stock motion stays within 0.02 levels of the app's moving-area error, but it was worse on 18 of 28 windows and moves some small bright lamps. No motion guide helped consistently. The guides improved the first four clips and then made at least 9 of the 12 further clips worse. Earlier night figures from fresh.log came from a processor fallback without Metal and are invalid. See the [corrected notes](experiments/coreml/split/motion/guide/README.md) and [per-clip tables](experiments/coreml/split/motion/guide/night/RESULTS.md).

A matched 200-second GPU run took 2451.2 s against 1894.5 s split, a gap of about 21 to 23% after allowing for a brief overlapping export. The earlier 24.9% used older GPU worker settings. About 92 s of the gap is overlapped encoding, which could be tested on the standard GPU path without changing any pictures. The speed goal remains unvalidated for dark footage.

## Overlapped encoding trial, 18 December

A [separate trial](experiments/overlap/README.md) of the standard GPU engine encodes each finished part during the next clean-up. The 200-second export took 2317.6 s and is byte-identical to the installed one. The fair saving is about 90 to 105 s, or 4%. All 101 tests, cancel, crash, resume and low-space checks passed. Installed later that day at the user's request. Against this trial, the split Neural Engine run's remaining lead is about 18%, with picture differences.

## 1.6.2 build 13 installed, 18 December

Adds Close Video and a tidier settings panel. Interface only. See the end of mac/README.md and mac/VERIFICATION.md. The overlapped encoding change was installed afterwards. See below.

## Overlapped encoding installed, 18 December

The live engine now encodes each finished part during the next clean-up. The version label stays 2.5.5. All 101 installed tests passed. In the installed app a preview, Stop and resume worked. Cancel, crash and low-space checks on the live engine resumed to byte-identical files. To go back, restore saved-work/2026-12-18/pre-overlap/enhance.py and remove tests/part_encoder.py. Neural Engine and motion-guide experiments remain off.

## 1.7.0 build 14 and Faster mode installed, 18 December

The user accepted very slight face changes for an optional mode. **Faster** (`--faster`, off by default) runs the split upscaler through `faster.py` and the native helper in `tools/faster`. With it off, a 99-frame export is byte-identical to the previous engine, and the version label stays 2.5.5. With it on, the 200-second export took 1875.9 s against 2317.6 s (19% less) and is byte-identical to the earlier lab split export, so its measurements apply. Scope: 8-bit 1280×720 to 1920×1080, x2plus, Light or Full noise removal. Light was tested on one dark clip only. A killed helper, Stop and resume all passed. See [Faster](experiments/faster/README.md).

Dark-scene motion guides are not included. On faces they gain about 0.02 levels in simulated darkness and they still make some clips worse.

The app also gained hover tips on every control (`mac/check-tips.sh` lists them). The smallest window is now 700 points high. 110 engine tests passed after installation. To go back, restore enhance.py, restore.py and installed.app from saved-work/2026-12-18/pre-faster, and remove faster.py and tests/faster_mode.py. `experiments/coreml/split/stage.py` was written for the engine before overlapped encoding and no longer applies cleanly. `install.sh` does not fetch the Neural Engine files.

## Review from baee3d4 and 1.7.1 build 15, 18 December

Whole-tree review of the engine and app. Default, faces, Faster and evidence exports stayed byte-identical on short local clips, and the version label stays 2.5.5, so unfinished jobs still resume. Fixed, each with a test that failed on the old engine:

- Resume asked for the space of the whole export again. It now counts only unfinished parts. Leftovers (`encoding`, `tmp`, a partial `prep.mkv`) are removed before the space check, and after a Stop or an error unless `--keep-temp` is used. Joining checks its exact need first.
- exFAT drives: macOS adds hidden `._` files there. Use `frame_files`, `frame_path`, `remove_tree` and `drop_companions` for frame folders, never a bare `*.png` glob.
- Folder names with `%` or square brackets.
- A source whose picture ends over a second early gets a warning at the start and in the report. It is still exported.
- Damage in copied sound is a warning. Damage in the finished picture is still refused.
- A missing `faster.py` falls back to the standard way, and install.sh now copies it.
- The app keeps an unreadable unfinished list under another name.

See tests/recovery_checks.py (needs macOS for the exFAT disk image) and the end of mac/check-queue.sh. All 124 staged tests ran: 123 passed, and the installer check is skipped outside the Git checkout. To go back, restore the files from saved-work/2026-12-18/pre-review and rebuild the app there with mac/build.sh. Old app bundles, including those in earlier backups, were moved to the Trash on 18 December at the user's request. Rebuild an older app from a backup's mac folder where it has one. Feature-length jobs and network drives are still untested.

## 1.8.0 build 16, 20 December

Default, faces, Faster (720p), evidence and 4K exports stayed byte-identical on short clips. The version label stays 2.5.5, so unfinished jobs still resume.

Fixed:
- The 180-second stuck timer also stopped the upscaler on the processor, where one frame can take that long. Slow Macs then got the 4x ncnn program, which can paint streaks. This was the failure in GitHub's Mac test on 15 December. The timer now applies to the graphics chip only.
- Extra sound tracks, subtitles and sound past the end of the picture were dropped silently. `left_out` now announces them before the export and in the report.
- Forgetting an unfinished export left its work folder on disk. `--work-folder` prints the folder for exact settings when nothing is using it, and the app moves it to the Trash.

New, both off by default:
- `--combine` (combine.py): aligned temporal averaging before SCUNet, written to `combined.mkv` in the work folder. `prep.mkv` stays the reference for the export checks. See experiments/combine.
- `--faster` on 4K (`clean_half` in restore.py, from 6 million pixels): SCUNet at half size plus fine detail from the frame. At 1080p it lost too much detail, so it is not used there. See experiments/large. `half_clean` is stored in state.json so a resumed job keeps one look.

Tests added: tests/large_clean.py, tests/combine_frames.py, more in tests/recovery_checks.py and mac/check-queue.sh. All 143 engine tests ran: one skipped (the installer check needs the Git checkout, where it passed). Every step of the GitHub workflow passed locally on the M6. It has not run on GitHub since.

A 2-hour film (172,628 frames, plain resize, no AI) survived a Stop, a crash and a kill, reused its parts, and kept sound and picture within 5 ms of the source at 119 marks. Peak engine memory was 248 MB. Long jobs with the AI steps on, and network drives, are still untested.

To go back, restore the files from saved-work/2026-12-20/pre-speed, remove combine.py, and copy its installed.app to ~/Applications.

## 1.8.1 build 17, 20 December

Faster now also speeds up noise removal at every size (`--quick` in restore.py, `quick_clean` in enhance.py, state key `quick_clean` so a resumed job keeps one look). Two changes, both only with Faster:
- Window attention uses PyTorch's `scaled_dot_product_attention` (`FAST_ATTENTION` in restore_arch.py). Shifted windows on the last row and column are redone with the usual mask. The attention step is about 4 times faster; outputs differ by at most 0.14 of a level inside the network.
- On Macs with 16 GB or more, pictures up to 1920×1088 go through SCUNet whole instead of in 768-pixel squares (about 5.5 GB). This also applies to the half-size picture of Faster on 4K.

Measured on 3-second clips: 1m 46s → 1m 26s (720p made 1080p), 2m 58s → 2m 10s (1080p), 1m 18s → 1m 05s (4K). Default exports stayed byte-identical. SCUNet on the Neural Engine was not retried: the 17 December lab showed most of it runs on the processor there. Tests: tests/quick_clean.py. See experiments/quick.

## Face repair from the source, 20 December

With `--faces` and noise removal on, restore.py also writes each frame with the same brightness changes but no AI (`--plain`), and face_repair.py runs CodeFormer on those frames and keeps their shapes (`--from-anchor`). Before, both came from the cleaned frames, which noise removal had made smooth and waxy. The repaired face is still pasted into the upscaled frame with the same mixing. State key `face_source` keeps one way per job; jobs started earlier continue the old way. Not used with `--model video`.

Measured against the true faces on six test clips (GarageBand lessons and iMovie themes, mild noise and compression): repair from the source was 0.3 to 0.5 dB more accurate than before on all five clips with repairable faces, with lower colour error and slightly less shimmer. Stronger mixing or stronger repair made faces less accurate. Lining up the previous frame's repair by motion did not reduce shimmer. Whole exports: piano face 27.56 → 27.81 dB with less shimmer, family close-up 25.31 → 25.33 dB, the same time as before. Tests: tests/face_source.py. See experiments/faces-source.

## 1.8.2 build 18, 20 December

All with Faster only, except the paste below:
- The Neural Engine runs the upscaler's middle for more sizes and for x4plus. `faster.make_variant` writes copies of `tools/faster/body.mlmodelc` with other weights and sizes into `tools/faster/sizes` (checked by `made.json` checksums); `neural.swift` takes an optional height and width (rebuild it with swiftc into `tools/faster/neural`). Limits: the shared worker (x4 up to 720×576, x2 up to 1280×720), 128 pixels per side at the middle. State key `faster_sizes`: jobs begun earlier keep the old rule.
- CodeFormer and the face parser at half precision (`--half` in face_repair.py, `codebook_feat`, `half_parser`). State key `face_half`.
- `paste_faces` in face_repair.py replaces CodeFormer's paste: the same numbers on a band of rows around each face, plus a writer thread. Byte-identical, so it is used by default too.

Exports of 3-second clips: 640×360 made 1080p 1m 43s → 52s, 854×480 1m 15s → 45s; with Repair faces 3m 09s → 1m 35s (piano), 3m 31s → 1m 47s (family). Dropped: face finding at half precision (landmarks moved up to 11 pixels), cleaning only changed areas (up to 0.3 dB worse). Tests: tests/faster_mode.py, tests/face_half.py. See experiments/speed2.

## Faster clean-up in channels-last order, 21 December

With Faster (not 4K's half-size way), restore.py keeps the half-precision SCUNet and its input in channels-last memory order: about 9% quicker, at most 0.25 of a level different. The worker resets the order for standard parts, so they stay byte-identical. 3-second clips: 720p made 1080p 1m 28s → 1m 23s, 1080p 2m 10s → 2m 00s. torch.compile (slower), `PYTORCH_MPS_FAST_MATH` and `PYTORCH_MPS_PREFER_METAL` (no change) were dropped. In-between frames were measured at about 12% of a low frame-rate Faster export, and a PyTorch version of RIFE was not faster, so that project was not built. Tests: tests/quick_clean.py. See experiments/speed3.

## Network drives and a long AI export, 21 December

Tested with a private WebDAV share served by macOS's own web server on the same Mac (tests/network_drive.py). Each problem was proven first, then fixed in enhance.py:
- A drive that reports a size of 0 was refused as full. `free_space` now returns None and the space checks are skipped.
- The final save failed with "Resource busy" after all the processing, and left an empty file. `publish` closes its reservation before moving the film into place, and removes an empty one after a failure.
- WebDAV accepts every lock, so the same job could run twice. `lock_job` also locks a file in this Mac's temporary folder. Two different Macs working on the same job are still not detected there.
- A job interrupted by a lost connection could never be resumed ("Unrecognized work folder"), because the marker was kept open and never stored. It is now written and closed first, and only read afterwards.
- A finished job left its empty work folder behind.
- A lost drive ended in a Python traceback. It is now one sentence: reconnect and retry.

Exports to the drive, after a Stop and after a lost connection are byte-identical to local ones. Real SMB shares (most NAS boxes) were not tested: that needs File Sharing turned on or a real server. The working frames are written beside the output, about 76 GB for 10 minutes of 720p made 1080p, so a slow network slows an export.

Very dark, noisy clips now get the Combine frames suggestion (noise from 2.5 with middle grey under 0.12). It changes no export.

A 24-minute film (21,600 frames, 320×180 made 720p) with noise removal, Combine frames, upscaling, faces and in-between frames all on took 3 h 15 min on a shared graphics chip. It was stopped at 20%, killed at 45% and had its image helper killed at 70%. Every source frame ended up in the right place, all 72 beeps were exact, and memory peaked at 2.7 GB.

## 1.8.3 build 19: independent review, 21 December

Three fresh reviewers read the engine, the app and the speed and quality side. Their bugs were reproduced before fixing. Tests: tests/old_formats.py, tests/network_drive.py, mac/check-recovery.sh.

Engine:
- `-ss 0` made FFmpeg skip the first full picture of many AVI and FLV files, so everything up to the next one was damaged or missing, and the export checks compared against the damaged copy. `seek_to` leaves the option out at 0. Keep it that way.
- FFmpeg's AAC encoder loops forever on mono sound at 192k that starts with digital silence. Mono now uses 128k; stereo is unchanged.
- SIGPIPE ended the program without a word when a helper died. It is now handled, and `Output` stops the job cleanly when the app reading the messages is gone.
- Variable-rate video is measured over its whole length, not the first minute. RGB sources name their colour formula. Previews line up when the picture starts late. Unreadable sound is reported before the picture work. MP3 under 16 kHz is converted.
- state.json is forced to disk and keeps a backup (state.json.bak). `publish` forces the movie to disk first.
- job.json in the work folder says what it is for, so `--work-folder` finds it after the source changed; exit code 3 means the job is running.
- Face repair starts from the uncleaned video only below measured noise limits (`faces_from_source`). Above them it left coloured blotches: 28 clips with a known face, experiments/faces-noise.
- Clean-up and face helpers that say nothing for 30 minutes are restarted.

App: Forget Export, skipped queue failures, Resume ignores settings that don't apply (`PendingExport.command`), Force Stop, Stop and Quit, clearer errors, missing tips.

Known and not changed: video that scrolls up one line per frame can be taken for interlaced; a line break in a folder name fails at the final join; hard cuts between dark scenes can be missed; colour is sited half a pixel to the right; HDR is a little flat.

## 1.8.4 build 20, 21 December: faster noise removal in one pass, dark scene cuts

With Faster, SCUNet's blocks at 32 and 64 channels run as two Metal kernels (`_BLOCK_SOURCE` in restore_arch.py), one before the attention and one after it, instead of about fifteen passes through memory. The network takes 30% less time at 720p and 1080p; mean error against full precision 0.025 of a level (0.022 before), worst pixel under 1. At 128 channels it was three times slower, so that level is left alone. 4K's half-size way uses it too.
- State key `one_pass`: a job started earlier keeps its old way.
- `_block_kernels` compares itself with the usual way before use and is skipped if it differs or can't be built. Maths mode is `relaxed`, not the default `fast`, so a broken frame stays visible and is redone in full precision.
- `compile_shader` raises SyntaxError when a kernel can't be built. That wasn't caught, so an older macOS could have failed instead of using the usual way. Fixed in restore_arch.py and esr_arch.py.
- restore.py saves and brightens a frame while the graphics chip upscales the one before, and faster.py converts pixels on the chip. Byte-identical, 1 to 7% of this step.

Whole exports with Faster: 720p made 1080p 84 → 65 s, 1080p 120 → 82 s (3-second clips), 4K 66 → 54 s (1 second). See experiments/speed4.

`scene_cuts` also accepts a weaker jump when it stands out from its neighbours and the pictures differ over most of their area (`picture_match`; without the area rule, a small thing moving over a plain background counted as a cut). The fixed limit missed cuts between dark scenes and the in-between frame melted both together. This is a bug fix, so it also applies to default exports; clips without such a cut are byte-identical. Cuts are stored with the job, so unfinished exports keep theirs. See experiments/scene-cuts.

Tests: tests/quick_clean.py, tests/scene_changes.py.

## 1.8.5 build 21, 22 December: noise removal on the matrix units, quicker 4K start

With Faster on an M5 or later, SCUNet's blocks at 32 and 64 channels run as two kernels on the graphics chip's matrix units (`_WINDOW_SOURCE` in restore_arch.py). The network takes 24% less time than in 1.8.4 and is slightly closer to full precision. Older chips, or a kernel that can't be built or differs from the usual way, keep 1.8.4's `_one_pass`.
- State key `windows`: a job that has finished parts keeps its old way.
- `_fast_attention` keeps its list of edge windows between frames; copying it made the chip wait six times per frame.
- `side_by_side`: with 16 GB, sample frames of videos up to 4K are read together. They took 18 s of every 4K export, now 3 s, with identical measurements. This also applies without Faster.

Whole exports with Faster: 720p made 1080p 67 → 56 s, 1080p 82 → 65 s (3-second clips), 4K 56 → 35 s (1 second). See experiments/speed5.

App: one long expression in the queue window is split up; GitHub's older Swift compiler gave up on it.

GitHub run 50965444993 on 1.8.4 failed in two tests that were wrong, not the tool: tests/faster_mode.py needed the Neural Engine helper that install.sh doesn't download, and tests/large_clean.py gave a slow Mac no margin. Both reproduced here and fixed.

Tests: tests/quick_clean.py, tests/preview_efficiency.py.

## 1.9.0 build 22, 22 December: macOS's own video tools

Two small Swift helpers in video-enhance/apple, built by install.sh into tools/faster. Without them, or on an older macOS, everything works as before.

`motion` (macOS 15.4): in-between frames with VideoToolbox's frame rate conversion, only with Faster and from 1280x720 up. Same meaning as RIFE's `-n`; real frames are copied. Below that size RIFE was more accurate (48.6 against 43.8 dB at 704x384).
- 92 frames made 186 in whole exports: 15 → 6.7 s at 1080p; 4K, 50 frames: 21 → 3.6 s. Fast hands that RIFE loses stay visible.
- With other work on the graphics chip macOS 27.3 now and then returned a wrong frame, a few of them visibly. Every frame is made twice and only taken when both agree to under one level. Keep that.
- The first use of a picture size costs macOS 16 to 21 s once. A job starts that in the background (`motion prepare`).
- State key `apple_motion`. Any problem falls back to RIFE.

`steady` (macOS 26): VideoToolbox's temporal noise filter after the averaging of Combine frames. Against a noise-free original of a noisy 1080p clip: 57% less flicker where nothing moves, fine detail 0.946 against 0.922, about 20 ms per frame at 720p. On its own it is much weaker than SCUNet; in 8 bits it cost detail in dark clips, so it works in 10.
- Results come in a packed format; macOS unpacks them exactly. Making a frame again without a reset hangs the filter, and resetting makes it weaker. So two filters run side by side, and where they disagree both start afresh a few frames back.
- It sees scene cuts itself. Repeated frames stay repeated.
- State key `steady`. If it stops, the frames are combined without it.

Fixed: whole pictures that scroll (credits) were taken for interlaced video and lost lines (`scrolls`); a line break in a folder name failed at the final join.

Looked at and left alone: colour lands at most 0.4 of a pixel off in a finished export, and exactly right at 1080p in the test. HDR lies between macOS's two conversions (darker for PQ, brighter for HLG), so changing it is a matter of taste.

Tests: tests/apple_motion.py, tests/steady_frames.py, tests/scrolling.py.

## 1.10.0 build 23, 22 December: the upscaler on the matrix units, slow motion, ProRes

Upscaler (`_UNIT_SOURCE` in esr_arch.py, only with Faster, M5 or later): all of Real-ESRGAN on the matrix units. Features lie pixel by pixel in a bordered buffer, and each 3x3 convolution is nine matrix products read straight from it, with sums in full precision.
- 720p made 2x: 0.89 → 0.48 s per frame; 640x360 made 4x: 0.92 → 0.53 s. Average error against full precision 0.058 → 0.041 of a level. Whole exports without noise removal: 28 → 16 s (1.5 s made 1080p), 69 → 44 s (0.6 s of 1080p made 4K).
- With noise removal on, up to 720p, the Neural Engine still makes the frames, the matrix units do its last steps, and with the 4x model they make every fourth frame alone: 640x360 0.49 → 0.38 s, 720p 0.55 → 0.52 s per frame. At 720p, sharing frames gained nothing because cleaning keeps the graphics chip busy.
- The choice of frames follows their numbers, so a part made again after a stop comes out the same. A part's last frame isn't reused for the next part if the matrix units made it.
- State key `units`. It checks itself against the usual way once and falls back.
- Tried without gain: tiles of 8, 16 and 64 pixels, three neighbours in one product, working in strips (computing is the limit, not memory). See experiments/speed6.

Noise removal (`_DEEP_SOURCE` in restore_arch.py, only with Faster, M5 or later): the levels at 128 and 256 channels run on the matrix units too, every product read straight from graphics memory. 720p 0.281 → 0.260 s, 1080p 0.595 → 0.551 s per frame, 0.009 of a level apart. State key `deep`.
- Tried without gain: the 3x3 convolutions (the framework already uses the matrix units), the finest level with wider products, and working in strips (time per pixel is the same at any height, so memory isn't the limit). See experiments/speed7.

Scene cuts (`scene_cuts`, all exports, a bug fix): noise hid cuts between dark scenes from ffmpeg's score, so the jump is now also measured on the tiny averaged pictures. 190 → 198 of 200 known cuts; on clips not used for tuning 134 → 141 of 152. Nothing more is marked in ordinary footage, pans, flashes or shaking. See experiments/scene-cuts.

Slow motion (`--slow 2|4`): the plan's `ratio` and `out_fps` carry it, `base_fps` stays the source's. Automatic picks the lowest smooth rate that still shows every real picture. Sound is stretched with rubberband, or atempo without it (start of a sound up to 0.1 s early at quarter speed). The app's comparison maps between both clocks.

ProRes (`--prores`): 422 HQ in .mov, 4:2:2 10-bit. The parts are .mov as well.

Tests: tests/matrix_units.py, tests/slow_motion.py, tests/prores.py, and new cases in tests/faster_mode.py, tests/quick_clean.py and tests/scene_changes.py.

## 1.11.0 build 24, 22 December: both chips for 1080p and without noise removal

With Faster on an M5 or later, the Neural Engine now also upscales video up to 1920x1088 made 2x (24 GB of memory or more) and video without noise removal. State key `both_chips`; a job begun earlier keeps its way.
- Whole exports of a 2-second 1080p clip made 4K: 104 → 72 s with noise removal, 82 → 57 s without. A 4-second 720p clip without noise removal: 63 → 46 s. Against 1.10.0 at least 47.7 dB in every frame.
- Without noise removal the graphics chip upscales every fourth frame itself (`SHARE` in faster.py). With it, at 2x, every share tried was slower: the chips compete for memory and power. Measure shares over 25 frames or more, leaving out the first ones: short runs count the wait for the last frames too heavily.
- The first use of a new size takes about 5 seconds.
- Above 720p only Faster uses the shared worker with both networks. If it fails, the worker is closed first and the standard way runs as before.
- The report no longer mentions the Neural Engine if it failed on the first part.

Tests: tests/faster_mode.py.

## 1.12.0 build 25, 22 December: quicker upscaling in every export, faces on both chips

**The normal export changed**, with the user's yes given on 22 December: on an M5 or later Real-ESRGAN runs on the matrix units (`_Units` in esr_arch.py) without Faster too. The condition was that no difference can be seen.
- Against full precision it is slightly closer than the usual way (x2plus mean 0.032 against 0.043 of a level, x4plus 0.038 against 0.042). The largest difference between the two on real frames was 3 levels.
- Whole normal exports of 1-second clips: 20 → 12 s, 12 → 11 s, 26 → 15 s. ProRes at least 54.6 dB against 1.11.0; MP4 at least 45.7 dB, mostly the encoder's own choices. No difference visible at 3x zoom where they differ most.
- Unfinished jobs keep their way (state key `units`). In-between frames and noise removal in normal exports are as before.
- Faster alone no longer changes anything for video that the Neural Engine can't upscale; `--dry-run` says so.

**Faster repairs faces on both chips** (neural_faces.py, state key `face_neural`, option `--neural` of face_repair.py). Two faces per frame at 1096x1080: 380 → 209 ms per frame. A 5-second export with two people: 103 → 83 s, of which faces 50 → 30 s. Against the standard face repair 63 dB; Faster was at 65 before.
- ParseNet, which finds the skin, always runs on the Neural Engine: 27 ms against 50 on the graphics chip, masks at most 0.03 apart. CodeFormer runs there for every second face, about 97 ms against 93.
- The models are written on the Mac from the weights that are already there, as program text and numbers. No converter is needed. They are `tools/faster/faces-1.mlmodelc` and `repair-1.mlmodelc` (220 MB); give them a new number when their program changes. The first use of the second takes about 10 seconds, so parts with fewer than 60 faces don't use it.
- Neural Engine lessons: the `pad` step made ParseNet 2.5 times slower than joining the mirrored rows on; `silu` and `sigmoid` were 18 times less exact in place than x/2 + x/2 tanh(x/2); variances need each group scaled to about 1 first, or squares overflow; CodeFormer's last two blocks reach 43,000, so they are made 64 times smaller before the last normalisation.
- The face finder runs its large first steps at half precision, 45 → 25 ms. All of it at half precision moved the found points by up to 4.5 pixels; with the last layers at full precision it is 0.02.
- If the Neural Engine fails, the graphics chip takes over within the same frame.

Tests: tests/face_half.py, tests/matrix_units.py.

## 1.13.0 build 26, 22 December: a lighter upscaler in Faster

With Faster, new jobs upscale with realesr-general-x4v3 from the Real-ESRGAN project (4.9 MB, BSD 3-Clause; the user approved the download and its use in Faster). Normal exports keep x2plus and x4plus. `Light` in esr_arch.py, `LightUpscaler` in faster.py, `--light` in upscale_esr.py, state key `light`: one network for the whole video, also when the Neural Engine or the graphics chip fails, and jobs begun before keep theirs. `--ai-4x` keeps x4plus. Without the file Faster works as in 1.12.0.
- Whole exports with Faster on the M6, 1.12.0 against this: 640x360 made 1080p, 3 seconds, 36 → 9 s, with noise removal 40 → 14 s; 1280x720 made 1080p, 2 seconds, 24 → 14 s, with noise removal 31 → 26 s.
- Closeness to real footage (shrunk, compressed, enlarged again): at 1.5x 33.5 to 33.6 dB against 33.1, at 3x the same. Flicker the same or less. At 1.5x fine detail is about 6% stronger than in the real footage. Very small text at 3x comes out a little worse, text and drawings at 1.5x better.
- The network was made for 4x. For 2x its last layer is averaged over each 2x2 pixels beforehand: the same as shrinking the 4x picture by half, for less work, and closer to real footage than going from 4x straight to the size needed.
- Without noise removal the graphics chip takes every second frame. With it, none.
- At 1280x720 with noise removal the two chips compete for memory: noise removal alone 267 ms a frame, beside the lighter network 396. Writing the middle in 8 strips with 8 rows of overlap gives the same numbers and brought that to 344 in a trial; not built in. **Do not write a middle with hundreds of convolutions more** (8x4 tiles, 1024 of them): macOS's ANECompilerService worked on it for more than ten minutes, and until it ends no new model can be prepared. Models already prepared keep running.
- Up to three pictures are now fitted and saved at the same time.

Tests: tests/faster_mode.py (Light, SmallVideoLight). Experiments: experiments/light-upscaler.

## 1.13.1 build 27, 22 December: the lighter upscaler in strips

On an M5 or later the Neural Engine's middle of the lighter upscaler is written in 8 strips at five common sizes (`STRIPS` in faster.py): 1280x720, 1920x1080, 1920x1088 and the upright forms of the first two. Eight layers at a time go strip by strip with 8 rows of overlap. The numbers and the finished files are identical to 1.13.0; 100 frames of 720p with noise removal take 44 s instead of 47 to 48.
- Why: the network's full-size pictures don't fit in the Neural Engine's own memory, and moving them slowed noise removal on the graphics chip from 267 to 396 ms a frame. In strips it is 344.
- Why only these sizes: how long macOS needs to prepare such a model can't be predicted. 4 to 6 seconds here, 100 for 640x360 in 4 strips, more than ten minutes for smaller pieces. Measure a size before adding it.

Tests: tests/faster_mode.py (test_strips_only_at_measured_sizes, test_strips_give_the_same_numbers).

## 1.14.0 build 28, 22 December: Faster leaves light noise to its upscaler

The lighter upscaler smooths light noise by itself, so Faster skips the separate noise removal (SCUNet) for well-lit video with light noise. A 50-frame 720p export (made 1080p) with noise removal on took 24 s and now takes 13 (with Repair faces 40 and 27). Standard exports are unchanged.
- The rule is `leave_noise` in enhance.py. It is decided once, in the plan of a new job (`new_plan`), so an unfinished job keeps the way it started.
- Measured on four real clips made smaller, noisier and more compressed, then enlarged 1.5x and compared with the original. Measured noise below 1.8: as close or closer (up to 1 dB), at most 10% more flicker. From 2.1 on flicker could grow by a quarter, so the step stays. Compression: as close or closer down to about 0.04 bits a pixel; the limit is 0.06, after the codec's credit.
- The step also stays for video that is dark or gets brightened, blocky video, Combine frames, the Video model, 4x on request, and Full noise removal chosen by hand.

Tests: tests/light_noise.py.

## 1.15.0 build 29, 22 December: Faster removes noise at half size below 1080p too

Faster already cleaned 4K at half size and put the fine detail back. It now does the same for well-lit video below 1080p that the lighter upscaler enlarges. 50 frames of noisy 720p made 1080p with noise removal took 24 s and now take 16; 480p 15 and 10. Standard exports are unchanged.
- The rule is `half_small` in enhance.py. It is saved with the job as `half_clean`, so an unfinished job keeps its way.
- Unlike 4K, both chips work at once. The graphics chip also upscales a third of the frames (`LIGHT_SHARE["half"]` in faster.py); a quarter to a half took the same time.
- Real exports against the original at 1080p, whole and half size: small text 30.52 and 30.55 dB, noisy clip 36.82 and 36.61, faces 36.45 and 36.03, small faces 33.16 and 33.04. No more flicker. Zoomed in, only the faintest lines differ, such as a seam on a dark jacket.
- The whole size stays for dark or brightened video (up to 0.7 dB less, and part of a guitar string was lost), for 1080p sources (0.8 dB less on small text), Combine frames, 4x on request, and Full noise removal chosen by hand.

Tests: tests/light_noise.py (test_half_size_noise_removal_below_4k, test_half_size_stop_and_older_jobs).

## 1.15.1 build 30, 22 December: bugs found by two independent reviews

Two fresh reviewers, without these notes, tried the engine and the app on made-up and public clips. Each bug below was shown by a test before it was fixed.
- **10-bit video could come out nearly black.** The fixes for faded video, colour casts and pale colours used 8-bit numbers (16 to 235) on 10-bit video (64 to 940) whenever they run before the AI. Average light fell from 119 to 59 of 255. Phones record 10 bits for HDR. The numbers now follow the depth. A job begun before this version keeps its old plan: start such an export again.
- **The final check missed it**, because it compared the result with the prepared picture. It now also compares the prepared picture with the original and warns above 35 of 255.
- **Changing text melted.** A clock or a screen recording repeats its picture and then jumps. The step that fills frames a camera skipped drew something in between, such as "10:52" between 10:59 and 11:52. `held_gaps` leaves a gap alone if the picture stood still around it or only a small part changed. Gaps in real movement are still filled.
- **Film on interlaced video** (24 pictures a second as 59.94 fields) came out at 59.94 frames, with uneven motion and 2.5 times the work. `film_cadence` looks at five places, and all of them must show the pattern; then every film picture is taken back out. Real interlaced video keeps every field.
- **Black bars changed the treatment.** They made a video look darker, cleaner and more squeezed than it is, which switched noise removal or the shadow lift on or off. `picture_area` measures only the picture. The bars themselves stay in the export.
- **Wide HD without a colour tag** (1280x536) was read as SD colour. Now anything from 1280 wide or above 576 high counts as HD.
- **HDR came out grey and dim.** Normal white is 203 nits in HDR; the conversion assumed 100 and pressed everything down. White rises from 193 to about 235 of 255, and mid tones match what a normal screen shows. HDR marked only in the file, not in its frames, was refused and now works.
- **Wide colours in normal video** (BT.2020, P3) were read as HD colours. They are now converted.
- **Sizes of the form 4n+3** (853x479, 1279x719) failed at once: ffv1 refuses four slices there (`slices`).
- **Phone video with skipped frames** was exported at its average rate, such as 28.65 instead of 30, without some real pictures. The file's own rate is used when at least half of the frames keep to it and no part is clearly faster, so a camera that speeds up later keeps its frames.
- **Daylight video: the default look changes.** The shadow lift for mixed light also lifted black hair and dark clothes, although the notes said it left them alone. The kids, guitar and piano clips are 3.1, 4.5 and 3.7 dB closer to their originals without it. Automatic now only suggests it; the new choice Shadows, Gentle (`--shadows gentle`) does what Automatic did. The lift for dark video is unchanged, the one for clearly shaded video needs a surer sign (`weight` 0.3).
- **"Faded" and "colour cast" fixes** changed good pictures. A dark shirt before a white wall isn't faded: whites must be dull too. A cast must move all the greyest things the same way.
- **A full disk is named**, whatever step trips over it, so the app's queue pauses. **With several sound tracks, the one the file marks as its main one is now used**, as players do. Before, it was always the first; tests/source_rates.py used to require that and was changed with it. Without a mark it is still the first. An unreadable file leaves no hidden folder. The app takes .mod, .tod, .dav, .divx, .m2t, .vro and .gif.

Ideas from the reviews not done yet: queue a video during an export and a notice at the end, Compare for MKV, Replace in Save As, timecode and chapters at half speed, the picture kept in 10 bits all the way, Faster as the default (needs the user's yes), a face model for business use.

Tests: tests/second_review.py.

## 1.16.0 build 31, 22 December: Rebuild, a large AI for poor video

Upscaling has a new choice, Rebuild (`--model rebuild`), for small, blurry or damaged video. It is only used when chosen; every other export is unchanged. The networks are RelayVSR (Apache-2.0), written again for the Mac in rebuild.py: a large one (5 billion numbers, 10 GB, built on Wan2.2) redraws one frame in 15 looking back at up to three earlier ones, and a small one (128 MB) makes every frame from the video, the frame before and the two key frames around it.
- It gets the video at its own size, at most 1.5 times a quarter of the result and about 640x480. On test clips more took twice as long and looked the same.
- Its picture comes out 4 times larger and is fitted to the final size. The broad colours and light of the video are put back underneath (`finish`), because the networks shift them by 3 to 5 levels of 255.
- Key frames lie at fixed places in each scene (`schedule`), and each part rebuilds up to three before it. So a stopped export goes on with the same frames.
- Noise removal set to Automatic, sharpening and Repair faces are left out: it does all three by itself.
- Needs 24 GB of memory (it uses 12 to 16) and the files in tools/rebuild (`install.sh --rebuild`). Without them the export stops at the start and says so.
- Measured on the M6: 0.3 s a frame from 320x180, about 0.6 s from 480x270, about 1.1 s from 640x360, plus 9 s to load.
- Whole exports to 1080p: 3 seconds of 320x180 in 44 s (the standard way with Repair faces: 61 s), 4 seconds of 640x360 in 2 min 45 s.
- Steady: on the piano clip, still areas change by 0.19 of 255 from frame to frame, the original by 0.31, and key frames don't show as a pulse.
- Compared by eye on nine clips, among them night, dim, noisy and text: hair, faces, cloth, strings and book spines far closer to the original than the standard way with Repair faces. By the numbers it is about 1 dB further away, as expected from invented detail. Eyes and lips can come out slightly different.

The app: drop several videos at once, or during an export, and they join the queue with the settings shown. The Dock icon bounces when an export ends in the background. Compare opens MKV, AVI and other files that macOS can't: ffmpeg takes the pictures, in the same video colours (stepping only, no moving split).

Also: chapters follow slow motion and a preview's start, and a ProRes export keeps the original's timecode.

Tests: tests/rebuild_mode.py, tests/second_review.py (test_chapters_and_timecode), mac/check-queue.sh, `mac/check-comparison.sh SOURCE RESULT 0 same COPY.mkv`.

## 1.17.0 build 32, 22 December: no work on black bars, a quicker start for large video

- **Black bars are left out of the AI's work.** `picture_window` takes the picture and about 16 pixels of bar around it, at a place that falls on even pixels in the source and the result (to within 0.16 of a pixel), so nothing shifts. The bars are put back, pure black, when a part is saved. Measured on two clips: 36 → 30 s and 40 → 31 s, 44.7 and 44.9 dB from the export made the old way, no difference to the eye.
- Only if the bars are flat black in every frame (`bars_are_black`): subtitles in a bar, or one taller scene, and the whole frame is worked on as before. Bars that save less than 8% are left alone. Never in an evidence copy. A job begun before 1.17 goes on the old way (`state["window"]`).
- **Large video starts sooner.** Three slow measurements (uneven frame times, compression blocks, light changes over the whole video) are kept in ~/Library/Caches/video-enhance, so the next preview, estimate or export of the same file skips them. Only numbers are kept, under a name that says nothing about the video, at most 200 of them; a changed file is measured again. `ENHANCE_CACHE` names another folder.
- Video taller than 1152 lines isn't checked for interlacing unless the file says it is interlaced: no such format exists. HEVC from 1440p up is measured with Apple's decoder, which gives the same numbers.
- A 1 second preview of 36 seconds of 4K HEVC: measuring took 39 s, now 21 s, and 3 s from the second time on. The plan is the same.

Tests: tests/black_bars.py, tests/quick_start.py.

Looked at and left: Apple's own phone tags (device, place, local recording date). ffmpeg can write them into an mp4, but AVFoundation doesn't read them back, so Photos would gain nothing. The ordinary recording date (creation_time) is kept, and that is the one that sorts the export.

## 1.18.0 build 33, 22 December: RIFE 4.25 for in-between frames

In-between frames now come from RIFE 4.25 instead of 4.6, in every export that adds frames, except where Faster uses Apple's way. The installed ncnn program is from 2022 and can't load the newer model, so `rife.py` reads the two model files and runs the layers in PyTorch, at half precision, in the worker that keeps the other networks loaded. With the 4.6 files it gives the program's own pictures (63 dB), which is how it was checked.
- Seven clips with real frames taken out and made again: 4.25 was closer in 13 of 14 comparisons (35.5 against 35.1 dB with every 2nd frame made, 32.0 against 31.6 with 3 of 4). Most on fast motion: 30.3 against 28.0 dB on the hardest clip, with fewer torn edges. Calm video looks the same. A very fast wipe still smears.
- Whole exports: 35 s against 34 at 720p to 1080p, 17 s against 19 at 4K. The model alone: 0.03 s a frame at 720p, 0.07 at 1080p.
- A real frame is passed on untouched, and frames need no padding step first.
- The choice is saved with the job (`state["rife_new"]`): one begun before 1.18 goes on with 4.6. If the model is missing, 4.6 is used. If it fails, 4.6 takes over for the rest of the video, and the export says so.
- `can_defer_motion_crop` is off while the newer model or Apple's way is in use: a failure in the middle of a part would have mixed frames of two sizes.
- Files: tools/rife/rife-v4.25 (11 MB, MIT), fetched by install.sh at a fixed version with checksums.

Tests: tests/newer_rife.py.

## 1.19.0 build 34, 22 December: film pictures shown twice are worked on once, in Faster

Film (24 pictures a second) stored at 30 repeats every fourth picture. Exact repeats were always skipped, but compression changes the copy a little, so most were missed. With Faster, `near_repeats` also finds those. Four of the ten test clips have such stretches.
- A picture counts as a repeat if no 16x16 patch of it differs by more than 2.5 of 255 (6 where the every-fifth rhythm shows), it changes less than a quarter as much as the pictures beside it, and those clearly move. Repeats change at most about a tenth as much as their neighbours, ordinary pictures at least 0.8 times. Slow pans, still scenes and film with a moving title over it are left alone.
- They are shown twice again, as in the source. No in-between frame is made there (`state["held"]`).
- 14 s of film at 1080p with noise removal and faces: 2 min 44 s → 2 min 18 s, at least 43.8 dB from the export before. Steady 30 fps video is unchanged. Normal exports don't use it.

Tests: tests/near_repeats.py.

## 1.19.1 build 35, 22 December: two faults in in-between frames

**RIFE 4.6 makes the in-between frames again.** 1.18.0 and 1.19.0 used RIFE 4.25, because it was closer in 13 of 14 comparisons on seven real clips. None of those had a small shape on a plain ground. There 4.25 lets the shape stand still and then jump, at moments other than halfway: 9 to 20 dB in the area of the shape, 4.6 22 to 54 dB. Not known yet: whether that is the model or the way rife.py runs it (checked only with the 4.6 files, which give the program's own pictures).
- `rife.py` stays for trials: `ENHANCE_RIFE_NEW=1` with the two files in tools/rife/rife-v4.25. install.sh no longer fetches them. A job begun in 1.18 or 1.19 goes on with 4.25.

**Small things that move are filled again** where a camera skipped frames. Since 1.15.1 `held_gaps` left a gap alone if less than 15% of the picture changed, meant for clocks and slides. A person far away changes less than that too, and stopped and jumped. Now `travels` looks at how it changes: something that moves shifts steadily and uncovers as much as it covers; a clock changes on the spot; typed text only adds. 59 made-up clocks: none of 1121 changes filled. Several things that move their own way are known by reaching new places all the time.
- Real clips with every second picture taken out: on the calm ones (guitar, piano) the old rule left 41 to 42 of 44 gaps alone, the new one 3 to 10. Very slow movement may still be left alone in places.
- In very noisy video everything counts as movement and is filled, a clock too, as before 1.15.1.

Both were found by the "Long video worked on in several parts" step on GitHub, which the local tests didn't have. They do now.

Tests: tests/second_review.py (test_small_things_that_move, test_thin_moving_bar_is_filled, test_busy_picture_at_25, test_shape_on_a_plain_ground_glides), tests/newer_rife.py.

## 1.20.0 build 36, 22 December: other sound tracks and subtitles are kept

Until now an export held one sound track and no subtitles, with a notice. `prepare_tracks` puts every other sound track (as AAC) and every text subtitle in a file of its own, on the clock of the finished video (previews, slow motion, a picture that starts late), and `track_options` joins them in with their language, name and marks. They are not cleaned or levelled.
- A file with one sound track and no subtitles is put together with the same command as before.
- A track that fails is left out and reported; if the joining fails, it is done again without them. They never cost the export.
- Not kept, and reported: subtitles that are pictures (PGS, DVD) and sound that ffmpeg can't read (Apple's spatial sound, APAC). ASS subtitles lose their styling in MP4.

Tests: tests/more_tracks.py. tests/recovery_checks.py expects one notice where there were three, tests/source_rates.py two sound tracks.

RIFE 4.25 was looked at once more: the chip, half precision and the processor give the same places, and even at exactly halfway it is far behind 4.6 on plain grounds once shapes move more than about 24 pixels. Not used.

## 1.20.1 build 37, 23 December: videos whose light changes stopped with "name 'wts' is not defined"

Since 1.17.0 every video with a lasting lighting change (a lamp, day to night) stopped while it was being measured, in `light_phases`: the brightness weights had moved into an inner function and were still needed outside it. Found by the user. No test had a video with such a change.

Tests: tests/lighting.py. It also checks that no function in any engine file reads a name that nothing defines, which would have caught this one.

## 1.20.2 build 38, 23 December: a lost drive is always named, and tests for what was never tested

- A drive that went away while its folder stayed behind could give "No such file or directory" instead of the message about the drive. `drive_lost` now also compares the drive the folder is on with the one at the start. Seen once on GitHub, in test_drive_disappears_and_comes_back.
- Every engine line the tests run was recorded once (Python's own sys.monitoring). enhance.py was at 92%. Not reached: stabilizing, hum removal, grain, the video and anime upscalers, the backups for when the graphics chip can't be used, very high frame rates. All worked when tried; tests/seldom_used.py now measures them.
- tests/more_tracks.py looked for the engine in the wrong folder in the Git checkout, which failed the GitHub run of 1.20.1.
- Correction to 1.20.1: the GitHub workflow did have a video whose light changes. Its runs for 1.17.0 to 1.19.0 were cancelled or stopped before that step. Run those steps before a release.
- Known: 23.976 or 29.97 fps film asked for 25 or 50 fps comes out a hair off (24.996 for 25), because the ratio is kept to small numbers. Picture and sound stay together.

## 1.21.0 build 39, 23 December: old, grainy and dark video

Sharp clips were damaged like old camera, tape and night recordings and restored, and the results compared with the sharp originals.

- The noise measurement read almost nothing on grain that a tape, camera or codec had smeared: six of eight tape-like clips got no clean-up at all, noisy camera clips the light one. `grain_level` compares neighbouring frames after lining them up, so texture and movement don't count. Grain from 3 up gets the full clean-up, from 1.5 the light one on small video.
- Grain in the dark was judged before brightening, which makes it two to seven times stronger (`lifted_grain`). It now gets the full clean-up, also when only part of the video is dark. The clean-up network sees such video twice as bright ("clean_at") and it is darkened again after. After a full clean-up more colour comes back ("colour" 0.75 instead of 0.5).
- The clean-up network works in steps of 64 pixels. The rest was filled by repeating the last row, which it took for stripes: streaks along the bottom, and noise left in a wide band above it. Now mirrored. Affects noisy video of nearly every size. Unfinished jobs from before keep their edges.
- Repair faces, in video with such grain only: starts from the cleaned picture, uses more of the repair, starts at eyes 10 pixels apart and is full at 16 (was 12 and 32), and keeps light and colour from the video instead of its shapes (`--worn`, `keep_tone`). On clean video the old way came closer, so it stays there, and also for a face fidelity above 0.8.
- Limits: below 10 pixels between the eyes the repair draws somebody else. Curls, gaps in teeth and small expressions that the recording lost do not come back, and expressions can change a little.
- A blind review of 18 pictures chose the new version 18 times. It called dark video "not ready" compared with the originals: still too dim and soft.
- Tried without gain: brightening with the full curve before the clean-up, cleaning twice, local contrast. Worth doing next: combining neighbouring frames by itself on grainy video (0.3 to 0.45 dB).

## 1.22.0 build 40, 23 December: more real detail in grainy video, fuller light in dark video

Measured as for 1.21.0: sharp clips damaged like old camera, tape and night recordings, against the originals (6 clips, whole picture).

| | 1.21.0 | 1.22.0 |
|---|---|---|
| old camera | 25.3 dB | 26.4 dB |
| tape | 23.8 dB | 24.9 dB |
| dark, brightness matched | 24.4 dB | 24.7 dB |
| dark, as shown | 15.9 dB | 21.6 dB |

- Combining neighbouring frames did nothing on smeared grain: its noise measure hardly saw it, so the frames looked unrelated. It now uses the grain measured between frames (`combine_grain`), and very grainy video ("worn") is combined by itself. Not with Faster. `--no-combine` prevents it.
- What must not be blended is judged by brightness and both colours over an area, against the neighbour that fits best. Before that, a red ribbon as dark as the hair behind it was averaged into the hair; the scores hardly showed it, the pictures did. A lone neighbour is not used, and near copies of the same picture (film stored at 30 frames a second) don't set the limit. Apple's flicker filter smeared the same ribbon, so dark video combined by itself goes without.
- Where a thing moves too fast to be blended it kept all its grain in a picture that was otherwise nearly clean, and the clean-up drew that as cracks. Such places are now smoothed, except at edges, until they are as grainy as the rest (`even_grain`). Trusting the motion less did not help; smoothing the colour along edges washed colours out.
- A disk too full for the second temporary copy no longer matters when nobody asked for combining: the export goes on without it.
- After strong grain is removed, the limit on the upscaler's detail held back the right detail too. Half of the upscaler's own picture now shows in such video, a third in the dark (`ai_share`).
- Dark video whose brightest tenth is nearly as bright as its brightest point was filmed in weak, even light. It gets a fuller range (`EVEN_*` in `tone_plan`), so white is white. Night scenes with lamps are brightened as before. Colour 0.85 instead of 0.75.
- Grainy night scenes without any lamp count as weak light too, and come out brighter than before. Clean ones don't.
- A blind review chose the new version in 16 of 18 pictures. The cracks it rejected one for and a pink patch were fixed afterwards; a mouth half covered by the ribbon and a boy seen from the side are still drawn a little wrong. It calls old camera video ready, tape nearly, dark video not yet: faces in deep shadow come out wrong or missing.

## 1.23.0 build 41, 23 December: light and colour in dark video, faces in grainy video

- The fuller range of 1.22.0 for weak, even light needed the grain that such light gives, and many cameras smooth it away: clips measuring 0.1 to 0.5 instead of 0.6 and up stayed at 0.32 in the middle, with grey for white, where the real scenes were at 0.41 to 0.52. In `tone_plan` a trace of grain is now enough where nothing at all is bright, also with only the light clean-up, and the gain may go as far as after the full one. Nothing bright: no more than 0.42 in the whole video, small lamps included (`l_top`). A dark part of a video that also has bright ones is lifted as before: the first try judged each part alone, and a room came out brighter with its lamp off than on (found in review). For grainy video that was so in 1.22.0 too. Against six known originals: 15.5 to 21.8 dB as shown. Night scenes with a lamp, far lights or a lit window come out exactly as before. A dark moment without any grain now measures 0.01; 0 means that none was seen.

- Brightened dark video looked grey: colour was lifted less than brightness to keep colour noise down. Skin kept 80% of its real colour after the full clean-up and only 68% without it, which is what most dark video gets: a camera that smooths its own noise away leaves too little grain for the full clean-up. Both now use 0.93 ("colour" in `tone_plan`), the second only when the grain was measured and is below `GRAIN_DARK`. Against known originals the error in colour fell by a quarter to a third (by half together with the fuller range), and colour speckle did not grow, also in clips with smooth brightness and blotchy colour.
- Colour that is already more vivid than skin in daylight ever is (0.65 to 0.9 of the brightness) fades to 0.85 ("vivid", in `restore.apply_tone`). Without that, faces in a real night clip in warm lamplight came out sunburnt.
- Faces in worn video are now repaired from the cleaned picture enlarged plainly, not from the upscaler's, which sharpens the clean-up's mistakes. A small gain: 0.02 to 0.06 dB, eyes a little clearer, same flicker, same time.
- Exports straight from video to video (plain resizing without colour changes, and faithful copies) of video marked with other colours than the output's stopped at the last check: "The video colour tags do not match". Every European SD video failed as a faithful copy. FFmpeg passes the source's names along with the frames and they won over the options; `encode_command` now names them on the frames, and the join names them too, so an export that failed this way can be finished from its kept parts. Faithful copies of HD video that names no colours were read as SD and came out in slightly other colours. Tests: tests/colour_tags.py.
- Tried on dark faces without gain: eleven other ways of running the clean-up (mirrored, shifted, half size, nine frames, blended twice, other brightness: all within 0.1 dB except darker, which was worse), the face AI on blended but uncleaned faces (it draws the grain as wrinkles and stubble), lower fidelity. The clean-up network itself takes grain for shapes when there are 8 to 15 pixels between the eyes. A network that sees several frames would be the next thing to try.
- The conversions between video and RGB were checked against exact arithmetic: no drift in 8 bit.
- A blind review of 18 pictures (before the fuller range) chose this version 12 times, 1.22.0 twice, and saw no difference in 4. One of the two was a sunburnt face, which the limit on vivid colour is for. Worst faults left: eyes and mouths of small faces, curls and braids, expressions.
- Known: a detailed dark drawing that moves can measure as slightly grainy and then gets the fuller range. How nearly even the light must be (`l_p90 / l_hi` from 0.60 to 0.72) is a steep limit: two very similar dark videos can come out up to 0.09 apart in the middle.

## 1.24.0 build 42, 23 December: Rebuild on grainy and dark video, quicker blending

- Rebuild drew texture and coloured blotches out of strong grain (old film, tape, brightened dark video) that were never there. `plan["rough"]` (strong grain, or grain that the brightening would lift) now makes it start from lightly cleaned frames that are blended with their neighbours, and `rebuild.finish` puts only the video's broader colours back (6 instead of 2 points). On three faces against the known originals: old film 29.02 to 29.79 dB, tape 27.87 to 28.53, dark 27.0 to 27.6. A cleanup setting chosen by hand stays as chosen; without noise removal nothing is blended.
- Dark video came out darker with Rebuild than without: it counted as not cleaned. It now gets the light and colour of a fully cleaned one, also without grain (two clips against their originals: 16.2 to 22.2 and 8.6 to 15.8 dB as shown). Not when the user turns noise removal off on grainy video.
- A comb of streaks along the bottom edge: the last row was repeated up to a multiple of 8 points, and the AI took that for stripes. The edge is mirrored now.
- Against the normal export with face repair, six clips each: whole picture 0.05 to 0.16 dB closer, fine detail at 88 to 96% of the real strength instead of 57 to 70%, the same flicker. Braids, curls and side-on faces in the dark come back that the normal export loses. Not always better: one smile came out with the mouth closed. So it stays a choice, and the plan suggests it for small video with strong grain.
- Blending works on up to three frames at once: 0.29 to 0.16 s a frame at 1080p on a 12-core chip, the same pictures bit for bit. Each frame at work takes about 370 bytes a pixel (1.4 GB at 2560x1440), so `combine.together` allows fewer on Macs with less memory or fewer cores; one, as before, for 1080p on 8 GB.
- The hint about noise removal no longer contradicts the plan with Rebuild, and the time estimate counts the frames before each part that are cleaned as well.
- Known (independent review): Rebuild can change a person's likeness, run teeth into the lip or invent an earring, and leaves a few white specks. `rough` is a hard limit at grain 3.0, so two similar clips can look different. The colour of a very small object that the AI gets wrong stays wrong in grainy video.
- Tried without gain: full clean-up before Rebuild (faces go soft), an even broader colour (10 points: the same).

## 1.25.0 build 43, 23 December: Repair faces together with Rebuild

- Repair faces was left out with Rebuild. Now half of each face comes from the face repair and half from Rebuild (`--worn --from-anchor --anchor-share 0.5 --blend 0` in `face_repair.py`). The two AIs make different mistakes: smiles that Rebuild closed come back, broken teeth heal, and hair stays Rebuild's.
- The repair starts from the average of the cleaned video and Rebuild's face. From the cleaned video alone it drew leftover grain as a scratch on a forehead and stubble on a chin; from Rebuild's face alone it kept more of its mistakes.
- The frames that Rebuild looks at before and after a part are now dropped from its input folder too, or later parts would take faces from the wrong frame.

## 1.26.0 build 44, 23 December: sharpening no longer darkens the picture

- Every export with sharpening (on by default, off with Rebuild) came out about one level darker, with red and blue 1.5 levels lower and green almost right: a slight green tint. FFmpeg's `cas` rounds down, half a level on each of the three stored values. It now works in 16 bits (`format=yuv444p16le` before it): no shift, no extra time. Found by comparing old clips with their originals: shadows and middle tones were 1.7 levels darker than the source and are now 0.7; what is left comes from the clean-up and upscaling AIs. Test: `test_sharpening_keeps_light_and_colour` in tests/colour_tags.py.
- Faces from Rebuild and Repair faces together are sharpened a little (`--crisp 0.4`), because a mix of two faces is soft. About half of the lost fine detail comes back for 0.07 to 0.2 dB; they stay closer to the real face than Rebuild's alone. Stronger settings lost that lead on lightly damaged video.
- `tests/black_bars.py` allows one more level of compression ripple beside the picture (5 before, 6 now, on average 0.28 of 255).
- Looked at and left: the "white specks" of Rebuild are mostly fine bright edges, and tape clips have the right contrast (slope 0.99 to 1.00 against the originals).

## 1.27.0 (build 45), 23 December 2026

Correction first: the local copy of GitHub's Mac test steps, used before the releases 1.24.0 to 1.26.0, printed the result of `echo` instead of the step's, so it said "passed" whatever happened. GitHub's own run on 1.23.0 showed two failures, and both were there locally too. The script keeps the step's own result now and starts from an empty folder.

- Looked at and left: colour in brightened dark video. Video from cameras that also darken the shadows gets skin 1.17 times too colourful on average, 1.5 or more at worst. 0.80 instead of 0.93 cured that (1.01) but turned video that only had too little light grey (skin 0.91 to 0.71 of its colour), and no measure told the two kinds apart. A quick calculation on still pictures had promised a gain; real exports didn't show it.
- Large, bright video that is clean but for its grain kept that grain: the clean-up decision doesn't look at the grain measure there. From grain 1.0 (`GRAIN_SEEN`) such video is blended with its neighbours, without the AI: 1 to 3 dB closer, a tenth of the time. Clean clips measured 0.61 at most. Not with Faster, --no-combine, --cleanup off or --evidence. Test in tests/blend_grain.py.
- Steadying without vidstab (FFmpeg's `deshake`) left the shake in soft pictures and made it worse in some. Blocks of 32 with contrast 40 follow them. The test used FFmpeg's moving test pattern, which misleads it: it uses a still scene now.
- Repair faces in brightened night video drew hairs across foreheads that weren't there, since 1.21.0: the stronger repair turned faint streaks from the clean-up into lines. `--only-seen` (face_repair.py) tones down fine lines where the video shows next to nothing, except on the eyes, nose and mouth. Detail that isn't in the original: 2.06 to 1.37 on GitHub's night clip (limit 1.45). Only when a dark part is brightened 1.8 times or more: on old and tape video it gained nothing and made hair and eyebrows softer. Tests: `OnlySeen` in tests/worn_faces.py, and the workflow's "Faces and content kept" step.

## 1.28.0 (build 46), 24 December 2026

- Colour in brightened night video is checked against the faces in it. Cameras that darken the shadows themselves make colours stronger, and people came out orange; a lower setting for every video turned others grey (see 1.27.0). Real faces in 28 known pictures have a colour of at most 0.67 of their light. `face_colour.py` brightens six frames, finds the faces and measures them: above 0.65 (`SKIN_MOST`) all colours are eased by the same amount, to 0.6 at the least. Skin of 1.46 and 1.33 times its real colour came to 0.93 and 1.09, and the error in colour halved. The normally dark test clips measured 0.65 or less and stay as they were. A few seconds at the start, only for video that is brightened to 1.8 times its light or more; if it fails, the export goes on without it. Not helped: video without a face that can be found, and pale people whose colour is too strong but still that of skin. Tests in tests/face_colour.py.

## 1.29.0 (build 47), 24 December 2026

- Enlarged video keeps the shapes it had. Real-ESRGAN redrew small things: letters 8 to 10 pixels high changed (an 8 became a 6), and braids, grass and stripes moved a little. Made small again, its picture was no longer the video's own frame; `faithful.put_right` adds that difference back. Against known originals: about +1.1 dB on clean small video, +0.4 on mild and +0.6 on lightly grainy video, +0.3 to +0.5 on strongly compressed video (measured before the noise limit below); from 480p, 360p and 180p to 720p +1.8, +1.7 and +0.7; Faster +1.0; repaired faces +0.6 (mild) and +0.9 (clean). The changes from frame to frame are closer to the real ones too, and sharpness is the same. 5 to 37 ms a frame (360p to 1080p before enlarging), beside the 30 to 240 this step took already. Differences up to 2.5 times the frame's own noise are left out: GitHub's step 03 caught that with the clean-up off in a dim room the camera's noise came back on faces (detail 1.78 against 1.13; limit 1.45). That costs a tenth of the gain on clean video. Not on worn video (0.2 dB worse: there the frame itself is less right than the AI's picture), not under 1.4 times, not with Rebuild. Kept in the plan (`put_right`), so an export stopped in an older version goes on looking the same. Letters under 8 pixels stay unreadable. Tests in tests/own_shapes.py.
- Lightly grainy video is only blended without the AI clean-up above 1000 pixels (`blend_only`, new in 1.27.0). Small video was 0.3 dB closer in one scene and 0.6 further off in another; 720p gains 1 to 2 dB and keeps it.
- Looked at and left alone: the step from light to full clean-up. On clips with plain, even grain (noise 3.5 to 10), light clean-up with frames combined and put right comes 0.3 to 0.6 dB closer than today's full clean-up and keeps more fine detail, but leaves blotches of grain in smooth areas; on old film and tape it is 0.4 and 0.9 dB worse on faces, 0.8 and 1.3 over the whole picture. A better rule would have to tell those kinds apart, perhaps by bits per pixel (2 and more against 0.5).

## 1.30.0 (build 48), 24 December 2026

- **The app starts with Faster on** (the user asked for defaults with the best quality for the time). Against known originals, normal and Faster: 360p made 1080p 35.0 and 35.2 dB in 35 and 8 s (1.5 s of video), 720p 37.2 and 37.6 in 28 and 15 s, grainy 720p 35.7 and 36.0 in 45 and 23 s; old film and tape the same, small clips with even grain 0.2 dB less, dark video the same. `AdvancedOptions.best` in Studio.swift; the empty `AdvancedOptions()` still means off, so jobs and presets from before go on as they were. The command line is unchanged: `--faster` is still asked for.
- **Faster combines the frames of grainy video too.** Leaving that out cost it 0.6 to 1.0 dB there. With heavy grain it also keeps the full upscaler (`worn_full` in the plan, so jobs begun before go on as they were).
- Measured and left off: Repair faces (1.3 to 1.8 times the time; no closer to the real face, though sharper on old and dark video, and it opened a nearly closed eye), Combine frames for clean video (0.3 dB further off; grainy video gets it anyway).
- **Softer colors** in Advanced, off (`--softer-colors`, `SOFTER` = 0.7): all colours a third weaker, light untouched, as the last step. For night video with orange faces, which can't be told from the picture itself (see IMPROVEMENT-PLAN of the same day): skin at 1.49 and 1.86 times its real colour came to 0.99 and 1.31, skin that was right to 0.72. Not with --no-color or --evidence.
- A preset with Rebuild could not be saved: Save did nothing. "rebuild" was missing from the list of known models in Presets.swift.
- Tests: tests/softer_colours.py, blend_grain.py, faster_mode.py, mac/check-controls.sh.

## 1.31.0 (build 49), 24 December 2026

- **Evenly grainy, well-lit video keeps more of its real detail.** The full clean-up wipes fine detail along with the grain. Where the cleaned picture has texture, 40% of what was taken away now comes back (`keep_texture` in restore.py, `--texture`); smooth places stay as clean as before. Against known originals: faces 0.2 to 0.4 dB closer (eight clips, four of them never used for tuning), 720p 0.2 and 0.75 dB, normal and Faster alike, flicker a little less.
- Only where it helps (`plan["texture"]`): automatic clean-up at full strength, at least 1.2 bits per pixel, noise that is as strong frame to frame as within a frame (`TEXTURE_EVEN`), nothing brightened, below 4K. Old film, tape and dark video came out 0.05 to 0.3 dB worse with it and are left as they were (two old-film exports compared to the bit with 1.30.0). Jobs begun before go on as they were. `--cleanup full` cleans everything, as before.
- Tried and left out: giving back only what is stronger than the noise (less gain, and old film and tape worse), 70% instead of 40% (0.04 dB more, speckle on dark skin), putting the upscaler right on grainy video as well (from 0.7 worse to 1.2 dB better by scene).
- Tests: tests/keep_texture.py.

## 1.32.0 (build 50), 24 December 2026

- **Fixed: grainy video with black bars could lose whole frames.** Combine frames (which grainy video gets by itself since 1.22) took the root of a running sum that ends a hair below zero where nothing changes. That spread over the picture and the frame came out black, or the export much too dark. Seen with movement: up to 8 of 8 frames. `np.maximum(..., 0)` in combine.py; tests/combine_bars.py fails on 1.31.
- **Old film, tape and grainy or dark small video: half of the picture now comes from Rebuild** (`mix_wanted`, `mix_rebuild` in enhance.py). The normal result and Rebuild make different mistakes, so the mean is closer to the real picture than either. Against known originals: faces in old film +0.4 dB, tape +0.45, dark +0.5; four scenes never used for tuning +0.5 (old) and +0.6 (dark); 640x360 clips +0.2 to +0.4. Eyes, teeth, hair and texture that the clean-up wiped are back.
- When: Upscaling on Automatic, clean-up automatic and full because of grain, source up to 1024x576, the Rebuild files installed and 24 GB of memory. Upscaling on Photo detail (`--model real`) leaves it out. Final sharpening is off then. Jobs begun before go on as they were. If Rebuild can't run, the export goes on without it and says so.
- Time: 9.6 s of grainy 360p took 51 s with Faster, now 2 min 25 s. Rebuild gets half the width and height; full size was no better in the mix, and 240 pixels wide lost the gain (`mix_feed`).
- Tried: other shares (30% is 0.1 dB closer still, with less detail; 70% worse), the lighter upscaler or plain enlargement as the second picture (a third of the gain or none), Rebuild without its own clean-up (flickers), key frames every 30 (no real saving).
- Tests: tests/rebuild_mix.py (needs the Rebuild files for the exports), rebuild_mode.py, combine_bars.py. Run them one at a time: each loads 10 GB. The other test files are run without the Rebuild files.

## 1.32.1 (build 51), 24 December 2026

- **Fixed: grainy video with a perfectly still title or black screen stopped with an error** ("min() iterable argument is empty"). Combine frames looks for neighbours that are not copies of the frame itself, and in a still title all are (`alike` in combine.py). Test: test_still_title in tests/combine_bars.py.
- Checked with 24 odd videos (bars, cuts, fades, flashes, 1 and 3 frames, vertical, 10-bit, repeated film frames, faces, smoother motion, night), each finished frame against its source frame: that was the only fault.
- Rebuild's half does not help small video without grain: 0.5 dB further off on clean clips, 0.2 closer on lightly damaged ones. It stays with grainy and dark video.

## 1.33.0 (build 52), 24 December 2026

From an independent review of 1.27 to 1.32. Each fault was shown with a test first (tests/wide_bars.py, tests/rebuild_mix.py).

- **Combine frames works between black bars.** What is usual in a frame is read from middle values, and bars pulled those to zero: with a quarter of bars most of the gain was gone, with 40% all of it. Only the picture between the bars is combined now (`area` in combine_frames), and the bars stay exactly as they were. Off with Steady shaky video, which moves the bars.
- **Upright phone video in a wide frame** (9:16 in 16:9, 32% of the width) was read as a dark scene: full clean-up and "areas in shade" lifted in well-lit video. picture_area now takes pictures down to a quarter of the frame, and the plan is the same as for the video without bars.
- **The final check looks for black frames** in the whole result (blackdetect) and warns when the original has a picture there. It looked at three moments only.
- **Rebuild's half:** a second try when it fails; if its own clean-up fails, the export goes on without it (it stopped); the parts after a failure get the normal sharpening back. AI detail below 100% turns the half down instead of leaving it out.

## 1.34.0 (build 53), 24 December 2026

- **Small night video gets half of Rebuild's picture too** (Upscaling on Automatic, up to 1024×576, middle grey under 0.18 before brightening; `mix_wanted`). It only came on when grain could be measured, and compression wipes grain in the dark. Brightening then showed the eyes and mouths that the clean-up had smeared. Against known originals: 0.5 dB closer on 16 small dark clips, 8 of them unseen before, with 10 to 30% more fine detail. An export takes about 3 times as long; Upscaling, Photo detail leaves it out. Dusk (0.23) stays without: 0.4 dB further off on faces.
- **Correction:** the 1280x720 "originals" in the notes for 1.31 and 1.32 were 360p pictures made larger, which favours soft results. Against sharp ones (four 360p clips side by side, and 4K footage made smaller), Rebuild's half at 640x360 is only 0.04 dB closer, 0.09 on faces, though faces are clearly better to the eye. Keeping texture in evenly grainy 720p video (1.31) holds up: 0.3 to 0.4 dB closer.
- At 1280x720, Rebuild's half made faces a little clearer and calmer, but took 43 s instead of 13 for 12 frames and was no closer in numbers. It stays off there.

## 1.35.0 (build 54), 25 December 2026

- **Large night video keeps more of its real detail, and flickers less.** Dark pictures take few bits by themselves, and the automatic clean-up read that as damage: it chose the full strength, which wiped grass, hair and hands. Video over 1000 pixels wide or high with a dark picture, no heavy blocks (under 2.2) and no measured noise (under 1.2, grain under the limits for old film) now gets the light one (`clean_night`), with the same brightening. Against sharp originals: 0.2 dB closer on average over 9 clips at 720p and 1080p (up to 0.4; one 0.03 further off). About 5% more time. Test: tests/night_detail.py.
- The light clean-up alone left more flicker in still shadows, so these frames are combined first, in a new way (`calm` in combine.py): freely where nothing moves, strictly elsewhere. In a still scene the picture now changes 1.3 times as much from frame to frame as the original, was 1.7.
- Apple's noise filter calmed still scenes even more, but blurred whatever moved fast (0.2 dB), so it stays off here.

## 1.36.0 (build 55), 25 December 2026

- **Small old and night video is closer to the real picture.** Half of the picture came from Rebuild at every size up to 1024x576. The larger the video, the more of its own detail is real, so the share now goes by size (`mix_share`): half at 320x180, a third from 640x360 up, in between by the number of pixels. At 640x360 a third came closer than half in all 13 old, tape and night clips tried (0.15 dB on average, 0.1 to 0.25 dB on faces), and draws fewer things that aren't there, like eyes on sunglasses. On 290x162 half is still 0.05 dB better.
- **Small night video gets the light clean-up too**, by the rule 1.35.0 brought for large video, except under 0.06 bits per pixel (the cheapest security cameras). Together: 0.3 dB closer at 640x360. This was the one kind of video that measured further from the original than 1.20.0 did (25.16 against 25.30 dB, now 25.63). No extra time. Test: tests/rebuild_mix.py, test_a_third_is_closer_than_half_at_640.
- Tried and left out: a share that changes from spot to spot (six rules, none better than a plain third), correcting Rebuild's picture against the video first, a little sharpening after the mix (no closer).
- Faces under about 35 pixels: every setting that brings back more also makes up more. The plain share does best there too.

## 1.37.0 (build 56), 25 December 2026

- **Face repair with DicFace**, when its file is there (`tools/DicFace/bfr_100k.pth`, 0.9 GB, `install.sh --dicface`; S-Lab License 1.0, non-commercial, like CodeFormer). It sees five frames of a face at once. The network is written again in `dicface.py`; the original draws its codes at random, here the expected value is used, so the same video gives the same faces. Whole exports against known originals, faces only, 1.36.0 to 1.37.0: old film 25.56 to 25.82 dB, tape 23.69 to 24.06, clean 31.52 to 31.62, a second old film 29.74 to 29.67 (4 faces), night and dusk the same (-0.04 to +0.01). On the first three it flickers less. Real shots of turning heads: the same (0.00 to +0.02).
- With it the whole repair is used (CodeFormer: 85%), from 6 pixels between the eyes (10), and a turned face is measured by its height too. Its input is the finished picture alone. `near` 1 (closest to the video) was better than 0.5 on old film, tape, clean and a newsreader's face; 0 measured 0.6 dB lower.
- More faces are repaired, so the face step takes longer in all, though less per face (about 0.27 s against 0.40 s, 640x360 enlarged twice).
- Without the file, with Rebuild chosen as the upscaler, and in a job started before, CodeFormer does it as before (`five_frames`, `state["five"]`).
- **Fixed:** when the graphics chip failed during face repair, the second try on the processor always failed too, because the face finder still looked for the chip. The export stopped. Test: tests/five_faces.py, test_the_processor_can_take_over (fails on 1.36.0).
- Tried and left out: the stronger way of grainy video on brightened night video (+0.05, +0.01, -0.03 and -0.16 dB on four clips); half of the original video in its input.

## 1.39.0 (build 58), 25 December 2026

Aimed at 720p and 1080p, the sizes the user has. New test set: sharp 1080p originals (nine 360p clips side by side, 4K footage made smaller) as web copies, dim phone video and soft video.

- **Soft video is made sharper by undoing its blur** (`edge_blur`, `unblur_filter`, `plan["unblur"]`). How soft it is comes from the video's own sharpest edges: blurs of 0.8 to 1.6 pixels read within 0.12, also under grain and strong compression; sharp video reads 0.25 to 0.5. Only steps from one even area to another count: grass, waves or gravel have gentle slopes however sharp they are and were first read as soft (tests/noise_level.py caught it). From 0.75 on, the round blur is inverted in the brightness before the clean-up (two one-way `convolution` filters, 0.02 s a frame), and the full clean-up follows at whole size. With black bars only the picture between them is corrected, or the bars glow. Only with clean-up and sharpening on automatic, light grain at most, and not at night. The sharpest sampled frame decides, so one soft shot doesn't count.
  Whole exports with Faster against the originals, 12 soft clips: 11 came 0.2 to 0.9 dB closer (out of focus 24.12 to 24.87, mild 26.85 to 27.59, noisy 24.76 to 25.69), one enlarged 360p scene 0.1 further off though crisper. They take about half as long again.
- Without the clean-up behind it, the inverse draws compression marks along hair and sleeves, which the numbers didn't show. Stronger settings (0.03 instead of 0.08) score up to 0.2 dB more and draw worm-like marks on skin. After the upscaler instead of before the clean-up: the same marks.
- **Sharp video gets no fixed sharpening any more** (reading under 0.55, `CRISP`, and no strong grain). Dim phone video, sharpened by the phone already: 1.0 and 1.1 dB closer without. Web copies -0.02 to +0.35, clean small video +0.3. Grainy and old video keeps it, there it helps (0.05 to 0.3 dB).
- Checked again at 720p and 1080p and left as it was: Faster's shortcuts (at most 0.3 dB behind, less than half the time), Repair faces off by default (faces 28.83 and 28.87 dB, twice the time), Rebuild (720p film: 29.63 and 28.58 dB against 30.97 and 29.41 for the normal export, more than three times the time).
- Tried and left out: ReCaVSR for Rebuild (own version for the Mac, matches the authors' network): further from the original where things move, 16 to 20 GB. DicFace on top of Rebuild: no difference.
- Test: tests/soft_video.py.
- Same eight 720p and 1080p clips with each version's own defaults: 1.7.1 358 s, 1.20.1 307 s, 1.39.0 134 s. The picture was the same in the first two; 1.39.0 is up to 1.2 dB closer. The versions between them were about grainy, dark and small video.
- 1.38.0 was built and tested but never released: it is part of this version.
- **Dim video that gets only the light clean-up keeps its colour.** Brightening gave back about half of it, against colour specks; that is still so for strong lifts, but up to twice the light the specks don't show (`tone_plan`, `colour`). Dim phone video at 1080p: colour error 7.4 to 4.8.

## 1.40.0 (build 59), 25 December 2026

Two things that made 720p and 1080p video look worse, found by comparing exports with their originals by eye and without evening out the light first (the usual score did, and hid both).

- **Areas in shade are lifted by themselves only when there is a face in them** (`spare_silhouettes`, `look_at_faces`). Rocks before a sunset measured as shade and went from black to dark grey: 720p 27.2 dB, 29.8 without the lift; 1080p 27.7 and 31.4. The face finder of `face_colour.py` looks at six frames; a face darker than 0.40 counts. Costs 3 s, only for video with large dark areas. Without such a face the lift is suggested instead. If the finder can't run, the lift stays.
- **Dark parts are no longer pushed towards black in dim video** (`tone_plan`, `black`). A little was always taken off, against haze; now only where even the darkest points are not black (0.025 to 0.05), and where the lift is steep (three to four times), because specks in pure black showed there (tests/black_bars.py). Dark hair and clothes got 74% of their light back while the rest got 90%; now 89 and 92%. Five dim clips came 0.5 to 1.1 dB closer.
- Tried and left out: more texture. 720p web copies keep 44 to 56% of the finest real texture and the export keeps nearly all of that; up to 13 neighbouring frames add 1 or 2 points, because each frame of web video copies the losses of the one before. Added texture (noise shaped by the coarser detail) looked like noise and scored lower.
- Tests: tests/weak_light.py.

## 1.41.0 (build 60), 25 December 2026

- **Dim, noisy video of 720p and up gets the full clean-up** (`automatic_cleanup`). Dark video noisier than `clean_night` allows (1.2) but brightened less than 1.8 times fell through to the light clean-up, which left specks and blotches on skin, hair and sky. Seven clips from three scenes, old against new: blotches in dark parts 6 to 12% less on six, specks 4 to 27% less, light-matched score 0.0 to 0.8 dB higher, flicker 1 to 11% less, no extra time. The seventh (dim phone video at 1080p) is the same within 0.1. The price: 1 to 5 points less of the finest detail, most on the noisiest clips. Two clips also came out properly lit, because the full clean-up allows a gain of 7 instead of 4.5 (19.2 to 23.8 and 19.5 to 24.5 dB plain).
- Only 8 of 61 test clips get another plan. Small video keeps the light clean-up: it gained next to nothing (two clips, blotches 6 to 8% less, score -0.1), and a small dim sunset went from 26.7 to 16.3 dB plain, because the full clean-up also allows the fuller range of weak, even light.
- **Known weakness, not new: a dim sunset is taken for weak, even light** and comes out far too bright (middle 0.55, really 0.42), at 720p and 1080p since 1.22.0. A lower `EVEN_MOST` is no cure: tried 0.50 to 0.42 on 33 originals dimmed four ways. The sunset gains up to 20 dB, but the nine other scenes where the limit matters lose up to 18. Beware of the average, which favours the lower limit: the same sunset is among the originals under four names. It takes something that tells the two apart.
- Tried and left out: combining frames on top (plain or calm): flicker 4 to 28% less, but at most 0.2 dB and 15 to 35% more time.
- Test: tests/noise_level.py (fails on 1.40.0).

## 1.42.0 (build 61), 25 December 2026

- **Frozen frames are found and filled** (`frozen_frames`). Frames missing from the file were filled already. Where the recorder saved the old picture again instead, 4 of 640 were. Now a picture that brings neither noise nor movement (change under 0.15 of its neighbours', patches under 0.4) and is followed by a jump (over 1.4 usual steps, by optical flow) counts as lost. Six known originals, bright and dark, saved five ways: 289 of 640 filled, nearly all where things move (60 of 60, 96 of 100), 0 good frames replaced in 120 clips, no false alarm in 94 clips and originals without losses. Most of the rest are nearly still scenes. Heavy compression (CRF 32) finds fewer.
- Left alone: every second to sixth picture shown again (film at 30 fps, drawings on twos), still scenes, everything next to a cut, and interlaced video. In 3 of 120 clips one doubled film picture next to real losses is filled.
- Lost frames in dark, noisy exports: 16.4 to 21.1, 15.4 to 19.2 and 19.1 to 20.3 dB. The good pictures are identical before the final compression (`combine_repeats` keeps the averaging of neighbours as it was). 3 ms per frame of 1080p.
- **Gaps are always filled by RIFE** (`gap` in `rife_run`). From 720p up Faster used Apple's way, which tore a still title apart and showed a runner twice where frames were missing. The dB hid it: it went up all the same, so look at filled frames. Ordinary in-between frames still use Apple's way.
- **A dim sunset is no longer taken for a dim room** (`l_glow`, `GLOW`). The lift up to 0.55 is for white things that came out grey. Where the brightest tenth has a colour (0.12 to 0.20 fades it out) nothing says it was brighter, and 0.42 is the most. Two dim sunset exports: 16.3 to 28.8 and 17.2 to 29.3 dB plain. On 22 pictures where the limit matters (66 cases): 11 closer, 3 further off (a pink desert at dusk -8 dB, blue rocks up to -2.5: a bit dark), 52 the same.
- Tests: tests/frozen_frames.py (new), tests/weak_light.py, tests/motion_timing.py.

## 1.43.0 (build 62), 25 December 2026

- **Dark specks on skin, in hair and in evening sky are gone from dark, noisy video** (`even_grain` with `dark`, `grain_by_light`). Frames are averaged with their neighbours before the clean-up, except where things move too fast. Those places were smoothed to match, with one grain level for the whole picture, but a camera's shadows are up to 1.5 times as grainy as its middle tones. The clean-up network, which judges the grain from about 100 pixels around, took what was left for texture: specks on a cheek, light ones in black hair, cracks in a flat sky. Now the grain is read by brightness, smoothed more (`EVEN_DARK`, `SMOOTH_DARK`), and over a wider reach where the picture is flat (`EVEN_FLAT`, `SMOOTH_FLAT`).
- 30 clips exported with 1.42.0 and this: 11 dark ones came 0.1 to 1.4 dB closer (0.7 on average), 19 are bit for bit the same. The worst block of 80 by 90 pixels in one frame went from 45.4 to 42.2 dB, in a flat sky. Flicker 12 to 40% less.
- In the dark the colour planes are not smoothed at all: that came closest, in colour and in brightness. Smoothed, they left blue and green stains in black hair.
- Only for video that is brightened after a clean-up. Anything else is bit for bit as before (in daylight it cost 0.1 dB), and so is large night video with the light clean-up (`calm`). Unfinished jobs from before keep their look (`state["dark_grain"]`). 7 ms more per frame of 1080p.
- Tried instead: added noise and 40% of the own frame everywhere (specks stay); leaving the own grain in a margin of 100 pixels around what moves (specks gone, but calm surroundings up to 0.3 dB further off: not worth it); a second clean-up pass.
- **Video of 20 pictures a second or less gets its in-between frames from RIFE, also with Faster** (`MOTION_RATE`, `quick_motion`). At 10 and 15 a second Apple's way tore still titles apart and arms shone through clothes. RIFE was closer in 72 of 100 made-up frames, 0.06 to 1.3 dB on average, for about 1 s more per second of 720p video. From 24 a second on nothing changes.
- No use on very dark video: showing it to the clean-up 3 or 5 times as bright instead of 2 (-0.1 to +0.2 dB), a second pass over the shadows only (-0.3 to +0.06 dB for 80% more time), three or four neighbours on each side instead of two (still scenes +0.3 dB, moving ones -0.3), Rebuild (1.2 to 1.5 dB further off).
- Tests: tests/combine_frames.py, tests/apple_motion.py.

## 1.44.0 (build 63), 26 December 2026

- **Dim video gets its full light back** (`tone_plan`, `WEAK_TOP`, `WEAK_WHITE`). When something white is seen (`l_glow`) and nothing in the whole video is bright (`l_top` below 0.66, fading out to 0.76), the light was simply too weak: white goes to 0.96 instead of 0.92 and the rest goes up in proportion, no longer held at 0.55. Video whose middle was at 0.35 or more was not touched at all before, however dim its whites. Judged on 209 scenes, each dimmed four ways (836 cases): 20.2 to 26.1 dB on average, 415 closer by more than 1 dB, 110 further off by more than 1 dB (mostly scenes whose own white is not quite white: a small difference by eye). 64 dark originals: two change, both were lifted before already.
- Left as they were: night with lamps, sunsets and other scenes without white, parts of a video judged apart (`parts`), and pictures without any grain (drawings, dark mode screens).
- On eight noisy night clips 0.9 to 2.2 dB closer. What is left there is mostly how much the camera darkened the shadows, which the picture doesn't tell.
- **Slow video stored in a 30 fps file gets real in-between frames** (`stored_doubled`). Webcams and phones in the dark record 15 or 10 pictures a second, and the file often shows each one two or three times. The copies used to count as pictures. Now they are left out of the work and RIFE fills their places: the replaced frames came 0.9 to 5.5 dB closer in four clips, for 1 to 5 s more per clip of 1 to 2 s. With `--fps keep` the pictures stay as they are. All 32 doubled test clips were found (CRF 20 to 34, light and dark), none of 149 ordinary ones. Cartoons on twos keep their rhythm where part of the picture stands still (`calm`); one whose whole background moves on twos would be filled.
- **More lost frames found in strongly compressed dark video** (`frozen_frames`, `lost_among`): 279 instead of 264 of 576 in 108 clips, still none wrong, and the same as before in 91 ordinary clips. Most of the others stand in nearly still scenes or in film stored at 30 fps, where nothing should be filled.
- An export stopped in 1.43.0 and finished with this one is bit for bit the same as one made in one go.
- Tests: tests/stored_doubled.py (new), tests/weak_light.py, tests/frozen_frames.py.

## 1.45.0 (build 64), 26 December 2026

- **Slow video stored several times over is found in more places** (`stored_doubled`). Also in 60 fps files, each picture three or four times, and stretch by stretch: a phone slows down only while the scene is dark. Nine steps in a row have to keep the rhythm, one may differ. In a clip of 46 doubled frames and 24 normal ones the standing steps went from 33% to 1%. All 32 doubled clips at 30 fps and 15 of 16 at 60 fps found (one of them only in part), none of 149 ordinary clips.
- **With Stabilize on, repeated and frozen frames are found again** (`unsteadied`). Steadying moves each copy a little, so none looked like one. They are now looked for in a small copy of the video as it was filmed.
- **Dim video whose light changes gets its full light too** (`tone_plan` with `parts`). 1.44.0 left video in parts as it was. The parts about as light as the lightest one now get it: 18.8 to 29.2 dB in 30 made-up videos of three scenes. A darker part in between stays darker, and videos with a normally lit part are the same as before (47 checked).
- Every kind of export was tried with doubled video: slow motion, 50 and 60 fps, kept rate, ProRes, faces, Stabilize, Rebuild, the video upscaler, holes in the file, interlaced, short parts. The number of frames was right in all of them.
- Test groups that press Stop must not be started with a plain `&` in a script: that switches the Stop signal off, and five tests fail for nothing.
- Tests: tests/stored_doubled.py, tests/weak_light.py.

## 1.46.0 (build 65), 26 December 2026

- **White specks on dark things in dark, squeezed video** had two causes.
  - The blur removal for soft video also came on in dark video with grain: compression smears the grain, so the video reads as soft (`soft` 0.87 to 1.15), and sharpened it became specks. It stays off now where a video with `dark_grain` from 0.15 is brightened to 1.5 times its light or more. Ordinary daylight clips keep it, also those with a little grain in their shadows. 14 dark clips: up to 4.3 dB closer to the real picture (7.4 dB in the dark places), six of them by more than 0.8 dB, the others within 0.2 dB.
  - The clean-up network takes coarse grain for texture. Dark, grainy video that gets brighter is now also cleaned at half size, where that grain is fine again, and where most of the fine detail is missing from that second picture, the place takes it (`calm_specks` in restore.py). Only in places that stay dark in the finished video (below 0.40, faded in from there to 0.20). On 100 crops of 50 clips: dark places 0.28 dB closer, none worse by more than 0.21 dB. The clean-up takes about a quarter longer in such video, everything else is untouched. The key `specks` sits in the brightness setting, so a job begun earlier ends the way it started.
  - Tried and dropped: blurring or a median filter in those places (0.3 to 1.1 dB worse), the half-size picture everywhere (0.6 dB worse), and in light places too (no gain).
- **20, 24 or 25 pictures a second stored at 30, some shown twice** (`uneven_rhythm`, `pulled` in the measurements): the copies are left out and the video gets its own rate back. 24 and 25 stay, 20 goes on to 30 with in-between frames. The movement is then the same step for step as in the video before it was converted. Three short looks first, then the whole video has to keep the rhythm, because one picture in every round goes: the copy always at the same place in the round, at most 3% doubtful and never two in a row. 364 test clips: ten found, from three recordings, all of them really like that. Missed: hardly any movement, or real pictures missing in the same video. Not with `--fps keep` or `--evidence`, not for a variable rate, not for 24 or 25 stored at 60.
- The usual frame-rate filter after `decimate` loses the last picture. For interlaced film that is still so (one picture at the very end).
- Tests: tests/dark_specks.py, tests/uneven_rhythm.py (new), tests/soft_video.py.

## 1.47.0 (build 66), 26 December 2026

- **Edited video: every shot gets its own treatment.** A part with its own brightness had to last four seconds, so a dark shot among normal ones stayed dark, or a normal shot next to dark ones went white. `light_phases` now also splits at a cut to another scene with clearly other light (from 0.4 s), and where a lamp goes on or off from one frame to the next and it stays so for a second. 42 edited clips with 190 shots: no normal shot changes any more, no dark one gets worse than it was filmed, on average they come 4 to 8 dB closer.
  - `light_at_cuts` moves each change to the very frame of the cut (`scene_cuts`, kept in the state as `light_cuts`). The search looks at 15 frames a second, and one frame with the setting of the other scene flashes.
  - `part_cleanup`: shots that aren't brightened get the clean-up they would get as a video of their own (`share`), measured on themselves. The grain of one dark shot used to decide for all. Clean ones (`own_frames`) are also left out of the combining and of Rebuild's part, and upscaled like clean video. Measured in exports: normal shots equal to 11 dB closer, and a mixed video is done faster (one 4m 51s, now 2m 01s).
  - Known limit: two dark shots in a row are judged one by one. One of them can come out darker than together (one of nine by 6 dB, others gain; over three sets of clips it evens out).
- **Colour in very dark, noisy video.** The extra care with grainy shadows (`shadow_grain`) held colour growth to 1.55 times there. Since the full clean-up takes the grain away first, that only made skin and clothes grey: without it 19 of 19 clips came closer (1 dB, 4 dB in the colours of dark places, colour strength 0.56 to 0.92 of the real scene). It stays for `--cleanup light` or `off` and for Rebuild, where grain is left.
- **Streaks on pale walls after a cut.** Combine frames took a picture of the shot before for the same wall with other grain, and bent it until it fitted that grain. Pictures of another shot are now told by tiny averaged copies (`another_shot`), and places where the movement is bent beyond anything real are left out (`bending`). 60 ordinary clips: unchanged (0.04 dB at most).
- **Up to one level too dark, exact now.** FFmpeg's white in 16-bit frames is 65280; restore.py read them as if it were 65535. This touched all combined and all 10-bit video.
- **Uneven rhythm, also in 60 fps files:** 24, 48 or 50 real pictures a second stored at 60. 12 of 12 made clips found, none of 320 others.
- tests/apple_motion.py expected macOS 26's movement engine, which GitHub's Mac doesn't have (since 1.43.0; fixed in 1.46.0's commit).
- Tests: tests/lighting.py, shadow_grain.py, blend_grain.py, combine_frames.py, uneven_rhythm.py.

## 1.48.0 (build 67), 26 December 2026

- **Streaks like hairs at the edge of the picture** (dark, noisy video with fast movement). Combine frames lined a neighbour up with movement that pointed outside it, and the last row, drawn out, fitted a plain wall. Places from beyond the edge of a neighbour aren't used any more when the video has grain. 60 ordinary clips: 0.03 dB difference at most.
- **Grainy patches on skin that came and went** in dark, very noisy video. `calm_specks` worked only in places that stay dark. It now also works in middling light (below 0.80, faded from 0.70), but only where nearly all the fine detail is missing from the half-size picture (ratio from 1.8). Skin grain in the clip that showed it: 18 → 7 of 1000. 24 dark pictures it was chosen on: 0.02 dB closer, 12 fresh ones: no difference. Looser limits (1.2, 1.4) cost up to 1.1 dB in single places of the fresh ones.
- **Sharp HD video with very many edges stopped while being measured** ("dst.cols < SHRT_MAX"; since the blur removal came in). `edge_blur` looked up all edge points in one row, and OpenCV takes 32766. Water, leaves or gravel at 1080p can have more. Every second or third point is used then.
- **Deep shadows ended in flat black patches** in very dark, noisy video. The clean-up network leaves them about half as bright as they were (2.0 instead of 3.8 of 255), and the brightening cut off all below its black point (2.2 there). The curve now lands softly (`toe` in `tone_lum`, set after the full clean-up of dark grain): a power of 1.25 from 0 up to three times the black point, unchanged above. 37 dark pictures: dark places 0.7 dB closer, at worst 0.05 dB further; places in flat black 10.8% to 3.5%; real black 0.7 of 255 brighter on average, black bars 5 at most. A straight line gained 1.0 dB but made the bars greyer; a lower black point cost up to 2.3 dB in single clips.
- Looked at and left: RIFE judging movement on a half or quarter size picture (0.2 dB worse at 720p, 0.05 to 0.2 better at 1080p); the worn-face repair in clean shots of mixed video (no visible difference); colour strength in dark video (0.85 to 0.93 of the real scene).
- Tests: tests/blend_grain.py, dark_specks.py, soft_video.py.

## 1.49.0 build 68, 26 December: leaves, lost frames and flickering light
- **Leaves, gravel and grass in dark HD video were cleaned away.** They count as noise (1.3 to 2.1) and so got the full clean-up. `clean_night` now also takes video above 1000 px whose grain in the dark is next to none (below 0.6; real noise 1 to 2.4). 0.2 to 2.2 dB closer in 12 clips, worst places too. Test: night_detail.py.
- **Pictures lost at a steady rhythm** (every fourth to sixth) were taken for film and left frozen. In film the movement goes on, here it jumps after each hold: `lost_among` fills them when 4 of 5 jump. 21 to 33 dB in those pictures; 216 made-up film cases come out as before. Test: frozen_frames.py.
- **Lamp flicker and the dark bands phones record under lamps** are evened out in the lossless copy, before anything compares frames (`light_track`, `even_light`). Bands 28.4 to 33.3 dB; flicker a tenth or less. 210 other clips, 15 strongly shaken ones among them, aren't touched. Not with "keep colours" or evidence. Test: even_light.py.
- Looked at and left: a strong colour cast of the light (can't be told from an intended one).

### Round two: people moving in dark, noisy HD video

Four 1080p pictures of nine scenes each (36 clips with faces), darkened and made noisy in three ways, next to their originals.

- Changed: only the report line for Repair faces. With the new face AI it said "fidelity 0.5, stronger for grainy video", but that AI runs at the fidelity asked for and also takes smaller faces. `tests/worn_faces.py` fails on the old line.
- Tried and left out: a stronger night repair, half of it (near 0.5, blend 0.5). It came 0.2 dB closer on 226 faces, but mixing today's repair half and half with no repair gave more (27.63 against 27.54 dB on 91 fresh faces). So the gain was softness, and on a plainly blurred face it was worse (match 0.912 against 0.934).
- Tried and left out: undoing the raised black that noise gives (floor taken off per colour, four strengths). 18 to 22 of 41 pictures better, others up to 3.7 dB worse, dark parts up to 9 dB worse.
- Known limits: with Repair faces, night faces in HD become a little more like the person (0.542 to 0.525 on 91 fresh faces), but 0.2 dB further off, for about 2.5 to 3 times the time. On the 135 faces of the first two sets they became less alike. Dim daylight people come out 1.2 to 1.4 times too bright and 1.2 times too colourful; not told apart from intended darkness.
- For any mix of two pictures: always compare with a plain half-and-half mix. dB rewards softness.

### Round three: lost frames along their real path

RIFE lets everything glide evenly from the picture before a gap to the one after it. The real pictures around the gap show how fast things moved on either side; `rife.bend` now uses them, so what speeds up or slows down stands where it was.

- Measured on 54 clips enlarged to 720p with real frames taken out (27 for tuning, 27 after that): 1 frame lost +0.55 dB, 2 lost +0.65, 3 lost +1.0, 5 lost +1.1; slow video stored doubled or tripled +0.3 to 0.5. The detail stays the same, so it isn't softness. More clips gain than lose (about 3 to 1 for one lost frame, 9 to 1 for five).
- Whole exports with frozen frames: dark and noisy 26.4 to 26.8 dB, daylight 25.4 to 26.3 dB; 49 of 72 lost frames closer, 4 further off. The real frames score the same.
- 60% of the measured change in speed is followed (`BEND`); all of it made more clips worse. What stands still across the gap stays put: without that, titles over moving things got bent.
- Speeds are read at a tenth from the ends and from both movement maps; at the very end RIFE finds them 3 to 9% too small.
- Used for gaps of up to 8 places and half a second, with a real picture on both sides in the same shot and no pause next to it. Everything else, and any problem, goes the usual way (`FALLBACK["bend"]`, state key `bend`; unfinished exports keep the old way).
- RIFE 4.6 runs in PyTorch for this, in the helper process that is already there: about 0.23 s per lost 1080p frame.
- Tried and left out: movement judged at half and quarter size, 4.25, averaging two directions (only softer), taking one side only where both disagree, choosing the best size spot by spot (+0.07 dB).
- On a drawn ball a single lost frame came out 0.6 dB worse; on real clips it is the other way round.

Tests: tests/lost_path.py.

## 1.50.0 build 69, 26 December: dark video comes back in its own light, fewer specks, hands that jump stay whole

Found by running the same six clips through 12 versions since the first one. Quality had been about flat since 1.32.1, and dark video with lost frames had become worse.

- **Middle tones of dark video came out up to 40% too bright** (`tone_plan`). Weak light takes the same share from everything, so once white is white again the rest is right as well; a lift of its own came on top. It now goes where the video's brightest things are below 0.38 to 0.48 (`WEAK_EVEN`), also in scenes without anything white (sunsets, coloured walls). 836 dimmed copies of 209 scenes: 26.05 to 27.46 dB, 156 more than 1 dB better, 7 more than 1 dB worse (4.0 at most), scenes that weren't dimmed not worse. Above that limit the lift stays: cameras that darken the shadows themselves need it. 88 of the cases still come out far too bright; nothing in the picture tells how bright they were. Test: weak_light.py. Three older limits in it expected the extra lift and were lowered.
- **Specks on skin, hair and walls in dim, squeezed video** (`plan["night_texture"]`, `restore.py --night`). Squeezing hides the noise from the measurement, so such video got the light clean-up, and brightening showed what it left. Now the full one where the picture is plain and the light one where it has texture (`keep_texture`, starting later: `NIGHT_TEXTURE`). 12 clips: 40% fewer specks; dim clips up to 0.3 dB closer, finely detailed ones at most 0.12 dB further off (the full one everywhere: 0.43). No extra time. Unfinished exports keep the old way. Test: night_detail.py.
- **Hands and other things that jump further than their own width where a frame is lost** (`rife.Jumps`). RIFE doesn't take them for the same thing and lets them dissolve. Their patches are looked for in the other picture, both ways, and only a single, good match counts that nothing else explains; it must have left one place and be new in the other, agree at least 2.2 times better than before, and move about as fast as things did before and after. Gaps of one or two lost frames. 24 fresh clips: 6 changed, all better. Two whole exports with 72 lost frames: 4 better, none worse; scenes without such a frame came out identical, and the real frames next to one score the same. Filling lost frames takes about twice as long (21 instead of 12 s for 36 frames). Test: jumping.py.
  - Tested by itself it worked; in a whole export at 1080p it stopped with an error (the picture isn't a whole number of cells) and every lost frame quietly went the older way. Compare whole exports with the same settings, and read the job's log.
- Looked at and left: soft daylight video takes twice as long since 1.39.0 because its blur is undone. Against sharp originals that is 0.9 to 2.3 dB closer, and without the clean-up behind it 0.6 to 2 dB of that is lost. The first comparison had an original that was soft itself, which rewards doing nothing.
- The long tests run in a job of their own on GitHub (`engine`); together with the rest they passed the five hours on a slow machine.

## 1.51.0 build 70, 28 December: a small model of its own does the clean-up and enlarging in one step

Faster (on by default) hands noisy dark, soft and compressed video, the kinds that took longest, to one network trained for this program (`own.py`, 14.9 million weights) in place of the separate clean-up, unblurring and enlarging. All other video comes out as in 1.50.0. 14 of 41 test clips use it.

- **What it does.** Five frames in, the middle one out, cleaned and at twice the size. Trained on REDS (CC BY 4.0, credited in THIRD-PARTY-NOTICES.md) with noise, squeezing, blur and changing ways of storing colour put on. Weights: `tools/own/own80.pth`, checked against `DIGEST` in own.py. They are NOT in this repository and nothing downloads them: an install without them uses the Faster of 1.50.0 (`own_export.py`, Fallback).
- **What keeps the older Faster**, decided in `own_network`:
  - clean video. The network sharpened things filmed out of focus (one clip 40.4 to 37.5 dB) and saved no time there.
  - dim video with little noise (`clean_night`). It left more specks in plain places (0.90, limit of night_detail.py 0.81, older Faster 0.78, of 255; not visible, but the limit stands), and dark areas changed colour the most there.
  - strong grain in good light, below 640x360, above 1920x1088, 10 bit, Rebuild mixed in, `--cleanup full` or `off`, an `--ai-mix` other than 1, under 16 GB of memory, Intel. The same if the model fails halfway; such an export doesn't begin combining frames when it is resumed.
- **Speed** (exports by themselves, nothing else running): a dark, noisy 720p clip 137 to 34 s (4.0x), a soft 720p clip 85 to 29 s (2.9x), 1080p night market 101 to 42 s (2.4x), 1080p street at night with lost frames 143 to 90 s (1.6x; filling the frames takes the same time).
- **Quality** against 1.50.0: 8 unseen scenes of these kinds, against the best quality of 1.50.0: 31.24 to 31.47 dB, structure 86.9 to 88.2 of 100, better in all 8; noisy ones level. Four clips with a known answer, against its Faster: soft 0.5 dB closer, three dark and noisy ones 0.15 to 0.3 dB further, structure 0.1 to 0.4 lower.
- **Weak spots**: in the noisiest dark clips faces come out slightly smoother than with the older Faster, with a little more flicker. Large areas can still change colour a little (at most 6 of 255 in the two real clips that use it, older Faster 2).
- **Half of the model's time went into evening out the brightness of its layers** (`Even`), more than into the convolutions: 52 of 118 ms a frame at 720p. A small Metal kernel does the same sums (`quick_even`): 72 ms, picture at most 0.25 of 255 different. It checks itself against the plain way when it starts and falls back to it.
- 1080p that stays 1080p no longer becomes a 4K picture first (`own_size`): 269 to 175 ms a frame together with the kernel. Short videos go in about four parts, so saving one overlaps with working on the next.
- Tests: own_net.py (no weights needed), own_export.py (whole exports; skipped without the weights).
- Tried and left out: calming plain places after the network, so that dim video could use it too. Saving the video adds about 0.25 to what the test measures (the real picture itself: 0.74), and even the strongest setting stayed at 0.82.

## 1.52.0 build 71, 28 December: dim video goes through the own network too

Dim video with little noise (`clean_night`), squeezed hard or not, kept the older way in 1.51.0: the network left more specks in plain places than night_detail.py allows. It now has weights of its own, trained five more hours, and two small steps after them. All other video uses the weights of 1.51.0 and comes out the same (five clips of four kinds compared, every frame identical).

- **Weights**: `tools/own/own80_dim.pth`, checked against `DIM_DIGEST` in own.py. Like `own80.pth` NOT in this repository, and nothing downloads them: without the file dim video keeps the older Faster. Trained from own80.pth on REDS (CC BY 4.0) with 700 more practice clips: dim, little noise, squeezed hard, half of them partly out of focus; with an extra price on fine specks where the real picture is plain and on colour over 8 and 32 pixels. They are weaker on soft video (30.6 against 30.8 dB), so they do only the dim kind.
- **melt_steps**: the darkest places of such video are a few brightness steps, stored as flat squares. The network kept them and lifting the light showed green blocks in a black sky (a real clip of a city at night; no score had noticed, looking did). Differences of a step or two over 25 pixels are smoothed where it is nearly black, lamps left out of the sum so that they get no ring, and the last four steps go down softly to black.
- **settle**: the older way combined frames first and flickered less. What stands still now keeps most of the frame before. Faint movers (2 of 255) leave no trail, and light that changes over a larger area comes through, so a slow fade neither lags nor jumps between parts.
- **Speed** against 1.51.0 (exports by themselves): 720p made 1440p 139 to 43 s (3.2x), 1080p security camera 155 to 45 s (3.4x), a one-second 1080p street clip 33 to 20 s.
- **Quality** against the older Faster, three dim clips with a known answer: 0.2 to 0.35 dB further from the real picture, colour of large areas level (4.2, 4.7, 3.4 of 255 off; before 4.2, 4.7, 3.5), flicker 0.57 to 0.61, 0.56 to 0.57, 0.33 to 0.37. Specks 0.79 (limit 0.81, older Faster 0.78); at five more strengths of noise and squeezing within 0.03 of the older Faster.
- **Weak spots**: very faint things in nearly black places (a fence a step or two lighter than the night) come out a little weaker; grass and the like slightly smoother.
- **Clean video still keeps the older way**: also the new weights sharpen what was filmed out of focus (face_good 40.4 to 39.7 dB), and there is no time to save.
- The colour drift reported for 1.51.0 was measured against the app's own best quality. Against real pictures the network is as true as the older way; on black-and-white video it is the truer one.
- Tests: own_net.py (Dim: steps, lamps, black, movers, fades; which weights), night_detail.py (limit unchanged; it accepts the network's own line in the plan).

## 1.53.0 build 72, 29 December: faint things and grass in dim video come back

Weak spots of 1.52.0 in dim video with little noise (`clean_night`): a faint fence at night and low-contrast grass came out weaker than with the older Faster. Same weights; only the steps after the network changed (own.py). All other video is untouched (six clips of other kinds compared with 1.52.0, every frame identical).

- **Cause of the first**: `melt_steps`, which smooths stored squares in black skies, took a fence one to three steps lighter than the night for such squares, and dark grass too. Without it the network was better than the older way in everything but the sky.
- **drawn**: squares have their edges on every eighth row and column of the stored video, real things anywhere. Only where edges lie between those lines, and not far fewer than on them, is something real drawn: there it stays, and slats are smoothed along their length only. `stored_grid` in enhance.py says where the squares begin (black bars cut off), or None after steadying or stretching: then melt_steps works as in 1.52.0. Made-up slats of ten sizes keep 66 to 99% of their contrast (25 to 30% before). Slats lying exactly on those lines can't be told from squares and stay weak.
- **faint_detail**: a lawn's low-contrast texture was taken for noise. Where nothing moves, the average of the five input frames shows it with little noise; 40% of the difference goes back, not in plain places. In moving parts there was nothing to gain (measured), and nothing is added.
- **settle** holds a little more (0.85, was 0.8; "still" up to 2 of 255, was 1.6): the texture that came back flickered. Flicker is now level with 1.52.0 or lower on most clips.
- melt_steps' width follows the enlarging: at twice the size soft squares had stayed in the sky, also in 1.52.0.
- After these steps broken numbers stop the part too (the root of a sum a hair below 0 had blackened half a picture while this was written; only the network's result was checked).
- **Quality**, clips with a known answer, older Faster / 1.52.0 / 1.53.0. The three of 1.52.0: 30.77 / 30.42 / 30.62, 29.62 / 29.41 / 29.57, 31.65 / 31.37 / 31.57 dB. Scenes kept aside until the end, still camera: dim 30.44 / 30.60 / 30.82, very dark 26.14 / 26.14 / 26.80; moving camera: 28.56 / 28.55 / 28.55, 25.13 / 25.22 / 25.45. Faint things in nearly black places, still camera: 35.51 / 34.28 / 35.34 and 29.49 / 28.59 / 29.94. Lawn of a real security camera, faint texture that is right: 92.9 / 84.8 / 90.5 of 100.
- Specks 0.78 (limit 0.81, unchanged; 1.52.0: 0.79).
- **Speed**: 5 to 9% slower than 1.52.0: 720p made 1440p 44 to 48 s, 1080p security camera 46 to 49 s, short 1080p street 20 to 21 s. Still about 3 times as fast as 1.51.0.
- **Still weaker than the older Faster**: faint things in dim video with a moving camera (33.4 against 33.8 dB), and the very faintest slats where the video itself holds only squares.
- Not changed, found on the way: dark video squeezed so hard that it isn't `clean_night` goes through the network without melt_steps, and a made-up night sky showed squares there which the older Faster didn't have.
- Tests: own_net.py (Dim: fence, squares, enlarged, texture, noise, lamp, where squares begin; Part: broken numbers after the network, dim video at both sizes).

## 1.53.1 build 73, 29 December: no more squares in the night sky of hard-squeezed video

Found while making 1.53.0, on a made-up night sky; then checked on nine real night clips, each squeezed hard in four ways. It showed in one of them, clearly: a city at night with a nearly black sky, squares of green steps where the older Faster was smooth. There since 1.51.0.

- **Cause**: dark video whose block score is 2.2 or more isn't `clean_night`, so it went through the network as any squeezed video, without `melt_steps`. The network keeps the flat squares such a sky is stored as, and brightening shows them.
- **Fix**: `black_squares` in enhance.py (middle light below 0.30 and block score from 2.2) sets `plan["squares"]`; own.py then runs `settle` and `melt_steps`, both in the nearly black places only. Same weights: the dim ones melted no better here and kept less grass. Everything lighter comes out of the network's result to the bit.
- **Results**, older Faster / 1.53.0 / 1.53.1. Squares in the real clip's dark places, worst spot (of 255): 0.92 / 1.91 / 1.46, 0.95 / 1.94 / 1.60, 1.00 / 1.35 / 1.15; most of what is left is the real fence. Made-up skies, plain sky only: 0.71 / 2.93 / 0.87. Flicker in the dark: 0.231 / 0.249 / 0.187, 0.167 / 0.184 / 0.153, 0.114 / 0.150 / 0.117. Without `settle` it had gone up by a fifth. Known-answer scenes: 25.45 / 25.52 / 25.44 dB, texture that is right 25.5 / 32.2 / 32.3 of 100.
- **All other video is untouched**: 33 other hard-squeezed exports (dim, small, lighter, HEVC) and 13 clips with a moving camera came out identical to 1.53.0 in every frame.
- **Speed**, only for this kind of video: 80 to 84 s for 7 seconds at 1080p (the older Faster about 115).
- **Still weak**: fences and leaves one step lighter than such a sky come out soft and a little lumpy: the video itself holds only squares there. Street lights are a little more colourful than with the older Faster (also in 1.53.0).
- Tests: own_net.py (squares melt, lighter places to the bit, no flicker, which video), own_export.py (NightSky: a whole export; steps of 12 with 1.53.0, 3 now).

## 1.54.0 build 74, 30 December: dim video keeps more fine texture

Only the weights for dim video with little noise (`clean_night`) are new: `tools/own/own80_dim.pth`, `DIM_DIGEST` in own.py. Same network, same steps after it, same speed. All other video uses `own80.pth` as before.

- **Why**: 1.53.1 wiped fine regular texture (knitted cloth, leather, ground) smooth in dim video. Its practice clips were bright ones made dark; the network had never seen what a real camera does in the dark.
- **Training**: on from the old dim weights for 90,350 steps, a third of them on 591 pieces of BVI-RLV (University of Bristol, CC BY 4.0): real low light with a bright partner of the same scene. The partners differ in hue as well as light, so they get the dark picture's hues first; without that the network would learn colour drift. Pieces where the two are shifted or nearly black are left out. Eight kinds of scene were held back for judging.
- **Real low light, held-back scenes, whole exports** (ten clips), 1.53.1 / 1.54.0: 31.96 / 33.03 dB, structure 84.4 / 87.2, texture that is right 75.2 / 78.6 of 100. Seven of the ten count as `clean_night`: six came closer (0.2 to 3.1 dB), one is level. The other three are squeezed into blocks (`black_squares`), so they keep `own80.pth` and come out as before. With the new weights they would score 0.05, 0.9 and 1.6 dB higher; not done, as the squares in night skies would have to be judged again.
- **Nine real night clips**: hardly any difference, also where the two differ most. The ground in the security camera clip keeps more texture; some edges are a touch softer.
- **Level**: dim clips with a known answer (within 0.1 dB; faint things with a still camera 0.2 further off), older held-back scenes, stored squares, specks 0.79 (limit 0.81), no garbage in 320 frames. Colour over large areas level, one street clip a little further off (largest difference 10.6 to 12.4 of 255).
- **Soft video would get worse** with these weights (30.8 to 29.1 dB on one clip), so they must stay away from everything but `clean_night`.
- **Untouched**: 68 whole exports compared with 1.53.1 (test clips, real night clips, the same squeezed hard, real low light). The 30 that aren't `clean_night` came out identical in every frame.
- The weights are NOT in this repository and nothing downloads them, as before. With the weights of 1.52.0 to 1.53.1 in place the digest doesn't match, and dim video goes the older Faster way.
- Tried just before and left out: training on more varied film and faces (VCD2, StEM2). Not clearly better, and worse on soft video.

## 1.55.0 build 75, 30 December: soft video gets weights of its own

New: a third set of weights for Faster's own network, `tools/own/own80_soft.pth` (`SOFT_WEIGHTS`, `SOFT_DIGEST` in own.py), used only for soft video: `plan["soft"]`, set in `new_plan` where the network takes the place of `unblur`. Same network, same steps, same speed. Dim video keeps `own80_dim.pth` (also when it is soft), all other video `own80.pth`. Without the new file soft video goes through `own80.pth`, as in 1.54.0.

- **Training**: on from `own80.pth` for 90,200 steps, mostly on 1000 pieces of the REDS scenes made soft: lens blur, out of focus, a small picture enlarged, then squeezed. Motion blur is never undone (that had bent edges before), and places that were filmed out of focus or streaked are in the goal, so they stay.
- **34 soft clips with a known answer, never trained on, whole exports**, 1.54.0 / 1.55.0: 28.59 / 29.13 dB, structure 81.8 / 83.0, fine detail that is right 52.5 / 57.0 of 100. Closer in 29 of 34. 360p +0.7, 720p +0.55, 1080p +0.4 dB. Easy to see with strong blur, slight otherwise. 32 soft pieces with faces: +0.6 dB, closer in 26.
- **Really soft footage** (film shots at three sizes, a night market, signs): hardly any difference to the eye. There was almost no naturally soft 720p or 1080p footage to judge with.
- **Worse in one**: the older clip with a soft face, 30.83 to 30.22 dB. It looks about level.
- **Level or better**: edges moved 0.60 to 0.50 pixels, real motion blur left alone, no garbage in 320 frames.
- **Untouched**: 68 whole exports compared with 1.54.0. The 60 that aren't soft came out identical in every frame.
- The weights are NOT in this repository and nothing downloads them, as before.
- Tests: `own_net.py` (who gets which weights, with the file missing or changed) and `own_export.py` (whole exports).

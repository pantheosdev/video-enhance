# Video enhancer implementation list

## Preview comparison completed with substitute footage on 16 December 2026

The original personal video is unavailable. The user approved substitute footage. A six-second Paris excerpt starting at 6 s was resized and centre-cropped from a 352×288 recording to 400×394 at 15 fps. Both runs used light cleanup, automatic shadows, face repair off and 25 fps output. All 150 frames decoded in each export.

| Output | Model | Processing | Upscaling alone | Size |
|---|---|---|---|---|
| 730×720 | Real-ESRGAN 2× | 48.90 s | 20 s | 1.54 MB |
| 1096×1080 | Real-ESRGAN 4× | 111.75 s | 76 s | 3.23 MB |

At equal display size, 1080p gave crisper hairlines, shirt patterns and book edges. Small lettering remained unclear and fingers in motion were still blurred. In pixels below 60/255 grayscale in the resized 720p image, average absolute difference was 2.51 levels and mean signed change was −0.09. This measures differences, not fidelity. Prefer 720p for routine viewing of similar clips. Consider 1080p for large displays or close crops. No personal footage was used. The local previews/paris/detail.png shows 720p on the left and 1080p on the right at 0.48, 1.60, 2.72 and 4.52 seconds.

## Completed format pass in 2.5.5

- Fixed files with multiple video tracks. Source measurements, duplicate-frame detection and export now use the same picture stream. Previews respect that stream's end when its duration is available.
- Verified 4K 10-bit HEVC input in evidence mode, including a preview near the end of a test clip. The output retained 3840×2160 and is 8-bit H.264. This was a short compatibility test.
- Verified DVD-style MPEG-2 inputs. The 4:3 NTSC clip deinterlaced to 60 progressive frames at 29.97 fps. The 16:9 PAL clip with AC-3 sound produced 120 progressive frames at 50 fps, sized 1280×720 with square pixels.
- Verified a heavily compressed 320×240 H.264 fixture with GPU cleanup and 2× upscaling. All 60 output frames decoded. These are generated fixtures, so this pass does not establish quality on every camera or disc.

## Completed stability pass on 16 December 2026

- The installed 2.5.5 patch checks the prepared video and new tracking checkpoints with SHA-256. Kept the version key unchanged so older interrupted jobs can resume. Older jobs rebuild the prepared file once and check older tracking files for presence only.
- Tested 180 seconds of repeated Paris footage at 4 fps with a 48 kHz test tone. Used 384×288 input, 2× Lanczos, AI face repair on MPS, AI cleanup off, original frame rate and copied sound. This isolates face repair and resume. It does not measure AI upscaling or feature-length jobs.
- Interrupted part 8 of 18 with SIGINT. No final output appeared. Restarted under the patch and verified reuse of all seven completed parts. Processing took 6m 55s combined versus 6m 53s uninterrupted. SHA-256 matched for all 720 decoded frames and for decoded PCM sound.
- Sampled process group RSS about twice per second. Peak across tests of the three-minute clip was 1,247 MiB. Uninterrupted median per part stayed at 989–996 MiB for parts 4–18. RSS may count shared pages multiple times and does not measure all GPU allocations.
- Damaged tracking data in part 2 of a separate five-part job. Only that part rebuilt and the decoded pictures matched. Passed 15 export, five tracking and one face worker tests.

## Completed AI speed pass on 16 December 2026

- Reuse the SCUNet and Real-ESRGAN models in one process per job for sources up to 414,720 pixels (720×576). Larger inputs and RealBasicVSR retain separate processes to limit memory. The single-run upscaler now wakes on completion. SCUNet reuses its fixed relative position bias during inference.
- MacBook MPS comparisons used 384×288 input at 5 fps, light AI cleanup, original frame rate and the default detail protection. SHA-256 of the complete decoded picture stream matched the previous build in all three cases. Timings include startup and export checks.

| Footage and part length | Total before → after | Cleanup | Upscale |
|---|---|---|---|
| Dark noisy Paris, 2×, 6 s in 2 s parts | 24 → 15 s | 7.1 → 5.1 s | 12 → 4.8 s |
| Daylight Paris, 4×, 6 s in 2 s parts | 38 → 29 s | 6.6 → 4.7 s | 25 → 19 s |
| Repeated dark Paris, 2×, about 20 s in default 10 s parts | 44 → 37 s | 18 → 15 s | 19 → 15 s |

- The first updated default-length test reported 233 s with 200 s attributed to other work. Cause unknown. Repeat measured 37.2 s independently. Both matched the original decoded output. These are individual timings, and startup savings shrink in proportion as frames per part increase.
- Rejected a channels-last experiment because it was slower on this Mac and changed model output. The installed models, precision and detail settings are unchanged.

## Final checks on 16 December 2026

All 35 discovered tests passed. See HANDOVER.md for the local installation, tests, limitations and release status.

## Mac interface completed on 16 December 2026

Installed the locally signed Video Enhance.app in ~/Applications. The SwiftUI and AppKit front end uses the installed engine. Automated launch tests confirmed a visible window, a 15-frame AI preview, refusal to replace an existing output, stop without publication and a resumed 90-frame full export matching the previous test by decoded SHA-256. Tests used the substitute Paris clip. Manual mouse interaction and all combinations of settings were not tested. See mac/README.md.

## Combined verification on 16 December 2026

- Passed mac/check-controls.sh for output paths, progress and 12 combinations of preview/full export, evidence mode and audio. These are controller tests. Dragging, clicking and playback are still unverified manually.
- Tested four seconds of substitute footage with a test tone on the Mac GPU. Two parts included light SCUNet cleanup, automatic shadow lift, 2× Real-ESRGAN, face repair and interpolation from 5 to 25 fps. The 730×720 output decoded all 100 frames. The report showed audio boundary differences under one millisecond.
- Interrupted a second run during part 2. It left no final file. The restart reused part 1. SHA-256 matched the uninterrupted run for decoded video and audio independently.

## Optional future work

- Publishing requires a separate request.

## Player verification on 16 December 2026

An isolated SwiftUI workspace loaded both local Paris previews into the embedded AVKit player. With sound muted, playback advanced about two seconds for each resolution after programmatic player selection. Synthetic button events did not reliably switch the player in the test harness. Physical clicks and dragging remain unverified. No app change was made.

## Completed Mac controls and HD verification, 16 December 2026

Version 1.1 supersedes the earlier player test limitations. Both simulated AppKit drops and the actual buttons passed, including verified playback after switching. The 200-second 1080p stress export completed with continuous video and audio timestamps. See mac/VERIFICATION.md for results and limitations.

## Completed HD speed and app recovery pass, 16 December 2026

The same 200-second export took 54m 18s, down from 56m 28s. The entire MP4 matched byte for byte. Changes include exact overlap reuse, overlapping CPU work with inference and deferring a safe crop until encoding. App 1.2 adds Estimate, Unfinished jobs, playhead selection and timeline alignment. The installed Python suite passed 42 tests. See mac/VERIFICATION.md for memory costs and test details.

## Version 1.3 installed, 16 December 2026

The app adds Advanced settings, stage progress and older saved job support. The engine streams face references, retries failed predictions from untouched frames, preserves high frame rates, handles audio priming and padding and checks matching frames in its quality report. The installed suite passed 56 tests. See mac/VERIFICATION.md for the app and comparison checks.

## Completed Real-ESRGAN acceleration, 16 December 2026

Installed and tested per-block channel reuse in esr_arch.py for Apple GPU single-image FP16 inference. All 59 Python tests passed. The 200-second all-feature run took 51m 37s, compared with 53m 52s immediately before this change. The complete file matched exactly. See mac/VERIFICATION.md for scope and measurements.

## SCUNet acceleration installed, 16 December 2026

The 200-second run now takes 48m 06s on the reference MacBook. Noise removal took 13m 41s, down from 18m 07s. Complete MP4 equality and all 62 tests passed. See mac/VERIFICATION.md for the memory trade-off.

## Face repair acceleration installed, 16 December 2026

Face repair took 10m 16s, down from 11m 02s in the full export. The 80-frame isolated comparison was 4.0% faster with identical images and track data. All 63 tests passed. See mac/VERIFICATION.md for timing variability and memory measurements.

## Version 1.4 installed, 16 December 2026

- Updated the native player workspace, comparison indicators, settings labels and progress display. The prior app is backed up locally.
- Installed optional Metal operations for Real-ESRGAN and SCUNet. Total time fell from 45m 53s to 44m 37s on the same 200-second test with byte-identical output.
- Updated time estimates and added resume timing based on completed frames. Added a repeatable local HD benchmark. See mac/VERIFICATION.md for test coverage and limitations.

The 1.4 interpolation follow-up avoids intermediate cropping for eligible multi-scene parts. Both HD and fractional-rate test clips matched exactly. The final installed suite passed all 72 tests.

## 1.5 preview and workflow update

Installed parallel sample reads, lower GPU model residency, a Metal window copy, the comparison viewer and named presets. The three preview files matched their 1.4 references byte for byte. See mac/VERIFICATION.md for timings and scope.

## 1.5.1 preview comparison

Implemented a direct comparison between two previews of the same interval, safe name selection and protection for unfinished jobs. Corrected fractional-rate stepping. Verified with the 1,800-frame test fixture and controller tests.

## December 17, 2026 follow-up

- Verified a 1,800-frame, 29.97 fps motion test with simulated low light, film noise and a forced restart. The two runs had identical video, tracking data and output decisions. See mac/VERIFICATION.md for measured differences.
- Corrected a 40 ms audio timestamp jump in normalized sound. Checked all video timestamps and decoded audio samples in both reassembled movies. Lighting and colour warnings now point to the relevant time in the result.
- Installed a guarded GPU conversion from model outputs to frame bytes. The three tested previews remained identical. All 80 tests passed.

- The HD benchmark after the GPU and sound changes took 42m 18s, 5.2% less time than the 1.4 run. The MP4 was identical. Combining three analysis views in one seek subsequently reduced preview setup time. See mac/VERIFICATION.md for results and limitations.

## 1.5.2 installed, December 17, 2026

- Review jumps to timed brightness, colour and still-picture warnings in the actual result and preserves preview alignment. Warnings without times stay readable. Estimates and stopped attempts leave the previous result's warnings intact.
- The fitted Apple GPU path prepares the next eligible upscaler input in parallel. Four warmed trials per path showed a 1.14% improvement on 24 moving frames. This uses one extra frame of memory while active.
- All 84 tests passed. On the 200-second HD reference, 41m 51s with the same MP4. On the 99-frame low-light preview, 270.39 seconds versus 261.91 seconds previously with the same MP4. See mac/VERIFICATION.md for limitations.

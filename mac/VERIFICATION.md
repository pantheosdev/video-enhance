# Mac app and HD tests, 16 December 2026

The locally signed app in ~/Applications passed an installed 25-frame preview. Reopen it if the older version is still running. The previous app was preserved in /private/tmp/enh-hd-5c7b901e/previous.app during installation.

## Interface

The old drop handler took only the first URL and could load folders. The new AppKit destinations check for a single readable movie and block changes during export. Both the empty hosting view and populated AVKit player passed simulated drag entry, update, preparation and drop. Folders and multiple files were rejected. The prior synthetic clicks were inconclusive. Native Original and Result buttons now explicitly pause the old player and switch movies. NSButton.performClick selected the expected URL each time and both movies played. This was an in-process test using an isolated window, not a physical Finder drag. Sandbox extension messages from the private test pasteboard did not prevent local playback.

Run bash mac/check-player.sh with two movie paths, or use the two installed Paris previews. The 12 controller combinations passed with bash mac/check-controls.sh. All 36 Python regression tests passed. Fixed the singular time estimate displayed as "1 hours".

## Sustained export

The local previews/hd folder contains the video, summary, four sample frames and process group RSS samples (Unix seconds and KiB). The output uses real two-person Paris footage, repeated and enlarged from 352×288 to pillarboxed 1280×720 at 4 fps, with darker sections and a test tone. This measures processing stability. It does not establish quality on native HD films or natural speech sync.

The 200-second run used 20 ten-second parts, stabilization, full SCUNet, Real-ESRGAN 2× with detail protection, face repair, 24 fps interpolation and audio leveling. Automatic shadows were enabled but no extra lift was selected. Alternative upscalers are mutually exclusive. All 20 cleanup and upscale parts reported MPS. No fallback or processing failure appeared. Face repair ran on all 800 source frames. One small face was skipped. Elapsed time was 56m 28s. Peak combined sampled RSS was 2,751 MiB, approximately 2.69 GiB. Four-second sampling may miss peaks and excludes some GPU memory.

The 137.4 MB 1920×1080 export decoded all 4,800 frames with the exact 3,750-tick spacing at 90 kHz, including all 19 joins. All 9,375 audio blocks were continuous, covering exactly 9,600,000 samples at 48 kHz. Both streams start at zero and last 200 seconds. Four sampled frames showed the expected people, framing and lighting changes.

## Faster export on the same 200-second source

Using the same settings on the same Mac, the optimized run took 54m 18s (130 seconds or 3.8% saved). The complete MP4 matched byte for byte. SHA-256 was 0bef817e3674189ced7c14cc79cb18b4d40b0e9221f8a92d2bb27e83268cbdfe. Decoded video and audio hashes and packet timing matched independently. The short four-second comparison took 82.22 s before and 75.72 s after. These are individual timings and the improvement may vary.

| Stage | Earlier | Optimized |
|---|---:|---:|
| Cleanup | 18m 33s | 18m 03s |
| Upscaling | 16m 59s | 16m 05s |
| Faces | 10m 41s | 10m 57s |
| Interpolation | 7m 43s | 6m 38s |
| Encoding | 1m 33s | 1m 35s |
| Other | 59s | 1m 00s |

All 20 parts used GPU cleanup and upscaling. Reusing the exact overlap eliminated 38 duplicate frame operations. Peak sampled process group RSS rose from 2.69 to 3.31 GiB. The larger persistent worker is limited to suitable input dimensions and Mac memory. See previews/hd/optimized.summary.txt and optimized-memory.csv locally. The original MP4 doubles as the optimized sample.

## App 1.2 and recovery

Rebuilt and locally signed the app. The player and controller tests passed, including history and timeline checks. The installed bundle completed a separate 15-frame preview. Estimate left the existing result intact. A stop followed by resume in a separate process restored settings from isolated history and removed the entry after success. All 90 decoded frames matched the earlier uninterrupted export. The Python regression suite passed 42 tests including six HD and batch cases.

## Recovery safeguards and motion accuracy

The installed engine now verifies the source hash on resume for new jobs and checks for replacement or disconnection during exports. Three tests caught failures in the previous build and passed after the change. The full regression suite passed 50 tests.

A moving circle advancing 20 pixels per source frame exposed drift when RIFE rounded its count for each scene. Sampling on the global timeline with repeated edges reduced worst measured error from 18.01 pixels to 0.35 pixels on the 25-to-30 fps cut test. On 24-to-30 with overlap, it fell from 3.19 to 0.07 pixels. These corrections intentionally change interpolated pictures. Scene boundaries, output counts and dropped slots are also covered by deterministic tests.

For isolated drops, ordinary intervals now use the target frame rate and the more expensive fine sampling is limited to gaps. The following tests used Lanczos with cleanup, faces and color adjustments off to isolate interpolation. Concurrent HD processing can influence timings. Savings do not apply to footage with no dropped frames.

| Footage and target | Before | After | Comparison |
|---|---:|---:|---|
| 8 s chart, one drop, 24 fps kept | 7.87 s | 5.37 s | Same decoded video and audio, square pixels now marked explicitly |
| Same chart, 24 to 30 fps | 38.40 s | 14.35 s | Identical MP4 |
| 6 s Paris, dark section, four dropped slots, 25 to 30 fps | 30.67 s | 14.23 s | Identical MP4 |
| Same Paris test, 24 to 30 fps | 25.92 s | 13.74 s | Identical MP4 |

## Installed app 1.3 build 4, 16 December 2026

The app in ~/Applications and the locally built copy both passed strict signature verification. The previous app and changed sources are backed up in saved-work/2026-12-16/pre-1.3 in the installation. A running 1.2 instance needs to be reopened to load the new interface.

- The installed Python suite passed 56 tests in 82.5 seconds. Tests include source replacement, interrupted exports, 4K HEVC input, interlaced inputs, colour, frame timing and audio. The 240 fps, 119.88 fps and 29.5 fps charts retained the expected frame sequence across parts. Audio tests checked compressed packets and decoded samples for compatible AAC and AC-3 recordings.
- The controller passed 15 option combinations, including older settings without an Advanced field. An isolated AppKit window passed 26 checks covering simulated drops, the Original and Result buttons, playhead alignment, mute, playback and Advanced sheet presentation, cancellation, application and blocking during exports.
- The installed app decoded all 15 preview frames. Estimate and an output collision left the prior video and report intact. A stopped job restored from isolated history in a second launch. The resumed 90-frame full export matched an uninterrupted export byte for byte.
- A saved custom job used 65% AI detail, 90% face fidelity, 15% sharpening, grain 2, automatic colour changes disabled, forced 4× AI, 4-second parts and CRF 14. The app's 25-frame MP4 matched the command-line export byte for byte.
- Paired two-second GPU tests compared the changed face pipeline with the previous one using identical frame-rate and audio fixes on both sides. The 4× pair took 56.79 and 56.22 seconds, the Lanczos pair took 19.29 and 18.68 seconds, and the face-free 2× pair took 19.42 and 18.89 seconds. Each pair produced byte-identical MP4s. The timing differences are small and individual runs can vary.

### 200-second all-feature retest on the installed build

The installed launcher took 53m 52s, compared with 54m 18s on the prior optimized version. This is a 26-second difference on one run. The complete MP4 was byte-identical to the original 56m 28s baseline. Verified all 4,800 frames, all 9,375 audio blocks covering 9,600,000 samples, and every timestamp. Both streams ran exactly 200 seconds. The tool reused 38 overlap frames. Peak combined process RSS was 3,385 MiB at four-second intervals. See previews/hd/1.3 locally for the summary, measurements and verification logs. The source is the same repeated and enlarged 4 fps Paris substitute described above.

### Faster Real-ESRGAN on Apple Silicon

The 1.3 engine now fills a per-block feature buffer during single-image, half-precision Mac GPU inference. It avoids rebuilding each earlier group of channels for the next convolution. Other devices, training, multi-image batches and full-precision retries retain the previous path. This change does not alter the models, weights, resolution, tile overlap or output settings.

All seven 2× and 4× comparisons with the actual models passed exact tensor checks, including dark and noisy images, odd dimensions and tiled inference. The 4× two-second export matched its reference MP4 exactly. The installed Python suite passed 59 tests, including the Mac GPU network comparison.

| Metric on the same 200-second test | 1.3 before | 1.3 with buffer |
|---|---:|---:|
| Upscaling | 16m 05s | 13m 44s |
| Whole export | 53m 52s | 51m 37s |
| Peak sampled process RSS | 3,385 MiB | 3,156 MiB |

The 135-second saving is 4.2% of total time. Upscaling alone took 14.6% less time. Compared with the earlier 56m 28s run, the cumulative change is 4m 51s, or 8.6%. These are single runs on a 4 fps source and actual savings vary. The original, version 1.3 and final MP4 files matched byte for byte. All 4,800 decoded frames, 9,600,000 audio samples and timestamps passed verification again. Local records are in previews/hd/1.3/buffered. The identical video is previews/hd/hd.mp4.

### SCUNet noise removal on the installed MacBook, 16 December 2026

The Apple GPU path reuses temporary attention scores and projection buffers during single-frame half-precision inference. The weights, precision, frame count, strength and tile settings are unchanged. Training, batches, CPU and full-precision retries retain their original computation.

Real model output matched exactly at six sizes from 256×256 to 1920×1080 with ordinary, dark noisy and random input. Both Light and Full cleanup produced byte-identical MP4s for the six-second dark Paris excerpt with automatic night lift. The installed test suite passed 62 tests in 75.3 seconds.

| Same 200-second source and full AI settings | Before | After |
|---|---:|---:|
| Noise removal | 18m 07s | 13m 41s |
| Total | 51m 37s | 48m 06s |
| Peak sampled process RSS | 3,156 MiB | 3,276 MiB |

Cleanup time fell 24.5% and total time fell 6.8%. The rest of the pipeline took 55 seconds longer in this run. These are individual measurements on enlarged 4 fps footage with two people. Peak RSS samples taken every four seconds exclude some GPU memory. The full MP4 matched the previous run byte for byte. Verification covered all 4,800 frames, 9,600,000 audio samples and timestamps. Local records are in previews/hd/1.3/denoise.

## Face repair on the MacBook, 16 December 2026

The installed 1.3 engine checks grayscale once when loading eligible frames for repair. Detection uses the same BGR data. On Metal the bundled ParseNet computes its segmentation mask without reconstructing the unused RGB image. Model precision, track decisions, alignment and blending are unchanged.

| Measurement | Previous | Updated |
| --- | ---: | ---: |
| Two faces, 80 HD frames | 67.18 s | 64.47 s |
| Face repair during full export | 11m 02s | 10m 16s |
| Total export | 48m 06s | 45m 53s |
| Peak sampled process RSS | 3,276 MiB | 3,454 MiB |

The isolated test matched every PNG, tracking state and counts for 160 repairs. Dark and monochrome six-second comparisons each matched byte for byte. All 63 regression tests passed. The 200-second Paris substitute (enlarged 720p at 4 fps to 1080p at 24 fps, all AI stages enabled) matched the reference MP4 byte for byte. Decoded stream hashes and timing passed for 4,800 frames and 9,600,000 audio samples. See previews/hd/1.3/faces in the installation.

Face time fell 6.9% in this run. Other stages also varied, so the full 133-second difference should not be attributed to this patch. Four-second RSS sampling excludes some GPU memory. Results depend on the footage and machine load.

## Version 1.4 on the MacBook, 16 December 2026

The interface shows the selected movie, separates output settings from picture enhancements and displays overall and current stage progress together. Light and dark layouts were rendered in a private window at 1060×720 and 940×680. All 15 GUI argument combinations, recovery and progress checks passed. The AppKit test used a private pasteboard and simulated drags. It verified both selection indicators, aligned playback, mute, playhead positioning, drop protection and Advanced controls. The installed Estimate command opened a test window with separate history and produced no movie.

A copy of the checkpoint after 12 of 20 parts projected 17m 24s of frame processing left. The existing running estimate at that point was 17m 26s. A four-part CPU fixture with a gap and a damaged saved part reproduced the uninterrupted MP4 exactly. Remaining time assumes later saved parts will verify. Final assembly, audio and export checks follow frame processing.

### Repeating the HD benchmark

Use the installation directory and its virtual environment. The local public test fixture is previews/hd/test.mp4. The benchmark script checks its hash before starting, runs the installed enhance-video command, records the log and process group RSS every four seconds, and compares the result with the recorded reference. Choose a fresh directory for each render. The second command checks an existing run without rendering.

```sh
venv/bin/python tests/hd_benchmark.py /private/tmp/video-enhance-hd-trial
venv/bin/python tests/hd_benchmark.py --verify /private/tmp/video-enhance-hd-trial
```

These checks target this exact 200-second fixture, encoder build and time base. A change in FFmpeg can affect container bytes even when decoded pixels and audio match. The verification mode passed the previous full export. A shifted test timestamp and an incorrect input file were rejected.

### Final results

| 200-second test | Previous face update | 1.4 engine |
|---|---:|---:|
| SCUNet cleanup | 12m 47s | 12m 04s |
| Real-ESRGAN upscaling | 13m 36s | 12m 43s |
| Face repair | 10m 16s | 10m 28s |
| Motion interpolation | 6m 44s | 6m 49s |
| Encoding and other | 2m 30s | 2m 33s |
| Total | 45m 53s | 44m 37s |
| Peak sampled process RSS | 3,454 MiB | 3,441 MiB |

The two target stages saved 96 seconds combined. The overall reduction was 76 seconds (2.8%). Other stages varied and the Mac was also used for light interface testing. These are individual runs. Sampled RSS excludes some GPU memory. The previous estimate for two faces was an hour. The new estimate was 45 minutes. The source has four frames per second and was enlarged from the Paris sample. The reference MP4, decoded stream hashes, 4,800 video timestamps and 9,600,000 audio samples all matched. There were 38 verified overlap reuses.

Both optional Metal paths passed their numerical probes. The 2× and 4× upscalers matched seven size and scale cases, and the cleanup model matched six resolutions including 1080p. The inputs included ordinary, dark noisy and random images. Light and Full dark-scene exports matched byte for byte. A separate 120-frame 29.97 fps excerpt, dimmed in the second half, took 32 seconds before and 31 seconds after for full cleanup and 2× upscaling. The files matched exactly. That short comparison is subject to timing noise.

All 71 installed Python tests passed. The 1.4 app exported a one-second preview and verified all 30 frames. Private AppKit checks passed 28 assertions, including simulated drag events and actual comparison button actions. The test log included sandbox extension warnings during the simulated drops. Playback and selection checks passed. Physical Finder interaction was not tested. Local logs and the opening screen are under previews/hd/1.4.

### Scene-cut interpolation follow-up

For a continuous HD shot the RIFE process took 6.00 s of 6.17 s. This measurement includes its own internal image handling. The wrapper spent 0.17 s padding the frames. In a separate 66-output-frame test with two cuts, moving the final crop into encoding saved a temporary round trip through PNG. Interpolation averaged 7.59 s before and 6.58 s after in reversed-order pairs. The cropped RGB hashes matched.

The new path requires every scene to have at least two input pictures including any final lookahead. Single-frame scenes, missing slots and already aligned dimensions keep the prior handling. The same model, scene boundaries and sampling times are used.

Four-second exports with two artificial cuts and audio matched their old MP4s byte for byte. The 1080p case (4 to 24 fps) took 10.42 s for interpolation before and 8.53 s after. The 720p case (25 to 30 fps) took 7.83 s before and 6.94 s after. The installed command repeated the HD result and all 72 tests passed. No part of the 200-second fixture contained internal cuts, so the follow-up was tested on these separate clips. Logs are under previews/hd/1.4/motion.

## Version 1.5 · MacBook preview, GPU and interface tests

Three independent sample seeks can run together. The timestamps, order, source-wide analysis and export verification stay the same. Missed sample positions get a serial retry. Sources above 1080p retain sequential sampling. Metal reorders and shifts SCUNet windows in a single copy. A runtime comparison checks both directions before use. A file-backed CPU copy holds full-precision weights until the GPU needs to retry. CPU and full-precision paths remain available.

| Preview test | 1.4 | 1.5 |
|---|---:|---:|
| 1 second, plain resize path, no AI cleanup | 5.70 s | 4.22 s |
| 4 seconds, dark, 4× model and full cleanup | 16.43 s | 14.59 s |
| 2 seconds, 720p to 1080p, all AI stages | 37.21 s | 34.31 s |

All three MP4s matched byte for byte. Timings include planning and verification and are individual runs, excluding Python interpreter startup. The 2-second sample uses a 4 fps input. The tests use public substitute footage. Six size cases from 256×256 to 1920×1080 matched SCUNet predictions exactly for ordinary, dark noisy and random inputs. The measured reduction in model time ranged from 3.5% to 5.7%.

With three small frames and the two networks loaded, live PyTorch MPS allocations after clearing the working cache fell from 200.08 MiB to 67.73 MiB. This excludes CPU allocations, mapped pages and GPU working storage. A forced nonfinite result triggered full precision in both networks. The retry and the next inference matched prior output. After a retry the full model can remain on the GPU. All 75 tests passed.

The comparison reader passed checks at 5, 25 and 29.97 fps and with an interpolated 24 fps result from a 4 fps source. Tested time offsets, frame stepping, missing files, zoom layout and first and last frames. The private AppKit test exercised both new sheets. The controller checks covered preset recall, damaged storage, duplicate names, active jobs, destination preservation and 15 option combinations. Real pointer drags on the split have not been tested. The installed estimate created no movie. Local logs are in previews/hd/1.5.

### Version 1.5.1, build 7

A 60.06-second 30000/1001 fps sample exposed a frame-stepping defect in 1.5. Forward from frame 600, 900 or 1798 could return the same image. Using the video track's frame duration and stepping by integer index passed all six probes through frame 1799. The comparison tests now step backward from the last frame and forward again. All four frame rate cases passed, including the two-preview path. AppKit checked the comparison sheet, differing time ranges and clearing the pair on loading a new input. The controller skipped an existing movie, report, dangling link and unfinished job when picking an unused path. Build 7 was locally signed, installed and checked in estimate mode with isolated history. Version 1.5 is backed up locally under saved-work/2026-12-16/pre-151.

### December 17 HD verification

The installed 1.5.1 preview created an independently decoded 960×720 file with 5 frames in one second. The 200-second HD reference (4 fps input and 24 fps result) matched all 4,800 frames, 9,600,000 audio samples, timestamps and complete MP4 bytes. The full export took 44m 39s versus 44m 37s on 1.4. This result shows no overall speed gain for that workload. Peak sampled process group RSS fell from 3,440.7 to 2,992.5 MiB (13%). This is the four-second sample maximum across processes, not a measurement of peak physical or GPU memory. Cleanup took 12m 01s, upscaling 12m 45s, faces 10m 38s, motion 6m 48s, encoding 1m 37s and other work 51s. The prior result's respective times were 12m 04s, 12m 43s, 10m 28s, 6m 49s, 1m 38s and 55s. The timing includes setup and export verification. The logs and report are in previews/hd/1.5, and the reference MP4 remains at previews/hd/hd.mp4.

### Audio continuity and timestamped review notes

The 60.06-second 29.97 fps stress export exposed a 1,920-sample (40 ms) jump during the final three seconds of the FFmpeg loudness filter. AAC playback contained 2,880,960 decoded samples with nominal track length 2,882,880. The fix timestamps the already synchronized, filtered audio by sample count before AAC encoding. Intentional input offsets and copied tracks retain their existing handling. Reassembling all 16 saved parts gave a matching encoded video stream, all 1,800 video timestamps and 2,882,880 continuous 48 kHz samples. The new report detects the gap in the old file by comparing decoded samples per channel to track duration. This check can miss gaps offset by overlaps elsewhere.

The stress report's large brightness change was in the deliberately darkened second portion. The check now identifies the affected time in the output, distinguishes luminance from channel imbalance and notes when shadow lifting was active. The 51.02-second sample was 57 levels brighter on average. The warning remains visible so the user can review the result. Both new regression tests failed before the patch and passed after it, including a two-channel synthetic gap.

### Mixed-light motion and restart test

Used a derived 60.06-second Paris clip at 30000/1001 fps with 1,800 source frames and a 48 kHz test tone. The final 24.5 seconds repeat a moving section with a new crop, artificial dimming and grain. The result is 1920×1080 at the same frame rate, with full cleanup, stabilization, Real-ESRGAN 2×, automatic shadows and face repair. This test does not evaluate speech intelligibility or a naturally dark camera recording.

| Stage | 1.4 | 1.5.1 before the audio and pixel conversion patches |
|---|---:|---:|
| Cleanup | 25m 59.6s | 24m 39.7s |
| Upscaling | 27m 27.0s | 27m 19.8s |
| Faces | 22m 07.2s | 22m 11.2s |
| Total wall time | 77m 25.9s | 76m 04.6s |
| Sampled process RSS peak | 3290.4 MiB | 3294.2 MiB |

The second job was interrupted after three complete parts. It reused all three and completed all 16. Every part and tracking file, the decision records and the complete MP4 matched the uninterrupted reference. The interrupted run took 1.75% less wall time, with 5.1% less time in cleanup. This is one pair of trials and both original files have the same audio defect. We independently reassembled the 16 verified video parts from each run with the corrected audio pipeline. Both MP4s then matched SHA-256 f881fc716ec72ac35a100bba1cee445177630e878712113d900a7a84758ef718. The video bitstream is unchanged. Local input, corrected movie, report, timing and memory logs are in previews/hd/1.5/stress.

### GPU output conversion

The new upscaler conversion reads the half-precision output once, checks for nonfinite values and emits interleaved BGR bytes. It checks every finite half value against PyTorch at startup, including the rounding of all three channels. Unsupported inputs and a failed check use the regular path. A nonfinite padded pixel triggered the full-precision retry and correct crop in testing. The conversion alone measured 10.61 ms versus 1.20 ms at 2560×1440 and 23.75 ms versus 3.15 ms at 3840×2160, using medians of 14 iterations per path. This operation accounts for only a small part of the full export. The final previews took 4.15, 14.22 and 33.78 seconds respectively, each matching the 1.4 MP4.

### Full benchmark with GPU output conversion and corrected audio

The 200-second benchmark on December 17 finished in 42m 18s, 2m 19s (5.2%) faster than 1.4's 44m 37s. All 4,800 frames and 9,600,000 audio samples, all timestamps and the full MP4 matched. Cleanup took 11m 01s, upscaling 12m 04s, face repair 10m 08s, motion 6m 42s, encoding 1m 34s and other work 49s. Stage timings varied even where the code was unchanged. This is one full export for this build and the total difference cannot be attributed to the conversion alone. Peak sampled process RSS was 3,430.6 MiB, close to the reference of 3,440.7 MiB. The earlier drop to 2,992.5 MiB did not repeat. All 80 tests passed. Logs are under previews/hd/1.5/final.

### Repeated preview trials and moving faces

Three pairs per setup, alternating the order (1.4 first, new first, 1.4 first). These measurements include analysis and verification and exclude interpreter startup. All nine pairs matched byte for byte. The results below include parallel sample seeks, the new AI kernels and corrected audio. They predate the final change to decode three views from one seek.

| Preview | 1.4 median | Updated median | Less time |
|---|---:|---:|---:|
| 1 s resize only, 720p | 5.79 s | 4.12 s | 28.8% |
| 4 s low light, 4× model | 15.65 s | 14.23 s | 9.1% |
| 2 s all features, 4 fps to 24 fps | 35.08 s | 32.94 s | 6.1% |

A 99-frame, 29.97 fps excerpt beginning at 49.8 seconds in the mixed-light test compared the pixel conversion alone with its previous implementation, both using the corrected audio. Upscaling took 90.15 versus 89.30 seconds. Whole preview times were effectively the same at 261.83 versus 261.91 seconds. Both MP4s matched, with faces repaired on all 99 frames. The brightness warning correctly points to 2.77 seconds within the preview. See previews/hd/1.5/final/repeat.

### Combined source sampling

The last change in this window combines the grayscale, YUV and RGB analysis views of each timestamp in one FFmpeg invocation. All ten positions and the individual filter chains stay unchanged. Each invocation uses two anonymous temporary files for the small images and a pipe for grayscale. Large sources and unsupported platforms keep independent seeks. A missing plane, decoder error or unavailable descriptor triggers independent reads.

All 180 raw buffers matched the previous three-pass code on the local dark, HD and mixed-light samples, an interlaced anamorphic PAL MPEG-2 sample, 10-bit HEVC and full-range MJPEG. On HD the three-view sample reads alone took 0.58 s instead of 1.73 s. The added tests cover output order, temporary resource failure, incomplete planes, large-frame fallback and actual FFmpeg selection of a video track after an audio track.

Three runs of each complete preview with combined sampling produced median times of 3.13, 13.72 and 32.10 seconds. Compared with the 1.4 medians of 5.79, 15.65 and 35.08 seconds, the reductions were about 46%, 12% and 8.5%. All nine MP4s were identical to the corresponding 1.4 files. The combined-sampling repeats came after the alternating trials. Test order and machine load may affect these differences. All 83 tests passed. Results under previews/hd/1.5/final/group.

## December 17 scheduled follow-up, version 1.5.2 build 8

The Review menu stores warnings with the successful export, independent of later estimates and stopped attempts. Timed items jump to the result. An AppKit check verified playback pause, mute, volume, 0.80 s in the result mapping back to 1.20 s in the source, missing result and report handling, old warnings without times, invalid timestamps, clearing stale warnings, and protection while processing. The installed app created the five-frame dark preview, recognized the brightness warning at 0.20 seconds, and produced an identical MP4. Tests exercised the review action in the controller. No physical pointer gestures were automated. The comparison test also checked the 29.97 fps dark excerpt from 49.8 seconds through its final frame.

The 2× upscaler now overlaps loading and preparing one input with Metal processing on fitted, half-precision video parts up to 720p. Input preparation measured 12.77 ms per frame. On 24 moving 1280×720 frames, fitted to 1080p, one warm-up per path and four measured runs each gave median times of 21.794 s and 21.546 s (1.14% less time for this stage). All four new runs were faster than any measured baseline run, and the output PNG files matched across all ten trials. Source read failure, skipping already written frames and retrying invalid padded outputs were checked. A prefetched frame requires additional temporary memory. Large frames, processor inference and explicit full precision retain synchronous reads.

### Installed 1.5.2 checks

All 84 tests passed in 48.35 seconds. The 200-second all-feature reference took 41m 51s, 2m 46s less than 1.4's 44m 37s (6.2%) and 27 seconds less than the preceding 42m 18s run. All 4,800 frames, 9,600,000 audio samples, timestamps and the MP4 bytes matched. Peak sampled RSS was 3,440.3 MiB, effectively unchanged from 1.4. Cleanup took 10m 55s, upscaling 11m 57s, face repair 10m 03s, motion interpolation 6m 34s, encoding 1m 33s and other work 49s.

The separate 99-frame dark 29.97 fps preview produced the same MP4 in 270.39 s compared with 261.91 s before the follow-up, a 3.2% slowdown in this run. The total varied more than the isolated stage improvement, including a change in face repair time on unchanged code. The 4 fps source used for the 200-second benchmark has far fewer AI frames per second than a typical phone clip. These timings should not be projected onto other footage. The measurements, test logs and reports are local in previews/hd/1.5.2.

Three further trials of each short preview using the final installed scripts gave the following times. All nine MP4s matched 1.4 exactly. Each timing includes planning and verification but excludes starting the Python interpreter.

| Preview | 1.4 median | 1.5.2 median | Reduction |
|---|---:|---:|---:|
| 1 s, resize only | 5.79 s | 3.17 s | 45.3% |
| 4 s, dark with AI cleanup and 4× model | 15.65 s | 13.90 s | 11.2% |
| 2 s, all features HD | 35.08 s | 32.32 s | 7.9% |

## December 17, 10:10 continuation

Version 1.5.4 build 10 uses one AVFoundation composition for synchronized playback. Checked the 49.8-second offset of the 29.97 fps moving-face preview with audio and the silent Paris previews. Decoded both halves and compared against full-width views. The two halves agreed to within one gray level on average, excluding the divider margin. Track counts, seeks, clock advancement, pause, frame steps, missing input, layout, controller and player checks passed. The installed signature was verified. No physical pointer testing. AVFoundation reports deprecation warnings for the older composition API.

The three 1.5-second 4-to-24 fps trials compared the GPU and experimental parallel Neural Engine paths on lossless frames around original indices 479, 296 and 365. Peak differences on the two input frames were 6, 9 and 7 levels. Peak midpoint differences were 99, 53 and 132 respectively. The first midpoint peak occurred at (1314, 664), also the peak location in the encoded 200-second comparison. Repeating RIFE with unchanged GPU inputs reproduced all 108 output pictures exactly. This shows amplification during interpolation, without proving which reconstruction is closer to the missing real frames. Keep the GPU default. Six motion and five tracking tests passed. See previews/hd/1.6/motion and previews/hd/1.6/split.

## Version 1.6 build 11

A new AppKit integration check queued two generated exports, rejected duplicate and occupied destinations, simulated a missing source, safely interrupted the first job, recreated the controller, finished both in order and recovered the history. It verified that clearing recent entries kept movies and that a damaged queue file was preserved. Controls, player, comparison and signature checks passed. Tests use local fixtures, without pointer automation or a physical power failure.

FFmpeg 9.1 wrote unknown primaries and transfer characteristics on existing H.264 outputs even with encoder options. The final join now writes the intended H.264 metadata in the bitstream, including for previously saved chunks, and checks it before publishing. A remux of the 99-frame GPU preview preserved both decoded SHA-256 hashes. The new two-part SD test checks SMPTE 170M tags for evidence output and BT.709 for regular output. All 89 staged engine tests passed. The fix changes file bytes. Previously completed movies are untouched.

The installed 1.6 GPU benchmark finished in 41m 30s on the 200-second sample, compared with 41m 51s previously. The 21-second difference is too small to establish a speed improvement. Peak sampled RSS was 3,482.5 MiB. The original file and the new file matched on decoded video and audio hashes, 4,800 video timestamps, 9,600,000 audio samples and H.264 coded slice hashes. The new file has limited-range BT.709 matrix, primaries and transfer characteristics. The legacy file omitted the last two. The container checksum initially failed as expected. After these independent checks the verifier was updated to recognize the second known checksum and both files passed again. See previews/hd/1.6/stable/verified.log.

## Face eligibility correction

For new jobs the face worker now measures actual Euclidean spacing between the two eye landmarks. The bundled helper had mixed a nose coordinate into its horizontal test, rejecting otherwise eligible turned faces. Existing saved plans keep the original eligibility filter. Legacy mode reproduced all prior worker PNGs exactly on 24 frames. No confidence or minimum size thresholds were reduced. All 91 tests passed on the staged engine. Seven installed tracking checks passed.

The 720p 12-frame dark preview at 49.8 seconds improved from 15 to 24 face repairs, with timing and 19,200 audio samples intact. This extra work cost three seconds (26 to 29 seconds). A sample face had sharper contours and some visible fine texture. It does not prove exact identity preservation. The separate stabilized 1080p preview had 193 repairs and the same decoded pictures and audio as the GPU control. The corrected fixed-area trials are described in experiments/regions/README.md.

With the new eligibility rule the complete 200-second run took 42m 02s, 32 seconds longer than the initial tagged build. Sampled peak RSS was 3,434.2 MiB. Face repairs increased from 1,511 to 1,558 across the same 800 source frames. The input has two real people talking and turning their heads. A count is not proof of identity accuracy. Video changed as expected, while all timestamps and 9.6 million audio samples matched. The corrected export measured SSIM 0.99414 and PSNR 48.97 dB relative to the earlier tagged output. On the 800 original-frame positions the largest average difference in the head regions occurred at frame 1434. Inspection showed added detail on the left face. The old checksum test initially rejected the changed video. After the eligibility checks the new reference was registered separately. New benchmark runs require the corrected MP4 and stream checksums. The verification command also recognizes both older reference files.

## 1.6.1 build 12 · 17 December 2026

The MacBook passed all 92 engine tests in 54.3 s on the staged files, then the installed app bundle and engine matched the staged files. Strict signature verification passed. Controller, preset, player and comparison checks passed, including split decoding of H.264 and Main 10. The installed queue test stopped, reopened and retried two jobs and verified H.264 and HEVC pixel formats. The engine resume test preserved part one and recreated a missing second part byte for byte. The prior H.264 and staged H.264 exports matched exactly on the ramp. No AI models or defaults changed.

A synthetic two-second 1280×720 24 fps 10-bit ramp with 48 kHz audio yielded 48 frames and an audio duration of 96,000 ticks at 48 kHz. The installed result matched the staged MP4 byte for byte. Verified HEVC Main 10, hvc1, limited BT.709, 870 distinct center-row luma codes of 877 input values, mean absolute error 0.1203 on the 10-bit scale. A separate PQ/BT.2020 HEVC sample converted to 10-bit BT.709 SDR. An FFV1 sample lost its transfer tag during test generation and exposed a potential wrong matrix fallback. The new mode now stops on that ambiguous BT.2020 input. No visual HDR assessment, HLG trial or long Main 10 endurance run. Legacy AVFoundation composition API deprecation warnings remain.

See experiments/coreml/threshold and experiments/review for the isolated temporal work. Local logs are under previews/hd/1.6/threshold and previews/hd/1.6/hevc.

## 1.6.2 build 13, 18 December 2026

Interface only. The engine is unchanged. Player checks (58), control, queue and comparison checks passed, including closing a video, refusing to close during an export, and keeping files, settings and unfinished jobs. A one-second preview exported through the built bundle. Layout was checked from drawings at 1060×720 and 940×680, in light and dark. Previous app and sources are in saved-work/2026-12-18/pre-tidy.

## 1.7.0 build 14, 18 December 2026

All 40 hover tips were read back through the same call macOS uses on a hover, in the main window, with a result open, and in Advanced. The pop-up itself was not watched on screen. Player (58), control, queue and comparison checks passed. A one-second preview with Faster on exported through the app's own controller, and the setting survived a preset. Layout checked from drawings at 1060×720 and 940×700. Previous app in saved-work/2026-12-18/pre-faster.

## 1.7.1 build 15, 18 December

`check-queue.sh` now also writes an unreadable unfinished list and confirms the app keeps it. Control, queue, comparison, player and hover-tip checks passed before installation.

## 1.8.0 build 16, 20 December

`check-queue.sh` now also interrupts two exports, forgets one, and confirms that only its hidden folder moved to the Trash. Control, queue, comparison, player and hover-tip checks (41 tips) passed before installation. Layout checked from a drawing at the smallest size.

## 1.8.1 build 17, 20 December

Control and hover-tip checks (41 tips) passed before installation. Default exports at 720p, 1080p and 4K were byte-identical to 1.8.0. Timings and comparisons are in experiments/quick/README.md.

## Face repair from the source, 20 December

Engine only; the app is still 1.8.1. Exports without Repair faces, and with Repair faces but noise removal off, were byte-identical to the installed engine. Whole exports: piano face 27.56 → 27.81 dB with less shimmer, family close-up 25.31 → 25.33 dB, the same time as before. Details in experiments/faces-source/README.md.

## 1.8.2 build 18, 20 December

Default exports at 720p and 1080p, and default exports with Repair faces (two clips), were byte-identical to the installed engine. Faster against the standard export: 47.6 dB at 360p and 47.4 dB at 480p, the same as Faster before; faces scored the same against the true faces. Stop and resume with Faster on a 320×180 video gave an identical file. Control and hover-tip checks passed. Details in experiments/speed2/README.md.

## Faster clean-up in channels-last order, 21 December

Engine only; the app is still 1.8.2. Default exports at 720p and 1080p were byte-identical to the installed engine. Faster against the standard export: 47.68 dB at 720p and 48.41 dB at 1080p, the same as before. Details in experiments/speed3/README.md.

## 1.8.3 build 19, 21 December

mac/check-recovery.sh is new: forgetting, failed queue entries, resuming, a closed app and a stuck engine. check-tips.sh also covers Queue, Presets, Compare and the empty window. All six app checks passed. See HANDOVER.md and tests/network_drive.py. Forget Export on a drive without a Trash leaves the saved parts and says where they are.

## 1.8.4 build 20, 21 December

Engine changes only (see HANDOVER.md); the app differs in its version number.

## 1.8.5 build 21, 22 December

The queue window's description line is built in steps. Settings, queue and recovery checks pass. The rest is engine work (see HANDOVER.md).

## 1.9.0 build 22, 22 December

Faster's tip names in-between frames. Tips, settings, queue and recovery checks pass. The rest is engine work (see HANDOVER.md).

## 1.10.0 build 23, 22 December

New: Speed in the main window and ProRes in Advanced. Tips, settings, queue and recovery checks pass. The before/after view was checked on exports at half and quarter speed: both sides show the same moment, still and playing.

## 1.11.0 build 24, 22 December

The app itself is unchanged apart from its version. Tips, settings, queue and recovery checks pass.

## 1.12.0 build 25, 22 December

The app itself is unchanged apart from its version. Tips, settings, queue and recovery checks pass.

## 1.13.0 build 26, 22 December

The app changed only in its version and the tip of Faster. Tips, settings, queue and recovery checks pass.

## 1.13.1 build 27, 22 December

The app itself is unchanged apart from its version.

## 1.14.0 build 28, 22 December

The app itself is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.15.0 build 29, 22 December

The app itself is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.15.1 build 30, 22 December

Shadows has a new choice, Gentle, and more kinds of files can be dropped on the window. The tips, controls, queue and recovery checks pass.

## 1.16.0 build 31, 22 December

Upscaling has a new choice, Rebuild. Several videos can be dropped at once, and videos can be dropped during an export; they join the queue. The Dock icon bounces when an export ends in the background. The tips, controls, queue and recovery checks pass, with new checks for both.

## 1.17.0 build 32, 22 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.18.0 build 33, 22 December

The progress line names the making of in-between frames. Otherwise only the version changed. The tips, controls, queue and recovery checks pass.

## 1.19.0 build 34, 22 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.19.1 build 35, 22 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.20.0 build 36, 22 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.20.1 build 37, 23 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.20.2 build 38, 23 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.21.0 build 39, 23 December

The app is unchanged apart from its version. The tips, controls, queue and recovery checks pass.

## 1.22.0 build 40, 23 December

The tip of Combine frames says that very grainy video gets it by itself. The tips, controls, queue and recovery checks pass.

## 1.23.0 build 41, 23 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.24.0 build 42, 23 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.25.0 build 43, 23 December

Repair faces can now be used with Rebuild too; it was greyed out before. The tips, controls, queue and recovery checks pass.

## 1.26.0 build 44, 23 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.27.0 build 45, 23 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.28.0 build 46, 23 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.29.0 build 47, 24 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.30.0 build 48, 24 December

Faster is on in a new window (AdvancedOptions.best); jobs and presets saved before keep it off. New in Advanced: Softer colors. Presets can be saved with Rebuild; before, Save did nothing. The tips, controls, queue and recovery checks pass.

## 1.31.0 build 49, 24 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.32.0 build 50, 24 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.32.1 build 51, 24 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.33.0 build 52, 24 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.34.0 build 53, 24 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.35.0 build 54, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.36.0 build 55, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.37.0 build 56, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.39.0 build 58, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.40.0 build 59, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.41.0 build 60, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.42.0 build 61, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.43.0 build 62, 25 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.44.0 build 63, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.45.0 build 64, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.46.0 build 65, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.47.0 build 66, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.48.0 build 67, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.49.0 build 68, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.50.0 build 69, 26 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.51.0 build 70, 28 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.52.0 build 71, 28 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.53.0 build 72, 29 December

No change in the app itself. The tips, controls, queue and recovery checks pass.
The queue check pressed Stop as soon as an export's hidden folder appeared. Now and then that was before the export had
stored anything, and the engine rightly removed the empty folder, which the check took for a fault. It now waits until
the export has really begun (25 of 25 runs).

## 1.53.1 build 73, 29 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.54.0 build 74, 30 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

## 1.55.0 build 75, 30 December

No change in the app itself. The tips, controls, queue and recovery checks pass.

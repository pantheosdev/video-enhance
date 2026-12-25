# Video Enhance for Mac

Open Video Enhance in your home Applications folder. Choose Open Video or drag a local movie onto the player. Preview defaults to ten seconds starting at zero. Set the start and duration in seconds, pick a resolution, then choose Create Preview. For older, small videos try 720p first. Switch to Full video to export the whole source. Start and length apply only to previews.

The default destination is beside the original. Save As selects an alternative. Switching between Preview and Full video resets that choice. Choose a new name if a video or report already exists. Use Original and Result to switch playback after an export. Report opens the quality checks. Activity shows recent processing messages. If the player cannot decode an older format, FFmpeg may still be able to process it.

Stop interrupts the active export. Keep the source, destination and settings unchanged and run again to reuse completed parts. The current part starts over. A short clip can be a single part. Use Queue to run multiple jobs in order. Evidence mode disables AI and uses original audio unless muted. It still re-encodes the picture. AI face repair can invent details.

## Build

This local front end requires the existing installation at ~/video-enhance including its venv and tools. Run `bash build.sh` in this directory with Swift command line tools installed. The locally signed app bundle is created beside this file. Quit any running copy before replacing it. The bundle is for local use and has no notarization or bundled models.

## Smoke tests

Run the executable inside the bundle with `--test-preview INPUT OUTPUT` for a one-second 720p preview, `--test-stop INPUT OUTPUT` for an interrupt after six seconds of processing, or `--test-full INPUT OUTPUT` to run the full video. Use absolute test paths and a fresh destination. The stop check needs a job lasting over six seconds. Exit status 3 indicates an existing result or report and 4 indicates a stopped job. Check the log for a visible window and decoded frame count.

Run `bash check-controls.sh` from this directory to compile the Studio controller in isolation and check its default destinations, progress updates and 12 combinations of export mode, evidence mode and audio options against the installed Python parser. This does not simulate mouse clicks.

## Comparing movies in version 1.1

Drop one readable local movie onto the empty window or the existing player. A new movie clears the prior result and output path. Drops are blocked during exports. After a successful export, Original and Result switch playback between the movies. See the position controls below.

Run `bash check-player.sh /absolute/path/movie1.mp4 /absolute/path/movie2.mp4` with two distinct playable clips longer than two seconds. This uses a private pasteboard and simulated AppKit drag events, invokes the actual buttons, checks the player URL and tests muted playback. There is no Finder or desktop automation.

## Long exports in version 1.2

- **Estimate** analyzes the chosen clip and settings and shows estimated runtime and temporary storage in Activity. It does not render a new movie. Estimates are approximate and may include the whole run when a job is partially complete.
- **Start at playhead** fills in the preview start time from playback, including when comparing an earlier result. Original and Result now switch to the corresponding position and preserve mute and playback state. The player can only seek accurately within the media's available timestamps.
- The app shows the current part and the estimated time left in frame processing once a part completes. Finishing audio, assembly and verification takes extra time.
- **Unfinished** lets you restore a stopped job's settings after reopening the app. Select the job, choose Restore Settings and check the displayed paths before clicking Resume. The engine checks whether the source and settings match, verifies saved parts and restarts the unfinished part. If the source changed, a fresh job may be necessary. The app never starts an export just because it reopened.
- Paths and settings for unfinished jobs are saved locally in ~/Library/Application Support/Video Enhance/Unfinished.json. Successful exports remove the matching entry. Forget Export removes the entry and moves that export's saved parts from their hidden folder to the Trash. Your videos are not touched. Choose New Name for a separate job.
- For smoke tests, set ENHANCE_TEST_HISTORY to an isolated file before using --test-stop and --test-resume in separate processes. Test launches never use normal history. --test-estimate uses the same argument format and leaves results untouched.

## Advanced settings in version 1.3

Choose **Advanced** below the audio controls. Changes take effect when you choose Apply. Cancel leaves your current settings alone. Reset to Defaults resets this panel when you choose Apply.

- **AI detail** controls how much detail the upscaler contributes. Lower values keep more of the original appearance. Shape protection remains enabled.
- **Face fidelity** becomes available with Repair faces. Higher values keep the repaired face closer to the input. The default is 80%.
- **Sharpening** is 30% by default. **Film grain** starts at zero. Use a preview to check the effect on dark areas.
- You can disable automatic color and brightness changes, including shadow lifting. Necessary format conversions such as HDR to SDR still apply.
- **Force the 4× AI model** applies to Auto and Real upscaling. It can take much longer. The size of the finished video still follows Resolution.
- **Video quality** controls output compression. Higher quality makes larger files. **Part length** controls how often the tool saves progress. Shorter parts generally use less temporary storage and may take longer. The defaults remain CRF 17 and 10 seconds.
- Evidence mode offers only video quality and part length. To resume a job with its original settings, use Unfinished. Settings from version 1.2 load with the original defaults.

The progress bar shows the active stage within a part while the model reports frames. A separate count shows completed parts between stages. Finding faces and repairing them are separate passes.

## Version 1.4

The player shows the current file name and marks the selected Original or Result button. Both buttons preserve the playback position within the preview. A new export switches playback back to the source. The Output controls set resolution, frame rate and audio. The Enhancement controls adjust the picture. Start and length are in seconds. Advanced remains available below the scrolling settings.

Photo detail uses Real-ESRGAN. Fast preview selects the fast model, Video model uses RealBasicVSR when available, Animation is for drawn content, and Resize only uses Lanczos for scaling. Rebuild redraws small, blurry or damaged video with a large AI. It invents detail, and needs 24 GB of memory and an extra download (`install.sh --rebuild`). Automatic selects the photo model when upscaling is needed. The model identifiers used in saved jobs are unchanged.

The large progress bar tracks completed parts and the smaller bar tracks the current operation. Time left in frame processing excludes audio and the final file checks. On resume, the initial projection assumes saved parts will pass verification.

## Version 1.5

**Compare** opens a still-frame view after an export. Pause at an interesting point or open Compare during playback to pause automatically. Drag the divider or move the first slider to reveal more of either picture. Use Fit, 2× or 4× to inspect detail. Drag the zoomed image to pan both views together and double-click to recenter. The bottom slider and frame buttons move through the result. Close with Done.

The time labels show the actual frame times in each file. Preview start is included when matching the result to the original. If you switch to Original and move outside the excerpt, Compare opens at its beginning. An interpolated output frame can fall between source pictures. Compare shows the source picture available at that moment. Stabilization can change the framing. The split is a visual aid and does not perform a geometric alignment. Both files need to be readable by the Mac video player.

**Presets** saves a named combination of resolution, frame rate, audio, enhancement and advanced settings on this Mac. Choose a name in the menu to apply it. Each clip retains its own source, destination, preview interval and choice of preview or full export. Check the applied settings before exporting. Save or Manage Presets also lets you remove saved choices. Removing a preset leaves exports and unfinished jobs untouched.

Run `bash check-comparison.sh` to exercise timing and frame selection with the two local Paris clips. The script also accepts absolute input and output paths followed by the offset in seconds for a preview. Use a result with a constant frame rate and at least half a second of video.

## Version 1.5.1

Use **New Name** to choose another output in the same folder. It uses the source name and skips existing videos, reports and destinations reserved in Unfinished. **Save As** still lets you choose any folder or filename. A different job cannot replace the settings for an unfinished export without first choosing Forget Settings.

For a direct comparison, make a preview, choose **New Name**, change the picture settings and make the second preview with the same start and duration. Choose **Compare Previews** to inspect the earlier and latest files together. The labels and filenames identify each result. Both files stay on disk. This shortcut remembers the last two matching consecutive previews only while the same source is open. Loading a file again or quitting clears the shortcut. **Compare** still shows the original against the latest result.

Frame stepping uses the duration of each video frame to handle fractional rates. The timeline ends at the video track even if sound continues.

## Version 1.5.2

When a completed video has warnings, **Review** appears in place of Report. Select a brightness, colour or still-picture time to pause the result at that position. The message below the player explains what to check. Select **Original** to see the corresponding point in the source or **Compare** to inspect both frames. Preview times start at zero within the result. Report times are rounded, so use frame stepping for fine adjustments.

Select **Open Report** in the menu to see all checks. A warning without a time is informational. The menu belongs to the last completed result and remains available after an estimate or an interrupted export. Opening another movie clears it.

## Estimate suggestions in 1.5.3

Choose Estimate to see guidance in Activity. When the lighting changes, the suggested time is relative to the start of the source video. The noise removal advice uses the same measurements as Automatic. The app leaves all controls as you set them. Suggestions are hidden in Evidence mode, after changing settings and when you load a different video. Run Estimate again to update them.

## Moving comparisons in 1.5.4

In Compare, position the divider and click Play split. The two pictures play on one timeline. Only the result supplies audio. A muted result is silent. The divider stays fixed during playback. Click Inspect frame to pause at the current time, reposition the divider or zoom. Preview pairs stop at their common end. The viewer does not undo stabilization or match crops.

## Queue and recent exports in version 1.6

1. Open a video, select Preview or Full video, and choose settings and an unused output name.
2. Click Queue and choose Add current settings. Click Done, open the next video, and repeat.
3. Choose Start queue when ready. Each saved job includes its own settings and output location. Only one export runs at a time.

Stop pauses the queue. If the app quits, reopen it and use Start queue to resume. The current part restarts. A changed or missing source, an existing output or an error pauses the queue. Check Activity and the destination before retrying. Removing an entry keeps its files and any saved progress. A job that finished just before a crash can still be listed. Verify its result before removing the entry.

The last 12 successful exports are saved locally in the queue file beside the recovery settings. Show reveals the movie in Finder. Reuse settings restores the source and options with a new destination. Clear recent list removes these entries without deleting movies. The separate Unfinished menu still restores older jobs.

GPU enhancement and H.264 MP4 remain the defaults. Neural Engine and ProRes are experimental.

## 10-bit export in 1.6.1

Turn on Evidence mode, choose Advanced, enable Export 10-bit HEVC and click Apply. Try a short preview first. The choice is stored with the job and can be saved in a preset. Turning Evidence mode off disables HEVC for AI exports. The command line equivalent is `enhance-video --evidence --hevc10 --out copy.mp4 source.mov`.

The result is a lossy Main 10 HEVC MP4 with 4:2:0 chroma and SDR color. Suitable high-precision sources can retain finer gradients. Original 8-bit footage cannot recover missing tones. Recognized PQ and HLG sources go through the existing HDR to SDR conversion. The new mode rejects ambiguous BT.2020 sources without a supported HDR transfer. Keep the original recording. Software encoding needs FFmpeg with 10-bit libx265 support and can take longer than the estimate.

## Version 1.6.2

**Close Video** (Command-W) clears the window and returns to the drop area. It is available whenever no export is running. Movies, reports, unfinished jobs, presets and picture settings are kept. The preview start returns to zero.

Start and Length are now single rows with the unit beside the field. The target button beside Start uses the player position. All dropdowns share one width, and Evidence mode, Repair faces and Stabilize are switches in the same column. The whole panel fits at the smallest window size.

Run `bash snapshot.sh OUT_FOLDER` to draw the main window in five states without opening the installed app. Video pictures appear black in these drawings.

An open copy keeps running its old version after an update. Quit and reopen the app to use the new one.

## Version 1.7.0

Rest the pointer on a control to see what it does and, where it matters, a warning. Tips are one or two short lines.

On an M5 or later every export upscales about twice as quickly as before. The pictures are as exact, and look the same.

**Faster** saves time on noise removal, Repair faces, in-between frames (from 1280×720 up, with macOS 15.4 or newer) and upscaling. Without any of these it has no effect. Estimate says so before you start, and the report says when it was used. Upscaling uses a lighter network, so small details can look slightly different from the standard export. In well-lit video with light noise that network also does the noise removal, which about halves the time. The report says so; choose Full noise removal to keep the separate step. Noisier well-lit video below 1080p is cleaned at half size, about a third quicker; the faintest lines can disappear, and Full avoids that too. It is off by default, is saved in presets and unfinished jobs, and switches to the standard way if it has a problem.

**Speed** makes slow motion: half or a quarter of the normal speed, sound included. Video with a high frame rate, such as 60 fps from a phone, needs few or no invented pictures.

**Save as ProRes for editing** is in Advanced settings. It makes a `.mov` that Final Cut and other editing apps handle well. Files are often 10 to 30 times larger than the MP4.

Run `bash check-tips.sh` to list every hover tip the window shows.

## Version 1.7.1

If the list of unfinished exports can't be read, the app keeps the old file beside the new one (`Unfinished.damaged-….json`) instead of replacing it. Nothing else in the window changed. The engine fixes installed with it are in HANDOVER.md.

## Version 1.8.0

**Combine frames** averages each frame with its neighbours, wherever they show the same thing, before noise removal. Noisy video keeps more of the detail that was really recorded and flickers less. It is off by default, needs noise removal on, works up to 2560×1440 and leaves clean video alone. Estimate suggests it when a sample is noisy.

**Faster** now also helps 4K video with noise removal on. It has no effect on 1080p or 1440p sources.

**Forget Export**, in the Unfinished menu, replaces Forget Settings. It moves the saved parts to the Trash, where they stay until you empty it. Before, they stayed in a hidden folder beside the output. If the source video is missing or was changed, the app can't tell which folder belongs to it and says that no saved parts were found.

The review notes now say when something from the source is not in the export: extra sound tracks, subtitles, or sound that goes on after the picture ends.

The smallest window is 730 points high.

## Version 1.8.1

**Faster** now speeds up noise removal at every size. Measured on the M6 with 3-second clips: 1m 46s → 1m 26s for 720p made 1080p, 2m 58s → 2m 10s for 1080p, 1m 18s → 1m 05s for 4K. The picture differs from the standard export by less than one brightness step in nearly every pixel. Exports with Faster off are unchanged.

## Version 1.8.2

**Faster** now uses the Neural Engine for smaller videos too, and speeds up Repair faces. Measured on the M6 with 3-second clips made 1080p: 640×360 1m 43s → 52s, 854×480 1m 15s → 45s; with Repair faces, a piano lesson 3m 09s → 1m 35s. Faces scored the same against the original faces. Exports with Faster off are unchanged; with Repair faces they are slightly quicker too.

## Version 1.30.0

**Faster** is on in a new window: measured against known originals the picture is as good, in half the time or less. Saved presets and unfinished exports keep the setting they were made with.

**Softer colors** in Advanced makes all colours weaker, for night video where faces come out too orange. Off by default.

## Version 1.32.0

Small, grainy or night video now gets a third to half of its picture from **Rebuild** when Upscaling is on Automatic and the Rebuild files are installed: faces and hair come out closer to the real ones, and the export takes nearly three times as long. Choose **Photo detail** for the quicker way.

Fixed: grainy video with black bars could come out with black frames.

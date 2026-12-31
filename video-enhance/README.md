# Video enhancer for Mac

Makes old videos look and sound better, with one command. It's free and runs on your Mac.

The local Mac interface is **Video Enhance** in your home Applications folder. Version 1.3 adds Advanced settings for AI detail, face fidelity, sharpening, grain, colour adjustments, model selection, output compression and part length. See mac/README.md in the installation or at the repository root. Open the app again after an update if a previous version was running.

For constant-rate recordings the enhancer preserves the source clock through 240 fps, including fractional rates such as 119.88. Explicit higher output rates can add frames. Very high frame rates increase processing time and disk usage. The engine reports a limit when input rates exceed 240 fps. Variable-rate footage is still converted to a fixed timeline. Keep the original recording.

What it does, automatically:

- **AI clean-up (SCUNet):** removes blocky compression, speckles and noise before anything is made bigger. This matters most for security and doorbell camera footage, which is squeezed very hard, and for old tapes and grainy video. Grain is measured by comparing neighbouring frames, so fine texture isn't mistaken for it.
- **Night brightness lift:** dark clips get a steady, natural brightness setting. It keeps blacks dark, eases bright spots instead of blowing them out, keeps the colour of skin and things natural as it brightens, and doesn't pump from frame to frame. Dim video in which something white came out grey gets its full light back. When the lighting really changes partway (lights switched off, a lamp turned on, or a cut to a darker shot in edited video), each part gets its own setting, so bright parts are left alone and only the dark parts are lifted. Dark video with grain is cleaned at full strength first, because brightening makes the grain much stronger.
- **Grain in extremely dark footage.** With automatic denoising and colour correction enabled, the night lift can also reduce colour speckles and residual shadow grain with edge-aware spatial filters. It keeps the same brightness curve and limits how much colour is amplified in noisy shadows. Use `--denoise off` to skip the extra grain cleanup or `--no-color` to skip the night lift as well.
- **Dark areas in uneven light.** Automatic mode lifts clearly shaded areas (a backlit room) when there is a face in them, and leaves bright ones alone; without a face it only suggests it, because rocks or trees before a sunset look like shade and turned grey. In well-lit video with some shade it leaves the picture as it is and suggests comparing `--shadows gentle`, because dark hair and clothes look like shade and get lighter too. `--shadows strong` lifts more, `--shadows off` disables local lifting. Whole-picture night correction is separate. Use `--no-color` to disable both.
- **AI upscaling (Real-ESRGAN):** makes small video bigger and sharper on the Mac's graphics chip. When the video only needs to grow by up to 2¼ times (for example 1280×720 or 862×454 to 1080p), a lighter 2× version is used: about 4 times faster, and in testing it kept faces at least as well. Bigger enlargements use the 4× version (`--ai-4x` always uses it). Left to itself, an AI upscaler draws texture the camera didn't record: in testing it painted streaks across faces and changed how eyes looked. So its picture is kept to the video's own shapes, and its fine detail is never stronger than the video's own; smooth skin stays smooth. After removing very strong grain the video has little fine detail left to compare with, so there up to half of the AI's own picture shows. `--ai-free` turns the limit off. A second, video-based upscaler (RealBasicVSR, `--model video`) uses several neighbouring frames together. On a Mac it is faster, but on dark, noisy footage it can paint blotches over faces, so it is off unless you ask for it. `--model lanczos` uses no AI at all.
- **AI face repair (CodeFormer), off unless you add `--faces`:** makes faces crisper. The face's shapes (eyes, brows, mouth, outline) are taken from your original video, only enlarged, not from the AI; the face AI only adds fine detail, and only where it agrees with the original. With noise removal on, the face AI starts from the video before noise removal (with the same brightness changes), so faces keep more of their real detail instead of the smooth, waxy look noise removal can give them. Even so, that fine detail is drawn by the AI from faces it has learned, so it can add detail the camera never recorded. That's why it's off by default. In old or dark video with strong grain, the original's shapes are blurred, so there more of the repair is used, also on smaller faces, and only light and colour come from the video. Such faces come out much clearer, but a smile, teeth or hair can differ from the real person; a `--face-fidelity` above 0.8 keeps to the original's shapes. `bash install.sh --dicface` adds a better face AI, DicFace (0.9 GB). It looks at five frames of a face together, comes closer to the real face in old film and on tape, repairs smaller and side-on faces too, and is used by itself once it is there.
- **Face tracking in motion.** Repair uses movement and a small visual comparison to reconnect a face after up to four missed source frames. An uncertain match can start a new track. A frame without a usable detection of that face gets no repair there. Tracking resets at scene cuts, and repair from before an obstruction is kept out of the first frame after it.
- **Smoother motion:** adds AI in-between frames to jerky low-frame-rate video, with RIFE (7.5 fps camera video becomes 30 fps). These frames are made up by the AI. Cameras that skip frames (repeating the last picture instead) get those gaps filled at the right moment too, so motion stays even instead of stopping and jumping. This happens even when the frame rate stays the same, for example a 25 fps camera that only sends 15 real pictures a second. Video of 20, 24 or 25 pictures a second stored at 30 with some shown twice, or of 24, 48 or 50 stored at 60, gets its own rate back, so it no longer stutters (not with `--fps keep`).
- **If a video may be needed as evidence** (police, insurance, court), always keep the original, and make a copy with `--evidence`. That uses no AI at all: plain resizing, no clean-up, no face repair, no new frames, no colour or brightness changes, no sharpening, and the sound isn't cleaned or levelled. A few things still change, because a normal MP4 needs them, and the plan lists them when they happen: frames a camera skipped are filled by repeating the last real picture; interlaced video (old DVD, camcorder) is deinterlaced; HDR video is converted to normal colours; and sound in a format an MP4 can't hold (many security cameras record G.711) is converted to AAC, which keeps the sound but not the exact file data. The picture is re-encoded too, so the original file is always the real evidence.
- **Other fixes:** interlacing lines, stretched pictures, full-range camera levels, faded or tinted colours, and optional shake removal (`--stabilize`).
- **Better sound:** removes hum and hiss when it finds them, and evens out the volume (aiming for -16 LUFS, a normal level for phones and laptops). A very quiet recording that is mostly background noise is lifted only part of the way, so the noise isn't turned up loud. The summary shows the level it reached.
- **Other sound tracks and subtitles stay in the file**, as they were recorded. Only the first sound track is cleaned. Subtitles that are pictures (from DVD and Blu-ray) and sound formats that can't be read, such as Apple's spatial sound, can't be kept; the report says so.

It measures each video first (brightness, noise, how hard it was compressed, hum, hiss) and decides each step from those measurements, so a clean, bright video gets far less done to it than a dark, blocky one. The plan is printed before it starts, and at the end it shows a before/after table.

## Set it up (once)

The installer needs macOS, an internet connection and at least 6 GB free on the home drive. Video exports need additional space. Setup checks Homebrew, FFmpeg, Python 3.12 and Git, then installs the app and model files under `~/video-enhance`.

1. Open a trusted copy of the project. Find `video-enhance/install.sh` inside the source folder. Keep the scripts together.
2. Open **Terminal**: press **Command + Space**, type `Terminal`, press **Return**.
3. Type `bash ` (with a space after it). Don't press Return yet.
4. Drag the file **install.sh** from the folder onto the Terminal window.
5. Press **Return**.
6. If it asks for your Mac password, type it and press **Return**. Nothing shows on screen while you type. That's normal.
7. Wait until it says **All set ✅**. It downloads about 3 GB.

Open a new Terminal and run `enhance-video --help` to check the installation. If the command is missing, try `~/video-enhance/enhance.sh --help`.

**HDR is optional.** For PQ or HLG video, run `brew install ffmpeg-full` once. The enhancer automatically uses that build and converts HDR to BT.709 SDR. Without the required filter it stops and explains how to proceed. If regular FFmpeg reports a missing library after a Homebrew upgrade, run `brew upgrade ffmpeg` and check `ffmpeg -version`.

## Check time and storage first

Run `enhance-video --dry-run` and drag your video into Terminal when prompted. Include the options you intend to use, such as `--faces` or `--res 720`. The estimates include the final output and temporary work. Face count, motion and compression affect actual results. The dry run analyzes the source without exporting a video.

## Try it on a short piece first

1. In Terminal, type `enhance-video --preview ` (with a space at the end).
2. Drag your video onto the Terminal window.
3. Press **Return**.

It makes a 10-second test called `yourvideo_preview.mp4`, next to the original. Watch it. If you like it, do the whole video.

## Do the whole video

1. Type `enhance-video ` (with a space at the end).
2. Drag your video onto the Terminal window.
3. Press **Return**.

The result is saved next to the original as `yourvideo_enhanced.mp4`. Your original is never changed. A short report is saved as `yourvideo_enhanced.summary.txt`.

Existing videos and reports are protected. Choose another name with `--out` or use `--overwrite` to replace previous results. Even with that option, an export cannot target another input in the batch. Each job uses a private hidden folder. Changing versions, source files, destinations or processing settings can start a separate job. Old work folders stay on disk.

For new jobs the enhancer reads the source once to save a SHA-256 checksum. On resume it checks that the original content still matches, even if the file size and date are identical. A large movie on an external drive can take extra time to read. Estimates skip this step. During rendering, source checks at part boundaries, before sound and before saving protect against disconnection and replacement. If this happens, reconnect the drive and restore the original file to resume. For a different recording, use a new output name. Older jobs acquire a checksum on the first run with this update.

Keep the Mac plugged in. The AI steps are slow, and the window shows how much time is left. As a rough guide, on a 14-inch MacBook Pro (Apple M6), a 10-second preview of a small camera clip (862×454, 7.5 fps, made 1080p at 30 fps) takes about 2 minutes; a 1280×720 camera clip at 15 real pictures a second, made 1080p, takes about 4 minutes; a 1080p day clip that needs no upscaling takes about 1 minute. `--model fast` is much quicker for a first look. The summary's "Time taken" line shows how long each part took (clean-up, upscale, in-between frames, encoding).

**To stop**, press **Control + C**. Retry the unfinished file with the same options and destination. Completed parts are checked against their saved hashes. Missing or damaged parts are rebuilt. For a batch, retry only unfinished files so completed exports stay protected.

## Read progress and the report

Step 2 shows how many input frames are complete, the percentage through that step and an estimate of its remaining time. Audio, assembly and verification follow. The last check decodes the full staged MP4, so it adds time even when reusing completed parts. A batch ends with success and failure counts.

After an interruption, run the same command with the same source and destination. The enhancer checks completed parts before reuse. If the cleaned video is missing or fails its checksum, the enhancer prepares it again from the source. Older jobs without a checksum repeat this preparation once. New face repair jobs also verify saved tracking data and rebuild a part if its tracking data is damaged. The interrupted part starts over.

Each saved video has a companion `.summary.txt` file. It lists before-and-after measurements, processing steps, timing and export checks.

- **Export blocked** means a required check failed. The tool checks dimensions, video duration, decoded frame count and expected audio presence. Decoding errors and missing audio samples also stop publication. An existing destination stays in place.
- **Items to review** are advisory. A motionless camera, silence or a deliberate lighting adjustment can trigger them. The tool checks for still sections of at least two seconds when supported, nearly silent audio and differences in audio and picture boundaries. It also compares decoded sound length to the audio track duration. A mismatch can indicate gaps, overlapping timestamps or codec padding. Check lip sync by watching the result.
- The colour check compares up to three matching samples from the prepared and finished video. Large changes in average brightness or channel balance are flagged separately with the time to check in the result. For a preview this time starts at zero in the excerpt. An intentional shadow lift can trigger the brightness warning. Local detail, identity and short glitches can escape these checks. Keep your original.

## Options

Put options after `enhance-video` and before the video. For example: `enhance-video --fps 60 --faces ` then drag the video.

| Option | What it does |
|---|---|
| `--preview` | Only a 10-second test piece. `--preview-seconds 20` makes it longer; `--start 90` starts it 90 seconds in. |
| `--evidence` | A faithful copy with no AI at all (see above). |
| `--res 720`, `1440` or `2160` | Target size. The default is `1080` (Full HD). `--scale 2` (or `3`, `4`) makes it exactly that many times bigger instead. |
| `--fps 60` | Very smooth motion (adds AI in-between frames). Also `50`, `30`, `25`, `24`, `keep`, or `auto` (the default: low frame rates go to 30). |
| `--faces` | Turns AI face repair on. Off by default. |
| `--face-fidelity 0.6` | With `--faces`: stronger face repair. Higher numbers, up to `1`, keep faces closer to the original. Default `0.8`. |
| `--shadows strong` | Lifts dark areas more (a backlit room, a dark corner). `--shadows gentle` lifts shade in well-lit video a little. `--shadows off` leaves them. |
| `--ai-4x` | Always uses the 4× AI upscaler. Slower; on very noisy night video it can look a little smoother in plain areas. |
| `--ai-free` | Lets the AI upscaler draw freely: crisper texture, but it can add streaks and change how faces look. Off by default. |
| `--faster` | Saves time, with small picture differences. On an Apple chip with 16 GB or more, noisy, soft or compressed 8-bit video from 640×360 to 1920×1088 goes through this project's own network, which cleans and enlarges it in one go from five frames at a time (`tools/own/own80.pth`, `own80_dim.pth` for dim video with little noise and `own80_soft.pth` for soft video; made for this app and not downloaded by `install.sh`, so without the first two the way below is used, and without the third soft video uses the first). Clean video, strong grain in good light, `--cleanup full` and lower `--ai-mix` values keep the way below too. There, upscaling uses a lighter network (realesr-general-x4v3), about three times as fast at 2x and more at 4x; in tests against real footage it came at least as close, but it draws small details differently, and very small text enlarged 3x a little worse (`--ai-4x` keeps the larger one). Well-lit video with light noise skips the separate noise removal, because the lighter network smooths that noise by itself: about half the time, and the plan and the report say so (`--cleanup full` always keeps the step; dark, noisy or badly compressed video keeps it too). Otherwise noise removal takes about a quarter less time at any size; for 4K, and for well-lit video below 1080p that is enlarged, it cleans a half-size picture and puts the fine detail back, about 4 times faster (the faintest lines can disappear; `--cleanup full` keeps the whole size below 4K). Video up to 1280×720 (up to 1920×1088 on an M5 or later with 24 GB) is upscaled on the Neural Engine, while the graphics chip removes noise or upscales a share of the frames itself. Repair faces takes about two thirds less time: the Neural Engine repairs every second face. In-between frames from 1280×720 up take a little under half the time (about a sixth at 4K), with macOS 15.4 or newer, and follow fast hands better. On 4K very thin, faint lines can soften. Any problem along the way switches to the standard way. Video with heavy grain keeps the larger upscaling network. On in the app since 1.30; here it is off by default. The Neural Engine kind needs the files in `tools/faster`, which `install.sh` does not download; it makes a copy for each new size there the first time, and one for faces (220 MB). Film stored at 30 frames a second repeats every fourth picture; Faster works on each picture once. |
| `--slow 2` | Slow motion: `2` plays at half speed, `4` at a quarter. Uses the video's own pictures where there are enough (60 fps phone video at half speed needs no others) and AI in-between frames for the rest. The sound is slowed too, at the same pitch. |
| `--prores` | Saves as ProRes 422 HQ in a `.mov`, for Final Cut and other editing programs. Files are often 10 to 30 times larger. The picture is the same as in the MP4, only packed with less loss. |
| `--combine` | For noisy video: averages each frame with its neighbours, where they show the same thing, before noise removal. Recovers real detail and calms flicker (more so with macOS 26 or newer). Up to 2560×1440. Adds a little time, and a second temporary copy on disk. Very grainy video gets it by itself. |
| `--no-combine` | Never combines frames. |
| `--ai-mix 0.75` | Less "AI look": keeps some of the original texture. Default `1.0`. |
| `--model video` | The video upscaler (RealBasicVSR): uses neighbouring frames. Slower than the default on most clips since the default got quicker, and on dark, noisy clips it can paint dark blotches over faces and smear clothes. Only for clips where it looks right in a `--preview`. |
| `--model auto` | The default: the photo upscaler (`--model real`). Small, grainy or night video (up to 1024×576) also gets a third (640×360 and up) to half (320×180) of its picture from Rebuild, if its files are installed (24 GB of memory): closer to the real picture, with eyes and hair back, in nearly three times the time. `--model real` leaves that out. |
| `--model rebuild` | For small, blurry or damaged video: a large AI (RelayVSR) redraws one frame in 15 and a small one carries it through the rest. Hair, faces, cloth and text come out far clearer, also in dark and noisy video. It invents that detail, so faces and small text can change; the broad colours stay the video's own. Slow: about 0.3 s a frame from 320×180, 1 s from 640×360. Needs a Mac with 24 GB of memory and a 10 GB download (`./install.sh --rebuild`). With `--faces`, half of each face comes from the face repair: usually closer to the real person, a little softer, about half a second a frame more. Grainy, tape and very dark grainy video is lightly cleaned and combined with its neighbouring frames first. |
| `--model fast` | Fastest, but smoother and a bit "painted" on real footage. `--model anime` is for cartoons. |
| `--model lanczos` | No AI upscaler: plain resizing that invents nothing. Softer, but true to the source. |
| `--cleanup full` | Strongest AI clean-up. Also `light` and `off`. Default is automatic: in well-lit video with even grain and a high bitrate it leaves part of the grain where the picture has texture, because fine detail goes with it, and night video without heavy damage gets the light one; `full` cleans everything. |
| `--stabilize` | Reduces camera shake from hand-held video. Uses two-pass stabilization when available. Basic stabilization crops about 6% to hide moving edges. Not needed for fixed cameras. |
| `--denoise strong` | Extra classic noise filter on top. Also `light`, `medium`, `off`. Default is automatic. |
| `--grain 3` | Adds light film grain back, for a natural look. |
| `--sharpen 0` | No final sharpening, and soft video isn't corrected. Default `0.3`, up to `1`. At the default the tool measures how soft the video is: already sharp video gets no sharpening, and soft video has its blur undone before the clean-up. |
| `--no-color` | Leaves brightness and colours as they are (turns off the night lift too). |
| `--softer-colors` | Makes all colours a third weaker and leaves the light alone. For night video whose faces come out too orange. |
| `--keep-audio` | Skips cleaning and levelling. As with `--evidence`, aligned compatible audio is copied for full exports. Previews and tracks with offset or unknown start times are encoded to AAC for sync. `--no-audio` leaves the sound out. |
| `--crf 14` | Higher picture quality and a bigger file. Default `17`; lower is better. |
| `--overwrite` | Allow replacement of existing results and reports. |
| `--out ~/Movies/new.mp4` | Choose where to save. |
| `--dry-run` | Show the plan, rough total runtime, peak disk use including output, and available space. With face repair, compare one and two faces per frame. No export is created. |
| `--chunk-seconds 4` | Reduce temporary frame storage by processing shorter parts. Default is 10 seconds. |
| `--keep-temp` | Keep the temporary files (for troubleshooting). |

Drag several videos to run them in order. If any destination conflicts with an input or another output, the batch stops before starting. Once processing begins, a failed file is reported and the remaining files continue.

To see every option: `enhance-video --help`

## If something goes wrong

| What you see | What to do |
|---|---|
| `command not found: enhance-video` | Close Terminal, open it again, and try again. Or use the full path: `~/video-enhance/enhance.sh` |
| "macOS cannot verify…" or the upscaler won't run | Open **System Settings → Privacy & Security**, scroll down, click **Open Anyway**. Then run `install.sh` again. |
| `Not enough free disk space` | Free up space, then run the same command again. The message says how much is needed. |
| `This is an HDR video` | Newer phones record HDR. Run `brew install ffmpeg-full` once (a large download), then the same command again. |
| `Already exists` | Pick a different name with `--out`. Use `--overwrite` only to replace an existing video and report intentionally. |
| `Input or output path conflict` | Separate the files or choose distinct destinations. Check for matching stems such as `trip.mov` and `trip.mp4`. |
| `Cannot read` or `Can't find the file` | Download the entire source locally, check that it opens and drag it into Terminal again. |
| A preview starts beyond the end | Use `--preview --start 0` to begin at the first frame. Times are in seconds. |
| The final check fails repeatedly | Test a short preview. Use a different `--out` name to rebuild from scratch and preserve earlier work. |
| A hidden work folder is mentioned | Use the log path to locate that specific folder. In Finder press **Command + Shift + .** to show hidden files. Only move it to Trash if the job has stopped and you no longer need to resume it. |
| It says "using the processor for the rest of this video" | Nothing to do. The upscaler couldn't use the graphics chip, so it runs on the processor: the same picture, about 10 times slower. Restarting the Mac usually fixes it for next time. |
| It says "switching to the standard upscaler program" | Nothing to do. The faster upscaler had a problem, so an older program finishes the job. Its picture is very close but not identical, and the faithful step still keeps faces as they were. |
| It says "switching to the backup upscaler" | It still works, just slower. The main upscaler couldn't reach the graphics chip. Restart the Mac and try again. |
| Face repair fails, or says it is "using the processor" and is very slow | Leave out `--faces`, or run `install.sh` again. |
| Faces look different from the real person (with `--faces`) | Compare a preview without `--faces` using a different output name. |
| Night video looks too bright or too dark | Add `--no-color` to keep the original brightness. |
| It's too slow | Use `--model fast` and `--res 720`. |
| The picture looks plastic or painted | Use `--cleanup light`, or `--ai-mix 0.75`, or add `--grain 3`. |
| Colours look wrong | Add `--no-color`. |
| Anything else | If a log path appears, open the log and check the last error. It may include personal filenames and paths. Review it before sharing. |

## Good to know

- The video goes out as MP4 (H.264), so it plays on any phone, Mac, PC or TV.
- If a file contains multiple video tracks, the enhancer uses the first picture track in file order and skips attached cover art. The chosen stream is shown in the plan. Select and export a different angle in a video editor before enhancing it.
- For large videos a few measured numbers are kept in `~/Library/Caches/video-enhance`, so the next preview starts sooner. No pictures, names or places. You can delete that folder at any time.
- Black bars are left out of the AI's work and put back at the end, unless something appears in them.
- Temporary files go in a hidden folder next to the output (its name starts with a dot). They are deleted when the video finishes. If a run stops early, they stay so the next run can pick up where it stopped; delete that folder if you give up on the video.
- Everything is installed in the folder `video-enhance` in your home folder.
- **Licences:** SCUNet (Apache-2.0), RealBasicVSR (Apache-2.0), Real-ESRGAN (BSD-3) and RIFE (MIT) are free to use, also for business. CodeFormer's and DicFace's licence (S-Lab 1.0) allows **non-commercial use only**. Family and personal videos are fine. Face repair is off by default; if you'll sell or use the results for business, don't add `--faces`. Details: `THIRD-PARTY-NOTICES.md` in the download.

## Update or reinstall

Finish or stop active jobs first. Use the installer from the source checkout containing the changes you want. For a local checkout at `~/video-enhance-git`, run the following in Terminal.

```bash
bash ~/video-enhance-git/video-enhance/install.sh
enhance-video --help
```

For a downloaded release, follow the setup steps using its extracted folder. Setup replaces installed scripts. Back up local edits first. Unpublished changes in a local checkout may be absent from the downloaded release.

## Remove it

Stop active jobs. Run `ls -l "$(brew --prefix)/bin/enhance-video"` and check that the link points to your installed `enhance.sh`. Remove that link with `unlink "$(brew --prefix)/bin/enhance-video"`. In Finder, review `~/video-enhance` for files you want to keep, then move the installed folder to Trash. Homebrew, FFmpeg, Python, source checkouts and work folders elsewhere remain on the Mac.

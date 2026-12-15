# Video enhancer for Mac

Makes old videos look and sound better, with one command. It's free and runs on your Mac.

What it does, automatically:

- **AI clean-up (SCUNet):** removes blocky compression, speckles and noise before anything is made bigger. This matters most for security and doorbell camera footage, which is squeezed very hard.
- **Night brightness lift:** dark clips get a steady, natural brightness setting. It keeps blacks dark, eases bright spots instead of blowing them out, tones colours down as it brightens, and doesn't pump from frame to frame. When the lighting really changes partway (lights switched off, a lamp turned on), each part gets its own setting, so bright parts are left alone and only the dark parts are lifted.
- **Dark areas in uneven light:** when part of the picture is in shadow (a room lit from behind by a bright window, a corner the light doesn't reach), those areas are lifted area by area, while areas that are already bright stay as they are, so the window doesn't turn white. Each area is about a fifth of the picture tall, so a whole head and body get the same lift and faces keep their look. An area counts as in shadow only when nothing near it is brightly lit either: in a well-lit room, black clothes, dark hair or a dark sofa are left as they are. Video that is dark all over gets the night lift above instead. `--shadows strong` lifts more; `--shadows off` leaves them.
- **AI upscaling (Real-ESRGAN):** makes small video bigger and sharper on the Mac's graphics chip. When the video only needs to grow by up to 2¼ times (for example 1280×720 or 862×454 to 1080p), a lighter 2× version is used: about 4 times faster, and in testing it kept faces at least as well. Bigger enlargements use the 4× version (`--ai-4x` always uses it). Left to itself, an AI upscaler draws texture the camera didn't record: in testing it painted streaks across faces and changed how eyes looked. So its picture is kept to the video's own shapes, and its fine detail is never stronger than the video's own; smooth skin stays smooth. `--ai-free` turns that off. A second, video-based upscaler (RealBasicVSR, `--model video`) uses several neighbouring frames together. On a Mac it is faster, but on dark, noisy footage it can paint blotches over faces, so it is off unless you ask for it. `--model lanczos` uses no AI at all.
- **AI face repair (CodeFormer), off unless you add `--faces`:** makes faces crisper. The face's shapes (eyes, brows, mouth, outline) are taken from your original video, only enlarged, not from the AI; the face AI only adds fine detail, and only where it agrees with the original. Even so, that fine detail is drawn by the AI from faces it has learned, so it can add detail the camera never recorded. That's why it's off by default.
- **Smoother motion:** adds AI in-between frames to jerky low-frame-rate video, with RIFE (7.5 fps camera video becomes 30 fps). These frames are made up by the AI. Cameras that skip frames (repeating the last picture instead) get those gaps filled at the right moment too, so motion stays even instead of stopping and jumping. This happens even when the frame rate stays the same, for example a 25 fps camera that only sends 15 real pictures a second.
- **If a video may be needed as evidence** (police, insurance, court), always keep the original, and make a copy with `--evidence`. That uses no AI at all: plain resizing, no clean-up, no face repair, no new frames, no colour or brightness changes, no sharpening, and the sound isn't cleaned or levelled. A few things still change, because a normal MP4 needs them, and the plan lists them when they happen: frames a camera skipped are filled by repeating the last real picture; interlaced video (old DVD, camcorder) is deinterlaced; HDR video is converted to normal colours; and sound in a format an MP4 can't hold (many security cameras record G.711) is converted to AAC, which keeps the sound but not the exact file data. The picture is re-encoded too, so the original file is always the real evidence.
- **Other fixes:** interlacing lines, stretched pictures, full-range camera levels, faded or tinted colours, and optional shake removal (`--stabilize`).
- **Better sound:** removes hum and hiss when it finds them, and evens out the volume (aiming for -16 LUFS, a normal level for phones and laptops). A very quiet recording that is mostly background noise is lifted only part of the way, so the noise isn't turned up loud. The summary shows the level it reached.

It measures each video first (brightness, noise, how hard it was compressed, hum, hiss) and decides each step from those measurements, so a clean, bright video gets far less done to it than a dark, blocky one. The plan is printed before it starts, and at the end it shows a before/after table.

## Set it up (once)

1. Put this folder somewhere easy, like your **Downloads** folder. Keep all the files together.
2. Open **Terminal**: press **Command + Space**, type `Terminal`, press **Return**.
3. Type `bash ` (with a space after it). Don't press Return yet.
4. Drag the file **install.sh** from the folder onto the Terminal window.
5. Press **Return**.
6. If it asks for your Mac password, type it and press **Return**. Nothing shows on screen while you type. That's normal.
7. Wait until it says **All set ✅**. It downloads about 3 GB.

If you see an error, read the line under ❌. It says what to do. Running `install.sh` again is always safe.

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

Keep the Mac plugged in. The AI steps are slow, and the window shows how much time is left. As a rough guide, on a 14-inch MacBook Pro (Apple M6), a 10-second preview of a small camera clip (862×454, 7.5 fps, made 1080p at 30 fps) takes about 2 minutes; a 1280×720 camera clip at 15 real pictures a second, made 1080p, takes about 4 minutes; a 1080p day clip that needs no upscaling takes about 1 minute. `--model fast` is much quicker for a first look. The summary's "Time taken" line shows how long each part took (clean-up, upscale, in-between frames, encoding).

**To stop:** press **Control + C**. Run the same command again later and it carries on where it stopped.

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
| `--shadows strong` | Lifts dark areas more (a backlit room, a dark corner). `--shadows off` leaves them. |
| `--ai-4x` | Always uses the 4× AI upscaler. Slower; on very noisy night video it can look a little smoother in plain areas. |
| `--ai-free` | Lets the AI upscaler draw freely: crisper texture, but it can add streaks and change how faces look. Off by default. |
| `--ai-mix 0.75` | Less "AI look": keeps some of the original texture. Default `1.0`. |
| `--model video` | The video upscaler (RealBasicVSR): uses neighbouring frames. About 3× faster than the default on a Mac, but on dark, noisy clips it can paint dark blotches over faces and smear clothes. Only for clips where it looks right in a `--preview`. |
| `--model fast` | Fastest, but smoother and a bit "painted" on real footage. `--model anime` is for cartoons. |
| `--model lanczos` | No AI upscaler: plain resizing that invents nothing. Softer, but true to the source. |
| `--cleanup full` | Strongest AI clean-up. Also `light` and `off`. Default is automatic. |
| `--stabilize` | Reduces camera shake from hand-held video. With Homebrew's ffmpeg this is ffmpeg's basic steadying, and the picture is zoomed in about 6% to hide the moving edges. Not needed for fixed cameras. |
| `--denoise strong` | Extra classic noise filter on top. Also `light`, `medium`, `off`. Default is automatic. |
| `--grain 3` | Adds light film grain back, for a natural look. |
| `--sharpen 0` | No final sharpening. Default `0.3`, up to `1`. |
| `--no-color` | Leaves brightness and colours as they are (turns off the night lift too). |
| `--keep-audio` | Leaves the sound as it is (copied unchanged when the file allows it). `--no-audio` leaves the sound out. |
| `--crf 14` | Higher picture quality and a bigger file. Default `17`; lower is better. |
| `--out ~/Movies/new.mp4` | Choose where to save. |
| `--dry-run` | Only measure the video and print the plan. |
| `--keep-temp` | Keep the temporary files (for troubleshooting). |

You can drag several videos at once. They are done one after another.

To see every option: `enhance-video --help`

## If something goes wrong

| What you see | What to do |
|---|---|
| `command not found: enhance-video` | Close Terminal, open it again, and try again. Or use the full path: `~/video-enhance/enhance.sh` |
| "macOS cannot verify…" or the upscaler won't run | Open **System Settings → Privacy & Security**, scroll down, click **Open Anyway**. Then run `install.sh` again. |
| `Not enough free disk space` | Free up space, then run the same command again. The message says how much is needed. |
| `This is an HDR video` | Newer phones record HDR. Run `brew install ffmpeg-full` once (a large download), then the same command again. |
| It stopped with an error and mentions a hidden work folder | Running the same command again carries on from where it stopped. If you'd rather give up on that video, delete the folder with the `rm -rf` line it shows, to free the space. |
| It says "using the processor for the rest of this video" | Nothing to do. The upscaler couldn't use the graphics chip, so it runs on the processor: the same picture, about 10 times slower. Restarting the Mac usually fixes it for next time. |
| It says "switching to the standard upscaler program" | Nothing to do. The faster upscaler had a problem, so an older program finishes the job. Its picture is very close but not identical, and the faithful step still keeps faces as they were. |
| It says "switching to the backup upscaler" | It still works, just slower. The main upscaler couldn't reach the graphics chip. Restart the Mac and try again. |
| Face repair fails, or says it is "using the processor" and is very slow | Leave out `--faces`, or run `install.sh` again. |
| Faces look different from the real person (with `--faces`) | Run it again without `--faces`, and tell Claude which video, so it can be fixed. |
| Night video looks too bright or too dark | Add `--no-color` to keep the original brightness. |
| It's too slow | Use `--model fast` and `--res 720`. |
| The picture looks plastic or painted | Use `--cleanup light`, or `--ai-mix 0.75`, or add `--grain 3`. |
| Colours look wrong | Add `--no-color`. |
| Anything else | Each error ends with "Full details:" and a file path. Send that file to Claude for help. |

## Good to know

- The video goes out as MP4 (H.264), so it plays on any phone, Mac, PC or TV.
- Temporary files go in a hidden folder next to the output (its name starts with a dot). They are deleted when the video finishes. If a run stops early, they stay so the next run can pick up where it stopped; delete that folder if you give up on the video.
- Everything is installed in the folder `video-enhance` in your home folder.
- **Licences:** SCUNet (Apache-2.0), RealBasicVSR (Apache-2.0), Real-ESRGAN (BSD-3) and RIFE (MIT) are free to use, also for business. CodeFormer's licence (S-Lab 1.0) allows **non-commercial use only**. Family and personal videos are fine. Face repair is off by default; if you'll sell or use the results for business, don't add `--faces`. Details: `THIRD-PARTY-NOTICES.md` in the download.

## Update to a new version

1. Open **Terminal**.
2. Copy this line, paste it, and press **Return**:

```
cd ~/Downloads && curl -L -o video-enhance.zip https://github.com/pantheosdev/video-enhance/archive/refs/heads/main.zip && unzip -oq video-enhance.zip && bash video-enhance-main/video-enhance/install.sh
```

3. Wait until it says **All set ✅**.

Your videos and settings aren't touched. Running it again is always safe.

## Remove it

1. In Terminal, run: `rm -rf ~/video-enhance`
2. Then run: `rm "$(brew --prefix)/bin/enhance-video"`

This deletes the tools for good. Your videos aren't touched. Homebrew, ffmpeg and Python stay installed; remove them with `brew uninstall ffmpeg python@3.12` if you don't need them.

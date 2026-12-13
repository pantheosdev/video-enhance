# Video enhancer for Mac

Makes old videos look and sound better, with one command. It's free and runs on your Mac.

What it does, automatically:

- **AI clean-up (SCUNet):** removes blocky compression, speckles and noise before anything is made bigger. This matters most for security and doorbell camera footage, which is squeezed very hard.
- **Night brightness lift:** dark clips get one steady, natural brightness setting for the whole clip. It keeps blacks dark, eases bright spots instead of blowing them out, tones colours down as it brightens, and uses the same setting for every frame so the brightness doesn't pump.
- **AI upscaling (Real-ESRGAN):** makes small video bigger and sharper on the Mac's graphics chip. A second, video-based upscaler (RealBasicVSR, `--model video`) uses several neighbouring frames together; it is much slower, so try it on a preview first.
- **AI face repair (CodeFormer):** makes faces a little crisper without changing who they are. The face's shapes (eyes, brows, mouth, outline) always come from your video; the AI only adds fine detail, and only where it agrees with your video. On blurry faces it therefore changes very little, on purpose. It skips faces too small to repair, and follows each face from frame to frame so nothing flickers.
- **Smoother motion:** adds AI in-between frames to jerky low-frame-rate video, with RIFE (7.5 fps camera video becomes 30 fps). These frames are made up by the AI.
- **If a video may be needed as evidence** (police, insurance, court), always keep the original, and make the copy with `--fps keep --no-faces --cleanup light`, so nothing is made up.
- **Other fixes:** interlacing lines, stretched pictures, faded or tinted colours, and optional shake removal (`--stabilize`).
- **Better sound:** removes hum and hiss and sets a steady volume.

It measures each video first (brightness, noise, how hard it was compressed) and only does what that video needs. At the end it shows a before/after table.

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

Keep the Mac plugged in. The AI steps are slow, and the window shows how much time is left. As a rough guide, before the clean-up step was added, a 10-second security-camera preview took about 7½ minutes on a 14-inch MacBook Pro; the clean-up adds to that. Each run's summary shows the real time taken, so run a preview first.

**To stop:** press **Control + C**. Run the same command again later and it carries on where it stopped.

## Options

Put options after `enhance-video` and before the video. For example: `enhance-video --fps 60 --no-faces ` then drag the video.

| Option | What it does |
|---|---|
| `--preview` | Only a 10-second test piece. |
| `--res 720`, `1440` or `2160` | Target size. The default is `1080` (Full HD). |
| `--fps 60` | Very smooth motion (adds AI in-between frames). Also `30`, `25`, `24`, or `keep`. |
| `--no-faces` | Turns face repair off. |
| `--face-fidelity 0.6` | Stronger face repair. Higher numbers, up to `1`, keep faces closer to the original. Default `0.8`. |
| `--ai-mix 0.75` | Less "AI look": keeps some of the original texture. Default `1.0`. |
| `--model video` | The video upscaler (RealBasicVSR): uses neighbouring frames, so detail can be steadier. Much slower, and it hasn't been timed on a Mac graphics chip yet. Try it with `--preview` first. |
| `--model fast` | Fastest, but smoother and a bit "painted" on real footage. `--model anime` is for cartoons. |
| `--cleanup full` | Strongest AI clean-up. Also `light` and `off`. Default is automatic. |
| `--stabilize` | Removes camera shake. |
| `--denoise strong` | Extra classic noise filter on top. Also `light`, `medium`, `off`. Default is automatic. |
| `--grain 3` | Adds light film grain back, for a natural look. |
| `--no-color` | Leaves brightness and colours as they are (turns off the night lift too). |
| `--keep-audio` | Leaves the sound as it is. |
| `--out ~/Movies/new.mp4` | Choose where to save. |

You can drag several videos at once. They are done one after another.

To see every option: `enhance-video --help`

## If something goes wrong

| What you see | What to do |
|---|---|
| `command not found: enhance-video` | Close Terminal, open it again, and try again. Or use the full path: `~/video-enhance/enhance.sh` |
| "macOS cannot verify…" or the upscaler won't run | Open **System Settings → Privacy & Security**, scroll down, click **Open Anyway**. Then run `install.sh` again. |
| `Not enough free disk space` | Free up space. Or add `--chunk-seconds 4` to use less temporary space. |
| It says "switching to the backup upscaler" | It still works, just slower. The main upscaler couldn't reach the graphics chip. Restart the Mac and try again. |
| Face repair fails, or says it is "using the processor" and is very slow | Add `--no-faces`, or run `install.sh` again. |
| Faces look different from the real person | Use `--no-faces`, and tell Claude which video, so it can be fixed. |
| Night video looks too bright or too dark | Add `--no-color` to keep the original brightness. |
| It's too slow | Use `--model fast` and `--res 720`. |
| The picture looks plastic or painted | Use `--cleanup light`, or `--ai-mix 0.75`, or add `--grain 3`. |
| Colours look wrong | Add `--no-color`. |
| Anything else | Each error ends with "Full details:" and a file path. Send that file to Claude for help. |

## Good to know

- The video goes out as MP4 (H.264), so it plays on any phone, Mac, PC or TV.
- Temporary files go in a hidden folder next to the output (its name starts with a dot). They are deleted when the video finishes. If a run stops early, they stay so the next run can pick up where it stopped; delete that folder if you give up on the video.
- Everything is installed in the folder `video-enhance` in your home folder.
- **Licences:** SCUNet (Apache-2.0), RealBasicVSR (Apache-2.0), Real-ESRGAN (BSD-3) and RIFE (MIT) are free to use. CodeFormer's licence (S-Lab 1.0) allows **non-commercial use only**. Family and personal videos are fine. If you'll sell or use the results for business, add `--no-faces`.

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

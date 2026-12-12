# Video enhancer for Mac

Makes old videos look and sound better, with one command. It's free and runs on your Mac.

What it does, automatically:

- **Picture clean-up:** removes noise and blocky compression, fixes interlacing lines, fixes stretched pictures, evens out brightness, contrast and faded or tinted colours.
- **AI upscaling:** makes the picture bigger and sharper, up to Full HD (1080p), with Real-ESRGAN.
- **AI face repair:** makes faces clearer, with CodeFormer. It's set to stay close to the real face.
- **Smoother motion:** adds AI in-between frames to jerky low-frame-rate video, with RIFE.
- **Better sound:** removes hum and hiss and sets a steady volume.

It measures each video first and only does what that video needs. At the end it shows a before/after table.

## Set it up (once)

1. Put this folder somewhere easy, like your **Downloads** folder. Keep all the files together.
2. Open **Terminal**: press **Command + Space**, type `Terminal`, press **Return**.
3. Type `bash ` (with a space after it). Don't press Return yet.
4. Drag the file **install.sh** from the folder onto the Terminal window.
5. Press **Return**.
6. If it asks for your Mac password, type it and press **Return**. Nothing shows on screen while you type. That's normal.
7. Wait until it says **All set ✅**. It downloads about 2–3 GB.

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

Keep the Mac plugged in. The AI steps are slow, and the window shows how much time is left.

**To stop:** press **Control + C**. Run the same command again later and it carries on where it stopped.

## Options

Put options after `enhance-video` and before the video. For example: `enhance-video --fps 60 --no-faces ` then drag the video.

| Option | What it does |
|---|---|
| `--preview` | Only a 10-second test piece. |
| `--res 720`, `1440` or `2160` | Target size. The default is `1080` (Full HD). |
| `--fps 60` | Very smooth motion (adds AI in-between frames). Also `30`, `25`, `24`, or `keep`. |
| `--no-faces` | Turns face repair off. |
| `--face-fidelity 0.5` | Stronger face repair. Higher numbers, up to `1`, keep faces closer to the original. Default `0.7`. |
| `--ai-mix 0.75` | Less "AI look": keeps some of the original texture. Default `1.0`. |
| `--model fast` | Faster upscaler, a bit less detail. `--model anime` is for cartoons. |
| `--denoise strong` | More noise clean-up. Also `light`, `medium`, `off`. Default is automatic. |
| `--grain 3` | Adds light film grain back, for a natural look. |
| `--no-color` | Leaves brightness and colours as they are. |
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
| Faces look fake or "too perfect" | Use `--face-fidelity 0.9`. |
| The picture looks plastic or painted | Use `--ai-mix 0.75`, or add `--grain 3`. |
| Colours look wrong | Add `--no-color`. |
| Anything else | Each error ends with "Full details:" and a file path. Send me that file and I'll help. |

## Good to know

- The video goes out as MP4 (H.264), so it plays on any phone, Mac, PC or TV.
- Temporary files go in a hidden folder next to the output and are deleted at the end.
- Everything is installed in the folder `video-enhance` in your home folder.
- **Licences:** Real-ESRGAN (BSD-3) and RIFE (MIT) are free to use. CodeFormer's licence (S-Lab 1.0) allows **non-commercial use only**. Family and personal videos are fine. If you'll sell or use the results for business, add `--no-faces`.

## Remove it

1. In Terminal, run: `rm -rf ~/video-enhance`
2. Then run: `rm "$(brew --prefix)/bin/enhance-video"`

This deletes the tools for good. Your videos aren't touched. Homebrew, ffmpeg and Python stay installed; remove them with `brew uninstall ffmpeg python@3.12` if you don't need them.

# Cuts between dark scenes, 21 December 2026

ffmpeg's scene score shrinks with brightness, so the fixed limit of 0.32 missed most cuts between dark scenes and the in-between frame melted both together. collect.py measures real shots spliced together at four brightness levels with and without noise, and unspliced shots (as they are, dark, with skipped frames, flashes and shaking). compare_rules.py compares rules.

The rule also needs most of the picture to change: at least 61% did at every real cut, 6% for a bar moving over a plain background (compare_rules.py).

The fixed limit found 59 of 200 cuts, the chosen rule 189, with nothing added in unspliced footage at normal brightness. Looser rules reached 195 but also marked fast pans. The clips came from media that ships with macOS, iMovie and GarageBand, not included.

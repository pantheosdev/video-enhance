# Face region experiment

The patch is for a private copy of face_repair.py. Copy region.py beside it. The optional --region flag takes left, top, right and bottom in the range 0 to 1, measured from the top left of the frame. All five detected landmarks must be inside the rectangle. The output blends back to the input within 16 pixels of its boundary. This is a fixed area. Anyone entering it can be selected.

On the 24-frame Paris test, all-face repair took 15.63 seconds (36 faces). The left half took 7.81 seconds (12 faces) and the right took 11.74 seconds (24 faces). These are single worker runs including startup. Each selection preserved every input pixel outside its half. All interior channels matched all-face repair away from the feathered edge. This applies only to the lossless face stage. Subsequent resampling, motion synthesis and encoding can affect pixels outside the region.

The inputs were frames 150–161 and 1493–1504 of the mixed-light stress file, decoded directly to PNG with a cut at 12. The second group was dark. The left face was missed on that entire group even in the all-face control without prior cleanup or lifting. No detection threshold was lowered. This test does not establish reliable identity selection during crossings or occlusions. Keep experimental.

To reproduce in an empty lab folder, copy the worker and helper, apply region.patch to the worker and set the engine path. The final check also requires compare_regions.py in that folder.

~~~sh
engine="$HOME/video-enhance"
mkdir source
ffmpeg -v error -i "$engine/previews/hd/1.5/stress/sample.mp4" -vf "select='between(n,150,161)+between(n,1493,1504)'" -fps_mode passthrough -frames:v 24 source/%08d.png
echo '{"cuts":[12],"end":24}' >timeline.json
run_region_trial() {
    output="$1"
    shift
    "$engine/venv/bin/python" face_repair.py source --codeformer-dir "$engine/tools/CodeFormer" --device mps --output "$output" --timeline timeline.json "$@"
}
run_region_trial all
run_region_trial left --region 0 0 0.5 1
run_region_trial right --region 0.5 0 1 1
"$engine/venv/bin/python" compare_regions.py
~~~

## Corrected detection, December 17

The earlier results describe the previous detector. A second trial with cleanup and a brightness lift also missed the left face. Inspection showed that the bundled landmark helper used the distance between one eye and the nose for the horizontal part of its eye filter. Changing detection resolution alone to 720 or 896 did not fix it. New jobs measure both eyes in face_repair.py.

After that correction, the prepared group yielded 48 repairs across 24 frames. The left and right trials each repaired 24 faces in 11.73 and 11.83 seconds, compared with 19.32 seconds for all faces. The selected interiors matched all-face repair, and all pixels outside the selected rectangles matched the inputs. The updated patch applies to the corrected worker. The second trial used the same source frames with full SCUNet and the per-section tone list saved in previews/hd/1.6/eyes/prior/tones.json. Rectangular selection remains a lab feature.

# 10-bit encoder probe

Run precision.py with the engine Python in an empty scratch folder. The script uses FFmpeg to generate a 48-frame limited-range 10-bit ramp and lossless audio, then checks output timing, decoded audio and color metadata. The ramp spans codes 64 to 940 and contains 877 distinct values.

| Format | Center row levels | Mean absolute luma error in 10-bit levels | File bytes |
|---|---:|---:|---:|
| H.264 High, 8-bit | 220 | 1.135 | 57,434 |
| HEVC Main 10 | 870 | 0.120 | 48,474 |
| ProRes 422 HQ | 877 | 0.000 | 3,123,532 |

All three files retained limited range and BT.709 signaling after explicitly setting frame properties. They preserved all 48 timestamps and the decoded 48 kHz audio. The synthetic ramp is unusually compressible. These sizes do not predict real footage. The app still has an 8-bit AI output stage. This probe bypasses it and does not establish 10-bit end-to-end support or HDR preservation.

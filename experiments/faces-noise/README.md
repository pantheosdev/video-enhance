# Which face repair for noisy video, 21 December 2026

Two bundled CodeFormer sample pictures with small movement, darkened, given noise and compressed. Both ways were scored against the true face, with brightness evened out. The new way (from the uncleaned video) wins with mild noise and loses with strong noise, more so after brightening. Rule: noise under 6, or under 2 with at least 0.05 bits per pixel when the picture is brightened. PSNR understates the coloured blotches; tests/faithful.py catches them.

```
a_bright_4     old way 35.98 dB  from source 36.28 dB  gain +0.30 | colour error 1.86 -> 1.78 | clean-up of compression and noise: light (noise 0.8, 0.198 bits per pixel) | ['mixed lighting → gentle local shadow lift']
a_bright_10    old way 34.19 dB  from source 34.37 dB  gain +0.18 | colour error 2.13 -> 2.16 | clean-up of compression and noise: full (noise 5.0, 1.800 bits per pixel) | ['mixed lighting → gentle local shadow lift']
a_bright_18    old way 32.77 dB  from source 31.86 dB  gain -0.91 | colour error 2.48 -> 3.15 | clean-up of compression and noise: full (noise 11.5, 2.942 bits per pixel) | ['mixed lighting → gentle local shadow lift']
a_dim_6        old way 32.24 dB  from source 32.26 dB  gain +0.02 | colour error 3.37 -> 3.36 | clean-up of compression and noise: light (noise 1.4, 0.634 bits per pixel) | ['dark video → brightness lifted (middle grey 0.17 → 0.32), one steady']
a_dim_12       old way 31.77 dB  from source 31.44 dB  gain -0.33 | colour error 3.53 -> 3.70 | clean-up of compression and noise: full (noise 7.3, 2.298 bits per pixel) | ['dark video → brightness lifted (middle grey 0.16 → 0.32), one steady']
a_dark_3       old way 29.28 dB  from source 29.74 dB  gain +0.46 | colour error 5.45 -> 5.19 | clean-up of compression and noise: full (noise 0.3, 0.081 bits per pixel) | ['dark video → brightness lifted (middle grey 0.06 → 0.32), one steady']
a_dark_7       old way 29.37 dB  from source 29.06 dB  gain -0.31 | colour error 4.96 -> 4.84 | clean-up of compression and noise: light (noise 2.8, 1.185 bits per pixel) | ['dark video → brightness lifted (middle grey 0.06 → 0.25), one steady']
a_dark_12      old way 27.95 dB  from source 27.70 dB  gain -0.24 | colour error 6.37 -> 6.12 | clean-up of compression and noise: full (noise 6.9, 2.319 bits per pixel) | ['very dark, grainy footage → extra shadow grain cleanup around the br']
b_bright_4     old way 33.20 dB  from source 33.54 dB  gain +0.34 | colour error 2.29 -> 2.14 | clean-up of compression and noise: light (noise 0.7, 0.181 bits per pixel) | []
b_bright_10    old way 31.54 dB  from source 31.97 dB  gain +0.43 | colour error 2.99 -> 2.80 | clean-up of compression and noise: full (noise 4.7, 1.724 bits per pixel) | []
b_bright_18    old way 30.73 dB  from source 30.61 dB  gain -0.11 | colour error 3.19 -> 3.47 | clean-up of compression and noise: full (noise 10.8, 2.887 bits per pixel) | []
b_dim_6        old way 29.24 dB  from source 29.36 dB  gain +0.12 | colour error 2.58 -> 2.55 | clean-up of compression and noise: light (noise 1.5, 0.652 bits per pixel) | ['dark video → brightness lifted (middle grey 0.05 → 0.17), one steady']
b_dim_12       old way 27.72 dB  from source 27.83 dB  gain +0.11 | colour error 3.15 -> 3.27 | clean-up of compression and noise: full (noise 6.3, 2.220 bits per pixel) | ['dark video → brightness lifted (middle grey 0.05 → 0.17), one steady']
b_dark_3       old way 27.32 dB  from source 27.65 dB  gain +0.33 | colour error 4.27 -> 4.16 | clean-up of compression and noise: full (noise 0.2, 0.076 bits per pixel) | ['dark video → brightness lifted (middle grey 0.01 → 0.07), one steady']
b_dark_7       old way 26.46 dB  from source 26.36 dB  gain -0.10 | colour error 4.80 -> 4.87 | clean-up of compression and noise: light (noise 2.3, 1.120 bits per pixel) | ['dark video → brightness lifted (middle grey 0.01 → 0.05), one steady']
b_dark_12      old way 25.57 dB  from source 25.44 dB  gain -0.13 | colour error 5.42 -> 5.55 | clean-up of compression and noise: full (noise 5.8, 2.261 bits per pixel) | ['very dark, grainy footage → extra shadow grain cleanup around the br']
a_bright_6x150 old way 34.68 dB  from source 34.99 dB  gain +0.31 | colour error 2.24 -> 2.13 | clean-up of compression and noise: full (noise 0.6, 0.040 bits per pixel) | ['mixed lighting → gentle local shadow lift']
a_bright_6x60  old way 33.78 dB  from source 33.76 dB  gain -0.02 | colour error 2.33 -> 2.35 | clean-up of compression and noise: full (noise 0.4, 0.018 bits per pixel) | ['mixed lighting → gentle local shadow lift']
a_dim_6x150    old way 31.34 dB  from source 31.36 dB  gain +0.03 | colour error 3.72 -> 3.71 | clean-up of compression and noise: full (noise 0.5, 0.025 bits per pixel) | ['dark video → brightness lifted (middle grey 0.17 → 0.32), one steady']
a_dim_6x60     old way 30.34 dB  from source 30.18 dB  gain -0.16 | colour error 3.73 -> 3.83 | clean-up of compression and noise: full (noise 0.3, 0.011 bits per pixel) | ['dark video → brightness lifted (middle grey 0.17 → 0.32), one steady']
a_dark_6x150   old way 28.73 dB  from source 28.88 dB  gain +0.15 | colour error 5.53 -> 5.34 | clean-up of compression and noise: full (noise 0.4, 0.016 bits per pixel) | ['dark video → brightness lifted (middle grey 0.06 → 0.32), one steady']
a_dark_8x60    old way 27.41 dB  from source 27.42 dB  gain +0.01 | colour error 5.71 -> 5.63 | clean-up of compression and noise: full (noise 0.3, 0.007 bits per pixel) | ['dark video → brightness lifted (middle grey 0.06 → 0.32), one steady']
b_bright_6x150 old way 31.43 dB  from source 31.90 dB  gain +0.47 | colour error 3.03 -> 2.74 | clean-up of compression and noise: full (noise 0.6, 0.046 bits per pixel) | []
b_bright_6x60  old way 31.10 dB  from source 31.44 dB  gain +0.34 | colour error 3.06 -> 2.86 | clean-up of compression and noise: full (noise 0.4, 0.024 bits per pixel) | []
b_dim_6x150    old way 28.52 dB  from source 28.75 dB  gain +0.23 | colour error 2.98 -> 2.87 | clean-up of compression and noise: full (noise 0.5, 0.028 bits per pixel) | ['dark video → brightness lifted (middle grey 0.05 → 0.17), one steady']
b_dim_6x60     old way 27.80 dB  from source 27.92 dB  gain +0.12 | colour error 3.19 -> 3.12 | clean-up of compression and noise: full (noise 0.3, 0.014 bits per pixel) | ['dark video → brightness lifted (middle grey 0.05 → 0.17), one steady']
b_dark_6x150   old way 26.48 dB  from source 26.64 dB  gain +0.16 | colour error 4.42 -> 4.40 | clean-up of compression and noise: full (noise 0.3, 0.017 bits per pixel) | ['dark video → brightness lifted (middle grey 0.01 → 0.07), one steady']
b_dark_8x60    old way 24.84 dB  from source 24.86 dB  gain +0.03 | colour error 4.84 -> 4.90 | clean-up of compression and noise: full (noise 0.2, 0.008 bits per pixel) | ['dark video → brightness lifted (middle grey 0.01 → 0.07), one steady']
```

The scripts expect the scratch folders they were written with.

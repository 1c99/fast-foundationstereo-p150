# Samples

`synthetic_left.png` and `synthetic_right.png` are a rectified 640 x 480 stereo pair rendered by
`code/scripts/make_samples.py` from seeded noise: a ground plane whose disparity grows from 6 to 16 px towards the
bottom, a bar at 18 px, a disc at 24 px and a box at 36 px, each with its own texture. `synthetic_disp_gt.png` is the
ground-truth disparity of the left view as a 16-bit PNG (value = disparity * 64). No third-party image is involved;
the files are Apache-2.0 like the code that made them.

`synthetic.reference.json` holds the output of the fp32 CPU backend for this pair (disparity statistics, 30 x 40
block means, errors against the ground truth) and the sha256 of each file. The server smoke test compares the
served disparity with it.

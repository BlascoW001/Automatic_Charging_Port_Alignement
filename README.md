# Vision-Guided EV Charging Port Detection and Pose Alignment

Computer Vision module project — ENISO, AU 2026-2027
Supervisor: Dr. Ing. Hanen Akkari · Deadline: end of November 2026

## Overview

This project estimates the 3D pose of an EV charging port from a single
camera, so that a robotic arm could align and plug in a connector without
human intervention. It deliberately combines two approaches covered across
the module rather than relying on one technique, and compares them:

- **Classical pipeline** — camera calibration (ChArUco), an ArUco-marker
  baseline (`solvePnP`), and a markerless pipeline using Hough-circle /
  template-matching detection of the connector's pin geometry with
  `solvePnPRansac`, tracked across frames with a quaternion-based Kalman
  filter.
- **Deep-learning pipeline** — transfer learning on a pretrained CNN,
  fine-tuned to regress the same keypoints (heatmap-based) from a custom
  dataset.

Both are benchmarked against each other and against the stereo
template-matching baseline reported in Miseikis et al. (2017), *"3D Vision
Guided Robotic Charging Station for Electric and Plug-in Hybrid Vehicles"*
(arXiv:1703.05381) — with a lack of a physical robot arm substituted by a
simulated arm (PyBullet) driven by the pose stream.

## Repository structure

```
.
├── Project_Specification_CV_Charging_Port_Alignment.docx   # full spec sent to the supervisor
├── repurpose_evci.py                                       # rebuilds evci_repurposed/ from the raw EVCI-A zips
├── dataset_overview.ipynb                                  # sample-image grid + pandas table view of the dataset
├── sample_grid.png                                         # example output of the notebook's image grid
├── evci_repurposed/
│   ├── keypoints.csv            # image, split, and 3 keypoint coordinates (tracked)
│   ├── manifest.json            # which original EVCI file each image came from (tracked)
│   ├── coco_*.json              # same split, COCO box format (ignored — derived data, regenerate locally)
│   └── images/                  # actual images (ignored — not redistributed, see Dataset below)
└── References/                  # paper PDFs used for the baseline and the dataset
```

Note: `evci_repurposed/images/` and the `coco_*.json` files are git-ignored
on purpose (see **Dataset** below) — running `repurpose_evci.py` locally
regenerates them.

## Dataset

Built from the **EVCI dataset** (Kang et al., Seoul Tech —
[github.com/machinevision-seoultech/evci](https://github.com/machinevision-seoultech/evci),
arXiv:2112.05290): 4,153 real images of EV charging inlets (Chevy Bolt, Kia
Niro) across indoor, daytime, and night conditions, each labeled with three
box annotations — `HolePairLeft`, `HolePairRight`, `ACHole`.

Only the public **EVCI-A Validation + Test** splits were available (no
training split was published alongside them). `repurpose_evci.py`:

1. Merges those two splits (~1,900 labeled images).
2. Derives one keypoint per part as the center of its bounding box.
3. Keeps only images where all 3 parts are present (1,842 images).
4. Re-splits the result into a new 70/15/15 train/val/test set (seeded,
   reproducible) for this project's own use.

Raw images are **not redistributed in this repository**, in line with the
original dataset's terms — anyone reproducing this work should download
EVCI-A themselves and run `repurpose_evci.py` locally.

## Reproducing the dataset step

```bash
pip install pillow
# Place EVCI_A_set_Test/ and EVCI_A_set_Validation/ next to this script
python repurpose_evci.py
```

Then explore it with:

```bash
pip install matplotlib pillow pandas
jupyter notebook dataset_overview.ipynb
```

## Status

- [x] Project scoped and specified
- [x] Dataset sourced, repurposed, and re-split
- [x] Dataset sanity-checked (sample visualization + pandas summary)
- [ ] Camera calibration (ChArUco)
- [ ] Classical pipeline A — ArUco baseline
- [ ] Classical pipeline B — markerless pin-geometry detection + RANSAC PnP
- [ ] Quaternion-based Kalman filter tracking
- [ ] CNN pipeline — transfer learning + keypoint heatmap regression
- [ ] Comparative evaluation (classical vs. CNN vs. 2017 baseline)
- [ ] Simulated arm demo (PyBullet)
- [ ] Final report and presentation

## References

- J. Miseikis et al., "3D Vision Guided Robotic Charging Station for
  Electric and Plug-in Hybrid Vehicles," arXiv:1703.05381, 2017.
- B. Kang et al., EVCI dataset, Seoul Tech,
  [github.com/machinevision-seoultech/evci](https://github.com/machinevision-seoultech/evci),
  arXiv:2112.05290.

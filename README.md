# Vision-Guided EV Charging Inlet Localisation and Pose Estimation

Computer Vision module project, ENISO, academic year 2026-2027.
Author: Ghaith. Supervisor: Dr. Ing. Hanen Akkari. Submission: end of November 2026.

## 1. Summary

The project localises the charging inlet (CCS1) of an electric vehicle in a camera image and studies how its three-dimensional
pose can be estimated, as a step towards a robot arm that plugs in a connector without human intervention. Two approaches are
developed and compared on real photographs:

- **Track B, deep learning.** An ImageNet-pretrained convolutional backbone with a heatmap head regresses three keypoints:
  HL and HR (the two large DC contacts) and AC (the centre of the AC section). Six backbones are compared, and ConvNeXt-Tiny
  is selected.
- **Track A, classical geometry.** A Hough-circle detector finds the DC contacts. Pose estimation from the keypoints
  (perspective-n-point), an ArUco-marker baseline, a quaternion Kalman filter, and a simulated robot arm (PyBullet) are
  studied on synthetic images, because no physical camera or arm is available and the dataset carries no pose ground truth.

The main findings are summarised in Section 3, the method in Section 6, and the limitations in Section 9.

## 2. Objectives and scope

1. Localise HL, HR and AC in real images, and compare a classical pipeline with a deep-learning pipeline on the same test images.
2. Justify the choice of network by a controlled comparison of backbones, with declared protocols and a single test evaluation.
3. Study pose estimation from the keypoints: how many poses are compatible with three points, how sensitive the pose is to
   measurement noise, and what a marker-based baseline achieves.
4. Track the pose over time with a Kalman filter, and test whether temporal information resolves the pose ambiguity.
5. Demonstrate a closed loop in simulation: a camera carried by an arm approaches the inlet using the estimated pose.

## 3. Key results

- **Track B (real test images, 261 images, 3 seeds, mean error over HL, HR and AC):** ConvNeXt-Tiny reaches 7.35 ± 0.12 px,
  ResNet-34 7.84 ± 0.18 px and ResNet-18 8.36 ± 0.21 px, against 192.0 px for a baseline that ignores the image. The gap
  between ConvNeXt-Tiny and ResNet-18 (1.01 px) exceeds the 0.5 px threshold declared beforehand, but it is concentrated in
  one of the test scenes (Section 8).
- **Classical detector against CNN (real test images, HL and HR only):** with a failure defined as no detection or an error
  above a quarter of the contact spacing, ConvNeXt-Tiny fails on 13% of the images, ResNet-18 on 21%, the Hough detector
  on 52%, and a hybrid (detector seeded by the CNN) on 46%. When the detector does succeed, its median error is 3.11 px, against
  6.66 px for ConvNeXt-Tiny on the same images.
- **Pose from three keypoints (synthetic):** three coplanar points leave two exact poses for 99 of 100 test poses; a simple
  least-tilt rule picks the true one in 56% of cases. The orientation error grows quickly with pixel noise (median 9.5 degrees
  at 3 px even when the correct branch is known).
- **ArUco baseline (synthetic):** 0.54 px corner error, 0.30 degrees and 1.18 mm median pose error on clean images.
- **Temporal filtering (synthetic sequences):** a Kalman filter alone does not resolve the ambiguity (rotation error 28.6 degrees
  against 27.6 degrees without filtering at 3 px noise). Known camera motion does: filters in a world frame reach 8.8 degrees.
- **Simulated arm (closed loop):** with a multi-view least-squares estimator, the camera ends within 18.1 mm and 2.3 degrees of the
  ideal pose at 3 px noise (32.1 mm and 4.1 degrees at 6 px). The Kalman filter and the per-frame estimate fail in closed loop.

![Simulated approach with the multi-view estimator](figures/pybullet_demo_multiview.gif)

## 4. Repository structure

```
.
├── README.md
├── docs/                          # project specification, reference papers, dataset terms
├── figures/                       # figures and videos used in the report
├── repurpose_evci.py              # builds evci_repurposed/ from the raw EVCI-A archives
├── keypoint_lib.py                # Track B: dataset, heatmap model, soft-argmax decoding, augmentation
├── kp_gpu.py                      # Track B: multi-backbone model, GPU data cache, training loop
├── run_sweep.py                   # Track B: backbone sweep driver (appends to results/sweep.jsonl)
├── trackA_lib.py                  # Track A: face geometry, virtual camera, synthetic image generator
├── trackA_detect.py               # Track A: image degradations, filters, Hough-circle detector
├── trackA_pose.py                 # Track A: pose from three keypoints and from marker corners
├── trackA_kalman.py               # Track A: quaternion Kalman filter for the pose
├── 00_dataset_overview.ipynb      # dataset grid and summary
├── 01_preprocessing_showcase.ipynb
├── 10_trackb_v1_resnet18.ipynb    # ResNet-18 versions: baseline, seeded control, augmentation, CLAHE
├── 11_trackb_v1b_resnet18.ipynb
├── 12_trackb_v2_augmentation.ipynb
├── 13_trackb_v3_clahe.ipynb
├── 14_trackb_test_eval_resnet18.ipynb
├── 15_trackb_backbone_sweep.ipynb
├── 16_trackb_test_eval_backbones.ipynb
├── 17_trackb_final_model.ipynb
├── 20_trackA_geometry.ipynb
├── 22_realimage_classical_vs_cnn.ipynb
├── 30_pnp_pose.ipynb
├── 40_kalman.ipynb
├── 50_pybullet_demo.ipynb
├── evci_repurposed/
│   ├── keypoints.csv, manifest.json            # tracked
│   └── images/, images_256/, images_256_clahe/, coco_*.json     # ignored (derived or not redistributable)
├── results/                       # logs, summaries and test evaluations (tracked)
└── checkpoints*/, trackA_data/    # weights and generated data (ignored)
```

## 5. Dataset and labels

The data come from the EVCI dataset [2]: real photographs (2048 x 1536) of charging inlets on two vehicles, a Chevy Bolt (2019)
and a Kia Niro (2018), in indoor, daytime and night conditions, each annotated with three boxes (`HolePairLeft`,
`HolePairRight`, `ACHole`). Only the public EVCI-A validation and test parts were available. `repurpose_evci.py` merges them,
derives one keypoint per part as the centre of its box (HL, HR, AC), and keeps the 1,842 images where all three parts are present.

A random split was found to leak information: the images come from 20 capture sessions of near-identical frames. The data are
therefore split **by scene**: train 1,333, validation 248, test 261. Keypoint coordinates in `keypoints.csv` are in original
pixels. The raw images are not redistributed; the EVCI terms apply (`docs/`).

## 6. Methods

### 6.1 Track B: heatmap regression

The model follows the "simple baselines" design [5]: a pretrained backbone (stride 32) followed by three transposed
convolutions producing three 64 x 64 heatmaps (stride 4 on 256 x 256 inputs). Training targets are Gaussian bumps (sigma = 2 cells)
centred on each keypoint, with a mean-squared-error loss. At prediction time, a soft-argmax (beta = 50) converts each heatmap into
sub-cell coordinates, as in integral regression [6]. Training uses AdamW [7] (learning rate 3e-4), a cosine schedule, mixed
precision, batch size 16 and photometric augmentation (brightness, contrast, colour gain). Errors are reported in original pixels.

Six backbones were compared with an identical recipe: ResNet-18, ResNet-34, ResNet-50 [3], MobileNetV3-Large [9],
EfficientNet-B0 [8] and ConvNeXt-Tiny [4], with three seeds each, first for 30 epochs and then for 100. A preprocessing study
(CLAHE [10] and a destriping filter, with stress tests that darken the images, quantise them to 8 bits and add banding) was run on ResNet-18.

### 6.2 Track A: classical geometry on synthetic images

- **Geometry.** The face geometry is estimated from the manufacturer's drawing [11]: 26 mm between the DC contacts and 43 mm
  from their midpoint to the AC centre, each with an uncertainty of about 2 to 3 mm. These are estimates, not printed values, so
  every millimetre result is conditional on them.
- **Synthetic generator** (`trackA_lib.py`). A 2D drawing of the face is warped into an image of 2048 x 1536 by a perspective
  transform for a chosen pose, which gives exact keypoint ground truth. The camera is virtual, with an assumed focal length of
  1400 px; the apparent size matches the real data (mean HL-HR spacing of 57.5 px).
- **Detector** (`trackA_detect.py`). The image is cropped around a coarse prior, rescaled so that the contact spacing is
  about 100 px, filtered (none, Gaussian, median, bilateral or CLAHE), and searched with the Hough circle transform [12]. The pair
  of circles with plausible spacing, size and orientation is kept.
- **Pose from three keypoints** (`trackA_pose.py`). All poses that reproduce the three image points exactly are found by
  multi-start least squares (Levenberg-Marquardt [13]), because standard solvers need four points. The ambiguity is analysed
  by simulation [14].
- **ArUco baseline.** A 32 mm marker [15] beside the inlet gives four corners, solved with the planar method IPPE [16].
- **Kalman filter** (`trackA_kalman.py`). A linear filter with a constant-velocity model for the position and a multiplicative
  quaternion filter [17, 18] with a constant-angular-velocity model for the orientation.
- **Multi-view estimator.** For a static target and known camera poses, the six world-pose parameters of the face are fitted by
  nonlinear least squares to the keypoints of all frames [19].

### 6.3 Simulation

PyBullet [20] provides a KUKA iiwa arm carrying the camera on its end effector, and a panel with the inlet. At each step, the
keypoints are the projection of the model points with Gaussian pixel noise (no rendered image is processed); an estimator
produces the face pose in the world; and a controller moves the camera from a 600 mm to a 450 mm stand-off. The arm is
position-controlled and ideal (no dynamics, exact kinematics). Insertion is not simulated.

## 7. Experimental protocol and integrity

- Decision rules were written before the corresponding results were seen, and are stored in the first cell of the relevant notebook.
- The test split was evaluated in three declared rounds: the ResNet-18 versions, the backbone finalists, and the real-image
  comparison of the detector. No model, setting or detector configuration was selected on it. Validation selected the checkpoints
  and the detector configuration.
- The test notebooks refuse to run twice (a guard on their output file), so that the stored numbers are final.
- Repeated runs of the same configuration differ by up to 0.35 px (0.96 px in one ResNet-50 case) because GPU kernels with mixed
  precision are not deterministic. Differences below about 0.5 px are not interpreted.
- Raw logs (`results/sweep.jsonl`, one record per run with the per-epoch history), summaries and per-image results are stored in `results/`.

## 8. Results

### 8.1 ResNet-18 versions and preprocessing

A baseline that ignores the image gives 192.0 px on the test split. The 30-epoch ResNet-18 versions reached 10.3 px (seeded
baseline), 10.0 px (with photometric augmentation) and 10.3 px (with CLAHE) on the test split. Augmentation did not improve
clean-image accuracy but improved robustness under the stress tests, and it was declared the primary model beforehand. CLAHE and the
destriping filter gave no benefit and degraded robustness. These conclusions concern ResNet-18 trained for 30 epochs.

### 8.2 Backbone comparison

At 100 epochs, the mean validation errors (3 seeds) are 8.20 ± 0.19 px for ConvNeXt-Tiny, 8.66 ± 0.20 for ResNet-34,
8.94 ± 0.07 for ResNet-18, 9.40 ± 0.07 for EfficientNet-B0, 9.45 ± 0.57 for ResNet-50 and 10.17 ± 0.20 for MobileNetV3-Large.
Every backbone improved by more than the declared 0.3 px from 30 to 100 epochs (by 1.4 to 2.5 px). ResNet-50 was the least stable
across seeds in both rounds.

The three finalists were evaluated once on the test split (mean ± standard deviation over 3 seeds): ConvNeXt-Tiny 7.35 ± 0.12 px
(HL 7.28, HR 7.66, AC 7.11), ResNet-34 7.84 ± 0.18 and ResNet-18 8.36 ± 0.21. Under the declared rule (a gap above 0.5 px and
above both standard deviations), ConvNeXt-Tiny is reported as better than ResNet-18. The gap is not uniform: on the Niro night
scene it is 1.5 px (7.61 against 9.12 px), and at most 0.5 px on the two Bolt scenes. The 0.49 px difference from ResNet-34 falls
below the threshold and was not part of the declared rule. ConvNeXt-Tiny has 31.6 million parameters and needed 14.9 s per training
epoch, against 13.9 million parameters and 4.5 s for ResNet-18. The final model is ConvNeXt-Tiny, seed 1, selected on validation
(8.06 px).

### 8.3 Classical detector against the CNN on real images

The detector configuration (filter and vote threshold) was selected on the validation images; the best of 15 configurations still
failed on 61% of them. On the 261 test images, with failure defined as no detection or an error above a quarter of the contact
spacing: ConvNeXt-Tiny 13% (median error 6.71 px), ResNet-18 21% (7.94 px), the Hough detector with a prior built from the truth
52%, and the hybrid with a CNN prior 46% (median 8.95 px). On the 126 images where the detector succeeds, its median error is
3.11 px against 6.66 px for ConvNeXt-Tiny, and 4.05 px for the hybrid. This conditional comparison is favourable to the detector
by construction. The detector, tuned on synthetic images, transfers poorly to real photographs, and its failures are concentrated in
the Bolt indoor scene. The result concerns this detector with these settings, not classical methods in general.

### 8.4 Pose estimation on synthetic images

For three noise-free points, 99 of 100 poses have exactly two exact solutions (one has four), the true pose is always among them, and
the least-tilt rule selects it in 56% of cases. With pixel noise of 1, 3 and 7 px per coordinate, the median rotation error is 3.3,
9.5 and 17.4 degrees when the correct branch is given, and 11.3, 22.7 and 40.2 degrees with the least-tilt rule; the median
translation error is 5.9, 16.4 and 35.8 mm. The ArUco baseline, run end to end on rendered images, detects the marker in
100 of 100 images under clean, darkened (0.3x) and noisy conditions, in 40 of 100 under strong darkening with banding, and in
80 of 100 under 3 px blur, with a corner error of 0.54 px (1.06 px under blur), a median rotation error of 0.30 degrees (0.66)
and a translation error of 1.18 mm (6.48 mm).

### 8.5 Kalman filtering and the world-frame idea

On 20 simulated approach sequences (60 frames), at 3 px noise, over frames 30 to 59: the per-frame rule gives a median rotation error of
27.6 degrees, the Kalman filter in the camera frame 28.6 degrees, and filters in the world frame (static target, known camera motion)
8.8 degrees, with the share of frames below 20 degrees rising from 54% to 67% to 87% over three frame ranges. At 6 px noise the
corresponding errors are 35.7, 38.8 and 17.3 degrees. Continuity alone does not choose between the two candidate poses, because each
track is smooth by itself; the known camera motion does.

### 8.6 Simulated arm

Over 8 runs per method and noise level (median over runs of the median over the last 10 steps), at 3 px noise, the per-frame estimate
leaves the face out of view for 40% of the steps and ends 430.5 mm and 115.2 degrees from the ideal pose; the world-frame Kalman
filter keeps the face in view but ends at 138.9 mm and 40.2 degrees; the multi-view estimator ends at 18.1 mm and 2.3 degrees, with
4 of 8 runs inside the declared tolerance (5 degrees and 20 mm). At 6 px noise: 432.7 mm and 112.4 degrees, 193.9 mm and 48.9 degrees,
and 32.1 mm and 4.1 degrees (2 of 8 runs aligned).

![Camera error during the approach](figures/pybullet_demo_errors.png)

## 9. Limitations and deviations from the specification

- **Pose is evaluated only on synthetic images.** The EVCI images carry no pose ground truth and no calibration. The focal length
  (1400 px) and the face geometry are assumptions, so millimetre results are conditional on them.
- **No camera calibration (ChArUco) was performed**, since no physical camera is available.
- **Template matching was not implemented**, and `solvePnPRansac` was not used: with three keypoints there is no redundancy for
  RANSAC. The ambiguity was handled by enumerating solutions and by multi-view fitting.
- **No quantitative comparison with the stereo baseline of [1] was made**; the reference is used for context only, since the
  setups differ (physical robot, stereo cameras).
- **The simulation is idealised:** exact arm kinematics and camera pose, a static target, keypoints produced by projection with
  Gaussian noise (not by running the detector or the CNN on rendered images), and no insertion. The scenario parameters were
  adjusted during development on the first six random seeds, so the demonstration is not an independent benchmark.
- **Test data are limited:** two vehicles, three scene groups with many near-identical frames, and three seeds per model.
  Conclusions do not extend to other vehicles or inlet types.
- The CNN, trained on real photographs, fails on synthetic images (about 127 px error) because of the domain gap, which is why the
  classical-against-CNN comparison is made on real images.

## 10. Reproducing

Environment used: Python 3.12.7, PyTorch 2.15.0 (CUDA 13.2 build), OpenCV 4.11.0, PyBullet 3.2.7, NumPy, SciPy, pandas,
Matplotlib and Pillow, on an NVIDIA GeForce RTX 3050 (6 GB, laptop). Take the exact PyTorch command from
https://pytorch.org/get-started/locally/. On Windows, installing PyBullet may require the Microsoft C++ Build Tools when no
prebuilt package exists for the Python version.

```bash
pip install opencv-python pandas numpy scipy matplotlib pillow pybullet
# 1. Dataset: download EVCI-A, place EVCI_A_set_Test/ and EVCI_A_set_Validation/ next to the script
python repurpose_evci.py
# 2. Track B sweep: 6 backbones x 3 seeds x 100 epochs, about 4 hours on the GPU above
python run_sweep.py
```

<!-- TODO: add the command or notebook that generates evci_repurposed/images_256 and images_256_clahe -->

Then run the notebooks in numerical order. The test-evaluation notebooks (14, 16, 22) refuse to run twice by design. Approximate
run times: the Kalman experiment (40) about 2 minutes, the PyBullet experiment (50) about 13 minutes.

## 11. Data terms and licence

The EVCI images are not redistributed; anyone reproducing this work should download EVCI-A from the original authors and
respect its terms. This repository contains course-project code; no licence has been attached yet.

## 12. References

1. J. Miseikis et al., "3D Vision Guided Robotic Charging Station for Electric and Plug-in Hybrid Vehicles," arXiv:1703.05381, 2017.
2. B. Kang et al., EVCI dataset, Seoul Tech, github.com/machinevision-seoultech/evci, arXiv:2112.05290.
3. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016, arXiv:1512.03385.
4. Z. Liu et al., "A ConvNet for the 2020s," CVPR 2022, arXiv:2201.03545.
5. B. Xiao, H. Wu, Y. Wei, "Simple Baselines for Human Pose Estimation and Tracking," ECCV 2018, arXiv:1804.06208.
6. X. Sun et al., "Integral Human Pose Regression," ECCV 2018, arXiv:1711.08229.
7. I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization," ICLR 2019, arXiv:1711.05101.
8. M. Tan, Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML 2019, arXiv:1905.11946.
9. A. Howard et al., "Searching for MobileNetV3," ICCV 2019, arXiv:1905.02244.
10. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in Graphics Gems IV, Academic Press, 1994.
11. Phoenix Contact, vehicle charging inlet CHARX T1HBI12-DC250-20M1 (article 1211606), datasheet drawing:
    phoenixcontact.com/en-us/products/vehicle-charging-inlet-charx-t1hbi12-dc250-20m1-1211606.
12. R. O. Duda, P. E. Hart, "Use of the Hough Transformation to Detect Lines and Curves in Pictures," Communications of the ACM 15(1), 1972.
13. K. Levenberg, Quarterly of Applied Mathematics 2, 1944; D. Marquardt, J. SIAM 11(2), 1963.
14. X.-S. Gao, X.-R. Hou, J. Tang, H.-F. Cheng, "Complete Solution Classification for the Perspective-Three-Point Problem,"
    IEEE TPAMI 25(8), 2003.
15. S. Garrido-Jurado et al., "Automatic generation and detection of highly reliable fiducial markers under occlusion,"
    Pattern Recognition 47(6), 2014.
16. T. Collins, A. Bartoli, "Infinitesimal Plane-Based Pose Estimation," International Journal of Computer Vision 109, 2014.
17. R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," Transactions of the ASME, Journal of Basic
    Engineering 82(1), 1960.
18. E. J. Lefferts, F. L. Markley, M. D. Shuster, "Kalman Filtering for Spacecraft Attitude Estimation," Journal of Guidance,
    Control, and Dynamics 5(5), 1982.
19. R. Hartley, A. Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004.
20. E. Coumans, Y. Bai, "PyBullet, a Python module for physics simulation for games, robotics and machine learning," pybullet.org, 2016-2021.
21. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS 2019.
22. G. Bradski, "The OpenCV Library," Dr. Dobb's Journal of Software Tools, 2000.
23. J. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," CVPR 2009.

## 13. Acknowledgements

Thanks to the authors of the EVCI dataset.
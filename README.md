# 🦌 Wildlife Species Detection & Monitoring — YOLO11 + TensorFlow/Keras 3

An end-to-end wildlife detection and monitoring system for **11 animal classes familiar in India**:
**Tiger, Leopard, Lion, Elephant, Rhinoceros, Deer, Bear, Monkey, Wild Boar, Crocodile and Snake**.
It **detects, localises, identifies and counts** animals in **photos, camera-trap images and videos** using
**YOLO11 Nano**, implemented in pure **Keras 3** ([kyolo](https://github.com/IMvision12/kyolo)) on the **TensorFlow**
backend. The model is fine-tuned on **Open Images V7** photos combined with real **camera-trap** images from LILA BC.
A **Streamlit** app adds single-image detection, batch analysis, **video detection with tracking** and an
interactive analytics dashboard.

> **Status:** the pipeline, notebook and app are built and tested end to end on CPU, with a small real-data download
> and with synthetic data. Real training results are added after the GPU run in Google Colab. No metrics are reported until then.

---

## Contents
1. [Features](#features)
2. [Project structure](#project-structure)
3. [Dataset](#dataset)
4. [Model: YOLO11 in Keras 3](#model-yolo11-in-keras-3)
5. [Pretrained weight conversion and validation](#pretrained-weight-conversion-and-validation)
6. [Dataset preparation](#dataset-preparation)
7. [Training methodology](#training-methodology)
8. [Video detection](#video-detection)
9. [Evaluation](#evaluation)
10. [Results](#results)
11. [Running the notebook in Google Colab](#running-the-notebook-in-google-colab)
12. [Local installation and the Streamlit app](#local-installation-and-the-streamlit-app)
13. [Licensing and attribution](#licensing-and-attribution)
14. [Limitations and future work](#limitations-and-future-work)

---

## Features
| Module | What it does |
|---|---|
| **Image Detection** | Upload a JPG/PNG photo or camera-trap image → bounding boxes, species labels, confidence scores, animal count, adjustable threshold, annotated-image download |
| **Batch Analysis** | Many images at once → per-image counts, species-wise totals, annotated gallery, CSV reports, ZIP of annotated images |
| **Video Detection** | Upload MP4/MOV/AVI/MKV/WEBM → frame-by-frame detection, a tracker that links each animal across frames so it is **counted once**, annotated H.264 video with track IDs, animals-over-time chart, tracked-animal and frame-level CSVs |
| **Analytics Dashboard** | Images processed, animals detected, unique species, most frequent species, confidence statistics, interactive Plotly charts, a video section (unique animals per species); can also re-analyse an exported CSV |
| **Model & Dataset** | Model configuration, exported test metrics, per-class results, training curves and confusion matrix |

Design choices worth noting:
* The model runs **once per image**; changing the confidence slider re-filters cached raw detections instantly.
* Without real trained artifacts the app shows setup instructions and **never produces predictions**.

## Project structure
```text
Wildlife_Species_Detection_YOLO/
├── notebooks/
│   └── Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb   # Colab: data → training → evaluation → export
├── src/
│   ├── dataset_preparation.py   # letterbox, box transforms, Open Images + camera-trap loaders, balanced selection, leakage-free split
│   ├── detection.py             # WildlifeDetector: rebuild YOLO11n, strict weight load, inference, drawing
│   ├── analytics.py             # summary statistics, species tables, Plotly charts
│   ├── tracking.py              # ByteTrack-style two-stage IoU tracker (unique animal counts)
│   └── video.py                 # video pipeline: sampled-frame detection, tracking, H.264 output
├── models/                      # ← extract wildlife_model_artifacts.zip here (see models/README.md)
├── reports/                     # ← metrics, figures and image credits from the notebook (created by the ZIP)
├── sample_images/               # ← held-out test images for trying the app, with attribution (created by the ZIP)
├── tools/build_notebook.py      # regenerates the notebook (embeds the src modules verbatim)
├── app.py                       # Streamlit application
├── requirements.txt
└── .streamlit/config.toml       # forest theme
```
The notebook embeds `src/dataset_preparation.py` and `src/detection.py` verbatim, so **training, evaluation and the
app share exactly the same preprocessing and inference code**. After editing either module, run
`python tools/build_notebook.py`.

## Dataset
Two kinds of images are combined, so the model handles everyday photos **and** real camera-trap frames
(night/infrared, partial views, cluttered forest backgrounds).

| Source | Contribution | Licence |
|---|---|---|
| **Open Images V7** (Google) | Human-verified boxes on photos for all 11 classes | Annotations CC BY 4.0; photos CC BY 2.0 |
| **WCS Camera Traps** (LILA BC; Indonesia, Laos, Africa, …) | Camera-trap tiger, leopard, lion, Asian & African elephants, rhinos, sambar & muntjac deer, macaques, sun bear, wild boar | CDLA-Permissive-1.0 |
| **SWG Camera Traps** (LILA BC; Vietnam & Laos) | Wild boar, sambar & muntjac deer, macaques, langurs, Asiatic black bear | CDLA-Permissive-1.0 |
| **Nkhotakota Camera Traps** (LILA BC; Malawi) | Leopard, African elephant | CDLA-Permissive-1.0 |

How the 11 classes were chosen (from a survey of public datasets with **bounding boxes**):
* All 11 classes have human-drawn boxes in Open Images V7, so every class has photo data. Typical counts per class
  (training split, excluding drawings): Deer ~3.5k boxes, Monkey ~2.7k, Elephant ~2.6k, Lion ~1.2k, Snake ~1.1k,
  Tiger ~1.1k, Crocodile ~1.0k, Bear ~0.8k, Leopard ~0.8k, Rhinoceros ~0.7k.
* **Wild boar** comes **only from camera traps**: Open Images has no wild-boar class, and its "Pig" class is mostly farm pigs.
* No public dataset with species-level boxes was found for peafowl, nilgai, chital/sambar as separate classes, gaur,
  jackal or langur as a separate class, so these are not included. India's public camera-trap data exists only as
  sighting tables, not labelled images.
* Classes are generic ("Tiger", "Elephant", "Deer", "Monkey"): Open Images has no box labels at the
  sub-species level (e.g. Bengal tiger or Asian elephant).

The notebook downloads only what it needs (annotation files plus about 15k selected images); nothing is pre-packaged.

## Model: YOLO11 in Keras 3
* **YOLO11n**: C3k2 backbone with SPPF and C2PSA attention, PAN-FPN neck, anchor-free decoupled head with DFL
  box regression (`reg_max = 16`), strides 8/16/32, about 2.6 M parameters.
* **kyolo 0.1.5** builds the network from pure `keras.ops`, so it is a standard `keras.Model` that trains with
  `.fit()` on the TensorFlow backend.
* Training wraps the model in a subclass of `kyolo.training.YOLODetector` with `YOLODetectionLoss`: Task-Aligned label
  assignment, CIoU box loss, BCE classification loss and Distribution Focal Loss.
* Post-processing (DFL decode and class-aware greedy NMS) is kyolo's `YOLOPostprocessor`, run inside a single
  `tf.function` with a fixed input shape.

## Pretrained weight conversion and validation
PyTorch and Ultralytics are used **only** to read the official `yolo11n.pt` checkpoint and to check the conversion.
The notebook proves each step instead of assuming it:

1. **Conversion:** kyolo's name-based converter must fill every Keras variable (0 misses allowed).
   A previous Colab run converted 417/417 variables.
2. **Numerical equivalence:** one letterboxed image goes through both the Keras and the PyTorch model.
   Raw head outputs (box-distribution and class logits for P3/P4/P5) are captured with forward hooks and compared,
   along with the decoded boxes and scores. The run fails if the maximum absolute difference is ≥ 5e-3.
   A previous Colab run measured **7.8e-5**.
3. **80-class inference sanity check** on a reference image.
4. **Transfer to our 11 classes, checked layer by layer** against the source checkpoint. YOLO11's classification
   branch has width `c3 = max(ch_P3, min(nc, 100))`: 80 for COCO and 64 for 11 classes.
   * **147 / 168** weighted layers transfer.
   * The **21 skipped layers are all `model-23-cv3-*` classification-branch layers** whose shapes depend on `nc`.
     That is 7 per pyramid level × 3 levels.
   * The whole backbone (80 layers), neck (46 layers) and box-regression head (15 layers) transfer exactly,
     as do the 6 depth-wise class-branch layers whose shapes don't change.
   * kyolo's one-line summary ("141/168") under-counts, because it labels those 6 loaded layers as re-initialised.
     The notebook uses the direct comparison instead.

## Dataset preparation
| Step | Implementation |
|---|---|
| Class ids | Every Open Images class id is checked against the official list of box-annotated classes before use |
| Open Images filtering | Images with drawings or toys (`IsDepiction`), group boxes (`IsGroupOf`) or a 90/180/270° rotation flag are dropped. *Bear* = "Bear" + "Brown bear" (no polar or teddy bears) |
| Camera-trap filtering | An image is kept only if every species on it is one of our classes and has a box. Human images (not public) are skipped. Look-alikes that would teach wrong labels (jaguar, small spotted cats, mouse-deer, American deer) are excluded. At most 3 frames per burst sequence |
| Balanced selection | At most 1,200 Open Images photos per class plus per-class camera-trap caps (500–1,500; all images for rare classes), filling the rarest classes first |
| Image verification | Every downloaded image is decoded once; corrupt files are reported and skipped. Boxes are clipped; boxes under 2 px are dropped; camera-trap boxes are rescaled if the file size differs from the metadata |
| Letterbox | Aspect-preserving resize to 640×640, grey (114) padding, YOLO rounding. `INTER_AREA` when shrinking. Ratio and padding match kyolo's own letterbox exactly |
| Box transform | `x' = x·r + pad_x`, `y' = y·r + pad_y`, with a round-trip check back to original pixels (error < 0.05 px) |
| Leakage-free split | Union-find groups that must stay together: the same **camera location**, near-identical photos (256-bit perceptual hash) and identical files (MD5). `StratifiedGroupKFold` then splits whole groups about 70/15/15, stratified by each image's rarest species. Reproducible (`SEED = 42`) and asserted: no group, file or camera location spans two splits |
| Targets | kyolo contract `(images, {"boxes", "labels", "mask"})`: xyxy pixels in the letterboxed frame, padded to a fixed `MAX_BOXES` |
| `tf.data` | Cached 640 px JPEGs, parallel decode, shuffle, `drop_remainder=True`, prefetch. Images stay `uint8` on the CPU (decode + horizontal flip with mirrored boxes only); normalisation and colour jitter run on the GPU |

## Training methodology
| Setting | Value |
|---|---|
| Initialisation | COCO-pretrained YOLO11n (converted), class branch re-initialised where shapes differ |
| Input / batch | 640×640, batch 16 |
| Optimiser | AdamW, peak LR 5e-4, linear warm-up (3 epochs) then cosine decay, weight decay 5e-4 (not on BN/bias), clipnorm 10 |
| Epochs | up to 30, early stopping on `val_loss` (patience 7); best epoch saved as `best.weights.h5` |
| Precision / compilation | Mixed precision (float16 compute on the T4's tensor cores, float32 weights, loss and exported weights) with XLA. The first training steps check stability and speed, then fall back automatically: mixed precision + XLA, then float32 + XLA, then float32 |
| Quick test | `QUICK_RUN = True`: about 650 images (Open Images validation/test splits + camera traps), 3 epochs |
| Resilience | Google Drive checkpoints (on by default) and resume after a Colab disconnect |

**Speed optimisations (driven by measurements):** an earlier quick test run was bound by Colab's 2 CPU cores
(47 images/s input pipeline vs 52 images/s of GPU training). Augmentation moved to the GPU and the pipeline keeps
images `uint8`, which measured about 2.2× faster on 2 CPU threads. Mixed precision targets the T4's tensor cores,
and batch 16 improves GPU utilisation. In the full run, training reached about 107 images/s at steady state (2× the
earlier 52 images/s), and 30 epochs took 59 minutes.

**Fixes for the proof-of-concept warnings:**
* *Keras build warning*: the detector (model and post-processor) is built on a real batch inside one `tf.function`
  **before** `compile()`, post-processor first. The warning came from Keras calling the default `Layer.build()` on the
  unbuilt wrapper (reproduced and fixed with Colab's Keras 3.13.2).
* *Retracing warnings*: fixed shapes plus `drop_remainder=True` give one trace for training and one for validation.
  Inference always goes through a single `tf.function`. Keras's TF backend wraps every eager grouped/depth-wise
  convolution in a new `tf.function(jit_compile=True)`, which triggered the warnings in eager calls.

The notebook captures and reports both warning types during `fit()`, plus steady-state training throughput
(after warm-up), input-pipeline throughput and peak GPU memory.

## Video detection
Video support needs **no extra training**: the same fine-tuned image detector runs on video frames locally.

1. Every *N*-th frame is analysed (by default about 6 frames per second of video; adjustable). Skipped frames re-use
   the latest boxes, so the annotated output keeps the original frame rate.
2. `src/tracking.py` links detections across frames, following the ByteTrack approach. Confident detections are matched
   to tracks first, then low-confidence detections extend existing tracks (so briefly hidden or blurred animals keep
   their ID), with constant-velocity box prediction. Matching ignores class, and each track's species is a
   confidence-weighted vote, so a brief Tiger / Leopard flip does not create a second animal.
3. **Duplicate boxes and scene cuts.**
   - The detector's NMS is class-aware, so one animal can get two near-identical boxes with different species
     (for example Deer 0.55 and Rhinoceros 0.6). Before tracking, boxes that overlap at IoU ≥ 0.7 are merged and
     both species go into the vote.
   - Hard cuts in edited footage are detected with a colour-histogram check and close every track. Without this,
     an animal in the next shot occupying the same area would inherit the previous animal's track.
   - Both cases were found while testing the trained model on clips built from test photos (a tiger, then a cut to
     a rhinoceros, then a cut to a bear). After the fix, that clip yields exactly 3 animals at every frame stride.
4. **Unique animals** = tracks detected in at least 3 analysed frames. An animal that appears in several shots is
   counted once per shot.
5. Output: an H.264 MP4 (bundled ffmpeg from `imageio-ffmpeg`) with `#track species confidence` labels, a chart of
   animals visible over time, and CSVs of tracked animals and frame-level detections.

The tracker is a simplified, dependency-free version: no Kalman filter, not the official ByteTrack package.
On a laptop CPU the model takes about 70 ms per analysed frame (measured), so a 1-minute clip at the default sampling (about 6 frames analysed per second) takes roughly 30 s.

## Evaluation
* **COCO-style metrics** with `pycocotools` on the held-out **test** split: mAP@0.5, mAP@0.5:0.95, mAP@0.75, AR@100
  and per-class AP.
* Evaluation reads the **original** test images and uses the same letterbox as the app; predictions are mapped back to
  original pixels.
* **Operating point:** the confidence threshold that maximises F1 is selected on the **validation** split and then applied to the test split,
  giving precision, recall, F1, per-class precision/recall and a **detection confusion matrix**
  (IoU ≥ 0.5, with background row/column).
* Figures: training/validation loss curves, threshold sweep, confusion matrix, per-class AP, ground truth vs predictions.
* Final checks: the exported weights are reloaded into a **newly constructed** YOLO11n (outputs must match exactly),
  and the app's own `WildlifeDetector` is run on test images and compared with the notebook's predictions.

## Results
Full run on a Colab T4 (`QUICK_RUN = False`), from `reports/evaluation_metrics.json` and `reports/per_class_metrics.csv`.
All numbers are on the held-out **test split: 2,040 images, 2,693 boxes**. No near-duplicate group, identical file or
camera location appears in more than one split.

| Metric (test split) | Value |
|---|---|
| **mAP@0.5** | **0.794** |
| **mAP@0.5:0.95** | **0.603** |
| mAP@0.75 | 0.659 |
| AR@100 | 0.695 |
| Precision / Recall / F1 at confidence 0.50 (selected by max F1 on validation) | 0.836 / 0.729 / 0.779 |

**Per class (test split)**

| Class | Test boxes | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| Tiger | 148 | 0.905 | 0.838 | 0.885 | 0.729 |
| Lion | 236 | 0.885 | 0.780 | 0.870 | 0.682 |
| Rhinoceros | 119 | 0.826 | 0.840 | 0.859 | 0.758 |
| Bear | 226 | 0.884 | 0.774 | 0.823 | 0.706 |
| Deer | 366 | 0.861 | 0.743 | 0.814 | 0.601 |
| Elephant | 442 | 0.816 | 0.744 | 0.794 | 0.551 |
| Leopard | 234 | 0.939 | 0.662 | 0.767 | 0.596 |
| Snake | 207 | 0.809 | 0.715 | 0.766 | 0.521 |
| Crocodile | 144 | 0.850 | 0.632 | 0.745 | 0.517 |
| Monkey | 262 | 0.718 | 0.691 | 0.719 | 0.492 |
| Wild Boar | 309 | 0.792 | 0.663 | 0.695 | 0.484 |

**Reading the results**
* The large, distinctive animals (tiger, lion, rhinoceros, bear) are the strongest classes.
* Wild boar is the weakest, and comes only from camera traps: small, often night-time (IR) animals.
  The confusion matrix (`reports/confusion_matrix.csv`) shows most of its errors are **misses**: 83 of 309 boxes went
  undetected, while only 9 were labelled Deer and 9 Monkey. Deer → Wild Boar happens 12 times.
* Leopard has high precision (0.94) but lower recall: 56 boxes were missed and 18 were labelled Elephant. One possible cause
  (not verified) is that Nkhotakota camera-trap scenes are dominated by elephants.
* Across classes, the largest error is missed animals (the background column), not wrong species.

**Training run**
* 30 epochs in **59 minutes** on a T4, with mixed precision and XLA. The best `val_loss` (3.107) came at epoch 27.
* Steady state: about **107 images/s** with 1.5 GB peak GPU memory.
* The data used 13,730 images (9,500 Open Images photos, 4,230 camera-trap frames), split 9,769 train / 1,921 val / 2,040 test.

**Integrity checks (all passed in the executed notebook)**
* PyTorch → Keras equivalence: max raw difference 7.8e-5.
* Weight transfer: 147/168 layers; the 21 class-branch layers were re-initialised for 11 classes.
* Fit ran with no Keras build warnings and no TF retracing warnings.
* The saved weights reload into a newly built model with 0 difference, and the app's detector matches the notebook to 1e-6.

**Local check of the app on this machine** (CPU, Keras 3.15):
* The 14 held-out sample images in `sample_images/` run at about 72 ms per image.
* 11 of 14 are correct, including every Open Images photo, at confidence 0.80–0.96.
* The 3 misses are camera-trap frames: an elephant cut off at the frame edge, a small night-time leopard, and a wild boar predicted as Deer.

Figures in `reports/`: training curves, threshold sweep, confusion matrix, per-class AP and
`predictions_vs_ground_truth.png`.

## Running the notebook in Google Colab
1. Upload `notebooks/Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb` to Colab (File → Upload notebook).
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all.** The defaults are the full training run (`QUICK_RUN = False`), and checkpoints are mirrored to
   Google Drive (`SAVE_TO_DRIVE = True`). Approve the Drive prompt that appears in the first minutes; nothing else needs input.
   Training speed is measured at the start of training and printed with a per-epoch time estimate.
4. If Colab disconnects, set `RESUME_FROM_DRIVE = True` and choose **Run all** again: training resumes from the last epoch.
5. Download `wildlife_model_artifacts.zip` (downloaded automatically at the end) and the executed notebook
   (**File → Download → Download .ipynb**). For a 15-minute pipeline test instead, set `QUICK_RUN = True`.

## Local installation and the Streamlit app
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Extract `wildlife_model_artifacts.zip` into the project root (it creates `models/`, `reports/` and `sample_images/`), then:
```bash
streamlit run app.py
```
The app loads the model once (`st.cache_resource`) on the CPU. To use artifacts from another folder, set the
`WILDLIFE_MODELS_DIR` environment variable.

## Licensing and attribution
| Component | Licence | What it means |
|---|---|---|
| Open Images V7 annotations | **CC BY 4.0** | Free use with attribution to Google / Open Images |
| Open Images V7 photos | **CC BY 2.0** (per photo) | Credit each photo's author; per-image credits are exported to `reports/open_images_attribution.csv`. The images themselves are not redistributed, except the few samples in `sample_images/` (credited in `ATTRIBUTION.txt`) |
| LILA BC camera-trap data (WCS, SWG, Nkhotakota) | **CDLA-Permissive-1.0** | Use, modify and share are allowed; keep the attribution and licence notice |
| kyolo | Apache-2.0 | Permissive |
| Official Ultralytics YOLO11 weights | **AGPL-3.0** | The converted and **fine-tuned weights in `models/` are derived from them and inherit AGPL-3.0** |
| TensorFlow, Keras, Streamlit, OpenCV, Plotly | Apache-2.0 / MIT / BSD-style | Permissive |

**Before redistributing or deploying**
* Publishing the code and weights on GitHub is compatible with AGPL-3.0, provided the project is released under
  AGPL-compatible terms and the licence notices are kept.
* **Serving the app over a network** (for example a public Streamlit deployment) with these weights triggers AGPL-3.0 §13:
  users must be offered the corresponding source code.
* **Commercial or closed-source deployment** needs either full AGPL compliance or an Ultralytics Enterprise licence,
  or retraining from weights that are not AGPL-licensed. Get proper legal advice for commercial use.

**Data credits**
* Open Images V7: Kuznetsova A. et al., *The Open Images Dataset V4*, IJCV 2020; <https://storage.googleapis.com/openimages/web/index.html>
* WCS Camera Traps, Wildlife Conservation Society: <https://lila.science/datasets/wcscameratraps>
* SWG (2021): Northern and Central Annamites Camera Traps 2.0, IUCN SSC Asian Wild Cattle Specialist Group, Saola Working Group:
  <https://lila.science/datasets/swg-camera-traps>
* Nkhotakota Camera Traps: Appel et al. 2025, *Ecological Applications* 35(6):e70096;
  <https://lila.science/datasets/nkhotakota-camera-traps/>

## Limitations and future work
* **Generic classes:** "Tiger", "Elephant", "Deer", "Monkey" and "Bear" cover several species; the model cannot tell a
  Bengal from an Amur tiger, or a sambar from a chital.
* **No data for some well-known Indian animals** (peacock, nilgai, gaur, jackal, chital as its own class): no public
  dataset with box labels was found. Images of animals outside the 11 classes may be missed or labelled as the closest known class.
* Camera-trap data is not from India (Southeast Asia and Africa), and rare classes have few camera-trap images
  (tiger ~180, lion ~120, rhino ~165), so camera-trap performance on those classes may be lower than on photos.
* Augmentation is deliberately simple (flip and colour jitter). Mosaic, scale and translate augmentation could improve small-object recall.
* Video results have not been evaluated quantitatively: no annotated videos were available, so tracking accuracy
  (ID switches, counting errors) is not measured. Fast or heavily overlapping animals can still split into two tracks.
* Future extensions: hand-labelling Indian camera-trap images for missing species, official ByteTrack/Kalman tracking,
  larger variants (YOLO11s/m), TFLite/ONNX export for edge camera traps, and time and location analytics.

---
**Author:** Trivikram K.

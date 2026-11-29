# 🐾 Wildlife Species Monitoring AI

An end-to-end wildlife species detection and CCTV / camera-trap monitoring system for **11 animal classes**:
**Tiger, Leopard, Lion, Elephant, Rhinoceros, Deer, Bear, Monkey, Wild Boar, Crocodile, and Snake**.

Powered by **YOLO11 Nano** (`yolo11n`) implemented in pure **Keras 3** ([kyolo](https://github.com/IMvision12/kyolo)) on the **TensorFlow** backend, fine-tuned on **Open Images V7** photos combined with real **camera-trap** imagery from **LILA BC** (`WCS`, `SWG`, `Nkhotakota`). The project includes a dark-themed **Streamlit** web application for single-image inspection, synchronized video tracking, and multi-image batch analysis.

---

## Contents
1. [Application Overview & Features](#application-overview--features)
2. [Project Structure](#project-structure)
3. [Dataset](#dataset)
4. [Model Architecture & Training](#model-architecture--training)
5. [Video Detection & Tracking](#video-detection--tracking)
6. [Evaluation & Results](#evaluation--results)
7. [Running Locally](#running-locally)
8. [Training in Google Colab](#training-in-google-colab)
9. [Licensing & Attribution](#licensing--attribution)
10. [Limitations & Future Work](#limitations--future-work)

---

## Application Overview & Features

The Streamlit application (`app.py`) uses a **deep slate-emerald dark theme** (`.streamlit/config.toml`), a **left-sidebar navigation menu**, and a **Confidence Threshold slider** (default `0.50`, calibrated on the validation split):

| Section | Description |
|---|---|
| **🏠 Home** | Project overview with key performance snapshots (`11 Species`, `YOLO11n`, Test Precision/Recall, `mAP@50`), supported species grid, and monitoring mode summaries. |
| **📷 Image Processing** | Upload a JPG/PNG image or CCTV frame to view **Original Image** (left) and **Detected Image** (right) side-by-side, along with KPI metrics, per-detection confidence bars, and annotated image download. |
| **🎬 Video Processing** | Upload MP4/MOV/AVI/MKV/M4V/WEBM clips for multi-frame detection and unique-animal tracking. Displays **Original Video** (left) and **Detected Video** (right) in a **synchronized simultaneous playback** player with unified play/pause, restart, and timeline scrubbing, plus track summaries and MP4 download. |
| **🗂️ Batch Processing** | Upload multiple camera-trap images at once for aggregate species counts, an interactive Plotly distribution chart, filterable annotated gallery, and **ZIP** (annotated images) + **CSV** (detection summary) exports. |

---

## Project Structure

```text
Wildlife_Species_Detection_YOLO/
├── .streamlit/
│   └── config.toml                 # Dark slate-emerald theme & upload config
├── models/
│   ├── best.weights.h5             # Trained YOLO11n Keras 3 weights (11 classes)
│   ├── class_names.json            # 11 class labels & source mappings
│   ├── inference_config.json       # Calibrated thresholds & NMS settings
│   ├── model_config.json           # Architecture & training metadata
│   └── preprocessing_config.json   # Letterbox size (640x640) & pad color
├── notebooks/
│   └── Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb  # Colab training & export
├── reports/                        # Evaluation metrics, confusion matrix & plots
├── sample_images/                  # Held-out test images with attribution
├── src/
│   ├── analytics.py                # Summary statistics, species tables & Plotly charts
│   ├── dataset_preparation.py      # Letterbox, box transforms & dataset loaders
│   ├── detection.py                # WildlifeDetector (YOLO11n load, inference, drawing)
│   ├── tracking.py                 # Two-stage IoU tracker for unique video counts
│   └── video.py                    # Video probing, frame sampling & H.264 output
├── tools/
│   └── build_notebook.py           # Regenerates the Colab notebook from src/
├── app.py                          # Streamlit web application
└── requirements.txt                # Python dependencies
```

---

## Dataset

Training combines everyday wildlife photography with real camera-trap imagery (including night/infrared, partial views, and cluttered forest backgrounds) across **13,730 images** (`9,769` train / `1,921` validation / `2,040` test), grouped by camera location, perceptual hash, and MD5 to prevent data leakage across splits.

The training dataset combines general wildlife photography with real-world camera-trap imagery, including night/infrared images, partial animal views, and cluttered forest backgrounds.

The final dataset contains **13,730 images**, divided into three subsets.

### Dataset Distribution

| Dataset Split | Images |
|---|---:|
| Training | 9,769 |
| Validation | 1,921 |
| Testing | 2,040 |
| **Total** | **13,730** |

The dataset was divided using camera location, perceptual hashing, and MD5 hashing to minimize data leakage between training, validation and test subsets.

### Dataset Sources

| Dataset Source | Contribution | License |
|---|---|---|
| **Open Images V7** (Google) | Human-verified bounding boxes across 10 classes | Annotations CC BY 4.0; photos CC BY 2.0 |
| **WCS Camera Traps** (LILA BC) | Tiger, leopard, lion, elephant, rhino, deer, monkey, bear, wild boar | CDLA-Permissive-1.0 |
| **SWG Camera Traps** (LILA BC) | Wild boar, deer, monkey, bear | CDLA-Permissive-1.0 |
| **Nkhotakota Camera Traps** (LILA BC) | Leopard, African elephant | CDLA-Permissive-1.0 |

---

## Model Architecture & Training

- **Architecture:** `YOLO11n` (`kyolo 0.1.5`, `640×640×3` input, `reg_max = 16`, strides `8/16/32`), initialized from official COCO-pretrained `yolo11n.pt` (`147/168` layers transferred; `21` classification-branch layers re-initialized for 11 classes).
- **Training Setup:** `AdamW` (`lr = 5e-4`, 3-epoch linear warmup, weight decay `5e-4`, `clipnorm = 10.0`), batch size `16`, mixed precision (`float16` compute / `float32` weights), `30` epochs in `59.3` minutes on an NVIDIA T4 GPU (`best_val_loss = 3.107` at epoch 27).
- **Post-Processing:** `YOLOPostprocessor` with DFL decoding, class-aware greedy NMS (`iou_threshold = 0.60`), and validation-calibrated confidence threshold (`0.50`).

---

## Video Detection & Tracking

Video monitoring reuses the trained image detector without requiring separate video training:
1. Frames are sampled at a selectable rate (`3`, `6`, or `12` fps), while skipped frames reuse the latest boxes for smooth playback.
2. Overlapping cross-class detections (`IoU ≥ 0.70`) are merged before tracking, and color-histogram scene-cut detection resets tracks on hard camera switches.
3. `src/tracking.py` links detections across frames using a two-stage IoU tracker with constant-velocity box prediction and confidence-weighted species voting so each animal is counted once per appearance.
4. Annotated output is encoded as browser-playable **H.264 MP4** via `imageio-ffmpeg`.

---

## Evaluation & Results

Evaluated on the held-out **test split (`2,040` images, `2,693` ground-truth boxes)** from `reports/evaluation_metrics.json` and `reports/per_class_metrics.csv`:

| Metric (Test Split) | Value |
|---|---|
| **mAP@0.5** | **0.794** |
| **mAP@0.5:0.95** | **0.603** |
| **mAP@0.75** | **0.659** |
| **AR@100** | **0.695** |
| **Precision / Recall / F1** (`conf = 0.50`) | **0.836 / 0.729 / 0.779** |

<details>
<summary>Per-Class Test Metrics (click to expand)</summary>

| Class | Test Boxes | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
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

</details>

---

## Running Locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Open **http://localhost:8501** in your browser. To point to model artifacts in another directory, set the `WILDLIFE_MODELS_DIR` environment variable.

### Deploying on Streamlit Community Cloud

1. On [share.streamlit.io](https://share.streamlit.io), click **Create app** and pick this repository, branch `main`, main file `app.py`.
2. Open **Advanced settings** and set **Python version** to **3.12** or **3.13**. Do **not** use 3.14: TensorFlow 2.21 has no Python 3.14 build, so the install fails at "Error installing requirements".
3. Click **Deploy**. The first build installs TensorFlow, which takes a few minutes.

The Python version cannot be changed on an existing app. If an app was already deployed with the wrong version, delete it (**⋮ → Settings → Delete**) and deploy it again with the right one.

---

## Training in Google Colab

1. Upload `notebooks/Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb` to Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells (`QUICK_RUN = False` for full training; checkpoints save to Google Drive).
4. Extract the exported `wildlife_model_artifacts.zip` into the project root.

---

## Licensing & Attribution

- **Open Images V7:** Annotations under **CC BY 4.0**; photos under **CC BY 2.0** (attribution exported in `reports/open_images_attribution.csv` and `sample_images/ATTRIBUTION.txt`).
- **LILA BC Camera Traps (WCS, SWG, Nkhotakota):** **CDLA-Permissive-1.0**.
- **Ultralytics YOLO11 Weights:** **AGPL-3.0** (the fine-tuned weights in `models/best.weights.h5` are derived from `yolo11n.pt` and inherit AGPL-3.0).
- **kyolo, TensorFlow, Keras, Streamlit, OpenCV, Plotly:** Apache-2.0 / MIT / BSD-style licenses.

---

## Limitations & Future Work

- **Grouped Classes:** `Tiger`, `Elephant`, `Deer`, `Monkey`, and `Bear` aggregate multiple sub-species due to dataset label granularity.
- **Night-Time / Small Objects:** Small or infrared camera-trap subjects (such as `Wild Boar`) have higher miss rates than daytime photos.
- **Future Extensions:** Fine-grained regional species labels, Kalman-filtered tracking, and TFLite/ONNX edge deployment for field camera traps.

---

## Training in Google Colab

The complete model training and export workflow is available in:

`notebooks/Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb`

To reproduce the training process:

1. Upload the notebook to Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Execute the notebook cells.
4. Set `QUICK_RUN = False` for full training.
5. Allow training checkpoints to be saved to Google Drive.
6. Extract the exported `wildlife_model_artifacts.zip` into the project root.

The exported artifacts contain the trained model weights and configuration files required for local inference.

---

## Licensing & Attribution

This project incorporates datasets, pretrained weights, and open-source libraries from multiple sources. Their respective licensing and attribution requirements must be followed.

| Component | License / Attribution |
|---|---|
| Open Images V7 Annotations | CC BY 4.0 |
| Open Images V7 Images | CC BY 2.0 |
| WCS Camera Traps | CDLA-Permissive-1.0 |
| SWG Camera Traps | CDLA-Permissive-1.0 |
| Nkhotakota Camera Traps | CDLA-Permissive-1.0 |
| Official YOLO11 Pretrained Weights | AGPL-3.0 |
| kyolo | Apache-2.0 |
| TensorFlow | Apache-2.0 |
| Keras | Apache-2.0 |
| Streamlit | Apache-2.0 |
| OpenCV | Apache-2.0 |

The fine-tuned model weights are derived from the official YOLO11 pretrained checkpoint and are subject to the applicable upstream licensing requirements.

Open Images V7 image and annotation attribution is maintained in:

- `reports/open_images_attribution.csv`
- `sample_images/ATTRIBUTION.txt`

Review the relevant licenses and attribution requirements before redistributing the dataset or model artifacts or using the application commercially.

---

## Limitations & Future Work

### Current Limitations

- **Grouped Wildlife Categories:** Tiger, Elephant, Deer, Monkey, and Bear aggregate multiple subspecies because of the original dataset annotation granularity.
- **Night-Time and Small Objects:** Small, distant, partially visible, and infrared camera-trap subjects can be more difficult to detect.
- **Wild Boar Detection:** Wild Boar has a comparatively lower AP@0.5 score because of challenging camera-trap appearances.
- **Domain Variation:** Detection performance can vary with lighting, image quality, camera placement, and environmental conditions.

### Future Improvements

- Introduce finer-grained regional wildlife species classifications.
- Improve small-object and night-time detection.
- Explore Kalman-filter-based tracking.
- Extend wildlife monitoring to continuous video streams.
- Investigate TensorFlow Lite and ONNX-based edge deployment for field camera traps.

---

## Author
**Trivikram Kambhampati**

© 2026 Trivikram K. All Rights Reserved.

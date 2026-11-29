# 🐾 Wildlife Species Monitoring AI

An end-to-end AI-powered wildlife species detection and CCTV/camera-trap monitoring system capable of identifying **11 animal classes**: Tiger, Leopard, Lion, Elephant, Rhinoceros, Deer, Bear, Monkey, Wild Boar, Crocodile, and Snake.

Powered by **YOLO11 Nano (YOLO11n)** implemented using **Keras 3 and TensorFlow** through [kyolo](https://github.com/IMvision12/kyolo), the model is fine-tuned on a combination of Open Images V7 photographs and real-world camera-trap imagery from LILA BC (WCS, SWG, and Nkhotakota).

The project includes an interactive **Streamlit application** supporting single-image inspection, video detection and tracking, and multi-image batch analysis.

---

## Contents

1. [Application Overview & Features](#application-overview--features)
2. [Supported Wildlife Species](#supported-wildlife-species)
3. [Project Structure](#project-structure)
4. [Dataset](#dataset)
5. [Model Architecture & Training](#model-architecture--training)
6. [Video Detection & Tracking](#video-detection--tracking)
7. [Evaluation & Results](#evaluation--results)
8. [Running Locally](#running-locally)
9. [Training in Google Colab](#training-in-google-colab)
10. [Licensing & Attribution](#licensing--attribution)
11. [Limitations & Future Work](#limitations--future-work)
12. [Author](#author)

---

## Application Overview & Features

The Streamlit application (`app.py`) uses a **dark slate-emerald theme** configured through `.streamlit/config.toml`, a left-sidebar navigation menu, and a configurable Confidence Threshold slider.

The default confidence threshold is `0.50`, calibrated using the validation split.

### Application Modules

| Section | Description |
|---|---|
| **Home** | Project overview with key performance snapshots, including 11 supported species, YOLO11n architecture, test Precision, Recall and mAP@50, supported species grid, and monitoring mode summaries. |
| **Image Processing** | Upload JPG/PNG images or camera-trap frames. View Original Image and Detected Image side by side, along with detection KPIs, confidence bars, and annotated image downloads. |
| **Video Processing** | Upload MP4/MOV/AVI/MKV/M4V/WEBM clips for multi-frame detection and unique-animal tracking. Includes synchronized original and detected video playback, unified play/pause, restart, timeline scrubbing, track summaries, and MP4 downloads. |
| **Batch Processing** | Upload multiple camera-trap images for aggregate species counts, interactive Plotly distribution charts, filterable annotated galleries, and ZIP/CSV exports. |

---

## Supported Wildlife Species

The trained model recognizes 11 wildlife categories:

| No. | Wildlife Species |
|---:|---|
| 1 | Tiger |
| 2 | Leopard |
| 3 | Lion |
| 4 | Elephant |
| 5 | Rhinoceros |
| 6 | Deer |
| 7 | Bear |
| 8 | Monkey |
| 9 | Wild Boar |
| 10 | Crocodile |
| 11 | Snake |

**Note:** Some categories aggregate multiple subspecies because of the available dataset annotation granularity. The model predicts the supported grouped categories rather than fine-grained subspecies.

---

## Project Structure

```text
Wildlife_Species_Detection_YOLO/
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── best.weights.h5
│   ├── class_names.json
│   ├── inference_config.json
│   ├── model_config.json
│   └── preprocessing_config.json
│
├── notebooks/
│   └── Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb
│
├── reports/
│   ├── evaluation_metrics.json
│   ├── per_class_metrics.csv
│   └── Evaluation plots and visualizations
│
├── sample_images/
│   └── ATTRIBUTION.txt
│
├── src/
│   ├── analytics.py
│   ├── dataset_preparation.py
│   ├── detection.py
│   ├── tracking.py
│   └── video.py
│
├── tools/
│   └── build_notebook.py
│
├── app.py
└── requirements.txt
```

### Important Files

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application. |
| `models/best.weights.h5` | Fine-tuned YOLO11n Keras model weights for 11 classes. |
| `models/class_names.json` | Wildlife class labels and source mappings. |
| `models/inference_config.json` | Calibrated confidence thresholds and NMS settings. |
| `models/model_config.json` | Model architecture and training metadata. |
| `models/preprocessing_config.json` | Image preprocessing configuration, including letterbox size and padding color. |
| `src/detection.py` | WildlifeDetector implementation, model loading, inference and bounding-box visualization. |
| `src/tracking.py` | Custom two-stage IoU-based video tracking implementation. |
| `src/video.py` | Video processing, frame sampling and H.264 encoding. |
| `src/analytics.py` | Species statistics, detection summaries and Plotly visualizations. |

---

## Dataset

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
| **Open Images V7 (Google)** | Human-verified bounding-box annotations across 10 animal categories. | Annotations: CC BY 4.0; Images: CC BY 2.0 |
| **WCS Camera Traps (LILA BC)** | Tiger, Leopard, Lion, Elephant, Rhinoceros, Deer, Monkey, Bear and Wild Boar. | CDLA-Permissive-1.0 |
| **SWG Camera Traps (LILA BC)** | Wild Boar, Deer, Monkey and Bear. | CDLA-Permissive-1.0 |
| **Nkhotakota Camera Traps (LILA BC)** | Leopard and African Elephant. | CDLA-Permissive-1.0 |

Combining these sources introduces variations in lighting conditions, camera angles, animal poses, image quality, and natural environments.

---

## Model Architecture & Training

The project uses **YOLO11 Nano (YOLO11n)** implemented through the `kyolo 0.1.5` library using Keras 3 with TensorFlow as the backend.

The architecture was initialized using official COCO-pretrained YOLO11n weights, converted into Keras-compatible weights, and fine-tuned for our 11 wildlife detection categories.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | YOLO11n |
| Implementation | kyolo 0.1.5 |
| Deep Learning Framework | TensorFlow |
| API | Keras 3 |
| Input Resolution | 640 × 640 × 3 |
| Number of Classes | 11 |
| Regression Bins | 16 |
| Detection Strides | 8, 16, 32 |
| Pretrained Layers Transferred | 147 / 168 |
| Classification Branch | Reinitialized for 11 classes |

### Training Configuration

The model was trained using the following configuration:

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning Rate | 0.0005 |
| Linear Warmup | 3 epochs |
| Weight Decay | 0.0005 |
| Gradient Clipping | 10.0 |
| Batch Size | 16 |
| Training Epochs | 30 |
| GPU | NVIDIA T4 |
| Training Time | 59.3 minutes |
| Best Validation Loss | 3.107 |
| Best Validation Epoch | 27 |

Mixed-precision training was enabled using FP16 computation and FP32 model weights.

### Detection Post-Processing

A custom `YOLOPostprocessor` is used to convert raw model predictions into final detections.

The post-processing workflow includes:

- Distribution Focal Loss (DFL) decoding.
- Bounding-box coordinate decoding.
- Class-aware greedy Non-Maximum Suppression (NMS).
- Confidence-based filtering.

**Post-processing configuration:**

- Confidence threshold: `0.50`
- NMS IoU threshold: `0.60`

The confidence threshold was calibrated using the validation split.

---

## Video Detection & Tracking

The application extends image-based wildlife detection to video monitoring without requiring a separately trained video detection model.

The same trained YOLO11 detector is reused to process individual video frames.

### Video Processing Workflow

1. **Frame Sampling:** Video frames are sampled at selectable rates of 3, 6, or 12 FPS. Skipped frames reuse the latest available detections to maintain smoother playback.

2. **Overlapping Detection Handling:** Cross-class overlapping detections with IoU ≥ 0.70 are merged before tracking.

3. **Scene-Cut Detection:** Color-histogram-based scene-cut detection resets tracks when a hard camera transition occurs.

4. **Object Tracking:** A custom two-stage IoU tracker links detections across frames using constant-velocity bounding-box prediction.

5. **Species Assignment:** Confidence-weighted species voting helps maintain consistent species labels for tracked animals.

6. **Video Export:** Annotated videos are encoded into browser-compatible H.264 MP4 format using `imageio-ffmpeg`.

The tracking system helps estimate unique animal appearances within a video instead of simply counting every detection across all frames.

---

## Evaluation & Results

The final YOLO11 model was evaluated on the held-out test dataset containing **2,040 images and 2,693 ground-truth bounding boxes**.

The results are taken from the project's evaluation artifacts:

- `reports/evaluation_metrics.json`
- `reports/per_class_metrics.csv`

### Overall Test Performance

| Evaluation Metric | Test Result |
|---|---:|
| **mAP@0.5** | **0.794** |
| **mAP@0.5:0.95** | **0.603** |
| **mAP@0.75** | **0.659** |
| **AR@100** | **0.695** |
| **Precision** (confidence = 0.50) | **0.836** |
| **Recall** (confidence = 0.50) | **0.729** |
| **F1-Score** (confidence = 0.50) | **0.779** |

### Per-Class Test Performance

| Wildlife Species | Test Boxes | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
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

### Performance Insights

- Tiger and Lion detection achieved AP@0.5 scores of 0.885 and 0.870, respectively.
- Rhinoceros detection achieved the highest AP@0.5:0.95 score of 0.758.
- Elephant detection had the highest number of ground-truth test boxes (442).
- Monkey and Wild Boar detection remain comparatively challenging, with AP@0.5 scores of 0.719 and 0.695.

These results highlight the importance of evaluating detection performance individually across wildlife categories rather than relying only on an overall metric.

---

## Running Locally

### 1. Clone the Repository

```bash
git clone https://github.com/vicky1332/Wildlife_Species_Detection_YOLO.git

cd Wildlife_Species_Detection_YOLO
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The trained model artifacts must be available inside the `models/` directory.

To use model artifacts stored in a different directory, configure the `WILDLIFE_MODELS_DIR` environment variable.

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

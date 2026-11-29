# Trained model artifacts

Extract `wildlife_model_artifacts.zip` (produced by the Colab notebook) into the
project root. This folder must then contain:

| File | Purpose |
|---|---|
| `best.weights.h5` | Fine-tuned YOLO11n weights (Keras 3, raw kyolo model) |
| `class_names.json` | Class names, class-id mapping, non-animal classes |
| `model_config.json` | kyolo factory, class count, input shape, training summary |
| `preprocessing_config.json` | Letterbox / normalisation settings |
| `inference_config.json` | Confidence (chosen on validation) and NMS thresholds |

The app refuses to run detection until these real artifacts are present.
Weights derived from Ultralytics YOLO11 are AGPL-3.0 licensed.

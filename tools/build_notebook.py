"""Generate notebooks/Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb.

The notebook embeds ``src/dataset_preparation.py`` and ``src/detection.py``
verbatim (via ``%%writefile`` cells), so the Colab training pipeline and the
local Streamlit app always share identical preprocessing and inference code.

Run from the project root after editing either module:

    python tools/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb"

cells = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n"),
        }
    )


def module_cell(rel_path: str, target: str) -> None:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    code(f"%%writefile {target}\n{src}")


# =========================================================================== #
md(r"""
# 🦌 Wildlife Species Detection & Monitoring — YOLO11n + TensorFlow/Keras 3

Fine-tunes **YOLO11 Nano** (pure Keras 3 implementation from [`kyolo`](https://github.com/IMvision12/kyolo), TensorFlow backend)
to detect **11 wildlife classes familiar in India**: Tiger, Leopard, Lion, Elephant, Rhinoceros, Deer, Bear, Monkey,
Wild Boar, Crocodile and Snake. Training data combines **Open Images V7** photos with real **camera-trap** images
(WCS, SWG and Nkhotakota collections on LILA BC). The notebook evaluates the model with COCO-style metrics and exports
everything the local Streamlit app needs.

**How to run**

1. `Runtime → Change runtime type → T4 GPU`.
2. Defaults are set for the **full training run** (`QUICK_RUN = False`, checkpoints mirrored to Google Drive).
   Set `QUICK_RUN = True` only for a ~15 min smoke test on ~650 images.
3. `Runtime → Run all`. Approve the Google Drive prompt that appears in the **first minutes** (section 3); after that the run needs no input.
   If Colab disconnects, set `RESUME_FROM_DRIVE = True` and `Run all` again: training continues from the last saved epoch.
4. At the end, download `wildlife_model_artifacts.zip` and `File → Download → Download .ipynb`.

| Stage | Full run (T4, approx.) |
|---|---|
| Install + weight conversion | 3–5 min |
| Annotation download + image download (~15k images) | 8–15 min |
| Preprocessing (letterbox cache) | 4–8 min |
| Training (up to 30 epochs, early stopping) | measured live in section 13 |
| Evaluation + export | 3–5 min |

PyTorch / Ultralytics are used **only** to read the official `yolo11n.pt` checkpoint and to verify the converted weights numerically.
All training and inference run in TensorFlow/Keras.
""")

md(r"""
## 1. Configuration
Every tunable setting lives here. Leave the defaults for the first run.
""")
code(r"""
# ---- run mode ---------------------------------------------------------------
QUICK_RUN = False             # False: full training (default). True: small subset + 3 epochs (pipeline test).

# ---- data ---------------------------------------------------------------------
SEED = 42
IMAGE_SIZE = 640
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
NEAR_DUP_HAMMING = 8          # dHash (256-bit) distance treated as a near-duplicate

# ---- classes and data sources -------------------------------------------------
CLASS_NAMES = ["Tiger", "Leopard", "Lion", "Elephant", "Rhinoceros", "Deer", "Bear", "Monkey",
               "Wild Boar", "Crocodile", "Snake"]
NC = len(CLASS_NAMES)
CLASS_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}
NON_ANIMAL = []               # every class is an animal

# Open Images V7 class ids (MIDs) -> our class. "Pig" is deliberately NOT used (mostly farm pigs).
OI_CLASS_MAP = {"/m/07dm6": "Tiger", "/m/0c29q": "Leopard", "/m/096mb": "Lion", "/m/0bwd_0j": "Elephant",
                "/m/03d443": "Rhinoceros", "/m/09kx5": "Deer", "/m/01dws": "Bear", "/m/01dxs": "Bear",
                "/m/08pbxl": "Monkey", "/m/09f_2": "Crocodile", "/m/078jl": "Snake"}

# LILA BC camera-trap box files: species name in the file -> our class (anything else is excluded)
LILA = "https://storage.googleapis.com/public-datasets-lila"
CT_SOURCES = {
    "wcs": {"meta_url": f"{LILA}/wcs/wcs_20220205_bboxes_with_classes.zip", "image_base": f"{LILA}/wcs-unzipped",
            "credit": "WCS Camera Traps, Wildlife Conservation Society, via LILA BC (CDLA-Permissive-1.0)",
            "classes": {"panthera tigris": "Tiger", "panthera pardus": "Leopard", "panthera leo": "Lion",
                        "elephas maximus": "Elephant", "loxodonta africana": "Elephant",
                        "diceros bicornis": "Rhinoceros", "dicerorhinus sumatrensis": "Rhinoceros",
                        "ceratotherium simum": "Rhinoceros", "rusa unicolor": "Deer", "muntiacus muntjak": "Deer",
                        "muntiacus rooseveltorum": "Deer", "muntiacus vuquangensis": "Deer", "muntiacus sp": "Deer",
                        "macaca nemestrina": "Monkey", "macaca arctoides": "Monkey", "macaca fascicularis": "Monkey",
                        "macaca assamensis": "Monkey", "macaca mulatta": "Monkey", "presbytis thomasi": "Monkey",
                        "presbytis sp": "Monkey", "helarctos malayanus": "Bear", "ursus thibetanus": "Bear",
                        "sus scrofa": "Wild Boar", "sus barbatus": "Wild Boar", "sus sp": "Wild Boar"}},
    "swg": {"meta_url": f"{LILA}/swg-camera-traps/swg_camera_traps.bounding_boxes.with_species.zip",
            "image_base": f"{LILA}/swg-camera-traps",
            "credit": "SWG (2021): Northern and Central Annamites Camera Traps 2.0, IUCN SSC Asian Wild Cattle SG "
                      "Saola Working Group, via LILA BC (CDLA-Permissive-1.0)",
            "classes": {"eurasian_wild_pig": "Wild Boar", "sambar": "Deer", "large_antlered_muntjac": "Deer",
                        "roosevelts_muntjac_group": "Deer", "red_muntjac": "Deer", "unidentified_muntjac": "Deer",
                        "stump_tailed_macaque": "Monkey", "pig_tailed_macaque": "Monkey",
                        "assam_or_rhesus_macaque": "Monkey", "macaque_not_stump_tailed": "Monkey",
                        "unidentified_macaque": "Monkey", "phayres_langur": "Monkey", "hatinh_langur": "Monkey",
                        "asiatic_black_bear": "Bear", "sun_bear": "Bear", "unidentified_bear": "Bear"}},
    "nk": {"meta_url": f"{LILA}/nkhotakota-camera-traps/nkhotakota_camera_traps.json.zip",
           "image_base": f"{LILA}/nkhotakota-camera-traps",
           "credit": "Nkhotakota Camera Traps (Appel et al. 2025, Ecological Applications 35(6):e70096), via LILA BC "
                     "(CDLA-Permissive-1.0)",
           "classes": {"leopard": "Leopard", "african_savanna_elephant": "Elephant"}},
}

# Images per class (an image counts for every class it contains). None = use all available.
OI_MAX_IMAGES_PER_CLASS = 40 if QUICK_RUN else 1200
CT_MAX_IMAGES_PER_CLASS = ({c: 20 for c in CLASS_NAMES} if QUICK_RUN else
                           {"Tiger": None, "Leopard": None, "Lion": None, "Rhinoceros": None, "Bear": None,
                            "Elephant": 500, "Deer": 500, "Monkey": 500, "Wild Boar": 1500})

# ---- training -----------------------------------------------------------------
BATCH_SIZE = 16               # T4 handles 16 easily with mixed precision
EPOCHS = 3 if QUICK_RUN else 30
PATIENCE = 7                  # early stopping on val_loss
LEARNING_RATE = 5e-4          # AdamW peak learning rate
WARMUP_EPOCHS = 1 if QUICK_RUN else 3
WEIGHT_DECAY = 5e-4
CLIP_NORM = 10.0
JIT_COMPILE = True            # XLA; falls back to False automatically if compilation fails
MIXED_PRECISION = True        # float16 compute on T4 tensor cores; automatic float32 fallback
SPEED_CHECK_STEPS = 30        # first real training steps, used to verify stability and measure speed

# ---- inference / evaluation ---------------------------------------------------
IOU_THRESHOLD = 0.6
MAX_DETECTIONS = 100
EVAL_BATCH = 16

# ---- persistence (recommended for full runs: survives Colab disconnects) ------
SAVE_TO_DRIVE = True          # mirror checkpoints + artifacts to Google Drive (asked once, at the start)
RESUME_FROM_DRIVE = False     # continue an interrupted run from Drive checkpoints

from pathlib import Path
WORK = Path("/content/wildlife")
DATA_DIR = WORK / "data"
IMG_DIR = DATA_DIR / "images"
PREP_DIR = WORK / "prepared"
PREP_IMG_DIR = PREP_DIR / "images_640"
RUN_DIR = WORK / "run"
ART_DIR = Path("/content/wildlife_artifacts")
ZIP_PATH = Path("/content/wildlife_model_artifacts.zip")
for p in (WORK, DATA_DIR, IMG_DIR, PREP_IMG_DIR, RUN_DIR,
          ART_DIR / "models", ART_DIR / "reports", ART_DIR / "sample_images"):
    p.mkdir(parents=True, exist_ok=True)
print("QUICK_RUN =", QUICK_RUN, "| EPOCHS =", EPOCHS, "| BATCH_SIZE =", BATCH_SIZE)
""")

md(r"""
## 2. Environment setup
Installs `kyolo` (Keras 3 YOLO), `ultralytics` (checkpoint reading only) and `pycocotools`.
If Colab asks you to restart the session after installation, restart and run all cells again.
""")
code(r"""
!pip install -q kyolo==0.1.5 ultralytics pycocotools
""")

md(r"""
## 3. TensorFlow / Keras backend verification and GPU check
`KERAS_BACKEND` must be set **before** Keras is imported. GPU memory growth lets TensorFlow share the GPU politely.
""")
code(r"""
import os, re, sys, gc, json, time, math, shutil, random, logging, warnings, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)

import keras
import kyolo
from kyolo.models import yolo11n, load_pretrained_weights
from kyolo.training import YOLODetector
from kyolo.losses import YOLODetectionLoss
from kyolo.postprocessing import YOLOPostprocessor

keras.utils.set_random_seed(SEED)
random.seed(SEED)

assert keras.backend.backend() == "tensorflow", keras.backend.backend()
VERSIONS = {
    "python": sys.version.split()[0],
    "tensorflow": tf.__version__,
    "keras": keras.__version__,
    "kyolo": kyolo.__version__,
    "numpy": np.__version__,
    "opencv": cv2.__version__,
}
for k, v in VERSIONS.items():
    print(f"{k:>10}: {v}")
print("Keras backend:", keras.backend.backend())
print("Image data format:", keras.config.image_data_format())

print("\nGPUs visible to TensorFlow:", gpus)
if not gpus:
    raise SystemExit("No GPU found. Select Runtime → Change runtime type → T4 GPU, then run all again.")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv"], capture_output=True, text=True).stdout)

# Forest-green, single-hue chart style used throughout the notebook.
# Google Drive is mounted NOW (not mid-run) so "Run all" never stops later waiting for approval.
DRIVE_DIR = None
if SAVE_TO_DRIVE or RESUME_FROM_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_DIR = Path("/content/drive/MyDrive/wildlife_yolo11_run" + ("_quick" if QUICK_RUN else ""))
        DRIVE_DIR.mkdir(parents=True, exist_ok=True)
        print("Checkpoints will be mirrored to", DRIVE_DIR)
    except Exception as e:
        print(f"Google Drive not available ({e}); continuing without Drive checkpoints.")
        DRIVE_DIR = None

FOREST, MOSS, MUTED = "#2E6B3F", "#7FA36B", "#5B6B5E"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3E9E1", "axes.axisbelow": True})
""")

md(r"""
## 4. Shared project modules
These two cells write the **exact same** `dataset_preparation.py` and `detection.py` used by the Streamlit app
(letterbox, box transforms, annotation cleaning, leakage-free splitting, inference).
""")
code(r"""
SRC_DIR = Path("/content/wildlife_src")
SRC_DIR.mkdir(parents=True, exist_ok=True)
""")
module_cell("src/dataset_preparation.py", "/content/wildlife_src/dataset_preparation.py")
module_cell("src/detection.py", "/content/wildlife_src/detection.py")
code(r"""
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import importlib, dataset_preparation as dp
importlib.reload(dp)
from dataset_preparation import (load_image_rgb, letterbox, boxes_to_letterbox, boxes_from_letterbox,
    open_images_records, camera_trap_records, select_balanced, finalize_boxes, dhash, file_md5,
    group_near_duplicates, primary_labels, stratified_group_split, pad_targets)
print("Shared modules imported from", SRC_DIR)
""")

# --------------------------------------------------------------------------- #
md(r"""
## 5. Official YOLO11n checkpoint → Keras conversion
Downloads the official COCO-pretrained `yolo11n.pt` and converts it with kyolo's name-based converter.
Every Keras variable must receive a tensor (no misses).

> **License:** the official YOLO11 weights are **AGPL-3.0**; weights converted or fine-tuned from them inherit AGPL-3.0.
""")
code(r"""
import urllib.request

def download(url, dest, desc=None, retries=3, verbose=True):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                done, t0, last = 0, time.time(), 0
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if verbose and total and (time.time() - last > 5 or done == total):
                        last = time.time()
                        print(f"  {desc or dest.name}: {done/1e6:,.0f}/{total/1e6:,.0f} MB "
                              f"({done/1e6/max(time.time()-t0,1e-6):.1f} MB/s)")
            tmp.rename(dest)
            return dest
        except Exception as e:
            if verbose or attempt == retries:
                print(f"  attempt {attempt} failed for {url}: {e}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"download failed: {url}")

PT_PATH = WORK / "yolo11n.pt"
COCO_H5 = WORK / "yolo11n_coco.weights.h5"
try:
    download("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt", PT_PATH)
except RuntimeError:
    from ultralytics import YOLO
    YOLO("yolo11n.pt")                       # ultralytics' own downloader
    shutil.move("yolo11n.pt", PT_PATH)
print("checkpoint:", PT_PATH, f"{PT_PATH.stat().st_size/1e6:.1f} MB")

from kyolo.models.yolo11.convert_yolo11_torch_to_keras import convert as convert_yolo11
conv_report = convert_yolo11(str(PT_PATH), variant="n", nc=80, imgsz=IMAGE_SIZE,
                             output=str(COCO_H5), method="name", verbose=True)
print(f"\nConversion: {conv_report['transferred']}/{conv_report['total']} variables, "
      f"{conv_report['skipped']} misses")
assert conv_report["skipped"] == 0 and conv_report["transferred"] == conv_report["total"]

coco_model = yolo11n(nc=80, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), weights=str(COCO_H5))
print("80-class Keras model loaded strictly from", COCO_H5.name)
""")

md(r"""
### 5.1 Numerical equivalence against the original PyTorch model
The same letterboxed image goes through both models. We compare the **raw head outputs** of every pyramid level
(box-distribution logits and class logits) captured with forward hooks on the Ultralytics `Detect` module,
plus the decoded boxes/scores when available.

All Keras inference calls go through a single `tf.function` with a fixed input signature, which also avoids TensorFlow retracing warnings.
""")
code(r"""
import torch
from ultralytics import YOLO
from kyolo.utils import COCO_CLASS_NAMES

def raw_fn(model):
    # One traced graph for any batch size -> no per-call retracing.
    @tf.function(input_signature=[tf.TensorSpec((None, IMAGE_SIZE, IMAGE_SIZE, 3), tf.float32)])
    def forward(x):
        return model(x, training=False)
    return forward

BUS = WORK / "bus.jpg"
download("https://ultralytics.com/images/bus.jpg", BUS)
bus_rgb = load_image_rgb(BUS)
bus_canvas, bus_meta = letterbox(bus_rgb, IMAGE_SIZE)
x_np = bus_canvas[None].astype(np.float32) / 255.0

keras_feats = [f.numpy() for f in raw_fn(coco_model)(x_np)]

torch_model = YOLO(str(PT_PATH)).model.float().eval()
head = torch_model.model[-1]
captured, hooks = {}, []
for i in range(len(head.cv2)):
    hooks.append(head.cv2[i].register_forward_hook(
        lambda m, a, o, i=i: captured.__setitem__(("box", i), o.detach().cpu().numpy())))
    hooks.append(head.cv3[i].register_forward_hook(
        lambda m, a, o, i=i: captured.__setitem__(("cls", i), o.detach().cpu().numpy())))
with torch.no_grad():
    torch_out = torch_model(torch.from_numpy(x_np).permute(0, 3, 1, 2).contiguous())
for h in hooks:
    h.remove()

reg = coco_model.reg_max * 4
rows = []
for i, kf in enumerate(keras_feats):
    k = np.transpose(kf, (0, 3, 1, 2))           # NHWC -> NCHW
    for part, kpart in (("box", k[:, :reg]), ("cls", k[:, reg:])):
        t = captured[(part, i)]
        rows.append({"level": f"P{i+3}", "branch": part, "shape": tuple(t.shape),
                     "max_abs_diff": float(np.abs(kpart - t).max()),
                     "mean_abs_diff": float(np.abs(kpart - t).mean())})
equiv = pd.DataFrame(rows)
display(equiv)

decoded_diff = None
y = torch_out[0] if isinstance(torch_out, (list, tuple)) else torch_out
if torch.is_tensor(y) and y.ndim == 3 and y.shape[1] == 84:
    try:
        from kyolo.ops.anchors import decode_raw_predictions
        from kyolo.layers.dfl import DFL
        kb, ks = decode_raw_predictions([tf.constant(f) for f in keras_feats], coco_model.strides,
                                        coco_model.reg_max, 80, DFL(coco_model.reg_max))
        y = y.numpy()
        decoded_diff = {"boxes_px": float(np.abs(kb.numpy() - np.transpose(y[:, :4], (0, 2, 1))).max()),
                        "scores": float(np.abs(ks.numpy() - np.transpose(y[:, 4:], (0, 2, 1))).max())}
        print("Decoded max |diff| (boxes in pixels, sigmoid scores):", decoded_diff)
    except Exception as e:
        print("Decoded-output comparison skipped:", e)
else:
    print("Decoded-output comparison skipped (unexpected Ultralytics output format); raw comparison above is authoritative.")

MAX_RAW_DIFF = float(equiv["max_abs_diff"].max())
EQUIV_TOL = 5e-3
print(f"Max raw-head |Keras − PyTorch| = {MAX_RAW_DIFF:.2e}  (tolerance {EQUIV_TOL:g})")
assert MAX_RAW_DIFF < EQUIV_TOL, "Converted weights do not reproduce the PyTorch model!"
print("✅ Numerical equivalence verified.")
""")

md(r"""
### 5.2 Pretrained 80-class inference sanity check
""")
code(r"""
coco_post = YOLOPostprocessor(nc=80, reg_max=coco_model.reg_max, strides=coco_model.strides,
                              conf_threshold=0.25, iou_threshold=0.7, max_detections=300)
dets = coco_post([tf.constant(f) for f in keras_feats]).numpy()[0]
dets = dets[dets[:, 4] > 0]
dets[:, :4] = boxes_from_letterbox(dets[:, :4], bus_meta)
print(f"{len(dets)} detections above 0.25:")
for x1, y1, x2, y2, s, c in dets:
    print(f"  {COCO_CLASS_NAMES[int(c)]:<12} {s:.3f}  [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
vis = bus_rgb.copy()
for x1, y1, x2, y2, s, c in dets:
    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (46, 107, 63), 3)
    cv2.putText(vis, f"{COCO_CLASS_NAMES[int(c)]} {s:.2f}", (int(x1), max(int(y1) - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (46, 107, 63), 2)
plt.figure(figsize=(5, 6)); plt.imshow(vis); plt.axis("off"); plt.title("Converted YOLO11n (COCO)"); plt.show()
assert len(dets) > 0, "pretrained model produced no detections"

del torch_model, head, captured, torch_out
gc.collect()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 6. Datasets: Open Images V7 + camera-trap images
Two kinds of images are combined, so the model works on everyday photos **and** on real camera-trap frames:

| Source | What it adds | Licence |
|---|---|---|
| **Open Images V7** (Google) | Human-verified boxes on photos for all 11 classes | Annotations CC BY 4.0, images CC BY 2.0 (attribution per image) |
| **WCS Camera Traps** (LILA BC) | Camera-trap tiger, leopard, lion, elephants, rhinos, deer, macaques, sun bear, wild boar | CDLA-Permissive-1.0 |
| **SWG Camera Traps** (LILA BC, Vietnam & Laos) | Camera-trap wild boar, sambar & muntjac deer, macaques, Asiatic black bear | CDLA-Permissive-1.0 |
| **Nkhotakota Camera Traps** (LILA BC, Malawi) | Camera-trap leopard and elephant | CDLA-Permissive-1.0 |

Quality rules applied automatically:
* Open Images: images with drawings/toys (`IsDepiction`), group boxes (`IsGroupOf`) or 90/180/270° rotation are dropped.
  *Bear* = Open Images "Bear" + "Brown bear" (no polar or teddy bears). Open Images "Pig" is **not** used (farm pigs);
  wild boar comes from camera traps only.
* Camera traps: an image is kept only if **every** species on it is one of our classes and has a box; at most 3 frames per
  burst sequence. Look-alikes that would teach wrong labels (jaguar, small spotted cats, mouse-deer, American deer) are excluded.
* Images per class are capped so no class dominates (`OI_MAX_IMAGES_PER_CLASS`, `CT_MAX_IMAGES_PER_CLASS`).
""")
code(r"""
# [data:open-images]  Open Images V7 box annotations for our classes
import zipfile
from collections import Counter
OI_DIR = DATA_DIR / "open_images"; OI_DIR.mkdir(parents=True, exist_ok=True)
OI_BASE = "https://storage.googleapis.com/openimages"
OI_BOX_CSVS = {"validation": f"{OI_BASE}/v5/validation-annotations-bbox.csv",
               "test": f"{OI_BASE}/v5/test-annotations-bbox.csv"}
OI_META_CSVS = {"validation": f"{OI_BASE}/2018_04/validation/validation-images-with-rotation.csv",
                "test": f"{OI_BASE}/2018_04/test/test-images-with-rotation.csv"}
if not QUICK_RUN:   # the train split is large (2.3 GB boxes + 0.6 GB metadata), streamed in chunks
    OI_BOX_CSVS["train"] = f"{OI_BASE}/v6/oidv6-train-annotations-bbox.csv"
    OI_META_CSVS["train"] = f"{OI_BASE}/2018_04/train/train-images-boxable-with-rotation.csv"

# verify every class id against the official list of box-annotated classes
boxable = pd.read_csv(download(f"{OI_BASE}/v7/oidv7-class-descriptions-boxable.csv", OI_DIR / "boxable.csv"),
                      header=None, names=["mid", "oi_name"])
missing = set(OI_CLASS_MAP) - set(boxable.mid)
assert not missing, f"class ids not boxable in Open Images: {missing}"
display(boxable[boxable.mid.isin(OI_CLASS_MAP)].assign(our_class=lambda d: d.mid.map(OI_CLASS_MAP)))

BOX_COLS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction"]
frames = []
for split, url in OI_BOX_CSVS.items():
    path = download(url, OI_DIR / Path(url).name, desc=f"Open Images {split} boxes")
    for chunk in pd.read_csv(path, usecols=BOX_COLS, chunksize=2_000_000):
        frames.append(chunk[chunk.LabelName.isin(OI_CLASS_MAP)].assign(split=split))
    if split == "train":
        path.unlink()                                  # free 2.3 GB
oi_boxes = pd.concat(frames, ignore_index=True)
oi_ids = set(oi_boxes.ImageID)

META_COLS = ["ImageID", "Rotation", "License", "Author", "OriginalLandingURL"]
metas = []
for split, url in OI_META_CSVS.items():
    path = download(url, OI_DIR / Path(url).name, desc=f"Open Images {split} metadata")
    for chunk in pd.read_csv(path, usecols=META_COLS, chunksize=1_000_000):
        metas.append(chunk[chunk.ImageID.isin(oi_ids)])
    if split == "train":
        path.unlink()
oi_meta = pd.concat(metas, ignore_index=True).drop_duplicates("ImageID").set_index("ImageID")

oi_records, oi_report = open_images_records(oi_boxes, OI_CLASS_MAP, CLASS_IDX, oi_meta)
print(f"Open Images: {len(oi_boxes):,} boxes on {len(oi_ids):,} images for our classes -> "
      f"{len(oi_records):,} clean images | {dict(oi_report)}")
del oi_boxes, frames, metas; gc.collect()
""")
code(r"""
# [data:camera-traps]  LILA BC camera-trap box files (COCO Camera Traps format)
LILA = "https://storage.googleapis.com/public-datasets-lila"
ct_records, ct_report = [], Counter()
for name, cfg in CT_SOURCES.items():
    z = download(cfg["meta_url"], DATA_DIR / Path(cfg["meta_url"]).name, desc=f"{name} box metadata")
    with zipfile.ZipFile(z) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".json"))
        coco = json.loads(zf.read(member))
    recs, rep = camera_trap_records(coco, cfg["classes"], CLASS_IDX, name, cfg["image_base"], seed=SEED)
    ct_records += recs; ct_report.update(rep)
    per_class = Counter(CLASS_NAMES[l] for r in recs for l in set(r["labels"].tolist()))
    print(f"{name}: {len(recs):,} usable images | {dict(per_class)}")
    del coco; gc.collect()
print("camera-trap filtering:", dict(ct_report))
""")
code(r"""
# [data:select-download]  class-balanced selection, then parallel image download
oi_sel = select_balanced(oi_records, NC, OI_MAX_IMAGES_PER_CLASS, seed=SEED)
ct_sel = select_balanced(ct_records, NC, {CLASS_IDX[c]: v for c, v in CT_MAX_IMAGES_PER_CLASS.items()}, seed=SEED)
selected = oi_sel + ct_sel

def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[-150:]

def fetch_image(r):
    dest = IMG_DIR / r["source"] / (safe_name(r["image_id"]) + ".jpg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        download(r["url"], dest, retries=3, verbose=False)
        return {**r, "path": str(dest)}
    except RuntimeError:
        return None

t0 = time.time()
with ThreadPoolExecutor(32) as ex:
    fetched = list(ex.map(fetch_image, selected))
records = [r for r in fetched if r is not None]
DOWNLOAD_FAILURES = len(selected) - len(records)
print(f"downloaded {len(records):,}/{len(selected):,} images in {time.time()-t0:.0f}s "
      f"(failed: {DOWNLOAD_FAILURES})")

sel_table = pd.DataFrame({
    "open_images": pd.Series(Counter(CLASS_NAMES[l] for r in records if r["source"] == "open_images" for l in set(r["labels"].tolist()))),
    "camera_traps": pd.Series(Counter(CLASS_NAMES[l] for r in records if r["source"] != "open_images" for l in set(r["labels"].tolist()))),
}).reindex(CLASS_NAMES).fillna(0).astype(int)
sel_table["total_images"] = sel_table.sum(1)
display(sel_table)
assert (sel_table.total_images > 0).all(), "a class has no images"
!du -sh {IMG_DIR}
""")

# --------------------------------------------------------------------------- #
md(r"""
## 7. Pretrained weight-transfer validation (COCO → our 11 classes)
We build YOLO11n with the **actual** class count, load the converted COCO weights with kyolo's
`load_pretrained_weights`, and then **compare every weighted layer against the source checkpoint**.

Why some layers cannot transfer: YOLO11's classification branch width is `c3 = max(ch_P3, min(nc, 100))`.
COCO (`nc=80`) gives `c3 = 80`; with our `NC = 11` classes it becomes `max(64, 11) = 64`, so those class-branch layers change shape.

> Note: kyolo's own one-line summary can under-count transferred layers (it labels shape-compatible class-branch layers that *did* load
> as re-initialised). The layer-by-layer comparison below is the authoritative check.
""")
code(r"""
model = yolo11n(nc=NC, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Skipping nested container")   # expected for skipped layers
    transfer_info = load_pretrained_weights(model, str(COCO_H5), verbose=True)

def layer_group(name):
    stage = int(name.split("-")[1])
    if name.startswith("model-23-cv2"): return "head: box regression (cv2)"
    if name.startswith("model-23-cv3"): return "head: classification (cv3)"
    return "backbone" if stage <= model.backbone_end else "neck"

src_layers = {l.name: l for l in coco_model.layers}
rows = []
for l in model.layers:
    if not l.weights:
        continue
    s = src_layers[l.name]
    t_shapes = [tuple(w.shape) for w in l.weights]
    s_shapes = [tuple(w.shape) for w in s.weights]
    compatible = t_shapes == s_shapes
    transferred = compatible and all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(l.weights, s.weights))
    rows.append({"layer": l.name, "group": layer_group(l.name), "shape_compatible": compatible,
                 "transferred": transferred, "target_shapes": t_shapes, "source_shapes": s_shapes})
transfer_df = pd.DataFrame(rows)

summary = transfer_df.groupby("group").agg(weighted_layers=("layer", "size"),
                                           transferred=("transferred", "sum"),
                                           shape_compatible=("shape_compatible", "sum"))
display(summary)
skipped = transfer_df[~transfer_df.transferred]
print(f"Transferred {transfer_df.transferred.sum()}/{len(transfer_df)} weighted layers; "
      f"{len(skipped)} not transferred:")
display(skipped[["layer", "group", "target_shapes", "source_shapes"]])

# ---- assertions: only incompatible class-specific layers may be skipped -----
assert (transfer_df.shape_compatible == transfer_df.transferred).all(), \
    "a shape-compatible layer was NOT transferred"
assert skipped.layer.str.startswith("model-23-cv3-").all(), \
    "a non-classification layer was skipped"
for g in ("backbone", "neck", "head: box regression (cv2)"):
    assert transfer_df[transfer_df.group == g].transferred.all(), f"{g} not fully transferred"
TRANSFER_SUMMARY = {"weighted_layers": int(len(transfer_df)),
                    "transferred": int(transfer_df.transferred.sum()),
                    "skipped_class_branch_layers": skipped.layer.tolist()}
print("✅ Backbone, neck and box-regression head fully transferred; only nc-dependent "
      "classification layers were re-initialised.")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 8. Image verification and conversion to the training format
Every downloaded image is decoded once (corrupt files are reported and skipped). Boxes are converted to absolute
`[x1, y1, x2, y2]` pixels (Open Images boxes are normalised; camera-trap boxes are COCO `[x, y, w, h]`), clipped to the
image, and boxes smaller than 2 px are dropped. The image is letterboxed to 640×640 with YOLO grey padding and cached as JPEG;
boxes go through the same transform: `x' = x·r + pad_x`, `y' = y·r + pad_y`.
A perceptual hash (dHash) and MD5 are computed for near-duplicate detection.
""")
code(r"""
def prepare_one(rec):
    try:
        img = load_image_rgb(rec["path"])
    except Exception as e:
        return {"image_id": rec["image_id"], "error": f"{type(e).__name__}: {e}"}
    h, w = img.shape[:2]
    boxes, labels, rep = finalize_boxes(rec, w, h)
    if not len(boxes):
        return {"image_id": rec["image_id"], "error": "no valid boxes"}
    canvas, meta = letterbox(img, IMAGE_SIZE)
    lb = boxes_to_letterbox(boxes, meta)
    keep = ((lb[:, 2] - lb[:, 0]) >= 1) & ((lb[:, 3] - lb[:, 1]) >= 1)
    if not keep.any():
        return {"image_id": rec["image_id"], "error": "all boxes vanished after resize"}
    out = PREP_IMG_DIR / f"{safe_name(rec['image_id'])}.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {**rec, "width": w, "height": h, "boxes": boxes[keep], "labels": labels[keep],
            "lb_boxes": lb[keep], "meta": meta, "lb_path": str(out), "dhash": dhash(img),
            "md5": file_md5(rec["path"]), "report": rep}

t0 = time.time()
prepared, failures = [], []
with ThreadPoolExecutor(max_workers=max(4, 2 * (os.cpu_count() or 2))) as ex:
    futures = [ex.submit(prepare_one, r) for r in records]
    for i, f in enumerate(as_completed(futures), 1):
        res = f.result()
        (failures if "error" in res else prepared).append(res)
        if i % 2000 == 0 or i == len(futures):
            print(f"  {i:,}/{len(futures):,}  ({i/(time.time()-t0):.0f} img/s)")
prepared.sort(key=lambda r: r["image_id"])

MAX_BOXES_LIMIT = 60
too_many = [r for r in prepared if len(r["labels"]) > MAX_BOXES_LIMIT]
prepared = [r for r in prepared if len(r["labels"]) <= MAX_BOXES_LIMIT]
clean_report = Counter()
for r in prepared:
    clean_report.update(r.pop("report"))
clean_report.update(oi_report); clean_report.update(ct_report)
clean_report.update({"download_failed": DOWNLOAD_FAILURES, "image_unreadable_or_no_boxes": len(failures),
                     "image_more_than_60_boxes_dropped": len(too_many),
                     "valid_images": len(prepared), "valid_boxes": int(sum(len(r["labels"]) for r in prepared))})
print(f"prepared {len(prepared):,} images in {time.time()-t0:.0f}s")
display(pd.Series(dict(clean_report), name="count").to_frame())
if failures:
    display(pd.DataFrame(failures).head(20))

MAX_BOXES = max(len(r["labels"]) for r in prepared)
print("MAX_BOXES (padding length) =", MAX_BOXES)

# ---- round-trip check: letterbox -> inverse must reproduce the original boxes
rt_err = max(float(np.abs(boxes_from_letterbox(r["lb_boxes"], r["meta"]) - r["boxes"]).max())
             for r in prepared)
print(f"max letterbox round-trip error: {rt_err:.2e} px")
assert rt_err < 0.05

# ---- geometry check against kyolo's own letterbox (same ratio + offsets) ----
from kyolo.preprocessing import YOLOPreprocessor
kpre = YOLOPreprocessor(image_size=IMAGE_SIZE, normalize=False, letterbox=True)
for r in prepared[:3]:
    k = kpre(load_image_rgb(r["path"]))
    k_ratio, k_pad = float(k["ratio"][0, 0]), k["pad"].numpy()[0]
    print(f"  {r['image_id'][:40]}: ratio ours={r['meta']['ratio']:.5f} kyolo={k_ratio:.5f} | "
          f"pad ours=({r['meta']['pad_x']:.0f},{r['meta']['pad_y']:.0f}) kyolo=({k_pad[0]:.1f},{k_pad[1]:.1f})")
""")

md(r"""
## 9. Dataset exploration
""")
code(r"""
box_rows = []
for r in prepared:
    for b, l in zip(r["boxes"], r["labels"]):
        bw, bh = b[2] - b[0], b[3] - b[1]
        box_rows.append({"image_id": r["image_id"], "class": CLASS_NAMES[l], "source": r["source"],
                         "rel_size": math.sqrt(bw * bh / (r["width"] * r["height"]))})
boxes_df = pd.DataFrame(box_rows)
img_df = pd.DataFrame({"image_id": [r["image_id"] for r in prepared], "source": [r["source"] for r in prepared],
                       "width": [r["width"] for r in prepared], "height": [r["height"] for r in prepared],
                       "n_boxes": [len(r["labels"]) for r in prepared],
                       "n_species": [len(set(r["labels"].tolist())) for r in prepared]})
class_dist = (boxes_df.groupby("class").agg(boxes=("image_id", "size"), images=("image_id", "nunique"))
              .reindex(CLASS_NAMES).fillna(0).astype(int))
class_dist["camera_trap_images"] = (boxes_df[boxes_df.source != "open_images"].groupby("class").image_id.nunique()
                                    .reindex(CLASS_NAMES).fillna(0).astype(int))
display(class_dist)
print(f"images={len(img_df):,}  boxes={len(boxes_df):,}  multi-species images={int((img_df.n_species > 1).sum())}")
display(img_df.groupby("source").agg(images=("image_id", "size"), boxes=("n_boxes", "sum"),
                                    median_width=("width", "median"), median_height=("height", "median")))

fig, ax = plt.subplots(1, 3, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.6, 1, 1]})
cd = class_dist.sort_values("boxes")
ax[0].barh(cd.index, cd.boxes, color=FOREST, height=0.6)
for i, v in enumerate(cd.boxes):
    ax[0].text(v + 5, i, str(v), va="center", fontsize=8, color="#1E2A20")
ax[0].set_title("Boxes per class"); ax[0].set_xlabel("boxes")
vc = img_df.n_boxes.clip(upper=10).value_counts().sort_index()
ax[1].bar([str(i) if i < 10 else "10+" for i in vc.index], vc.values, color=FOREST, width=0.6)
ax[1].set_title("Boxes per image"); ax[1].set_xlabel("boxes"); ax[1].set_ylabel("images")
ax[2].hist(boxes_df.rel_size, bins=40, color=FOREST, edgecolor="white")
ax[2].set_title("Relative box size  √(box area / image area)")
plt.tight_layout(); plt.savefig(ART_DIR / "reports" / "class_distribution.png", bbox_inches="tight"); plt.show()
""")

md(r"""
## 10. Bounding-box visualisation and validation
Left: original image with its boxes. Right: the cached 640×640 letterboxed training image with transformed boxes.
They must line up perfectly. Examples are drawn from both Open Images and camera traps.
""")
code(r"""
def draw_boxes(img, boxes, labels, color=(46, 107, 63), scores=None, thick=None):
    img = img.copy()
    t = thick or max(2, int(max(img.shape[:2]) / 400))
    fs = max(0.5, max(img.shape[:2]) / 1400)
    for i, (b, l) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        txt = CLASS_NAMES[int(l)] + (f" {scores[i]:.2f}" if scores is not None else "")
        cv2.putText(img, txt, (x1 + 2, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, fs, color, max(1, t - 1))
    return img

rng = np.random.default_rng(SEED)
oi_idx = [i for i, r in enumerate(prepared) if r["source"] == "open_images"]
ct_idx = [i for i, r in enumerate(prepared) if r["source"] != "open_images"]
show = list(rng.choice(oi_idx, min(2, len(oi_idx)), replace=False)) + list(rng.choice(ct_idx, min(2, len(ct_idx)), replace=False))
fig, ax = plt.subplots(len(show), 2, figsize=(13, 4.3 * len(show)), squeeze=False)
for row, i in enumerate(show):
    r = prepared[i]
    ax[row, 0].imshow(draw_boxes(load_image_rgb(r["path"]), r["boxes"], r["labels"]))
    ax[row, 0].set_title(f"{r['source']} original {r['width']}×{r['height']}")
    ax[row, 1].imshow(draw_boxes(load_image_rgb(r["lb_path"]), r["lb_boxes"], r["labels"], color=(220, 90, 30)))
    ax[row, 1].set_title("letterboxed 640×640 (training input)")
    for a in ax[row]: a.axis("off")
plt.tight_layout(); plt.savefig(ART_DIR / "reports" / "bbox_validation.png", bbox_inches="tight", dpi=80); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 11. Leakage-free train / validation / test split
Images that must stay together are joined into one group with union-find:
* the same **camera location** (camera traps): bursts and repeat visits of the same scene never leak across splits;
* near-identical photos (256-bit perceptual hash within `NEAR_DUP_HAMMING` bits) or identical files (MD5).

`StratifiedGroupKFold` then splits **whole groups** (≈70/15/15), stratified by each image's rarest species. Reproducible via `SEED`.
""")
code(r"""
hashes = np.stack([r["dhash"] for r in prepared])
groups = group_near_duplicates(hashes, NEAR_DUP_HAMMING,
                               key_lists=[[r["md5"] for r in prepared], [r["group_key"] for r in prepared]])
gsizes = pd.Series(groups).value_counts()
print(f"{len(prepared):,} images -> {len(gsizes):,} groups | images in multi-image groups: "
      f"{int(gsizes[gsizes > 1].sum()):,} | largest group: {int(gsizes.max())}")

strat = primary_labels(prepared)
split = stratified_group_split(strat, groups, VAL_FRACTION, TEST_FRACTION, seed=SEED)
for r, s, g in zip(prepared, split, groups):
    r["split"], r["group"] = s, int(g)

# ---- leakage checks ---------------------------------------------------------
gs = pd.DataFrame({"group": groups, "split": split, "md5": [r["md5"] for r in prepared],
                   "loc": [r["group_key"] for r in prepared]})
assert (gs.groupby("group").split.nunique() == 1).all(), "a group spans two splits"
assert (gs.groupby("md5").split.nunique() == 1).all(), "identical files in two splits"
assert (gs.dropna(subset=["loc"]).groupby("loc").split.nunique() == 1).all(), "a camera location spans two splits"
print("✅ No near-duplicate group, identical file or camera location crosses splits.")

train_recs = [r for r in prepared if r["split"] == "train"]
val_recs = [r for r in prepared if r["split"] == "val"]
test_recs = [r for r in prepared if r["split"] == "test"]
split_table = pd.DataFrame({
    s: pd.Series([CLASS_NAMES[l] for r in recs for l in r["labels"]]).value_counts()
    for s, recs in (("train", train_recs), ("val", val_recs), ("test", test_recs))
}).reindex(CLASS_NAMES).fillna(0).astype(int)
split_table.loc["— images —"] = [len(train_recs), len(val_recs), len(test_recs)]
display(split_table)
missing = {s: split_table.index[:-1][split_table[s].iloc[:-1] == 0].tolist() for s in split_table}
print("classes absent from a split:", {k: v for k, v in missing.items() if v} or "none")

manifest = pd.DataFrame([{"image_id": r["image_id"], "source": r["source"], "url": r["url"], "split": r["split"],
                          "group": r["group"], "n_boxes": len(r["labels"])} for r in prepared])
manifest.to_csv(ART_DIR / "reports" / "split_manifest.csv", index=False)
split_table.to_csv(ART_DIR / "reports" / "split_class_distribution.csv")
assert len(val_recs) >= BATCH_SIZE and len(train_recs) >= BATCH_SIZE
""")

md(r"""
## 12. TensorFlow data pipeline (fast path)
Targets follow the kyolo training contract proven in the proof of concept: `(images, {"boxes", "labels", "mask"})` with
boxes as **xyxy pixels in the 640×640 letterboxed frame**, integer labels and a padding mask, all padded to a fixed `MAX_BOXES`.
Fixed shapes + `drop_remainder=True` mean the training graph is traced exactly once.

**Speed design.** Colab's T4 machine has only 2 CPU cores, which were the bottleneck in the quick run (47 img/s).
The CPU now only decodes the cached JPEG and applies the random horizontal flip (boxes mirrored); images stay **`uint8`**
(4× less host→GPU traffic). Normalisation and the brightness / contrast / saturation jitter run **on the GPU** inside the
training step (section 13). Measured on 2 CPU threads, this pipeline is about 2.2× faster than per-image CPU augmentation.
""")
code(r"""
AUTOTUNE = tf.data.AUTOTUNE
S = IMAGE_SIZE

def to_arrays(recs):
    b, l, m = zip(*(pad_targets(r["lb_boxes"], r["labels"], MAX_BOXES) for r in recs))
    return (np.array([r["lb_path"] for r in recs]), np.stack(b), np.stack(l), np.stack(m))

def load_example(path, boxes, labels, mask):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.ensure_shape(img, (S, S, 3)), boxes, labels, mask          # stays uint8

def random_flip(img, boxes, labels, mask):
    flip = tf.random.uniform(()) < 0.5
    img = tf.cond(flip, lambda: img[:, ::-1, :], lambda: img)
    flipped = tf.stack([S - boxes[:, 2], boxes[:, 1], S - boxes[:, 0], boxes[:, 3]], axis=-1)
    boxes = tf.where(flip, flipped * mask[:, None], boxes)
    return img, boxes, labels, mask

def to_model_inputs(img, boxes, labels, mask):
    return img, {"boxes": boxes, "labels": labels, "mask": mask}

def make_dataset(recs, training):
    ds = tf.data.Dataset.from_tensor_slices(to_arrays(recs))
    if training:
        ds = ds.shuffle(len(recs), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load_example, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(random_flip, num_parallel_calls=AUTOTUNE)
    ds = ds.map(to_model_inputs, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE, drop_remainder=True)
    opts = tf.data.Options()
    opts.deterministic = not training
    return ds.with_options(opts).prefetch(AUTOTUNE)

train_ds = make_dataset(train_recs, training=True)
val_ds = make_dataset(val_recs, training=False)
STEPS_PER_EPOCH = len(train_recs) // BATCH_SIZE
print(f"train: {len(train_recs)} images / {STEPS_PER_EPOCH} steps of {BATCH_SIZE} | val: {len(val_recs)} | test: {len(test_recs)}")

# ---- input-pipeline throughput (can it feed the GPU?) -----------------------
it = iter(train_ds); next(it)
t0 = time.time(); n = 0
for _ in range(min(25, STEPS_PER_EPOCH - 1)):
    next(it); n += BATCH_SIZE
PIPELINE_IPS = n / (time.time() - t0)
print(f"input pipeline: {PIPELINE_IPS:.0f} images/s (quick run with CPU-side augmentation: 47 images/s)")

# ---- visual check of one training batch (flip only; colour jitter happens on the GPU) ----
xb, yb = next(iter(train_ds))
n_show = min(4, BATCH_SIZE)
fig, ax = plt.subplots(1, n_show, figsize=(4.5 * n_show, 5), squeeze=False); ax = ax[0]
for i in range(n_show):
    m = yb["mask"][i].numpy() > 0
    ax[i].imshow(draw_boxes(xb[i].numpy(), yb["boxes"][i].numpy()[m], yb["labels"][i].numpy()[m], color=(220, 90, 30)))
    ax[i].axis("off")
plt.suptitle("Training batch with targets"); plt.tight_layout(); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 13. Model construction, pretrained initialisation and training
* A fresh YOLO11n with `NC` classes is built and initialised with the same COCO weights validated in section 7.
* `WildlifeTrainer` extends kyolo's `YOLODetector` (task-aligned loss: CIoU box + BCE class + DFL) with
  **on-GPU normalisation and colour jitter**, and returns float32 head outputs to the loss.
* **Mixed precision:** the YOLO11 body computes in float16 on the T4's tensor cores (weights stay float32). The loss,
  post-processing and saved weights are float32. Dynamic loss scaling (`LossScaleOptimizer`) prevents gradient underflow.
* **Automatic safety net:** the first training steps double as a stability and speed check. If mixed precision or XLA
  fails or gives a non-finite loss, the notebook automatically falls back to float32, then to non-XLA, so one
  `Run all` always completes. The check steps are real training steps, so nothing is wasted.
* **Build / retracing fixes:** the detector is built inside one `tf.function` before `compile()`, and fixed shapes give one trace.
* AdamW with linear warm-up then cosine decay, gradient clipping, no weight decay on BN/bias; batch 16.
* The best epoch (lowest `val_loss`) is saved as raw float32 model weights: `best.weights.h5`.
""")
code(r"""
from keras import ops

class WildlifeTrainer(YOLODetector):
    # YOLODetector + on-GPU uint8 -> [0,1] scaling, colour jitter (training only), float32 head outputs.
    def __init__(self, model, jitter=True, **kwargs):
        super().__init__(model, **kwargs)
        self.jitter = jitter
        self.seed_gen = keras.random.SeedGenerator(SEED)

    def _prep(self, x, training):
        if x.dtype == "uint8":
            x = ops.cast(x, "float32") / 255.0
        if training and self.jitter:
            b = ops.shape(x)[0]
            def u(lo, hi):
                return keras.random.uniform((b, 1, 1, 1), lo, hi, seed=self.seed_gen)
            mean = ops.mean(x, axis=(1, 2, 3), keepdims=True)
            x = (x - mean) * u(0.85, 1.15) + mean + u(-0.10, 0.10)                 # contrast + brightness
            gray = ops.sum(x * ops.convert_to_tensor([0.299, 0.587, 0.114]), axis=-1, keepdims=True)
            x = ops.clip(gray + (x - gray) * u(0.7, 1.3), 0.0, 1.0)                # saturation
        return x

    def call(self, inputs, training=False):
        feats = self.body(self._prep(self._images(inputs), training), training=training)
        return [ops.cast(f, "float32") for f in feats]

def make_optimizer(mixed):
    warmup = WARMUP_EPOCHS * STEPS_PER_EPOCH
    sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE * 0.01, warmup_target=LEARNING_RATE, warmup_steps=warmup,
        decay_steps=max(1, EPOCHS * STEPS_PER_EPOCH - warmup), alpha=0.01)
    opt = keras.optimizers.AdamW(learning_rate=sched, weight_decay=WEIGHT_DECAY, clipnorm=CLIP_NORM)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    return keras.optimizers.LossScaleOptimizer(opt) if mixed else opt

xb_build, yb_build = next(iter(val_ds))

def build_detector(precision, jit):
    keras.mixed_precision.set_global_policy("mixed_float16" if precision == "mixed" else "float32")
    body = yolo11n(nc=NC, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping nested container")
        load_pretrained_weights(body, str(COCO_H5), verbose=False)
    keras.mixed_precision.set_global_policy("float32")       # wrapper, loss and post-processor stay float32
    det = WildlifeTrainer(body, loss=YOLODetectionLoss(nc=NC, reg_max=body.reg_max, strides=body.strides))

    @tf.function
    def build_all(x):
        # detect() first builds the post-processor, so calling the wrapper leaves no unbuilt state
        # (this avoids the Keras 3.13 `build()` warning seen in the quick run).
        dets = det.detect(tf.cast(x, tf.float32) / 255.0)
        return det(x, training=False), dets
    build_all(xb_build)
    det.compile(optimizer=make_optimizer(precision == "mixed"), jit_compile=jit)
    return body, det

BEST_PATH = RUN_DIR / "best.weights.h5"
LAST_PATH = RUN_DIR / "last.weights.h5"
HIST_PATH = RUN_DIR / "training_history.csv"

class BestCheckpoint(keras.callbacks.Callback):
    # Saves the raw YOLO11 body (not the wrapper) so the app can rebuild it with the kyolo factory.
    def __init__(self, best=np.inf):
        super().__init__(); self.best = best; self.best_epoch = None
    def on_epoch_end(self, epoch, logs=None):
        detector.body.save_weights(str(LAST_PATH))
        if logs["val_loss"] < self.best:
            self.best, self.best_epoch = logs["val_loss"], epoch + 1
            detector.body.save_weights(str(BEST_PATH))
            print(f"\n  ✔ new best val_loss {self.best:.4f} (epoch {epoch+1}) -> {BEST_PATH.name}")
        if DRIVE_DIR is not None:
            for p in (LAST_PATH, BEST_PATH, HIST_PATH):
                if p.exists(): shutil.copy(p, DRIVE_DIR / p.name)

class Throughput(keras.callbacks.Callback):
    def __init__(self, warmup_steps=5):
        super().__init__(); self.warmup_steps = warmup_steps; self.step = 0; self.times = []
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_t0 = time.time(); self.epoch_steps = 0
    def on_train_batch_begin(self, batch, logs=None):
        self.t = time.perf_counter()
    def on_train_batch_end(self, batch, logs=None):
        self.step += 1; self.epoch_steps += 1
        if self.step > self.warmup_steps:
            self.times.append(time.perf_counter() - self.t)
        self.train_end = time.time()
    def on_epoch_end(self, epoch, logs=None):
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        logs["lr"] = lr
        logs["img_per_sec"] = float("nan")       # key always present -> stable CSV columns
        train_s = self.train_end - self.epoch_t0
        if self.times:
            ips = BATCH_SIZE / float(np.median(self.times[-300:]))
            logs["img_per_sec"] = ips
            peak = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e9 if gpus else float("nan")
            left = (EPOCHS - epoch - 1) * (time.time() - self.epoch_t0) / 60
            print(f"\n  ⏱ steady-state {ips:.1f} img/s | epoch train time {train_s/60:.1f} min | "
                  f"peak GPU mem {peak:.2f} GB | lr {lr:.2e} | ETA ≤ {left:.0f} min")

initial_epoch, best_so_far = 0, np.inf
RESUME = RESUME_FROM_DRIVE and DRIVE_DIR is not None and (DRIVE_DIR / "last.weights.h5").exists()
if RESUME:
    prev = pd.read_csv(DRIVE_DIR / "training_history.csv")
    initial_epoch, best_so_far = len(prev), float(prev.val_loss.min())
    shutil.copy(DRIVE_DIR / "training_history.csv", HIST_PATH)
    if (DRIVE_DIR / "best.weights.h5").exists():
        shutil.copy(DRIVE_DIR / "best.weights.h5", BEST_PATH)
    print(f"Resuming from epoch {initial_epoch} (best val_loss so far {best_so_far:.4f})")
""")
code(r"""
# ---- choose the fastest configuration that works: mixed+XLA -> float32+XLA -> float32 ------
candidates = ([("mixed", JIT_COMPILE)] if MIXED_PRECISION else []) + [("float32", JIT_COMPILE)]
if JIT_COMPILE:
    candidates.append(("float32", False))

def finite(h):
    return all(np.isfinite(v) for v in h.history["loss"])

PRECISION, used_jit, SPEED_CHECK = None, None, {}
for precision, jit in candidates:
    try:
        model, detector = build_detector(precision, jit)
        if RESUME:
            model.load_weights(str(DRIVE_DIR / "last.weights.h5"))
            detector.optimizer.build(detector.trainable_variables)
            detector.optimizer.iterations.assign(initial_epoch * STEPS_PER_EPOCH)
        # These first steps are real training on the training set, used to verify stability and speed.
        t = time.time()
        h1 = detector.fit(train_ds.take(5), epochs=1, verbose=0, shuffle=False)
        v1 = detector.evaluate(val_ds.take(2), verbose=0, return_dict=True)    # compiles the validation graph too
        compile_s = time.time() - t
        t = time.time()
        h2 = detector.fit(train_ds.take(SPEED_CHECK_STEPS), epochs=1, verbose=0, shuffle=False)
        ips = SPEED_CHECK_STEPS * BATCH_SIZE / (time.time() - t)
        if not (finite(h1) and finite(h2) and np.isfinite(v1["loss"])):
            raise FloatingPointError("non-finite loss")
        PRECISION, used_jit = precision, jit
        SPEED_CHECK = {"precision": precision, "jit_compile": jit, "compile_and_warmup_s": round(compile_s, 1),
                       "img_per_sec": round(ips, 1), "loss_after_check": round(float(h2.history["loss"][-1]), 3)}
        print(f"✅ training config: {precision} precision, XLA={jit} | compile + warm-up {compile_s:.0f} s | "
              f"{ips:.0f} img/s (quick run, float32 / batch 8: 52 img/s) | loss {SPEED_CHECK['loss_after_check']}")
        break
    except Exception as e:
        print(f"⚠️ {precision} precision, XLA={jit} not usable: {type(e).__name__}: {str(e)[:300]}")
        print("   -> falling back to the next configuration")
        keras.mixed_precision.set_global_policy("float32")
        gc.collect()
if PRECISION is None:
    raise RuntimeError("No training configuration worked; see the messages above.")
print(f"parameters: {model.count_params():,} | steps per epoch: {STEPS_PER_EPOCH} | "
      f"estimated epoch time ≈ {STEPS_PER_EPOCH * BATCH_SIZE / SPEED_CHECK['img_per_sec'] / 60 + 0.25:.1f} min")
""")
code(r"""
class TFLogCapture(logging.Handler):
    def __init__(self):
        super().__init__(); self.records = []
    def emit(self, record):
        self.records.append(record.getMessage())

ckpt = BestCheckpoint(best_so_far)
callbacks = [                       # order matters: metrics are added to logs before the CSV row is written
    Throughput(),
    keras.callbacks.CSVLogger(str(HIST_PATH), append=initial_epoch > 0),
    ckpt,
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, min_delta=1e-3),
    keras.callbacks.TerminateOnNaN(),
]

tf_log = TFLogCapture(); tf.get_logger().addHandler(tf_log)
t_train = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    history = detector.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, initial_epoch=initial_epoch,
                           callbacks=callbacks, shuffle=False, verbose=1)
tf.get_logger().removeHandler(tf_log)
TRAIN_MINUTES = (time.time() - t_train) / 60
keras.mixed_precision.set_global_policy("float32")     # evaluation / export always run in float32

build_w = [str(w.message) for w in caught if "build()" in str(w.message)]
retrace = [m for m in tf_log.records if "retracing" in m]
print(f"\nTraining finished in {TRAIN_MINUTES:.1f} min | {PRECISION} precision | jit_compile={used_jit} | "
      f"best val_loss {ckpt.best:.4f} at epoch {ckpt.best_epoch}")
print("Keras build warnings during fit:", build_w or "none ✅")
print("TensorFlow retracing warnings during fit:", len(retrace) or "none ✅")
assert BEST_PATH.exists(), "no checkpoint was written"
""")

md(r"""
## 14. Training and validation history
""")
code(r"""
hist = pd.read_csv(HIST_PATH)
display(hist.round(4))
fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
for a, key in zip(ax, ["loss", "box_loss", "cls_loss", "dfl_loss"]):
    a.plot(hist.epoch + 1, hist[key], color=FOREST, lw=2, marker="o", ms=4, label="train")
    a.plot(hist.epoch + 1, hist["val_" + key], color=MOSS, lw=2, ls="--", marker="s", ms=4, label="validation")
    a.set_title(key); a.set_xlabel("epoch"); a.legend(frameon=False)
plt.tight_layout(); plt.savefig(ART_DIR / "reports" / "training_curves.png", bbox_inches="tight"); plt.show()
if "lr" in hist:
    plt.figure(figsize=(6, 2.8)); plt.plot(hist.epoch + 1, hist.lr, color=FOREST, lw=2)
    plt.title("learning rate (end of epoch)"); plt.xlabel("epoch"); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 15. Detection evaluation on the held-out test set
* The best checkpoint is loaded **strictly** into a newly built YOLO11n.
* Test images are read from the **original files** and letterboxed exactly as the app will do it;
  predictions are mapped back to original pixel coordinates.
* **COCO metrics** (`pycocotools`): mAP@0.5 and mAP@0.5:0.95, plus per-class AP.
* **Operating-point metrics:** the confidence threshold maximising F1 is chosen on the **validation** set and then applied to
  the test set for precision, recall, F1 and a detection confusion matrix (IoU ≥ 0.5, extra *background* row/column).
""")
code(r"""
eval_model = yolo11n(nc=NC, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
eval_model.load_weights(str(BEST_PATH))           # strict
eval_post = YOLOPostprocessor(nc=NC, reg_max=eval_model.reg_max, strides=eval_model.strides,
                              conf_threshold=0.001, iou_threshold=IOU_THRESHOLD, max_detections=MAX_DETECTIONS)

@tf.function(input_signature=[tf.TensorSpec((EVAL_BATCH, IMAGE_SIZE, IMAGE_SIZE, 3), tf.float32)])
def eval_predict(x):
    return eval_post(eval_model(x, training=False))

def predict_records(recs):
    # Returns one (N, 6) array per record: [x1, y1, x2, y2, score, class] in ORIGINAL pixels.
    def load(r):
        return letterbox(load_image_rgb(r["path"]), IMAGE_SIZE)
    outs, gpu_s = [], 0.0
    chunks = [recs[i:i + EVAL_BATCH] for i in range(0, len(recs), EVAL_BATCH)]
    with ThreadPoolExecutor(8) as ex:
        nxt = ex.map(load, chunks[0]) if chunks else None
        for ci, chunk in enumerate(chunks):
            loaded = list(nxt)
            if ci + 1 < len(chunks):
                nxt = ex.map(load, chunks[ci + 1])      # prefetch next chunk while the GPU works
            x = np.zeros((EVAL_BATCH, IMAGE_SIZE, IMAGE_SIZE, 3), np.float32)
            for i, (canvas, _) in enumerate(loaded):
                x[i] = canvas / 255.0
            t = time.perf_counter(); det = eval_predict(x).numpy(); gpu_s += time.perf_counter() - t
            for i, (_, meta) in enumerate(loaded):
                d = det[i][det[i][:, 4] > 0].copy()
                if len(d):
                    d[:, :4] = boxes_from_letterbox(d[:, :4], meta)
                outs.append(d)
    return outs, gpu_s

eval_predict(np.zeros((EVAL_BATCH, IMAGE_SIZE, IMAGE_SIZE, 3), np.float32))   # trace once
val_preds, _ = predict_records(val_recs)
test_preds, test_gpu_s = predict_records(test_recs)
GPU_MS_PER_IMAGE = 1000 * test_gpu_s / max(1, len(test_recs))
print(f"predicted val={len(val_preds)} test={len(test_preds)} | GPU model+NMS: {GPU_MS_PER_IMAGE:.1f} ms/image")
""")
code(r"""
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import contextlib, io

def coco_eval(recs, preds):
    gt = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)]}
    dt, aid = [], 1
    for img_id, (r, p) in enumerate(zip(recs, preds), 1):
        gt["images"].append({"id": img_id, "width": r["width"], "height": r["height"], "file_name": r["file_name"]})
        for b, l in zip(r["boxes"], r["labels"]):
            w, h = float(b[2] - b[0]), float(b[3] - b[1])
            gt["annotations"].append({"id": aid, "image_id": img_id, "category_id": int(l) + 1,
                                      "bbox": [float(b[0]), float(b[1]), w, h], "area": w * h, "iscrowd": 0})
            aid += 1
        for x1, y1, x2, y2, s, c in p:
            dt.append({"image_id": img_id, "category_id": int(c) + 1, "score": float(s),
                       "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    with contextlib.redirect_stdout(io.StringIO()):
        cgt = COCO(); cgt.dataset = gt; cgt.createIndex()
        cdt = cgt.loadRes(dt) if dt else COCO()
    E = COCOeval(cgt, cdt, "bbox"); E.params.maxDets = [1, 10, MAX_DETECTIONS]
    E.evaluate(); E.accumulate(); E.summarize()
    prec = E.eval["precision"]          # [T, R, K, A, M]
    per_class = []
    for k in range(NC):
        p_all = prec[:, :, k, 0, -1]; p50 = prec[0, :, k, 0, -1]
        per_class.append({"class": CLASS_NAMES[k],
                          "AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else np.nan,
                          "AP50_95": float(p_all[p_all > -1].mean()) if (p_all > -1).any() else np.nan})
    return {"mAP50_95": float(E.stats[0]), "mAP50": float(E.stats[1]), "mAP75": float(E.stats[2]),
            "AR100": float(E.stats[8])}, pd.DataFrame(per_class)

print("=== TEST SET — COCO evaluation ===")
coco_test, per_class_ap = coco_eval(test_recs, test_preds)
print({k: round(v, 4) for k, v in coco_test.items()})
""")
code(r"""
def box_iou(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)

def detection_confusion(recs, preds, conf, iou_thr=0.5):
    # rows = ground truth (last = background / missed), cols = prediction (last = background / false positive)
    cm = np.zeros((NC + 1, NC + 1), np.int64)
    for r, p in zip(recs, preds):
        p = p[p[:, 4] >= conf]
        gb, gl = r["boxes"], r["labels"]
        pc = p[:, 5].astype(int)
        mg, mp = set(), set()
        if len(gb) and len(p):
            iou = box_iou(gb, p[:, :4])
            for same_class_pass in (True, False):    # match correct-class pairs first, then any class
                cand = [(iou[i, j], i, j) for i, j in zip(*np.where(iou >= iou_thr))
                        if (gl[i] == pc[j]) == same_class_pass or not same_class_pass]
                for _, i, j in sorted(cand, reverse=True):
                    if i in mg or j in mp: continue
                    mg.add(i); mp.add(j); cm[gl[i], pc[j]] += 1
        for i in range(len(gb)):
            if i not in mg: cm[gl[i], NC] += 1
        for j in range(len(p)):
            if j not in mp: cm[NC, pc[j]] += 1
    return cm

def prf(cm):
    tp = np.diag(cm)[:NC].astype(float)
    fp = cm[:, :NC].sum(0) - tp
    fn = cm[:NC, :].sum(1) - tp
    P = tp.sum() / max(tp.sum() + fp.sum(), 1); R = tp.sum() / max(tp.sum() + fn.sum(), 1)
    per_p = np.divide(tp, tp + fp, out=np.full(NC, np.nan), where=(tp + fp) > 0)
    per_r = np.divide(tp, tp + fn, out=np.full(NC, np.nan), where=(tp + fn) > 0)
    return P, R, 2 * P * R / max(P + R, 1e-9), per_p, per_r

# ---- choose the operating threshold on VALIDATION ---------------------------
sweep = []
for t in np.round(np.arange(0.05, 0.91, 0.05), 2):
    P, R, F1, _, _ = prf(detection_confusion(val_recs, val_preds, t))
    sweep.append({"conf": t, "precision": P, "recall": R, "f1": F1})
sweep = pd.DataFrame(sweep)
CONF_THRESHOLD = float(sweep.loc[sweep.f1.idxmax(), "conf"])
print(f"Confidence threshold chosen on validation (max F1): {CONF_THRESHOLD:.2f}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for col, ls in (("precision", "-"), ("recall", "--"), ("f1", ":")):
    ax.plot(sweep.conf, sweep[col], color=FOREST if col != "recall" else MOSS, ls=ls, lw=2, label=col)
ax.axvline(CONF_THRESHOLD, color=MUTED, lw=1); ax.set_xlabel("confidence threshold"); ax.legend(frameon=False)
ax.set_title("Validation P / R / F1 vs threshold"); plt.tight_layout()
plt.savefig(ART_DIR / "reports" / "threshold_sweep_val.png", bbox_inches="tight"); plt.show()

# ---- TEST metrics at that threshold -----------------------------------------
cm = detection_confusion(test_recs, test_preds, CONF_THRESHOLD)
P, R, F1, per_p, per_r = prf(cm)
test_inst = pd.Series([CLASS_NAMES[l] for r in test_recs for l in r["labels"]]).value_counts()
per_class = per_class_ap.assign(precision=per_p, recall=per_r,
                                test_instances=[int(test_inst.get(n, 0)) for n in CLASS_NAMES])
per_class = per_class[["class", "test_instances", "precision", "recall", "AP50", "AP50_95"]]

TEST_METRICS = {"precision": P, "recall": R, "f1": F1, **coco_test, "conf_threshold": CONF_THRESHOLD,
                "iou_threshold_nms": IOU_THRESHOLD, "iou_threshold_match": 0.5,
                "test_images": len(test_recs), "test_instances": int(test_inst.sum())}
print("=== TEST SET — summary ===")
display(pd.Series(TEST_METRICS).to_frame("value"))
display(per_class.sort_values("AP50", ascending=False).round(3).style.hide(axis="index"))
""")
code(r"""
# ---- confusion matrix (row-normalised by ground truth) ----------------------
labels_cm = CLASS_NAMES + ["background"]
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
ax.set_xticks(range(NC + 1)); ax.set_xticklabels(labels_cm, rotation=90, fontsize=8)
ax.set_yticks(range(NC + 1)); ax.set_yticklabels(labels_cm, fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("ground truth"); ax.grid(False)
for i in range(NC + 1):
    for j in range(NC + 1):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                    color="white" if cmn[i, j] > 0.5 else "#1E2A20")
plt.colorbar(im, fraction=0.04, label="fraction of ground-truth row")
ax.set_title(f"Test detection confusion matrix (conf ≥ {CONF_THRESHOLD:.2f}, IoU ≥ 0.5)")
plt.tight_layout(); plt.savefig(ART_DIR / "reports" / "confusion_matrix.png", bbox_inches="tight"); plt.show()

pc = per_class.sort_values("AP50")
fig, ax = plt.subplots(figsize=(8, 0.32 * NC + 1.5))
ax.barh(pc["class"], pc["AP50"], color=FOREST, height=0.6)
ax.set_xlim(0, 1); ax.set_xlabel("AP@0.5 (test)"); ax.set_title("Per-class AP@0.5")
plt.tight_layout(); plt.savefig(ART_DIR / "reports" / "per_class_ap50.png", bbox_inches="tight"); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 16. Predictions on unseen wildlife images
Test images were never used for training or model selection. Left: ground truth. Right: model predictions at the chosen threshold.
""")
code(r"""
rng = np.random.default_rng(SEED + 7)
pick = rng.choice(len(test_recs), min(6, len(test_recs)), replace=False)
fig, ax = plt.subplots(len(pick), 2, figsize=(14, 4.6 * len(pick)), squeeze=False)
for row, i in enumerate(pick):
    r, p = test_recs[i], test_preds[i]
    p = p[p[:, 4] >= CONF_THRESHOLD]
    img = load_image_rgb(r["path"])
    ax[row, 0].imshow(draw_boxes(img, r["boxes"], r["labels"])); ax[row, 0].set_title(f"ground truth — {r['file_name']}")
    ax[row, 1].imshow(draw_boxes(img, p[:, :4], p[:, 5].astype(int), color=(220, 90, 30), scores=p[:, 4]))
    ax[row, 1].set_title(f"prediction — {len(p)} detection(s)")
    for a in ax[row]: a.axis("off")
plt.tight_layout(); plt.savefig(ART_DIR / "reports" / "predictions_vs_ground_truth.png", bbox_inches="tight", dpi=90)
plt.show()
""")
md(r"""
**Optional:** to try your own photos, upload `.jpg/.png` files to `/content/my_images/` (Files panel) and run the next cell.
""")
code(r"""
MY_DIR = Path("/content/my_images")
mine = sorted(p for p in MY_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if MY_DIR.exists() else []
if not mine:
    print("No images in /content/my_images — skipped.")
for pth in mine[:6]:
    img = load_image_rgb(pth); canvas, meta = letterbox(img, IMAGE_SIZE)
    x = np.zeros((EVAL_BATCH, IMAGE_SIZE, IMAGE_SIZE, 3), np.float32); x[0] = canvas / 255.0
    d = eval_predict(x).numpy()[0]; d = d[d[:, 4] >= CONF_THRESHOLD]
    d[:, :4] = boxes_from_letterbox(d[:, :4], meta)
    plt.figure(figsize=(9, 6)); plt.imshow(draw_boxes(img, d[:, :4], d[:, 5].astype(int), (220, 90, 30), d[:, 4]))
    plt.axis("off"); plt.title(f"{pth.name}: {len(d)} detection(s)"); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 17. Save artifacts, verify reload, and export the ZIP
1. Write weights + every config the app needs.
2. **Reload test:** build a brand-new YOLO11n from `model_config.json`, load `best.weights.h5` strictly and check the outputs are identical.
3. **App-path test:** run the Streamlit app's own `WildlifeDetector` (from `detection.py`) on test images.
4. Zip everything as `wildlife_model_artifacts.zip`.
""")
code(r"""
MODELS = ART_DIR / "models"; REPORTS = ART_DIR / "reports"; SAMPLES = ART_DIR / "sample_images"
shutil.copy(BEST_PATH, MODELS / "best.weights.h5")

def dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

dump({"class_names": CLASS_NAMES,
      "class_id_to_name": {str(i): n for i, n in enumerate(CLASS_NAMES)},
      "non_animal_classes": NON_ANIMAL,
      "sources": {"open_images_v7": {mid: c for mid, c in OI_CLASS_MAP.items()},
                  **{f"lila_{k}": v["classes"] for k, v in CT_SOURCES.items()}}}, MODELS / "class_names.json")
dump({"architecture": "YOLO11", "variant": "n", "kyolo_factory": "yolo11n", "nc": NC,
      "input_shape": [IMAGE_SIZE, IMAGE_SIZE, 3], "data_format": "channels_last",
      "reg_max": int(eval_model.reg_max), "strides": list(eval_model.strides), "deploy": True,
      "weights_file": "best.weights.h5", "weights_format": "keras .weights.h5 of the raw kyolo model (not the YOLODetector wrapper)",
      "pretrained_from": "official Ultralytics yolo11n.pt (COCO), converted with kyolo name-based converter",
      "weights_license": "AGPL-3.0 (derived from Ultralytics YOLO11 weights)",
      "quick_run": QUICK_RUN, "versions": VERSIONS,
      "training": {"epochs_run": int(len(hist)), "best_epoch": ckpt.best_epoch,
                   "best_val_loss": float(ckpt.best), "batch_size": BATCH_SIZE,
                   "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "warmup_epochs": WARMUP_EPOCHS,
                   "weight_decay": WEIGHT_DECAY, "clipnorm": CLIP_NORM, "jit_compile": used_jit,
                   "precision": PRECISION, "speed_check": SPEED_CHECK,
                   "train_minutes": round(TRAIN_MINUTES, 1), "max_boxes": MAX_BOXES,
                   "augmentation": "hflip (CPU); brightness +-0.10, contrast 0.85-1.15, saturation 0.7-1.3 (GPU)",
                   "loss": "kyolo YOLODetectionLoss (TAL, CIoU x7.5, BCE x0.5, DFL x1.5)"}},
     MODELS / "model_config.json")
dump({"image_size": IMAGE_SIZE, "letterbox": True, "pad_color": [114, 114, 114],
      "interpolation": "cv2.INTER_AREA when shrinking, cv2.INTER_LINEAR when enlarging",
      "color_order": "RGB", "scale": "divide by 255 -> [0, 1]", "channels": "last",
      "box_format_model": "xyxy pixels in the letterboxed frame",
      "inverse_transform": "x = (x_lb - pad_x) / ratio, y = (y_lb - pad_y) / ratio"},
     MODELS / "preprocessing_config.json")
dump({"conf_threshold": CONF_THRESHOLD, "conf_threshold_source": "max F1 on validation split",
      "min_conf_threshold": 0.05, "iou_threshold": IOU_THRESHOLD, "max_detections": MAX_DETECTIONS,
      "nms": "kyolo class-aware greedy NMS"}, MODELS / "inference_config.json")

dump({"quick_run": QUICK_RUN, "test": TEST_METRICS,
      "validation_threshold_sweep": sweep.round(4).to_dict(orient="records"),
      "pytorch_equivalence": {"max_raw_abs_diff": MAX_RAW_DIFF, "decoded": decoded_diff},
      "weight_transfer": TRANSFER_SUMMARY, "gpu_ms_per_image": GPU_MS_PER_IMAGE,
      "train_img_per_sec": float(hist["img_per_sec"].dropna().median()) if "img_per_sec" in hist else None,
      "input_pipeline_img_per_sec": PIPELINE_IPS}, REPORTS / "evaluation_metrics.json")
per_class.to_csv(REPORTS / "per_class_metrics.csv", index=False)
pd.DataFrame(cm, index=labels_cm, columns=labels_cm).to_csv(REPORTS / "confusion_matrix.csv")
shutil.copy(HIST_PATH, REPORTS / "training_history.csv")
dump({"sources": ["Open Images V7"] + [v["credit"] for v in CT_SOURCES.values()],
      "images_by_source": img_df.source.value_counts().to_dict(),
      "selection_caps": {"open_images_per_class": OI_MAX_IMAGES_PER_CLASS, "camera_traps": CT_MAX_IMAGES_PER_CLASS},
      "cleaning_report": dict(clean_report), "prepared_images": len(prepared), "failed_images": len(failures),
      "near_duplicate_groups": int(len(gsizes)), "near_dup_hamming": NEAR_DUP_HAMMING,
      "split_images": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
      "class_distribution": class_dist.to_dict(orient="index")}, REPORTS / "dataset_summary.json")
print("configs and reports written")
""")
code(r"""
# ---- 2. reload test with a newly constructed model --------------------------
cfg = json.load(open(MODELS / "model_config.json"))
import kyolo.models as kmodels
fresh = getattr(kmodels, cfg["kyolo_factory"])(nc=cfg["nc"], input_shape=tuple(cfg["input_shape"]))
fresh.load_weights(str(MODELS / "best.weights.h5"))            # strict: raises on any mismatch
xb = np.stack([letterbox(load_image_rgb(r["path"]), IMAGE_SIZE)[0] for r in test_recs[:4]]).astype(np.float32) / 255
a = [f.numpy() for f in raw_fn(eval_model)(xb)]
b = [f.numpy() for f in raw_fn(fresh)(xb)]
RELOAD_DIFF = max(float(np.abs(u - v).max()) for u, v in zip(a, b))
print(f"reload max |diff| on raw outputs: {RELOAD_DIFF:.2e}")
assert RELOAD_DIFF < 1e-5, "reloaded model does not reproduce the trained model"
print("✅ save → rebuild → reload verified")

# ---- 3. the Streamlit app's inference class on the exported artifacts -------
import detection; importlib.reload(detection)
app_det = detection.WildlifeDetector(MODELS)
diffs = []
for i in range(min(8, len(test_recs))):
    r = test_recs[i]
    out = app_det.predict(r["path"], conf_threshold=CONF_THRESHOLD)
    ref = test_preds[i][test_preds[i][:, 4] >= CONF_THRESHOLD]
    names = [f"{d.species} {d.confidence:.2f}" for d in out["detections"]]
    print(f"  {r['file_name']}: app={names} | notebook={len(ref)} det | {out['inference_ms']:.0f} ms (CPU/GPU incl. letterbox)")
    nb_top = float(test_preds[i][:, 4].max()) if len(test_preds[i]) else 0.0
    app_top = float(out["raw"][:, 4].max()) if len(out["raw"]) else 0.0
    if nb_top >= app_det.min_conf:            # app keeps candidates >= min_conf only
        diffs.append(abs(app_top - nb_top))
print("max |top score app − notebook| :", f"{max(diffs):.2e}" if diffs else "n/a (no detection above min_conf)")
if diffs:
    assert max(diffs) < 1e-3, "app inference path disagrees with the notebook evaluation path"

# ---- sample test images for local testing: at least one per class + camera traps ----
sample_recs, seen = [], set()
for c in range(NC):
    for r in test_recs:
        if c in set(r["labels"].tolist()) and r["image_id"] not in seen:
            sample_recs.append(r); seen.add(r["image_id"]); break
for r in [x for x in test_recs if x["source"] != "open_images"][:4]:
    if r["image_id"] not in seen:
        sample_recs.append(r); seen.add(r["image_id"])
sample_rows, attribution_lines = [], []
for r in sample_recs:
    img = load_image_rgb(r["path"]); scale = min(1.0, 1280 / max(img.shape[:2]))
    small = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    name = f"test_{safe_name(r['image_id'])}.jpg"
    cv2.imwrite(str(SAMPLES / name), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for bx, l in zip(r["boxes"] * scale, r["labels"]):
        sample_rows.append({"file": name, "species": CLASS_NAMES[l], "x1": bx[0], "y1": bx[1], "x2": bx[2], "y2": bx[3]})
    if r["source"] == "open_images":
        a = r.get("attribution") or {}
        attribution_lines.append(f"{name}: Open Images V7 photo by {a.get('Author') or 'unknown'}, "
                                 f"{a.get('License') or 'CC BY 2.0'}, {a.get('OriginalLandingURL') or r['url']}")
    else:
        attribution_lines.append(f"{name}: {CT_SOURCES[r['source']]['credit']}")
pd.DataFrame(sample_rows).round(1).drop_duplicates().to_csv(SAMPLES / "ground_truth.csv", index=False)
(SAMPLES / "ATTRIBUTION.txt").write_text(
    "Sample images (downscaled) and their sources / licences:\n" + "\n".join(attribution_lines) + "\n",
    encoding="utf-8")
# per-image attribution for every Open Images photo used in training/evaluation (CC BY 2.0 requires credit)
pd.DataFrame([{"image_id": r["image_id"], "split": r["split"], **(r.get("attribution") or {})}
              for r in prepared if r["source"] == "open_images"]).to_csv(REPORTS / "open_images_attribution.csv", index=False)
print(f"{len(list(SAMPLES.glob('*.jpg')))} sample test images saved")
""")
code(r"""
# ---- 4. ZIP + optional Drive copy + download ---------------------------------
if ZIP_PATH.exists():
    ZIP_PATH.unlink()
shutil.make_archive(str(ZIP_PATH.with_suffix("")), "zip", root_dir=ART_DIR)
print(f"{ZIP_PATH}  ({ZIP_PATH.stat().st_size/1e6:.1f} MB)")
import zipfile
for n in sorted(zipfile.ZipFile(ZIP_PATH).namelist()):
    print("  ", n)
if DRIVE_DIR is not None:
    shutil.copy(ZIP_PATH, DRIVE_DIR / ZIP_PATH.name)
    print("copied to", DRIVE_DIR)

print("\n" + "=" * 70)
print("RUN MODE:", "QUICK_RUN (pipeline test only — not a final model)" if QUICK_RUN else "FULL TRAINING")
print(f"Test mAP@0.5 = {TEST_METRICS['mAP50']:.4f} | mAP@0.5:0.95 = {TEST_METRICS['mAP50_95']:.4f} | "
      f"P = {TEST_METRICS['precision']:.3f} | R = {TEST_METRICS['recall']:.3f} @ conf {CONF_THRESHOLD:.2f}")
print("=" * 70)
try:
    from google.colab import files
    files.download(str(ZIP_PATH))
except Exception as e:
    print("Automatic download unavailable:", e, "— use the Files panel (right-click → Download).")
""")

md(r"""
## 18. What to download and send back
1. **`wildlife_model_artifacts.zip`** — downloaded automatically by the previous cell
   (or Files panel → `/content/wildlife_model_artifacts.zip` → ⋮ → Download).
2. **This executed notebook** — `File → Download → Download .ipynb`.

Extract the ZIP into the project root so you get `models/`, `reports/` and `sample_images/`; then run `streamlit run app.py`.

**Licensing reminder:** Open Images annotations are CC BY 4.0 and its photos CC BY 2.0 (per-image credits are in
`reports/open_images_attribution.csv`); the LILA camera-trap data is CDLA-Permissive-1.0 (attribution required).
The fine-tuned weights derive from Ultralytics YOLO11 weights and are therefore **AGPL-3.0**. kyolo code is Apache-2.0.
""")

# =========================================================================== #
nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": [], "name": OUT.name},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)} ({len(cells)} cells)")

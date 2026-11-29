"""Wildlife Species Monitoring AI — Streamlit Application.

Automated wildlife species identification and CCTV / camera-trap monitoring
powered by a trained YOLO11n (kyolo / Keras 3, TensorFlow backend) model.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import math
import os
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.analytics import detections_table, species_bar_chart, species_counts
from src.dataset_preparation import load_image_rgb
from src.detection import ArtifactError, encode_image, missing_artifacts

MODELS_DIR = Path(os.environ.get("WILDLIFE_MODELS_DIR", ROOT / "models")).resolve()

APP_NAME = "Wildlife Species Monitoring AI"
APP_SLUG = "wildlife_species_monitoring_ai"

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMOJI = {
    "Tiger": "🐅",
    "Leopard": "🐆",
    "Lion": "🦁",
    "Elephant": "🐘",
    "Rhinoceros": "🦏",
    "Deer": "🦌",
    "Bear": "🐻",
    "Monkey": "🐒",
    "Wild Boar": "🐗",
    "Crocodile": "🐊",
    "Snake": "🐍",
}

# --------------------------------------------------------------------------- #
# Dark Theme Styling (Deep Slate-Emerald)
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
:root {
    --bg: #0F171A;
    --surface: #162226;
    --surface-hover: #1C2B30;
    --primary: #10B981;
    --primary-bright: #34D399;
    --primary-soft: rgba(16, 185, 129, 0.14);
    --ink: #E6F1ED;
    --muted: #93A8A1;
    --line: #24353B;
}
.stApp {
    background:
        radial-gradient(950px 420px at 8% -5%, rgba(16, 185, 129, 0.12) 0%, rgba(15, 23, 26, 0) 60%),
        radial-gradient(850px 380px at 95% 0%, rgba(56, 189, 248, 0.08) 0%, rgba(15, 23, 26, 0) 55%),
        var(--bg);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1240px;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #131E22 0%, #0F171A 100%);
    border-right: 1px solid var(--line);
}
.app-header {
    background: linear-gradient(125deg, rgba(22, 34, 38, 0.95) 0%, rgba(18, 42, 38, 0.9) 100%);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.45rem 1.8rem;
    margin-bottom: 1.3rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
}
.app-header .badge {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--primary-bright);
    background: var(--primary-soft);
    border: 1px solid rgba(52, 211, 153, 0.25);
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}
.app-header h1 {
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--ink);
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}
.app-header p {
    color: var(--muted);
    font-size: 0.96rem;
    margin: 0;
    line-height: 1.5;
}
.section-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0.85rem 0 0.5rem 0;
}
.snap-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    height: 100%;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}
.snap-card:hover {
    transform: translateY(-3px);
    border-color: rgba(16, 185, 129, 0.45);
    box-shadow: 0 10px 24px rgba(16, 185, 129, 0.1);
}
.snap-card .label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--primary-bright);
    margin-bottom: 0.35rem;
}
.snap-card .val {
    font-size: 1.45rem;
    font-weight: 800;
    color: var(--ink);
    margin-bottom: 0.25rem;
}
.snap-card .desc {
    font-size: 0.88rem;
    color: var(--muted);
    line-height: 1.45;
}
.species-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
    gap: 0.75rem;
    margin-top: 0.45rem;
}
.species-chip {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.75rem 0.5rem;
    text-align: center;
    transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease;
}
.species-chip:hover {
    transform: translateY(-3px);
    background: var(--surface-hover);
    border-color: rgba(16, 185, 129, 0.45);
}
.species-chip .emo {
    font-size: 1.75rem;
}
.species-chip .nm {
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--ink);
    margin-top: 0.2rem;
}
.det-card {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.7rem 0.95rem;
    margin-bottom: 0.5rem;
    transition: transform 0.14s ease, border-color 0.14s ease;
}
.det-card:hover {
    transform: translateX(3px);
    border-color: rgba(16, 185, 129, 0.45);
}
.det-card .emo {
    font-size: 1.55rem;
    width: 2rem;
    text-align: center;
}
.det-card .main {
    flex: 1;
}
.det-card .name {
    font-weight: 700;
    color: var(--ink);
    font-size: 0.95rem;
}
.det-card .meta {
    color: var(--muted);
    font-size: 0.8rem;
}
.det-card .bar {
    height: 6px;
    background: #223339;
    border-radius: 99px;
    margin-top: 0.35rem;
    overflow: hidden;
}
.det-card .bar span {
    display: block;
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--primary), var(--primary-bright));
}
.det-card .pct {
    font-weight: 700;
    color: var(--primary-bright);
    font-size: 0.92rem;
    min-width: 3rem;
    text-align: right;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: var(--primary-soft);
    border: 1px solid rgba(52, 211, 153, 0.28);
    color: var(--primary-bright);
    border-radius: 999px;
    padding: 0.28rem 0.8rem;
    margin: 0.15rem 0.35rem 0.15rem 0;
    font-weight: 600;
    font-size: 0.86rem;
}
.footer {
    text-align: center;
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--line);
}
div[data-testid="stImage"] img {
    border-radius: 10px;
}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def esc(text: object) -> str:
    return html.escape(str(text))


def file_key(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def fmt_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def det_card(species: str, confidence: float, meta: str = "") -> str:
    pct = max(0, min(100, round(confidence * 100)))
    meta_html = f'<div class="meta">{esc(meta)}</div>' if meta else ""
    return (
        f'<div class="det-card">'
        f'<div class="emo">{EMOJI.get(species, "🐾")}</div>'
        f'<div class="main">'
        f'<div class="name">{esc(species)}</div>{meta_html}'
        f'<div class="bar"><span style="width:{pct}%"></span></div>'
        f'</div>'
        f'<div class="pct">{pct}%</div>'
        f'</div>'
    )


def species_pills(counter: Counter) -> str:
    return "".join(
        f'<span class="pill">{EMOJI.get(s, "🐾")} {esc(s)} × {n}</span>'
        for s, n in counter.most_common()
    )


def render_header(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="app-header">'
        f'<div class="badge">{esc(badge)}</div>'
        f'<h1>{esc(title)}</h1>'
        f'<p>{esc(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        f'<div class="footer">🐾 {APP_NAME} · YOLO11n (Keras 3 / TensorFlow) · Made by Trivikram K.</div>',
        unsafe_allow_html=True,
    )


def render_rgb_image(image_rgb, alt: str = "Image") -> None:
    """Render an RGB numpy array inline as base64 JPEG (avoids /media/ 404s on Streamlit Cloud)."""
    b64 = base64.b64encode(encode_image(image_rgb, ".jpg")).decode("ascii")
    st.markdown(
        f'<img src="data:image/jpeg;base64,{b64}" alt="{esc(alt)}" '
        f'style="width:100%; height:auto; border-radius:10px; display:block;" />',
        unsafe_allow_html=True,
    )


def _video_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".mov": "video/mp4",
        ".webm": "video/webm",
    }.get(ext, "video/mp4")


def render_synced_videos(
    orig_bytes: bytes,
    orig_name: str,
    det_bytes: bytes,
    aspect_ratio: float = 9 / 16,
) -> None:
    """Render Original (left) and Detected (right) videos playing simultaneously in sync."""
    orig_b64 = base64.b64encode(orig_bytes).decode("ascii")
    det_b64 = base64.b64encode(det_bytes).decode("ascii")
    orig_mime = _video_mime(orig_name)
    # Estimate tight initial height (~540px per pane on desktop) before JS exact-fit runs
    est_video_h = min(380, max(200, int(round(540 * aspect_ratio))))
    initial_height = est_video_h + 112

    html_code = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  * {{ box-sizing: border-box; font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; color: #E6F1ED; }}
  .sync-shell {{
    background: #162226;
    border: 1px solid #24353B;
    border-radius: 14px;
    padding: 14px;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }}
  .btn {{
    background: #10B981;
    color: #07130F;
    border: none;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    transition: background 0.15s ease, transform 0.1s ease;
  }}
  .btn:hover {{ background: #34D399; }}
  .btn:active {{ transform: scale(0.98); }}
  .btn.secondary {{
    background: #1F3036;
    color: #E6F1ED;
    border: 1px solid #2D444C;
  }}
  .btn.secondary:hover {{ background: #283E45; }}
  .scrubber {{
    flex: 1;
    min-width: 140px;
    accent-color: #10B981;
    cursor: pointer;
  }}
  .time-lbl {{
    font-size: 12px;
    color: #93A8A1;
    min-width: 82px;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }}
  @media (max-width: 720px) {{
    .grid {{ grid-template-columns: 1fr; }}
  }}
  .pane {{
    background: #0F171A;
    border: 1px solid #24353B;
    border-radius: 10px;
    padding: 10px;
  }}
  .pane-title {{
    font-size: 13px;
    font-weight: 700;
    color: #E6F1ED;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .pane-tag {{
    font-size: 11px;
    font-weight: 600;
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
    padding: 2px 8px;
    border-radius: 999px;
  }}
  video {{
    width: 100%;
    border-radius: 8px;
    background: #000;
    display: block;
    max-height: 400px;
  }}
</style>
</head>
<body>
  <div class="sync-shell">
    <div class="controls">
      <button id="playBtn" class="btn">⏸ Pause Both</button>
      <button id="restartBtn" class="btn secondary">↺ Restart</button>
      <input id="seekBar" class="scrubber" type="range" min="0" max="100" step="0.1" value="0" />
      <span id="timeLbl" class="time-lbl">0:00 / 0:00</span>
    </div>
    <div class="grid">
      <div class="pane">
        <div class="pane-title"><span>Original Video</span><span class="pane-tag">Input</span></div>
        <video id="vLeft" controls muted playsinline autoplay loop>
          <source src="data:{orig_mime};base64,{orig_b64}" type="{orig_mime}" />
        </video>
      </div>
      <div class="pane">
        <div class="pane-title"><span>Detected Video</span><span class="pane-tag">YOLO11n</span></div>
        <video id="vRight" controls muted playsinline autoplay loop>
          <source src="data:video/mp4;base64,{det_b64}" type="video/mp4" />
        </video>
      </div>
    </div>
  </div>
  <script>
    const vL = document.getElementById("vLeft");
    const vR = document.getElementById("vRight");
    const playBtn = document.getElementById("playBtn");
    const restartBtn = document.getElementById("restartBtn");
    const seekBar = document.getElementById("seekBar");
    const timeLbl = document.getElementById("timeLbl");
    let syncing = false;

    function fmt(s) {{
      if (!isFinite(s)) return "0:00";
      const t = Math.max(0, Math.floor(s));
      return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0");
    }}

    function updateBtn() {{
      playBtn.textContent = vR.paused ? "▶ Play Both" : "⏸ Pause Both";
    }}

    function syncTime(src, dst) {{
      if (syncing) return;
      syncing = true;
      if (Math.abs(dst.currentTime - src.currentTime) > 0.12) {{
        dst.currentTime = Math.min(src.currentTime, dst.duration || src.currentTime);
      }}
      syncing = false;
    }}

    vL.addEventListener("play", () => {{ if (vR.paused) vR.play().catch(() => {{}}); updateBtn(); }});
    vR.addEventListener("play", () => {{ if (vL.paused) vL.play().catch(() => {{}}); updateBtn(); }});
    vL.addEventListener("pause", () => {{ if (!vR.paused) vR.pause(); updateBtn(); }});
    vR.addEventListener("pause", () => {{ if (!vL.paused) vL.pause(); updateBtn(); }});
    vL.addEventListener("seeking", () => syncTime(vL, vR));
    vR.addEventListener("seeking", () => syncTime(vR, vL));

    vR.addEventListener("timeupdate", () => {{
      const dur = vR.duration || vL.duration || 0;
      if (dur > 0) {{
        seekBar.value = (vR.currentTime / dur) * 100;
        timeLbl.textContent = fmt(vR.currentTime) + " / " + fmt(dur);
      }}
      if (!vR.paused && Math.abs(vL.currentTime - vR.currentTime) > 0.2) {{
        vL.currentTime = Math.min(vR.currentTime, vL.duration || vR.currentTime);
      }}
    }});

    playBtn.addEventListener("click", () => {{
      if (vR.paused) {{
        vL.play().catch(() => {{}});
        vR.play().catch(() => {{}});
      }} else {{
        vL.pause();
        vR.pause();
      }}
    }});

    restartBtn.addEventListener("click", () => {{
      vL.currentTime = 0;
      vR.currentTime = 0;
      vL.play().catch(() => {{}});
      vR.play().catch(() => {{}});
    }});

    seekBar.addEventListener("input", () => {{
      const dur = vR.duration || vL.duration || 0;
      if (dur > 0) {{
        const target = (parseFloat(seekBar.value) / 100) * dur;
        vL.currentTime = target;
        vR.currentTime = target;
      }}
    }});

    function fitFrame() {{
      try {{
        const shell = document.querySelector(".sync-shell");
        if (shell && window.frameElement) {{
          window.frameElement.style.height = (shell.offsetHeight + 4) + "px";
        }}
      }} catch (e) {{}}
    }}
    vL.addEventListener("loadedmetadata", fitFrame);
    vR.addEventListener("loadedmetadata", fitFrame);
    window.addEventListener("resize", fitFrame);
    setTimeout(fitFrame, 80);
  </script>
</body>
</html>
"""
    components.html(html_code, height=initial_height, scrolling=False)


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading Wildlife Species Monitoring AI model…")
def get_detector(models_dir: str):
    from src.detection import WildlifeDetector

    return WildlifeDetector(models_dir)


def load_detector():
    missing = missing_artifacts(MODELS_DIR)
    if missing:
        return None, missing
    try:
        return get_detector(str(MODELS_DIR)), None
    except ArtifactError as exc:
        return None, [str(exc)]


@st.cache_data(max_entries=64, show_spinner=False)
def decode_image(data: bytes):
    return load_image_rgb(data)


def run_detection(detector, name: str, data: bytes) -> dict:
    """Run inference once per unique image file and cache raw predictions."""
    key = file_key(data)
    entry = st.session_state.processed.get(key)
    if entry is None:
        out = detector.predict(decode_image(data))
        entry = {
            "name": name,
            "raw": out["raw"],
            "inference_ms": out["inference_ms"],
            "width": out["width"],
            "height": out["height"],
        }
        st.session_state.processed[key] = entry
    return entry


# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #
for key, default in (("processed", {}), ("videos", {})):
    if key not in st.session_state:
        st.session_state[key] = default
if "video_dir" not in st.session_state:
    st.session_state.video_dir = tempfile.mkdtemp(prefix="wildlife_video_")

detector, problem = load_detector()


# --------------------------------------------------------------------------- #
# Sidebar Navigation & Threshold Slider
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(f"## 🐾 {APP_NAME}")
    st.caption("Camera-trap & CCTV species monitoring")
    st.divider()

    nav_choice = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📷 Image Processing",
            "🎬 Video Processing",
            "🗂️ Batch Processing",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    if detector is not None:
        st.markdown("**Confidence Threshold**")
        conf_threshold = st.slider(
            "Detection confidence threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(detector.default_conf),
            step=0.05,
            label_visibility="collapsed",
            help="Default is calibrated on validation data. Lower values catch more distant/low-light animals; higher values reduce false positives.",
        )
        st.caption(f"Default model threshold: `{detector.default_conf:.2f}`")
    else:
        conf_threshold = 0.50


# --------------------------------------------------------------------------- #
# Missing Artifacts Guard
# --------------------------------------------------------------------------- #
if detector is None:
    render_header(
        "Setup Required",
        APP_NAME,
        "Model artifacts are missing, so inference cannot run yet.",
    )
    st.error("Required model files were not found in `models/`.", icon="🚫")
    st.markdown(
        f"""
1. Run `notebooks/Wildlife_Species_Detection_YOLO11_TensorFlow.ipynb` in Google Colab.
2. Extract **`wildlife_model_artifacts.zip`** into the project root so `models/` contains `best.weights.h5` and its `.json` configuration files.
3. Restart the app with `streamlit run app.py`.

Looking in `{MODELS_DIR}` — missing: {", ".join(f"`{m}`" for m in problem or [])}
"""
    )
    render_footer()
    st.stop()


# --------------------------------------------------------------------------- #
# Page 1: Home
# --------------------------------------------------------------------------- #
def page_home() -> None:
    render_header(
        "Project Overview",
        APP_NAME,
        "Automated wildlife species identification and CCTV / camera-trap monitoring powered by YOLO11n.",
    )

    metrics = (detector.artifacts.get("metrics") or {}).get("test")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="snap-card">'
            '<div class="label">Objective</div>'
            '<div class="val">11 Species</div>'
            '<div class="desc">Real-time wildlife detection for conservation camera traps and perimeter CCTV monitoring.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="snap-card">'
            '<div class="label">Architecture</div>'
            '<div class="val">YOLO11n</div>'
            '<div class="desc">Trained in Keras 3 / TensorFlow at 640×640 resolution with calibrated NMS postprocessing.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c3:
        prec_txt = f"{metrics['precision']:.1%}" if metrics else "—"
        rec_txt = f"{metrics['recall']:.1%}" if metrics else "—"
        st.markdown(
            f'<div class="snap-card">'
            f'<div class="label">Test Precision / Recall</div>'
            f'<div class="val">{prec_txt} / {rec_txt}</div>'
            f'<div class="desc">Evaluated on {metrics["test_images"]:,} unseen test images.</div>'
            f'</div>'
            if metrics
            else '<div class="snap-card"><div class="label">Evaluation</div><div class="val">Ready</div>'
            '<div class="desc">Calibrated confidence threshold loaded from model artifacts.</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        map_txt = f"{metrics['mAP50']:.1%}" if metrics else "—"
        st.markdown(
            f'<div class="snap-card">'
            f'<div class="label">mAP@50</div>'
            f'<div class="val">{map_txt}</div>'
            f'<div class="desc">Supports single-image, synchronized video tracking, and multi-image batch workflows.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Supported Wildlife Species</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="species-grid">'
        + "".join(
            f'<div class="species-chip"><div class="emo">{EMOJI.get(name, "🐾")}</div>'
            f'<div class="nm">{esc(name)}</div></div>'
            for name in detector.class_names
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Monitoring Modes</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            '<div class="snap-card">'
            '<div class="label">📷 Image Processing</div>'
            '<div class="desc">Upload a single photo or CCTV frame to compare the original and detected output side-by-side.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            '<div class="snap-card">'
            '<div class="label">🎬 Video Processing</div>'
            '<div class="desc">Analyze video clips with multi-frame tracking and synchronized side-by-side playback.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            '<div class="snap-card">'
            '<div class="label">🗂️ Batch Processing</div>'
            '<div class="desc">Process folders of camera-trap images together with species charts and ZIP/CSV export.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    render_footer()


# --------------------------------------------------------------------------- #
# Page 2: Image Processing
# --------------------------------------------------------------------------- #
def page_image_processing(conf: float) -> None:
    render_header(
        "Image Processing",
        "Single Image Species Detection",
        "Upload a wildlife or CCTV snapshot to compare the original image and detected bounding boxes side-by-side.",
    )

    uploaded = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        help="Upload a single image for species identification.",
    )

    if uploaded is None:
        st.info("Upload an image above to run species detection.", icon="📷")
        render_footer()
        return

    data = uploaded.getvalue()
    try:
        with st.spinner("Analyzing image…"):
            entry = run_detection(detector, uploaded.name, data)
    except ValueError:
        st.error(f"Could not decode `{uploaded.name}` as a valid image.", icon="⚠️")
        render_footer()
        return

    image = decode_image(data)
    dets = [d for d in detector.filter(entry["raw"], conf) if d.is_animal]
    annotated = detector.draw(image, dets)

    unique_species = len({d.species for d in dets})
    avg_conf = (sum(d.confidence for d in dets) / len(dets)) if dets else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Animals Detected", len(dets))
    m2.metric("Unique Species", unique_species)
    m3.metric("Avg Confidence", f"{avg_conf:.1%}" if dets else "—")
    m4.metric("Inference Time", f"{entry['inference_ms']:.0f} ms")

    st.markdown('<div class="section-title">Visual Comparison</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Original Image**")
            render_rgb_image(image, alt=f"Original: {uploaded.name}")
    with right:
        with st.container(border=True):
            st.markdown("**Detected Image**")
            render_rgb_image(annotated, alt=f"Detected: {uploaded.name}")

    st.markdown('<div class="section-title">Detection Summary</div>', unsafe_allow_html=True)
    if dets:
        counts = Counter(d.species for d in dets)
        st.markdown(species_pills(counts), unsafe_allow_html=True)
        st.write("")
        st.markdown(
            "".join(det_card(d.species, d.confidence) for d in dets),
            unsafe_allow_html=True,
        )
    else:
        st.warning(
            "No target wildlife species detected at the current confidence threshold. "
            "Try lowering the slider in the left sidebar.",
            icon="🔍",
        )

    st.download_button(
        "⬇️ Download Detected Image",
        encode_image(annotated, ".jpg"),
        file_name=f"{Path(uploaded.name).stem}_detected.jpg",
        mime="image/jpeg",
        type="primary",
    )

    render_footer()


# --------------------------------------------------------------------------- #
# Page 3: Video Processing
# --------------------------------------------------------------------------- #
VIDEO_DETAIL = {"Quick (3 fps)": 3, "Balanced (6 fps)": 6, "Detailed (12 fps)": 12}


def page_video_processing(conf: float) -> None:
    from src.video import VIDEO_TYPES, VideoError, probe_video, process_video

    render_header(
        "Video Processing",
        "CCTV & Camera-Trap Video Tracking",
        "Upload a video clip to detect and track wildlife across frames, with synchronized side-by-side playback.",
    )

    uploaded = st.file_uploader(
        "Upload a video clip",
        type=VIDEO_TYPES,
        help="MP4, MOV, AVI, MKV, M4V, or WEBM (up to 200 MB).",
    )

    if uploaded is None:
        st.info(
            "Upload a video clip above to detect and track wildlife.",
            icon="🎬",
        )
        render_footer()
        return

    data = uploaded.getvalue()
    vdir = Path(st.session_state.video_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    src_path = vdir / f"{file_key(data)}{Path(uploaded.name).suffix.lower() or '.mp4'}"
    if not src_path.exists():
        src_path.write_bytes(data)

    try:
        info = probe_video(src_path)
    except VideoError:
        st.error("Unable to open this video file. Please try an MP4 clip.", icon="⚠️")
        render_footer()
        return

    dur = info["duration_s"]
    max_len = max(5, int(math.ceil(dur))) if dur else 300

    c1, c2 = st.columns([2, 2])
    with c1:
        detail_choice = st.selectbox(
            "Sampling Rate",
            list(VIDEO_DETAIL.keys()),
            index=1,
            help="Higher frame sampling improves tracking accuracy on fast-moving animals.",
        )
    with c2:
        max_s = st.slider(
            "Clip Duration Limit (seconds)",
            min_value=5,
            max_value=min(600, max_len),
            value=min(60, max_len),
        )

    stride = max(1, int(round(info["fps"] / VIDEO_DETAIL[detail_choice])))
    cache_key = f"{file_key(data)}|{stride}|{max_s}|{conf:.2f}"
    result = st.session_state.videos.get(cache_key)

    if result is None:
        seconds = min(dur or max_s, max_s)
        est = seconds * info["fps"] / stride * 0.09 + 2
        st.caption(
            f"File: **{uploaded.name}** · Duration: `{fmt_time(dur or 0)}` · "
            f"Estimated processing time: ~{max(3, round(est))} s"
        )
        if not st.button("🔍 Process Video", type="primary"):
            render_footer()
            return

        bar = st.progress(0.0, text="Processing video frames…")
        out_path = vdir / f"{file_key(data)}_{stride}_{max_s}_{int(conf * 100)}_{APP_SLUG}.mp4"
        try:
            res = process_video(
                detector,
                src_path,
                out_path,
                conf_threshold=conf,
                stride=stride,
                max_seconds=max_s,
                progress=lambda f, _m: bar.progress(f, text=f"Analyzing video… {round(f * 100)}%"),
            )
        except VideoError:
            bar.empty()
            st.error("An error occurred while processing this video.", icon="⚠️")
            render_footer()
            return
        bar.empty()
        res["name"] = uploaded.name
        res["video_bytes"] = Path(res["output_path"]).read_bytes()
        st.session_state.videos[cache_key] = res
        result = res

    tracks = result["tracks"]
    animals = tracks[tracks["is_animal"]] if len(tracks) else tracks
    unique_species = animals["species"].nunique() if len(animals) else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Unique Animal Tracks", len(animals))
    m2.metric("Unique Species", unique_species)
    m3.metric("Analysed Duration", fmt_time(result["analysed_s"]))
    m4.metric("Confidence Threshold", f"{conf:.2f}")

    # Synchronized Side-by-Side Video Comparison
    st.markdown('<div class="section-title">Synchronized Video Comparison</div>', unsafe_allow_html=True)
    if result["output_playable"] and len(data) + len(result["video_bytes"]) <= 45 * 1024 * 1024:
        ar = (info["height"] / info["width"]) if info.get("width") and info.get("height") else (9 / 16)
        render_synced_videos(data, uploaded.name, result["video_bytes"], aspect_ratio=ar)
    else:
        left, right = st.columns(2, gap="medium")
        with left:
            with st.container(border=True):
                st.markdown("**Original Video**")
                st.video(data)
        with right:
            with st.container(border=True):
                st.markdown("**Detected Video**")
                if result["output_playable"]:
                    st.video(result["video_bytes"], format="video/mp4")
                else:
                    st.info("Inline preview is unavailable for this codec, but you can download the annotated MP4 below.")

    # Track Summary & Download
    st.markdown('<div class="section-title">Detection Summary</div>', unsafe_allow_html=True)
    if len(animals):
        counts = Counter(animals["species"])
        st.markdown(species_pills(counts), unsafe_allow_html=True)
        st.write("")
        cards = "".join(
            det_card(
                r.species,
                r.mean_confidence,
                f"Track #{r.track_id} · {fmt_time(r.first_seen_s)} – {fmt_time(r.last_seen_s)}",
            )
            for r in animals.sort_values("first_seen_s").itertuples()
        )
        st.markdown(cards, unsafe_allow_html=True)
        st.caption("Track IDs correspond to the bounding box labels in the detected video.")
    else:
        st.warning(
            "No wildlife detected in the analyzed clip. Try lowering the confidence slider "
            "or increasing the sampling rate.",
            icon="🔍",
        )

    if result["truncated"]:
        st.caption(f"Analyzed the first {fmt_time(result['analysed_s'])}. Adjust the duration slider to process more.")

    st.download_button(
        "⬇️ Download Detected Video (MP4)",
        result["video_bytes"],
        file_name=f"{Path(result['name']).stem}_detected.mp4",
        mime="video/mp4",
        type="primary",
    )

    render_footer()


# --------------------------------------------------------------------------- #
# Page 4: Batch Processing
# --------------------------------------------------------------------------- #
def _zip_annotated(results, conf: float) -> bytes:
    cache_key = (tuple(file_key(d) for _, d, _ in results), conf)
    cache = st.session_state.setdefault("zip_cache", {})
    if cache_key not in cache:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, data, dets in results:
                annotated = detector.draw(decode_image(data), dets)
                zf.writestr(f"{Path(name).stem}_detected.jpg", encode_image(annotated, ".jpg"))
        cache.clear()
        cache[cache_key] = buf.getvalue()
    return cache[cache_key]


def page_batch_processing(conf: float) -> None:
    render_header(
        "Batch Processing",
        "Multi-Image Camera-Trap Analysis",
        "Upload multiple images at once to generate aggregate species counts, visual previews, and exportable reports.",
    )

    uploads = st.file_uploader(
        "Upload multiple images (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Select multiple camera-trap or CCTV frames to analyze together.",
    )

    if not uploads:
        st.info("Select two or more images above to run batch wildlife detection.", icon="🗂️")
        render_footer()
        return

    entries, errors = [], []
    progress = st.progress(0.0, text="Processing batch…")
    for idx, up in enumerate(uploads, 1):
        data = up.getvalue()
        try:
            entries.append((up.name, data, run_detection(detector, up.name, data)))
        except ValueError:
            errors.append(up.name)
        progress.progress(idx / len(uploads), text=f"Processed {idx} of {len(uploads)} images")
    progress.empty()

    for name in errors:
        st.warning(f"Skipped `{name}` — not a valid image file.", icon="⚠️")

    if not entries:
        render_footer()
        return

    results = []
    det_frames = []
    for name, data, entry in entries:
        dets = [d for d in detector.filter(entry["raw"], conf) if d.is_animal]
        results.append((name, data, dets))
        det_frames.append(detections_table(name, dets))

    all_dets_df = pd.concat(det_frames, ignore_index=True) if det_frames else pd.DataFrame()
    total_counts = Counter(d.species for _, _, dets in results for d in dets)
    total_animals = sum(total_counts.values())
    images_with_animals = sum(1 for _, _, dets in results if dets)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Images Processed", len(results))
    m2.metric("Images with Wildlife", images_with_animals)
    m3.metric("Total Animals Found", total_animals)
    m4.metric("Unique Species", len(total_counts))

    if total_counts:
        st.markdown(species_pills(total_counts), unsafe_allow_html=True)
        counts_df = species_counts(all_dets_df, animals_only=True)
        if not counts_df.empty:
            fig = species_bar_chart(counts_df, title="Species Distribution Across Batch")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(22,34,38,0.6)",
                font=dict(color="#E6F1ED"),
            )
            fig.update_traces(marker_color="#10B981")
            st.plotly_chart(fig, width="stretch")

    filter_mode = "All images"
    if images_with_animals < len(results):
        filter_mode = st.radio(
            "Display filter",
            ["All images", "Only images with wildlife"],
            horizontal=True,
        )

    shown = [r for r in results if filter_mode == "All images" or r[2]]
    st.markdown('<div class="section-title">Annotated Gallery</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i, (name, data, dets) in enumerate(shown):
        with cols[i % 3]:
            with st.container(border=True):
                render_rgb_image(detector.draw(decode_image(data), dets), alt=name)
                found = Counter(d.species for d in dets)
                summary_lbl = ", ".join(
                    f"{EMOJI.get(s, '🐾')} {s}{f' ×{n}' if n > 1 else ''}"
                    for s, n in found.most_common()
                ) or "No wildlife detected"
                st.markdown(f"**{summary_lbl}**")
                st.caption(name)

    st.markdown('<div class="section-title">Export Batch Results</div>', unsafe_allow_html=True)
    summary_df = pd.DataFrame(
        [
            {
                "image": name,
                "animals_detected": len(dets),
                "species_breakdown": ", ".join(
                    f"{s} x{n}" for s, n in Counter(d.species for d in dets).most_common()
                ),
            }
            for name, _, dets in results
        ]
    )

    c1, c2 = st.columns(2)
    c1.download_button(
        "⬇️ Download Annotated Images (ZIP)",
        _zip_annotated(results, conf),
        file_name=f"{APP_SLUG}_batch_annotated.zip",
        mime="application/zip",
        type="primary",
        width="stretch",
    )
    c2.download_button(
        "⬇️ Download Detection Summary (CSV)",
        summary_df.to_csv(index=False).encode(),
        file_name=f"{APP_SLUG}_batch_summary.csv",
        mime="text/csv",
        width="stretch",
    )

    render_footer()


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
if nav_choice == "🏠 Home":
    page_home()
elif nav_choice == "📷 Image Processing":
    page_image_processing(conf_threshold)
elif nav_choice == "🎬 Video Processing":
    page_video_processing(conf_threshold)
else:
    page_batch_processing(conf_threshold)

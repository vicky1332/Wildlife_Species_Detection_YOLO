"""Wildlife monitoring analytics: tables, summary statistics and Plotly charts.

All functions take a *detections table* with one row per detected object:

    image, species, class_id, confidence, x1, y1, x2, y2, is_animal

and (optionally) an *images table* with one row per processed image:

    image, width, height, detections, animals, inference_ms

Charts follow one rule: species are compared by magnitude, so they use a
single forest-green hue on sorted bars (never a rainbow over 20+ species).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

FOREST = "#2E6B3F"      # primary series colour
FOREST_DARK = "#1F4A2C"
MOSS = "#7FA36B"        # secondary / reference marks
TEXT = "#1E2A20"
TEXT_MUTED = "#5B6B5E"
GRID = "#E3E9E1"
SURFACE = "#FFFFFF"

DETECTION_COLUMNS = [
    "image", "species", "class_id", "confidence", "x1", "y1", "x2", "y2", "is_animal",
]
IMAGE_COLUMNS = ["image", "width", "height", "detections", "animals", "inference_ms"]


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def detections_table(image_name: str, detections: Iterable) -> pd.DataFrame:
    """Build the per-object table for one image from ``Detection`` objects/dicts."""
    rows = []
    for d in detections:
        d = d.to_dict() if hasattr(d, "to_dict") else dict(d)
        rows.append({"image": image_name, **{k: d[k] for k in DETECTION_COLUMNS[1:]}})
    df = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
    return df.astype({"class_id": "int64", "confidence": "float64", "is_animal": "bool"})


def image_record(image_name: str, width: int, height: int, det_df: pd.DataFrame, ms: float) -> dict:
    return {
        "image": image_name,
        "width": int(width),
        "height": int(height),
        "detections": int(len(det_df)),
        "animals": int(det_df["is_animal"].sum()) if len(det_df) else 0,
        "inference_ms": round(float(ms), 1),
    }


def species_counts(det_df: pd.DataFrame, animals_only: bool = False) -> pd.DataFrame:
    """Count, image coverage and confidence statistics per species (sorted)."""
    df = det_df[det_df["is_animal"]] if animals_only and len(det_df) else det_df
    if df.empty:
        return pd.DataFrame(
            columns=["species", "count", "images", "mean_confidence", "max_confidence"]
        )
    g = df.groupby("species")
    out = pd.DataFrame(
        {
            "count": g.size(),
            "images": g["image"].nunique(),
            "mean_confidence": g["confidence"].mean().round(3),
            "max_confidence": g["confidence"].max().round(3),
        }
    ).reset_index()
    return out.sort_values(["count", "species"], ascending=[False, True]).reset_index(drop=True)


def per_image_species_matrix(det_df: pd.DataFrame, images: Iterable[str]) -> pd.DataFrame:
    """Rows = images, columns = species, values = counts (0 when absent)."""
    images = list(images)
    if det_df.empty:
        return pd.DataFrame({"image": images})
    mat = det_df.pivot_table(index="image", columns="species", values="class_id",
                             aggfunc="count", fill_value=0)
    mat = mat.reindex(images, fill_value=0).reset_index()
    mat.columns.name = None
    return mat


def summary_metrics(det_df: pd.DataFrame, img_df: pd.DataFrame) -> Dict[str, object]:
    """Headline numbers for the dashboard KPI row."""
    n_images = int(len(img_df))
    animals = det_df[det_df["is_animal"]] if len(det_df) else det_df
    counts = species_counts(det_df, animals_only=True)
    conf = det_df["confidence"] if len(det_df) else pd.Series(dtype=float)
    return {
        "images_processed": n_images,
        "total_detections": int(len(det_df)),
        "total_animals": int(len(animals)),
        "unique_species": int(animals["species"].nunique()) if len(animals) else 0,
        "most_frequent_species": counts.iloc[0]["species"] if len(counts) else None,
        "most_frequent_count": int(counts.iloc[0]["count"]) if len(counts) else 0,
        "images_with_animals": int((img_df["animals"] > 0).sum()) if n_images else 0,
        "mean_confidence": float(conf.mean()) if len(conf) else None,
        "median_confidence": float(conf.median()) if len(conf) else None,
        "min_confidence": float(conf.min()) if len(conf) else None,
        "max_confidence": float(conf.max()) if len(conf) else None,
        "mean_inference_ms": float(img_df["inference_ms"].mean()) if n_images else None,
    }


def confidence_stats(det_df: pd.DataFrame) -> pd.DataFrame:
    """Per-species confidence distribution summary."""
    if det_df.empty:
        return pd.DataFrame(columns=["species", "n", "mean", "std", "min", "median", "max"])
    g = det_df.groupby("species")["confidence"]
    out = pd.DataFrame(
        {
            "n": g.size(),
            "mean": g.mean(),
            "std": g.std().fillna(0.0),
            "min": g.min(),
            "median": g.median(),
            "max": g.max(),
        }
    ).round(3).reset_index()
    return out.sort_values("n", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Charts (Plotly)
# --------------------------------------------------------------------------- #
def _layout(fig, title: Optional[str], height: int):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT), x=0.0, xanchor="left")
        if title else None,
        height=height,
        margin=dict(l=10, r=20, t=50 if title else 10, b=10),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=13),
        hoverlabel=dict(bgcolor="white", font_color=TEXT, bordercolor=GRID),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT_MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT_MUTED)
    return fig


def species_bar_chart(counts: pd.DataFrame, title: Optional[str] = "Detections by species",
                      count_label: str = "Detections", group_label: str = "Images"):
    """Horizontal bars, sorted by count, one hue, value printed at the bar end."""
    import plotly.graph_objects as go

    data = counts.sort_values("count", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=data["count"],
            y=data["species"],
            orientation="h",
            marker=dict(color=FOREST, cornerradius=4),
            text=data["count"],
            textposition="outside",
            textfont=dict(color=TEXT),
            cliponaxis=False,
            customdata=np.stack([data["images"], data["mean_confidence"]], axis=-1)
            if len(data) else None,
            hovertemplate=f"<b>%{{y}}</b><br>{count_label}: %{{x}}<br>{group_label}: %{{customdata[0]}}"
            "<br>Mean confidence: %{customdata[1]:.2f}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(title_text=count_label)
    return _layout(fig, title, height=max(260, 34 * len(data) + 90))


def confidence_histogram(det_df: pd.DataFrame, threshold: Optional[float] = None,
                         title: Optional[str] = "Confidence distribution"):
    """Histogram of detection confidences with the active threshold marked."""
    import plotly.graph_objects as go

    fig = go.Figure(
        go.Histogram(
            x=det_df["confidence"],
            xbins=dict(start=0.0, end=1.0001, size=0.05),
            marker=dict(color=FOREST, line=dict(color=SURFACE, width=2)),
            hovertemplate="Confidence %{x}<br>Detections: %{y}<extra></extra>",
        )
    )
    if threshold is not None:
        fig.add_vline(x=threshold, line=dict(color=TEXT_MUTED, width=2, dash="dash"),
                      annotation_text=f"threshold {threshold:.2f}",
                      annotation_font_color=TEXT_MUTED)
    fig.update_xaxes(title_text="Confidence", range=[0, 1])
    fig.update_yaxes(title_text="Detections")
    return _layout(fig, title, height=320)


def confidence_by_species(det_df: pd.DataFrame,
                          title: Optional[str] = "Confidence by species"):
    """One box per species (ordered by median), all in the same hue."""
    import plotly.graph_objects as go

    order = (det_df.groupby("species")["confidence"].median().sort_values().index.tolist()
             if len(det_df) else [])
    fig = go.Figure()
    for sp in order:
        vals = det_df.loc[det_df["species"] == sp, "confidence"]
        fig.add_trace(
            go.Box(
                x=vals, name=sp, orientation="h", boxpoints="all", jitter=0.4, pointpos=0,
                marker=dict(color=FOREST, size=8, opacity=0.55),
                line=dict(color=FOREST_DARK, width=2),
                fillcolor="rgba(127,163,107,0.25)",
                hovertemplate=f"<b>{sp}</b><br>Confidence: %{{x:.2f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title_text="Confidence", range=[0, 1.02])
    return _layout(fig, title, height=max(260, 40 * len(order) + 90))


def animals_per_image_chart(img_df: pd.DataFrame,
                            title: Optional[str] = "Animals per image"):
    """Distribution of animal counts per processed image."""
    import plotly.graph_objects as go

    vc = img_df["animals"].value_counts().sort_index()
    fig = go.Figure(
        go.Bar(
            x=vc.index.astype(str), y=vc.values,
            marker=dict(color=FOREST, cornerradius=4),
            hovertemplate="%{x} animal(s): %{y} image(s)<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(title_text="Animals detected in the image", type="category")
    fig.update_yaxes(title_text="Images")
    return _layout(fig, title, height=300)


def track_species_counts(tracks: pd.DataFrame, animals_only: bool = True) -> pd.DataFrame:
    """Unique animals (tracks) per species, in the same shape as :func:`species_counts`.

    ``tracks`` needs ``species``, ``is_animal``, ``mean_confidence`` and optionally
    ``video`` (the ``images`` column then counts the videos a species appears in).
    """
    df = tracks[tracks["is_animal"]] if animals_only and len(tracks) else tracks
    if df.empty:
        return pd.DataFrame(columns=["species", "count", "images", "mean_confidence", "max_confidence"])
    g = df.groupby("species")
    out = pd.DataFrame({
        "count": g.size(),
        "images": g["video"].nunique() if "video" in df.columns else 1,
        "mean_confidence": g["mean_confidence"].mean().round(3),
        "max_confidence": g["max_confidence"].max().round(3),
    }).reset_index()
    return out.sort_values(["count", "species"], ascending=[False, True]).reset_index(drop=True)


def animals_over_time_chart(timeline: pd.DataFrame, title: Optional[str] = "Animals visible over time"):
    """Line of animals visible per analysed frame (single series)."""
    import plotly.graph_objects as go

    fig = go.Figure(
        go.Scatter(
            x=timeline["time_s"], y=timeline["animals_visible"], mode="lines",
            line=dict(color=FOREST, width=2, shape="hv"),
            fill="tozeroy", fillcolor="rgba(46,107,63,0.12)",
            hovertemplate="t = %{x:.1f} s<br>Animals visible: %{y}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Time in video (s)")
    fig.update_yaxes(title_text="Animals visible", rangemode="tozero", dtick=1)
    fig.update_layout(hovermode="x unified")
    return _layout(fig, title, height=300)


def merge_history(history: List[dict]) -> tuple:
    """Concatenate stored per-run tables into (detections_df, images_df)."""
    dets = [h["detections"] for h in history if len(h["detections"])]
    imgs = [h["images"] for h in history if len(h["images"])]
    det_df = pd.concat(dets, ignore_index=True) if dets else pd.DataFrame(columns=DETECTION_COLUMNS)
    img_df = pd.concat(imgs, ignore_index=True) if imgs else pd.DataFrame(columns=IMAGE_COLUMNS)
    if len(det_df):
        det_df = det_df.astype({"confidence": "float64", "is_animal": "bool"})
    return det_df, img_df

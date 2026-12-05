"""PixelRestore AI — Intelligent Image Reconstruction Studio."""

from __future__ import annotations

import logging
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import base64
import io
from pathlib import Path
from typing import Any

import altair as alt
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.dataset import (
    MNIST_CACHE_PATH,
    add_gaussian_noise,
    get_dataset_summary,
    load_test_split,
    resolve_test_index,
)
from src.evaluate import (
    compute_dataset_metrics,
    compute_single_image_metrics,
)
from src.model import (
    DEFAULT_MODEL_PATH,
    get_architecture_table,
    load_autoencoder,
)
from src.train import (
    DEFAULT_HISTORY_PATH,
    DEFAULT_LOSS_PLOT_PATH,
    train_denoising_autoencoder,
)
from src.utils import (
    DEFAULT_NOISE_FACTOR,
    DEFAULT_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    load_json,
)

logger = logging.getLogger(__name__)
logger.info("PixelRestore AI configured for CPU inference (CUDA_VISIBLE_DEVICES=-1).")

# ---------------------------------------------------------------------------
# Page Configuration & Warm-White / Deep-Navy / Coral-Red / Sky-Blue Palette
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PixelRestore AI · Intelligent Image Reconstruction Studio",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEME = {
    "bg_main": "#F7F6F2",
    "bg_panel": "#FFFFFF",
    "bg_subtle": "#F2F0EA",
    "text_navy": "#17243A",
    "text_body": "#26354D",
    "text_slate": "#65738A",
    "coral": "#E56B5D",
    "coral_hover": "#D15648",
    "coral_tint": "#FDF0EE",
    "coral_border": "#F5C2BC",
    "sky": "#83B9D5",
    "sky_deep": "#4B89AC",
    "sky_tint": "#EEF6FA",
    "border": "#E5E7EB",
    "border_strong": "#D1D6E0",
    "slate_chart": "#7B8BA3",
}

NAV_ITEMS = [
    "Studio",
    "Reconstruction",
    "Model Lab",
    "Performance",
    "Experiments",
    "About",
]


def html_block(raw: str) -> str:
    """Strip per-line leading whitespace so CommonMark never parses nested HTML as <pre><code>."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def render_html(raw: str) -> None:
    """Render clean, indentation-safe HTML via st.markdown."""
    st.markdown(html_block(raw), unsafe_allow_html=True)


def inject_studio_css() -> None:
    """Eliminate Streamlit header/sidebar overlays and apply commercial AI studio styling."""
    render_html(
        f"""
        <style>
        /* 1. Completely eliminate sidebar & top Streamlit toolbar overlay (fixes 60px click occlusion) */
        section[data-testid="stSidebar"],
        div[data-testid="stSidebarNav"],
        div[data-testid="collapsedControl"],
        button[data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapsedControl"],
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"] {{
            display: none !important;
            height: 0 !important;
            max-height: 0 !important;
            width: 0 !important;
            pointer-events: none !important;
            visibility: hidden !important;
            overflow: hidden !important;
        }}

        /* 2. Global Studio Canvas & High-Contrast Readable Typography */
        .stApp {{
            background-color: {THEME['bg_main']};
            color: {THEME['text_navy']};
        }}
        .block-container {{
            padding-top: 1.35rem !important;
            padding-bottom: 3.2rem !important;
            max-width: 1340px !important;
        }}
        h1, h2, h3, h4, h5 {{
            color: {THEME['text_navy']} !important;
            letter-spacing: -0.024em;
            font-weight: 700 !important;
        }}
        p, li {{
            color: {THEME['text_body']};
            font-size: 0.97rem;
            line-height: 1.6;
        }}
        label, [data-testid="stWidgetLabel"] p {{
            color: {THEME['text_navy']} !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
        }}

        /* 3. Top Navigation Bar Container (st.container(key="top_navbar")) */
        .st-key-top_navbar {{
            background: {THEME['bg_panel']};
            border: 1px solid {THEME['border']};
            border-radius: 16px;
            padding: 0.7rem 1.15rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 18px rgba(23, 36, 58, 0.05);
        }}
        /* Navigation Tab Buttons inside st.container(key="nav_tabs_group") */
        .st-key-nav_tabs_group div.stButton > button {{
            border-radius: 10px !important;
            padding: 0.46rem 0.72rem !important;
            min-height: 2.38rem !important;
            font-size: 0.88rem !important;
            transition: all 0.16s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
            box-shadow: none !important;
        }}
        .st-key-nav_tabs_group div.stButton > button[kind="secondary"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            color: {THEME['text_body']} !important;
        }}
        .st-key-nav_tabs_group div.stButton > button[kind="secondary"] p,
        .st-key-nav_tabs_group div.stButton > button[kind="secondary"] span {{
            color: {THEME['text_body']} !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
        }}
        .st-key-nav_tabs_group div.stButton > button[kind="secondary"]:hover {{
            background: {THEME['bg_main']} !important;
            border-color: {THEME['border_strong']} !important;
            transform: translateY(-1px);
        }}
        .st-key-nav_tabs_group div.stButton > button[kind="secondary"]:hover p {{
            color: {THEME['text_navy']} !important;
        }}
        .st-key-nav_tabs_group div.stButton > button[kind="primary"] {{
            background: {THEME['coral']} !important;
            border: 1px solid {THEME['coral']} !important;
            box-shadow: 0 3px 10px rgba(229, 107, 93, 0.28) !important;
        }}
        .st-key-nav_tabs_group div.stButton > button[kind="primary"] p,
        .st-key-nav_tabs_group div.stButton > button[kind="primary"] span {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
        }}

        /* 4. Global Action Buttons (High-Contrast Text & Hover/Active/Disabled States) */
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(180deg, #EA7365 0%, {THEME['coral']} 100%) !important;
            border: 1px solid {THEME['coral']} !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
            padding: 0.55rem 1.2rem !important;
            font-weight: 700 !important;
            box-shadow: 0 3px 10px rgba(229, 107, 93, 0.22) !important;
            transition: transform 0.14s ease, box-shadow 0.14s ease, filter 0.14s ease !important;
        }}
        div.stButton > button[kind="primary"] p,
        div.stButton > button[kind="primary"] span {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background: {THEME['coral_hover']} !important;
            border-color: {THEME['coral_hover']} !important;
            box-shadow: 0 5px 14px rgba(229, 107, 93, 0.32) !important;
            transform: translateY(-1px);
        }}
        div.stButton > button[kind="primary"]:active {{
            transform: translateY(0px);
        }}
        div.stButton > button:disabled {{
            opacity: 0.55 !important;
            cursor: not-allowed !important;
            box-shadow: none !important;
        }}
        div.stButton > button[kind="secondary"] {{
            background: {THEME['bg_panel']} !important;
            border: 1px solid {THEME['border_strong']} !important;
            color: {THEME['text_navy']} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: all 0.14s ease !important;
        }}
        div.stButton > button[kind="secondary"] p {{
            color: {THEME['text_navy']} !important;
            font-weight: 600 !important;
        }}
        div.stButton > button[kind="secondary"]:hover {{
            border-color: {THEME['coral']} !important;
            background: {THEME['coral_tint']} !important;
        }}

        /* 5. Brand Identity Lockup */
        .pr-brand {{
            display: flex;
            align-items: center;
            gap: 0.78rem;
            padding: 0.1rem 0;
        }}
        .pr-brand-name {{
            font-size: 1.24rem;
            font-weight: 800;
            color: {THEME['text_navy']};
            letter-spacing: -0.025em;
            line-height: 1.15;
        }}
        .pr-brand-accent {{
            color: {THEME['coral']};
        }}
        .pr-brand-tag {{
            font-size: 0.77rem;
            font-weight: 500;
            color: {THEME['text_slate']};
            line-height: 1.2;
            margin-top: 0.1rem;
        }}

        /* 6. Studio Hero Banner & Page Section Headers */
        .pr-hero-shell {{
            background: linear-gradient(135deg, #FFFFFF 0%, #FAF9F6 65%, #FDF3F1 100%);
            border: 1px solid {THEME['border']};
            border-radius: 18px;
            padding: 1.65rem 1.9rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 6px 24px rgba(23, 36, 58, 0.04);
        }}
        .pr-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {THEME['coral_hover']};
            background: {THEME['coral_tint']};
            border: 1px solid {THEME['coral_border']};
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }}
        .pr-hero-title {{
            font-size: 2.35rem;
            font-weight: 800;
            color: {THEME['text_navy']};
            letter-spacing: -0.032em;
            line-height: 1.12;
            margin: 0 0 0.5rem 0;
        }}
        .pr-hero-desc {{
            font-size: 1.04rem;
            color: {THEME['text_body']};
            line-height: 1.58;
            margin: 0;
            max-width: 690px;
        }}
        .pr-section-banner {{
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
            padding-bottom: 0.95rem;
            margin-bottom: 1.3rem;
            border-bottom: 2px solid {THEME['border']};
        }}
        .pr-section-title {{
            font-size: 1.82rem;
            font-weight: 800;
            color: {THEME['text_navy']};
            letter-spacing: -0.028em;
            margin: 0;
        }}
        .pr-section-sub {{
            font-size: 0.98rem;
            color: {THEME['text_body']};
            margin: 0;
        }}

        /* 7. Control Toolbar Surface */
        .st-key-control_toolbar {{
            background: {THEME['bg_panel']};
            border: 1px solid {THEME['border']};
            border-radius: 14px;
            padding: 0.95rem 1.2rem 0.55rem 1.2rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 10px rgba(23, 36, 58, 0.03);
        }}

        /* 8. Optical Image Preview Stages */
        .pr-stage {{
            background: {THEME['bg_panel']};
            border: 1px solid {THEME['border']};
            border-radius: 16px;
            padding: 1.05rem;
            box-shadow: 0 4px 14px rgba(23, 36, 58, 0.045);
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }}
        .pr-stage:hover {{
            transform: translateY(-2px);
            border-color: {THEME['sky']};
            box-shadow: 0 10px 24px rgba(23, 36, 58, 0.08);
        }}
        .pr-stage-featured {{
            background: linear-gradient(180deg, #FFFDFC 0%, #FFFFFF 100%);
            border: 2px solid {THEME['coral']};
            border-radius: 16px;
            padding: 1.05rem;
            box-shadow: 0 8px 26px rgba(229, 107, 93, 0.14);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .pr-stage-featured:hover {{
            transform: translateY(-2px);
            box-shadow: 0 12px 30px rgba(229, 107, 93, 0.20);
        }}
        .pr-stage-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.75rem;
        }}
        .pr-stage-title-wrap {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .pr-step-num {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.72rem;
            font-weight: 700;
            color: {THEME['text_navy']};
            background: {THEME['bg_subtle']};
            padding: 0.16rem 0.45rem;
            border-radius: 6px;
        }}
        .pr-step-num-coral {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.72rem;
            font-weight: 700;
            color: #FFFFFF;
            background: {THEME['coral']};
            padding: 0.16rem 0.45rem;
            border-radius: 6px;
        }}
        .pr-stage-title {{
            font-size: 1.0rem;
            font-weight: 700;
            color: {THEME['text_navy']};
        }}
        .pr-stage-tag {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.76rem;
            font-weight: 600;
            color: {THEME['text_body']};
            background: {THEME['bg_main']};
            border: 1px solid {THEME['border']};
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
        }}
        .pr-stage-tag-coral {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.76rem;
            font-weight: 700;
            color: {THEME['coral_hover']};
            background: {THEME['coral_tint']};
            border: 1px solid {THEME['coral_border']};
            padding: 0.15rem 0.58rem;
            border-radius: 999px;
        }}
        .pr-stage-frame {{
            background: #0D1422;
            border-radius: 11px;
            padding: 0.55rem;
            border: 1px solid #1E2B42;
        }}
        .pr-stage-img {{
            width: 100%;
            aspect-ratio: 1 / 1;
            display: block;
            border-radius: 7px;
        }}
        .pr-stage-foot {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 0.75rem;
            padding-top: 0.6rem;
            border-top: 1px solid {THEME['border']};
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.80rem;
            font-weight: 600;
            color: {THEME['text_navy']};
        }}
        .pr-stage-foot-muted {{
            color: {THEME['text_slate']};
            font-weight: 500;
        }}

        /* 9. Rich Visual Telemetry Strip with Progress Gauges */
        .pr-telemetry-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1.0rem;
            margin-top: 1.2rem;
        }}
        .pr-telemetry-grid-3 {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1.0rem;
            margin-top: 1.2rem;
        }}
        .pr-kpi {{
            background: {THEME['bg_panel']};
            border: 1px solid {THEME['border']};
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 10px rgba(23, 36, 58, 0.035);
            position: relative;
            overflow: hidden;
        }}
        .pr-kpi::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: {THEME['coral']};
        }}
        .pr-kpi-sky::before {{
            background: {THEME['sky']};
        }}
        .pr-kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 0.3rem;
        }}
        .pr-kpi-label {{
            font-size: 0.81rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            color: {THEME['text_body']};
        }}
        .pr-kpi-pill {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.74rem;
            font-weight: 700;
            color: {THEME['coral_hover']};
            background: {THEME['coral_tint']};
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
        }}
        .pr-kpi-pill-sky {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.74rem;
            font-weight: 700;
            color: {THEME['text_navy']};
            background: {THEME['sky_tint']};
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
        }}
        .pr-kpi-val {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 1.72rem;
            font-weight: 800;
            color: {THEME['text_navy']};
            line-height: 1.18;
            margin-bottom: 0.45rem;
        }}
        .pr-gauge-track {{
            width: 100%;
            height: 6px;
            background: {THEME['bg_subtle']};
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.42rem;
        }}
        .pr-gauge-fill-coral {{
            height: 100%;
            background: linear-gradient(90deg, {THEME['sky']} 0%, {THEME['coral']} 100%);
            border-radius: 999px;
        }}
        .pr-kpi-sub {{
            font-size: 0.81rem;
            color: {THEME['text_body']};
            font-weight: 500;
        }}

        @media (max-width: 920px) {{
            .pr-telemetry-grid-4, .pr-telemetry-grid-3 {{
                grid-template-columns: 1fr 1fr;
            }}
            .pr-hero-title {{
                font-size: 1.85rem;
            }}
        }}
        @media (max-width: 580px) {{
            .pr-telemetry-grid-4, .pr-telemetry-grid-3 {{
                grid-template-columns: 1fr;
            }}
        }}

        /* 10. Architecture Flow Diagram */
        .pr-arch-flow {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            padding: 1.05rem 1.25rem;
            background: {THEME['bg_panel']};
            border: 1px solid {THEME['border']};
            border-radius: 14px;
            margin: 0.9rem 0 1.25rem 0;
            box-shadow: 0 2px 8px rgba(23, 36, 58, 0.03);
        }}
        .pr-arch-node {{
            font-family: "JetBrains Mono", "Consolas", monospace;
            font-size: 0.80rem;
            font-weight: 600;
            color: {THEME['text_navy']};
            background: {THEME['bg_main']};
            border: 1px solid {THEME['border_strong']};
            padding: 0.38rem 0.72rem;
            border-radius: 8px;
        }}
        .pr-arch-latent {{
            color: #FFFFFF;
            background: {THEME['text_navy']};
            border-color: {THEME['text_navy']};
            font-weight: 700;
        }}
        .pr-arch-out {{
            color: {THEME['coral_hover']};
            background: {THEME['coral_tint']};
            border-color: {THEME['coral']};
            font-weight: 700;
        }}
        .pr-arch-arrow {{
            color: {THEME['coral']};
            font-weight: 800;
            font-size: 0.95rem;
        }}
        </style>
        """
    )


# ---------------------------------------------------------------------------
# Image & Chart Rendering Helpers (Thread-Safe Figure API)
# ---------------------------------------------------------------------------
def array_to_data_uri(img_2d: np.ndarray, upscale_px: int = 420, mode: str = "grayscale") -> str:
    """Upscale a 28x28 [0, 1] array with nearest-neighbor crisp pixels to a PNG data URI."""
    clipped = np.clip(np.squeeze(img_2d), 0.0, 1.0)
    if mode == "residual":
        norm = np.clip(clipped / 0.5, 0.0, 1.0)
        r = np.interp(norm, [0.0, 0.35, 0.75, 1.0], [15.0, 131.0, 229.0, 255.0]).astype(np.uint8)
        g = np.interp(norm, [0.0, 0.35, 0.75, 1.0], [23.0, 185.0, 107.0, 225.0]).astype(np.uint8)
        b = np.interp(norm, [0.0, 0.35, 0.75, 1.0], [42.0, 213.0, 93.0, 210.0]).astype(np.uint8)
        rgb = np.stack([r, g, b], axis=-1)
        pil_img = Image.fromarray(rgb, mode="RGB")
    else:
        u8 = (clipped * 255.0).round().astype(np.uint8)
        pil_img = Image.fromarray(u8, mode="L")

    upscaled = pil_img.resize((upscale_px, upscale_px), resample=Image.Resampling.NEAREST)
    buf = io.BytesIO()
    upscaled.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_stage_panel(
    step_num: str,
    title: str,
    badge_text: str,
    img_2d: np.ndarray,
    footer_left: str,
    footer_right: str,
    featured: bool = False,
    mode: str = "grayscale",
) -> None:
    """Render an optical studio image preview panel with crisp pixel scaling."""
    uri = array_to_data_uri(img_2d, upscale_px=420, mode=mode)
    stage_cls = "pr-stage-featured" if featured else "pr-stage"
    num_cls = "pr-step-num-coral" if featured else "pr-step-num"
    tag_cls = "pr-stage-tag-coral" if featured else "pr-stage-tag"
    render_html(
        f"""
        <div class="{stage_cls}">
            <div class="pr-stage-head">
                <div class="pr-stage-title-wrap">
                    <span class="{num_cls}">{step_num}</span>
                    <span class="pr-stage-title">{title}</span>
                </div>
                <span class="{tag_cls}">{badge_text}</span>
            </div>
            <div class="pr-stage-frame">
                <img class="pr-stage-img" src="{uri}" alt="{title}" />
            </div>
            <div class="pr-stage-foot">
                <span>{footer_left}</span>
                <span class="pr-stage-foot-muted">{footer_right}</span>
            </div>
        </div>
        """
    )


def render_telemetry_gauges(items: list[dict[str, Any]]) -> None:
    """Render visual KPI displays with progress bars (indentation-safe HTML)."""
    grid_cls = "pr-telemetry-grid-3" if len(items) == 3 else "pr-telemetry-grid-4"
    cards = []
    for item in items:
        pct = max(4.0, min(100.0, float(item.get("pct", 85.0))))
        sky_variant = bool(item.get("sky", False))
        kpi_cls = "pr-kpi pr-kpi-sky" if sky_variant else "pr-kpi"
        pill_cls = "pr-kpi-pill-sky" if sky_variant else "pr-kpi-pill"
        cards.append(
            f"""
            <div class="{kpi_cls}">
                <div class="pr-kpi-top">
                    <span class="pr-kpi-label">{item['label']}</span>
                    <span class="{pill_cls}">{item['pill']}</span>
                </div>
                <div class="pr-kpi-val">{item['value']}</div>
                <div class="pr-gauge-track">
                    <div class="pr-gauge-fill-coral" style="width: {pct:.1f}%;"></div>
                </div>
                <div class="pr-kpi-sub">{item['sub']}</div>
            </div>
            """
        )
    render_html(f'<div class="{grid_cls}">{"".join(cards)}</div>')


def render_section_banner(title: str, subtitle: str) -> None:
    render_html(
        f"""
        <div class="pr-section-banner">
            <h1 class="pr-section-title">{title}</h1>
            <p class="pr-section-sub">{subtitle}</p>
        </div>
        """
    )


def style_studio_altair(chart: alt.Chart, height: int = 300) -> alt.Chart:
    """Apply high-contrast, legible typography and grid styling to Altair charts."""
    return (
        chart.properties(height=height, background=THEME["bg_panel"], padding={"left": 12, "right": 14, "top": 12, "bottom": 10})
        .configure_axis(
            labelColor=THEME["text_body"],
            titleColor=THEME["text_navy"],
            gridColor="#ECEFF4",
            domainColor=THEME["border_strong"],
            tickColor=THEME["border_strong"],
            labelFontSize=11.5,
            titleFontSize=12.5,
            titleFontWeight=700,
            titlePadding=10,
        )
        .configure_legend(
            labelColor=THEME["text_navy"],
            orient="top",
            labelFontSize=12,
            labelFontWeight=600,
            symbolSize=120,
            symbolStrokeWidth=2.5,
            title=None,
            padding=6,
        )
        .configure_title(
            color=THEME["text_navy"],
            fontSize=14.5,
            fontWeight=700,
            anchor="start",
            offset=12,
        )
        .configure_view(stroke=THEME["border"], strokeWidth=1)
    )


def build_strip_figure(
    clean_batch: np.ndarray,
    noisy_batch: np.ndarray,
    rec_batch: np.ndarray,
    col_titles: list[str],
    row_labels: tuple[str, str, str] = ("Original", "Noisy input", "AI reconstructed"),
) -> Figure:
    """Thread-safe object-oriented Matplotlib Figure (never touches global pyplot state)."""
    n = len(clean_batch)
    fig = Figure(figsize=(1.75 * n, 5.15), dpi=160, facecolor=THEME["bg_panel"])
    axes = fig.subplots(3, n)
    if n == 1:
        axes = np.expand_dims(axes, axis=1)

    for i in range(n):
        c_img = np.squeeze(clean_batch[i])
        n_img = np.squeeze(noisy_batch[i])
        r_img = np.squeeze(rec_batch[i])
        m = compute_single_image_metrics(c_img, r_img)

        axes[0, i].imshow(c_img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[0, i].set_title(col_titles[i], fontsize=9.2, fontweight="bold", color=THEME["text_navy"], pad=7)

        axes[1, i].imshow(n_img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")

        axes[2, i].imshow(r_img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[2, i].set_xlabel(
            f"{m['psnr']:.1f}dB · {m['ssim']:.2f}",
            fontsize=8.0,
            color=THEME["coral_hover"],
            fontweight="bold",
            labelpad=6,
        )

        for r in range(3):
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])
            for spine in axes[r, i].spines.values():
                spine.set_edgecolor(THEME["coral"] if r == 2 else THEME["border_strong"])
                spine.set_linewidth(1.5 if r == 2 else 0.9)

    for r, label in enumerate(row_labels):
        axes[r, 0].set_ylabel(label, fontsize=9.0, fontweight="bold", color=THEME["text_navy"])

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders with Explicit Error Resilience
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_test_split() -> tuple[np.ndarray, np.ndarray]:
    return load_test_split()


@st.cache_data(show_spinner=False)
def cached_dataset_summary() -> dict[str, Any]:
    return get_dataset_summary()


@st.cache_resource(show_spinner=False)
def cached_load_model(model_path_str: str, file_mtime: float):
    _ = file_mtime
    return load_autoencoder(Path(model_path_str))


def get_active_model() -> tuple[Any, bool, str | None]:
    """Load the saved Keras model safely, returning (model, is_trained, error_message)."""
    try:
        if DEFAULT_MODEL_PATH.exists():
            mtime = DEFAULT_MODEL_PATH.stat().st_mtime
            return cached_load_model(str(DEFAULT_MODEL_PATH), mtime), True, None
        return None, False, f"Trained model file not found at: {DEFAULT_MODEL_PATH}"
    except Exception as exc:  # pragma: no cover - defensive runtime safeguard
        logger.exception("Failed to load model checkpoint from %s", DEFAULT_MODEL_PATH)
        return None, False, f"Failed to load saved model checkpoint: {exc}"


@st.cache_data(show_spinner=False)
def cached_test_distributions(model_mtime: float, sample_limit: int = 2000) -> pd.DataFrame:
    _ = model_mtime
    model, _, _ = get_active_model()
    x_test_clean, _ = cached_test_split()
    sub_clean = x_test_clean[:sample_limit]
    sub_noisy = add_gaussian_noise(sub_clean, noise_factor=DEFAULT_NOISE_FACTOR, seed=DEFAULT_SEED + 303)
    sub_rec = np.clip(model.predict(sub_noisy, batch_size=256, verbose=0), 0.0, 1.0)

    _, noisy_arr = compute_dataset_metrics(sub_clean, sub_noisy)
    _, rec_arr = compute_dataset_metrics(sub_clean, sub_rec)

    rows = []
    for metric_name in ["mse", "psnr", "ssim"]:
        for val in noisy_arr[metric_name]:
            rows.append({"Stage": "Noisy input", "Metric": metric_name, "Value": float(val)})
        for val in rec_arr[metric_name]:
            rows.append({"Stage": "AI reconstructed", "Metric": metric_name, "Value": float(val)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Atomic Navigation State & Modern Clickable Top Navigation Bar
# ---------------------------------------------------------------------------
def _navigate_to(section_name: str) -> None:
    """Atomic callback updating the active Studio tab without widget-key collisions."""
    if section_name in NAV_ITEMS:
        st.session_state["active_section"] = section_name


def render_top_navbar() -> str:
    """Render modern clickable horizontal top navigation bar with active tab state."""
    if st.session_state.get("active_section") not in NAV_ITEMS:
        st.session_state["active_section"] = "Studio"

    current = str(st.session_state["active_section"])

    with st.container(key="top_navbar"):
        brand_col, nav_col = st.columns([1.25, 2.75], vertical_alignment="center")
        with brand_col:
            render_html(
                f"""
                <div class="pr-brand">
                    <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <rect width="36" height="36" rx="10" fill="{THEME['text_navy']}"/>
                        <rect x="7" y="7" width="6" height="6" rx="1.6" fill="{THEME['sky']}" opacity="0.55"/>
                        <rect x="15" y="7" width="6" height="6" rx="1.6" fill="{THEME['sky']}"/>
                        <rect x="23" y="7" width="6" height="6" rx="1.6" fill="{THEME['coral']}"/>
                        <rect x="7" y="15" width="6" height="6" rx="1.6" fill="{THEME['sky']}"/>
                        <rect x="15" y="15" width="6" height="6" rx="1.6" fill="#FFFFFF"/>
                        <rect x="23" y="15" width="6" height="6" rx="1.6" fill="{THEME['coral']}"/>
                        <rect x="7" y="23" width="6" height="6" rx="1.6" fill="{THEME['sky']}" opacity="0.55"/>
                        <rect x="15" y="23" width="6" height="6" rx="1.6" fill="{THEME['sky']}"/>
                        <rect x="23" y="23" width="6" height="6" rx="1.6" fill="{THEME['coral']}"/>
                    </svg>
                    <div>
                        <div class="pr-brand-name">PixelRestore <span class="pr-brand-accent">AI</span></div>
                        <div class="pr-brand-tag">Intelligent Image Reconstruction Studio</div>
                    </div>
                </div>
                """
            )

        with nav_col:
            with st.container(key="nav_tabs_group"):
                tab_cols = st.columns([0.88, 1.32, 1.05, 1.18, 1.15, 0.82], gap="small")
                for col, item in zip(tab_cols, NAV_ITEMS):
                    is_active = item == current
                    slug = item.lower().replace(" ", "_")
                    with col:
                        st.button(
                            item,
                            key=f"nav_tab_{slug}",
                            type="primary" if is_active else "secondary",
                            width="stretch",
                            on_click=_navigate_to,
                            args=(item,),
                        )

    return str(st.session_state["active_section"])


# ---------------------------------------------------------------------------
# 1. Studio Landing Page
# ---------------------------------------------------------------------------
def render_studio_landing(model, is_trained: bool) -> None:
    render_html(
        """
        <div class="pr-hero-shell">
            <div class="pr-eyebrow">Neural Denoising Engine · Real-Time Inference</div>
            <h1 class="pr-hero-title">Precision Image Reconstruction, <span class="pr-brand-accent">Engineered for Clarity.</span></h1>
            <p class="pr-hero-desc">
                PixelRestore AI eliminates heavy Gaussian sensor corruption while preserving crisp stroke geometry,
                structural contrast, and clean tonal boundaries across unseen grayscale imagery.
            </p>
        </div>
        """
    )

    bar_left, bar_mid, bar_right = st.columns([1.25, 1.15, 2.2], vertical_alignment="center")
    with bar_left:
        st.button(
            "Launch Reconstruction Studio →",
            key="hero_open_reconstruction",
            type="primary",
            width="stretch",
            on_click=_navigate_to,
            args=("Reconstruction",),
        )
    with bar_mid:
        demo_digit = st.selectbox(
            "Showcase Specimen",
            options=[8, 3, 2, 0, 7, 5, 6, 9, 4, 1],
            format_func=lambda d: f"Showcase Digit {d} (σ = 0.40)",
            key="studio_demo_digit",
            label_visibility="collapsed",
        )
    with bar_right:
        st.caption("Live inference on held-out test specimens — switch digits or open the full workspace to vary noise.")

    x_test_clean, y_test = cached_test_split()
    sample_idx = int(np.where(y_test == int(demo_digit))[0][0])
    clean_img = x_test_clean[sample_idx : sample_idx + 1]
    noisy_img = add_gaussian_noise(clean_img, noise_factor=0.40, seed=DEFAULT_SEED + sample_idx)
    rec_img = np.clip(model.predict(noisy_img, verbose=0), 0.0, 1.0) if is_trained else noisy_img

    c2d, n2d, r2d = np.squeeze(clean_img), np.squeeze(noisy_img), np.squeeze(rec_img)
    noisy_m = compute_single_image_metrics(c2d, n2d)
    rec_m = compute_single_image_metrics(c2d, r2d)

    vp1, vp2, vp3 = st.columns(3, gap="medium")
    with vp1:
        render_stage_panel(
            step_num="01",
            title="Original",
            badge_text=f"28×28 · Test #{sample_idx}",
            img_2d=c2d,
            footer_left="Ground-Truth Reference",
            footer_right="SSIM 1.000",
        )
    with vp2:
        render_stage_panel(
            step_num="02",
            title="Noisy input",
            badge_text="Gaussian σ = 0.40",
            img_2d=n2d,
            footer_left=f"PSNR {noisy_m['psnr']:.2f} dB",
            footer_right=f"SSIM {noisy_m['ssim']:.3f}",
        )
    with vp3:
        render_stage_panel(
            step_num="03",
            title="AI reconstructed",
            badge_text=f"+{rec_m['psnr'] - noisy_m['psnr']:.2f} dB Restored",
            img_2d=r2d,
            footer_left=f"PSNR {rec_m['psnr']:.2f} dB",
            footer_right=f"SSIM {rec_m['ssim']:.3f}",
            featured=True,
        )

    eval_path = RESULTS_DIR / "test_evaluation_metrics.json"
    if eval_path.exists():
        ev = load_json(eval_path)
        rec = ev["reconstructed"]
        imp = ev["improvement"]
        render_telemetry_gauges(
            [
                {
                    "label": "Noise Error Reduction",
                    "pill": "MSE ↓",
                    "value": f"{imp['mse_reduction_pct']:.1f}%",
                    "pct": imp["mse_reduction_pct"],
                    "sub": f"{ev['noisy_baseline']['mse']:.4f} → {rec['mse']:.5f} MSE",
                },
                {
                    "label": "Average Test PSNR",
                    "pill": f"+{imp['psnr_gain_db']:.2f} dB",
                    "value": f"{rec['psnr']:.2f} dB",
                    "pct": min(100.0, (rec["psnr"] / 28.0) * 100.0),
                    "sub": f"Baseline noisy input: {ev['noisy_baseline']['psnr']:.2f} dB",
                },
                {
                    "label": "Structural Similarity",
                    "pill": f"+{imp['ssim_gain']:.4f}",
                    "value": f"{rec['ssim']:.4f}",
                    "pct": rec["ssim"] * 100.0,
                    "sub": f"Baseline noisy SSIM: {ev['noisy_baseline']['ssim']:.4f}",
                },
                {
                    "label": "Unseen Benchmark",
                    "pill": "100% Held-Out",
                    "value": f"{ev['num_test_images']:,}",
                    "pct": 100.0,
                    "sub": "Verified test-set images evaluated",
                    "sky": True,
                },
            ]
        )


# ---------------------------------------------------------------------------
# 2. Reconstruction Workspace
# ---------------------------------------------------------------------------
def render_reconstruction_workspace(model, is_trained: bool) -> None:
    render_section_banner(
        "Reconstruction Workspace",
        "Inspect synchronized original, corrupted, and AI-reconstructed images with real-time MSE, PSNR, and SSIM telemetry.",
    )

    x_test_clean, y_test = cached_test_split()

    with st.container(key="control_toolbar"):
        c1, c2, c3, c4, c5 = st.columns([1.25, 1.35, 2.05, 1.2, 1.05], vertical_alignment="bottom")
        with c1:
            digit_choice = st.selectbox(
                "Digit Class Filter",
                options=["All"] + list(range(10)),
                format_func=lambda x: "All Digits (0–9)" if x == "All" else f"Digit {x}",
                key="recon_digit_filter",
            )

        digit_filter = None if digit_choice == "All" else int(digit_choice)
        valid_indices = (
            np.arange(len(y_test))
            if digit_filter is None
            else np.flatnonzero(y_test == digit_filter)
        )
        max_index = len(y_test) - 1
        requested_index = int(np.clip(st.session_state.get("recon_img_index", 0), 0, max_index))
        resolved_index = resolve_test_index(requested_index, y_test, digit_filter)
        if resolved_index != requested_index:
            st.session_state["recon_img_index"] = resolved_index
            st.info(f"Image index adjusted to {resolved_index} to match Digit {digit_filter}.")

        def _pick_random_sample(indices: np.ndarray) -> None:
            st.session_state["recon_img_index"] = int(np.random.choice(indices))

        with c4:
            st.button(
                "Random Sample",
                key="recon_random_btn",
                type="primary",
                width="stretch",
                on_click=_pick_random_sample,
                args=(valid_indices,),
            )

        with c2:
            chosen_pos = st.number_input(
                f"Image Index (test set 0–{max_index})",
                min_value=0,
                max_value=max_index,
                step=1,
                key="recon_img_index",
            )

        with c3:
            sigma = st.slider(
                "Gaussian Noise Intensity (σ)",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_NOISE_FACTOR),
                step=0.05,
                key="recon_sigma_slider",
            )

        with c5:
            show_residual = st.toggle("Residual Map", value=False, key="recon_residual_toggle")

    global_test_idx = int(chosen_pos)
    clean_img = x_test_clean[global_test_idx : global_test_idx + 1]
    digit_label = int(y_test[global_test_idx])

    noisy_img = add_gaussian_noise(clean_img, noise_factor=sigma, seed=DEFAULT_SEED + global_test_idx)
    rec_img = np.clip(model.predict(noisy_img, verbose=0), 0.0, 1.0) if is_trained else noisy_img

    c2d, n2d, r2d = np.squeeze(clean_img), np.squeeze(noisy_img), np.squeeze(rec_img)
    noisy_m = compute_single_image_metrics(c2d, n2d)
    rec_m = compute_single_image_metrics(c2d, r2d)

    p1, p2, p3 = st.columns(3, gap="medium")
    with p1:
        render_stage_panel(
            step_num="01",
            title="Original",
            badge_text=f"Digit {digit_label} · #{global_test_idx}",
            img_2d=c2d,
            footer_left="MSE 0.00000",
            footer_right="SSIM 1.0000",
        )
    with p2:
        render_stage_panel(
            step_num="02",
            title="Noisy input",
            badge_text=f"σ = {sigma:.2f}",
            img_2d=n2d,
            footer_left=f"MSE {noisy_m['mse']:.5f}",
            footer_right=f"PSNR {noisy_m['psnr']:.2f} dB",
        )
    with p3:
        render_stage_panel(
            step_num="03",
            title="AI reconstructed",
            badge_text=f"SSIM {rec_m['ssim']:.4f}",
            img_2d=r2d,
            footer_left=f"MSE {rec_m['mse']:.5f}",
            footer_right=f"PSNR {rec_m['psnr']:.2f} dB",
            featured=True,
        )

    mse_red_pct = (
        100.0 * (noisy_m["mse"] - rec_m["mse"]) / noisy_m["mse"]
        if noisy_m["mse"] > 0.0
        else 0.0
    )
    render_telemetry_gauges(
        [
            {
                "label": "Mean Squared Error (MSE)",
                "pill": f"{rec_m['mse'] - noisy_m['mse']:+.5f}",
                "value": f"{rec_m['mse']:.6f}",
                "pct": max(5.0, min(100.0, mse_red_pct)),
                "sub": f"Noisy input MSE: {noisy_m['mse']:.6f}",
            },
            {
                "label": "Peak Signal-to-Noise Ratio",
                "pill": f"{rec_m['psnr'] - noisy_m['psnr']:+.2f} dB",
                "value": f"{rec_m['psnr']:.2f} dB",
                "pct": min(100.0, (rec_m["psnr"] / 30.0) * 100.0),
                "sub": f"Noisy input PSNR: {noisy_m['psnr']:.2f} dB",
            },
            {
                "label": "Structural Similarity (SSIM)",
                "pill": f"{rec_m['ssim'] - noisy_m['ssim']:+.4f}",
                "value": f"{rec_m['ssim']:.4f}",
                "pct": rec_m["ssim"] * 100.0,
                "sub": f"Noisy input SSIM: {noisy_m['ssim']:.4f}",
            },
        ]
    )

    if show_residual:
        st.write("")
        err_2d = np.abs(c2d - r2d)
        rc1, rc2 = st.columns([1.0, 2.0], gap="medium")
        with rc1:
            render_stage_panel(
                step_num="Δ",
                title="Pixel Residual |Original − Reconstructed|",
                badge_text=f"Max |Δ| {err_2d.max():.3f}",
                img_2d=err_2d,
                footer_left=f"Mean |Δ| {err_2d.mean():.4f}",
                footer_right="Sky → Coral Scale",
                mode="residual",
            )
        with rc2:
            comp_df = pd.DataFrame(
                [
                    {
                        "Stage": "Noisy input",
                        "MSE (↓)": round(noisy_m["mse"], 6),
                        "PSNR dB (↑)": round(noisy_m["psnr"], 2),
                        "SSIM (↑)": round(noisy_m["ssim"], 4),
                    },
                    {
                        "Stage": "AI reconstructed",
                        "MSE (↓)": round(rec_m["mse"], 6),
                        "PSNR dB (↑)": round(rec_m["psnr"], 2),
                        "SSIM (↑)": round(rec_m["ssim"], 4),
                    },
                ]
            )
            st.markdown("#### Specimen Fidelity Table")
            st.dataframe(comp_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 3. Model Lab
# ---------------------------------------------------------------------------
def render_model_lab(model, is_trained: bool) -> None:
    render_section_banner(
        "Model Lab",
        "Convolutional denoising autoencoder architecture, training configuration, recorded loss trajectories, and interactive training.",
    )

    size_mb = DEFAULT_MODEL_PATH.stat().st_size / (1024 * 1024) if DEFAULT_MODEL_PATH.exists() else 0.0
    if DEFAULT_HISTORY_PATH.exists():
        hd = load_json(DEFAULT_HISTORY_PATH)
        render_telemetry_gauges(
            [
                {
                    "label": "Engine Checkpoint",
                    "pill": f"{size_mb:.2f} MB",
                    "value": "Verified" if is_trained else "Untrained",
                    "pct": 100.0 if is_trained else 15.0,
                    "sub": "models/denoising_autoencoder.keras",
                    "sky": True,
                },
                {
                    "label": "Network Parameters",
                    "pill": f"{len(model.layers)} Layers",
                    "value": f"{model.count_params():,}",
                    "pct": 88.0,
                    "sub": "28×28×1 → 7×7×64 → 28×28×1",
                    "sky": True,
                },
                {
                    "label": "Training Configuration",
                    "pill": f"Batch {hd['batch_size']}",
                    "value": f"{hd['epochs_completed']} Epochs",
                    "pct": 100.0,
                    "sub": f"Adam lr={hd['learning_rate']} · σ_train={hd['noise_factor']:.2f}",
                },
                {
                    "label": "Best Validation MSE",
                    "pill": "Converged",
                    "value": f"{hd['best_val_loss']:.6f}",
                    "pct": 94.0,
                    "sub": f"Final Train MSE: {hd['final_train_loss']:.6f}",
                },
            ]
        )

    render_html(
        """
        <div class="pr-arch-flow">
            <span class="pr-arch-node">Input 28×28×1</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node">Conv2D(32) + BN + LeakyReLU + Pool 14×14×32</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node">Conv2D(64) + BN + LeakyReLU + Pool 7×7×64</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node pr-arch-latent">Conv2D(64) + BN + LeakyReLU 7×7×64</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node">ConvTranspose(64) + BN + LeakyReLU 14×14×64</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node">ConvTranspose(32) + BN + LeakyReLU 28×28×32</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node">Conv2D(32) + BN + LeakyReLU 28×28×32</span>
            <span class="pr-arch-arrow">→</span>
            <span class="pr-arch-node pr-arch-out">Conv2D(1, Sigmoid) 28×28×1</span>
        </div>
        """
    )

    if DEFAULT_HISTORY_PATH.exists():
        hd = load_json(DEFAULT_HISTORY_PATH)
        h = hd["history"]
        ep = list(range(1, len(h["loss"]) + 1))

        mse_df = pd.DataFrame(
            {
                "Epoch": ep + ep,
                "Split": ["Training"] * len(ep) + ["Validation"] * len(ep),
                "MSE": h["loss"] + h["val_loss"],
            }
        )
        mae_df = pd.DataFrame(
            {
                "Epoch": ep + ep,
                "Split": ["Training"] * len(ep) + ["Validation"] * len(ep),
                "MAE": h["mae"] + h["val_mae"],
            }
        )

        lc1, lc2 = st.columns(2, gap="medium")
        with lc1:
            c_mse = (
                alt.Chart(mse_df, title="MSE Reconstruction Loss Across Epochs")
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.8)
                .encode(
                    x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("MSE:Q", title="Mean Squared Error (MSE)"),
                    color=alt.Color(
                        "Split:N",
                        scale=alt.Scale(domain=["Training", "Validation"], range=[THEME["text_navy"], THEME["coral"]]),
                    ),
                    tooltip=["Epoch:Q", "Split:N", alt.Tooltip("MSE:Q", format=".6f")],
                )
            )
            st.altair_chart(style_studio_altair(c_mse, height=295), width="stretch")

        with lc2:
            c_mae = (
                alt.Chart(mae_df, title="Mean Absolute Error (MAE) Across Epochs")
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.8)
                .encode(
                    x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("MAE:Q", title="Mean Absolute Error (MAE)"),
                    color=alt.Color(
                        "Split:N",
                        scale=alt.Scale(domain=["Training", "Validation"], range=[THEME["sky_deep"], THEME["coral"]]),
                    ),
                    tooltip=["Epoch:Q", "Split:N", alt.Tooltip("MAE:Q", format=".6f")],
                )
            )
            st.altair_chart(style_studio_altair(c_mae, height=295), width="stretch")

        with st.expander("Inspect Network Layer Architecture & Epoch History Tables", expanded=False):
            t1, t2 = st.tabs(["Network Architecture Layers", "Epoch-by-Epoch Loss Log"])
            with t1:
                st.dataframe(pd.DataFrame(get_architecture_table(model)), width="stretch", hide_index=True)
            with t2:
                hist_table = pd.DataFrame(
                    {
                        "Epoch": ep,
                        "Train MSE": [round(v, 6) for v in h["loss"]],
                        "Validation MSE": [round(v, 6) for v in h["val_loss"]],
                        "Train MAE": [round(v, 6) for v in h["mae"]],
                        "Validation MAE": [round(v, 6) for v in h["val_mae"]],
                    }
                )
                st.dataframe(hist_table, width="stretch", hide_index=True)
    else:
        st.info("Training history is unavailable; loss curves and epoch tables have not been evaluated.")

    st.divider()
    st.subheader("Train Custom Model Checkpoint")
    tc1, tc2, tc3 = st.columns(3, gap="medium")
    with tc1:
        epochs = st.number_input("Epochs", min_value=1, max_value=50, value=8, step=1, key="lab_epochs")
        batch_size = st.selectbox("Batch Size", options=[64, 128, 256], index=1, key="lab_batch")
    with tc2:
        learning_rate = st.select_slider("Learning Rate", options=[1e-4, 5e-4, 1e-3, 2e-3], value=1e-3, key="lab_lr")
        noise_factor = st.slider("Training Noise (σ)", min_value=0.1, max_value=0.8, value=0.4, step=0.05, key="lab_sigma")
    with tc3:
        train_subset = st.selectbox("Training Samples", options=[54000, 27000, 10000], index=1, key="lab_subset")
        overwrite_default = st.checkbox("Update primary active model checkpoint", value=False, key="lab_overwrite")

    if st.button("Start Model Training", key="lab_start_train_btn", type="primary"):
        try:
            progress_bar = st.progress(0.0, text="Initializing training pipeline...")
            status_box = st.empty()
            live_chart_box = st.empty()
            epoch_rows: list[dict[str, float]] = []

            def on_epoch_end(ep_idx: int, total_ep: int, logs: dict[str, float]) -> None:
                pct = min(1.0, ep_idx / max(total_ep, 1))
                progress_bar.progress(
                    pct,
                    text=f"Epoch {ep_idx}/{total_ep} · Train MSE {logs.get('loss', 0.0):.5f} · Val MSE {logs.get('val_loss', 0.0):.5f}",
                )
                epoch_rows.append(
                    {
                        "Epoch": ep_idx,
                        "Train MSE": logs.get("loss", 0.0),
                        "Validation MSE": logs.get("val_loss", 0.0),
                    }
                )
                live_chart_box.line_chart(pd.DataFrame(epoch_rows).set_index("Epoch"))

            save_path = DEFAULT_MODEL_PATH if overwrite_default else (MODELS_DIR / "custom_trained_autoencoder.keras")
            hist_path = DEFAULT_HISTORY_PATH if overwrite_default else (MODELS_DIR / "custom_training_history.json")
            plot_path = DEFAULT_LOSS_PLOT_PATH if overwrite_default else (RESULTS_DIR / "custom_training_loss_curve.png")

            record = train_denoising_autoencoder(
                epochs=int(epochs),
                batch_size=int(batch_size),
                learning_rate=float(learning_rate),
                noise_factor=float(noise_factor),
                seed=DEFAULT_SEED,
                max_train_samples=int(train_subset),
                model_save_path=save_path,
                history_save_path=hist_path,
                loss_plot_path=plot_path,
                progress_fn=on_epoch_end,
                verbose=0,
            )
            cached_load_model.clear()
            status_box.success(
                f"Completed in {record['training_time_seconds']:.1f}s · Best Validation MSE: {record['best_val_loss']:.6f} · Saved to `{save_path.name}`."
            )
        except Exception as exc:
            logger.exception("Model training failed")
            st.error(f"Model training encountered an error: {exc}")


# ---------------------------------------------------------------------------
# 4. Performance
# ---------------------------------------------------------------------------
def render_performance(model, is_trained: bool) -> None:
    render_section_banner(
        "Performance",
        "Verified reconstruction metrics, per-digit class fidelity, and distributional behavior across 10,000 unseen test images.",
    )

    eval_path = RESULTS_DIR / "test_evaluation_metrics.json"
    digit_csv = RESULTS_DIR / "per_digit_metrics.csv"

    if eval_path.exists():
        ev = load_json(eval_path)
        rec = ev["reconstructed"]
        base = ev["noisy_baseline"]
        imp = ev["improvement"]

        render_telemetry_gauges(
            [
                {
                    "label": "Unseen Test MSE",
                    "pill": f"−{imp['mse_reduction_pct']:.2f}%",
                    "value": f"{rec['mse']:.6f}",
                    "pct": imp["mse_reduction_pct"],
                    "sub": f"Noisy baseline: {base['mse']:.6f}",
                },
                {
                    "label": "Unseen Test PSNR",
                    "pill": f"+{imp['psnr_gain_db']:.2f} dB",
                    "value": f"{rec['psnr']:.2f} dB",
                    "pct": min(100.0, (rec["psnr"] / 28.0) * 100.0),
                    "sub": f"Noisy baseline: {base['psnr']:.2f} dB",
                },
                {
                    "label": "Unseen Test SSIM",
                    "pill": f"+{imp['ssim_gain']:.4f}",
                    "value": f"{rec['ssim']:.4f}",
                    "pct": rec["ssim"] * 100.0,
                    "sub": f"Noisy baseline: {base['ssim']:.4f}",
                },
                {
                    "label": "Test Partition",
                    "pill": f"σ = {ev['noise_factor']:.2f}",
                    "value": f"{ev['num_test_images']:,}",
                    "pct": 100.0,
                    "sub": "Zero overlap with training/validation",
                    "sky": True,
                },
            ]
        )

        st.write("")
        summary_df = pd.DataFrame(
            [
                {
                    "Evaluation Stage": "Noisy input",
                    "MSE (Mean ± Std)": f"{base['mse']:.6f} ± {base['mse_std']:.6f}",
                    "PSNR (Mean ± Std)": f"{base['psnr']:.2f} ± {base['psnr_std']:.2f} dB",
                    "SSIM (Mean ± Std)": f"{base['ssim']:.4f} ± {base['ssim_std']:.4f}",
                },
                {
                    "Evaluation Stage": "AI reconstructed",
                    "MSE (Mean ± Std)": f"{rec['mse']:.6f} ± {rec['mse_std']:.6f}",
                    "PSNR (Mean ± Std)": f"{rec['psnr']:.2f} ± {rec['psnr_std']:.2f} dB",
                    "SSIM (Mean ± Std)": f"{rec['ssim']:.4f} ± {rec['ssim_std']:.4f}",
                },
            ]
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)
    else:
        st.info("Full test-set evaluation results are unavailable. Run `python -m src.evaluate` to generate them.")

    if digit_csv.exists():
        st.subheader("Per-Digit Reconstruction Analysis (Digits 0–9)")
        ddf = pd.read_csv(digit_csv)

        psnr_long = pd.DataFrame(
            {
                "Digit": ddf["digit"].astype(str).tolist() * 2,
                "Stage": ["Noisy input"] * len(ddf) + ["AI reconstructed"] * len(ddf),
                "PSNR": ddf["noisy_psnr"].tolist() + ddf["reconstructed_psnr"].tolist(),
            }
        )
        ssim_long = pd.DataFrame(
            {
                "Digit": ddf["digit"].astype(str).tolist() * 2,
                "Stage": ["Noisy input"] * len(ddf) + ["AI reconstructed"] * len(ddf),
                "SSIM": ddf["noisy_ssim"].tolist() + ddf["reconstructed_ssim"].tolist(),
            }
        )

        dc1, dc2 = st.columns(2, gap="medium")
        with dc1:
            pc = (
                alt.Chart(psnr_long, title="Mean PSNR (dB) by Digit Class")
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Digit:N", title="Digit Class", axis=alt.Axis(labelAngle=0)),
                    xOffset="Stage:N",
                    y=alt.Y("PSNR:Q", title="PSNR (dB)"),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(domain=["Noisy input", "AI reconstructed"], range=[THEME["sky"], THEME["coral"]]),
                    ),
                    tooltip=["Digit:N", "Stage:N", alt.Tooltip("PSNR:Q", format=".2f")],
                )
            )
            st.altair_chart(style_studio_altair(pc, height=295), width="stretch")

        with dc2:
            sc = (
                alt.Chart(ssim_long, title="Mean SSIM by Digit Class")
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Digit:N", title="Digit Class", axis=alt.Axis(labelAngle=0)),
                    xOffset="Stage:N",
                    y=alt.Y("SSIM:Q", title="SSIM", scale=alt.Scale(domain=[0, 1.0])),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(domain=["Noisy input", "AI reconstructed"], range=[THEME["sky"], THEME["coral"]]),
                    ),
                    tooltip=["Digit:N", "Stage:N", alt.Tooltip("SSIM:Q", format=".4f")],
                )
            )
            st.altair_chart(style_studio_altair(sc, height=295), width="stretch")

        with st.expander("View Per-Digit Numerical Table"):
            st.dataframe(ddf.round(5), width="stretch", hide_index=True)
    else:
        st.info("Per-digit evaluation results are unavailable.")

    if is_trained and DEFAULT_MODEL_PATH.exists():
        st.subheader("Test-Set Metric Distributions")
        total_test_images = len(cached_test_split()[0])
        distribution_sample_size = min(2000, total_test_images)
        dist_df = cached_test_distributions(
            DEFAULT_MODEL_PATH.stat().st_mtime,
            sample_limit=distribution_sample_size,
        )
        st.caption(
            f"Distributions use the first {distribution_sample_size:,} of {total_test_images:,} held-out test images; "
            "the aggregate benchmark above uses all recorded evaluation images."
        )
        hc1, hc2, hc3 = st.columns(3, gap="medium")
        for col_obj, key, title_txt, xlabel in [
            (hc1, "mse", "MSE Distribution (↓)", "MSE"),
            (hc2, "psnr", "PSNR Distribution (↑)", "PSNR (dB)"),
            (hc3, "ssim", "SSIM Distribution (↑)", "SSIM"),
        ]:
            sub = dist_df[dist_df["Metric"] == key]
            hist_c = (
                alt.Chart(sub, title=title_txt)
                .mark_bar(opacity=0.82)
                .encode(
                    x=alt.X("Value:Q", bin=alt.Bin(maxbins=36), title=xlabel),
                    y=alt.Y("count():Q", stack=None, title="Images"),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(domain=["Noisy input", "AI reconstructed"], range=[THEME["sky"], THEME["coral"]]),
                    ),
                    tooltip=["Stage:N", "count():Q"],
                )
            )
            with col_obj:
                st.altair_chart(style_studio_altair(hist_c, height=265), width="stretch")

        st.subheader("Multi-Sample Reconstruction Showcase")
        gc1, gc2 = st.columns([1.4, 2.0], gap="medium")
        with gc1:
            mode = st.selectbox(
                "Sample Selection",
                options=["Digits 0–9 Showcase", "Sequential Test Batch"],
                key="perf_sample_mode",
            )
        with gc2:
            strip_sigma = st.slider(
                "Batch Noise Intensity (σ)",
                min_value=0.1,
                max_value=0.9,
                value=0.4,
                step=0.05,
                key="perf_strip_sigma",
            )

        x_test_clean, y_test = cached_test_split()
        if mode == "Digits 0–9 Showcase":
            idxs = [int(np.where(y_test == d)[0][0]) for d in range(10)]
        else:
            idxs = list(range(10))

        sub_c = x_test_clean[idxs]
        sub_n = add_gaussian_noise(sub_c, noise_factor=strip_sigma, seed=DEFAULT_SEED + 50)
        sub_r = np.clip(model.predict(sub_n, verbose=0), 0.0, 1.0)
        titles = [f"Digit {y_test[i]}" for i in idxs]

        strip_fig = build_strip_figure(sub_c, sub_n, sub_r, titles)
        st.pyplot(strip_fig, width="stretch")


# ---------------------------------------------------------------------------
# 5. Experiments
# ---------------------------------------------------------------------------
def render_experiments(model, is_trained: bool) -> None:
    render_section_banner(
        "Experiments",
        "Controlled evaluation across Gaussian noise intensities (σ = 0.10 to 0.80) and cross-noise training generalization.",
    )

    sweep_csv = RESULTS_DIR / "noise_level_metrics.csv"
    regime_csv = RESULTS_DIR / "training_intensity_comparison.csv"
    summary_path = RESULTS_DIR / "experiments_summary.json"
    summary = load_json(summary_path) if summary_path.exists() else {}

    if sweep_csv.exists():
        sweep_df = pd.read_csv(sweep_csv)
        st.subheader("Noise-Intensity Sweep (σ = 0.10 – 0.80)")
        sweep_count = summary.get("num_test_images_sweep")
        if sweep_count is not None:
            st.caption(f"Each saved sweep point was evaluated on {int(sweep_count):,} held-out test images.")
        else:
            st.caption("The saved sweep does not record its test-image count.")

        nc1, nc2, nc3 = st.columns(3, gap="medium")
        for col_obj, n_col, r_col, c_title, y_label in [
            (nc1, "noisy_mse", "reconstructed_mse", "MSE vs Noise Intensity (↓)", "MSE"),
            (nc2, "noisy_psnr", "reconstructed_psnr", "PSNR (dB) vs Noise Intensity (↑)", "PSNR (dB)"),
            (nc3, "noisy_ssim", "reconstructed_ssim", "SSIM vs Noise Intensity (↑)", "SSIM"),
        ]:
            ldf = pd.DataFrame(
                {
                    "Noise σ": sweep_df["noise_factor"].tolist() * 2,
                    "Stage": ["Noisy input"] * len(sweep_df) + ["AI reconstructed"] * len(sweep_df),
                    "Value": sweep_df[n_col].tolist() + sweep_df[r_col].tolist(),
                }
            )
            lc = (
                alt.Chart(ldf, title=c_title)
                .mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2.8)
                .encode(
                    x=alt.X("Noise σ:Q", title="Noise Intensity (σ)"),
                    y=alt.Y("Value:Q", title=y_label),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(domain=["Noisy input", "AI reconstructed"], range=[THEME["slate_chart"], THEME["coral"]]),
                    ),
                    strokeDash=alt.StrokeDash(
                        "Stage:N",
                        scale=alt.Scale(domain=["Noisy input", "AI reconstructed"], range=[[5, 4], [1, 0]]),
                    ),
                    tooltip=["Noise σ:Q", "Stage:N", alt.Tooltip("Value:Q", format=".4f")],
                )
            )
            with col_obj:
                st.altair_chart(style_studio_altair(lc, height=285), width="stretch")

        if is_trained:
            x_test_clean, y_test = cached_test_split()
            exp_digit = st.selectbox(
                "Inspect Digit Progression Across Noise Levels",
                options=list(range(10)),
                index=3,
                key="exp_digit_selector",
            )
            d_idx = int(np.where(y_test == int(exp_digit))[0][0])
            sigmas = sweep_df["noise_factor"].tolist()

            c_list = np.repeat(x_test_clean[d_idx : d_idx + 1], len(sigmas), axis=0)
            n_list = np.concatenate(
                [add_gaussian_noise(x_test_clean[d_idx : d_idx + 1], s, seed=DEFAULT_SEED + int(s * 1000)) for s in sigmas],
                axis=0,
            )
            r_list = np.clip(model.predict(n_list, verbose=0), 0.0, 1.0)
            prog_fig = build_strip_figure(c_list, n_list, r_list, [f"σ = {s:.2f}" for s in sigmas])
            st.pyplot(prog_fig, width="stretch")

        st.dataframe(sweep_df.round(5), width="stretch", hide_index=True)
    else:
        st.info("Noise-intensity sweep results are unavailable. Run `python -m experiments.run_experiments` to generate them.")

    if regime_csv.exists():
        st.divider()
        st.subheader("Cross-Noise Generalization (σ_train ∈ {0.20, 0.40, 0.60})")
        regime_count = summary.get("num_test_images_regime")
        if regime_count is not None:
            st.caption(f"Each training/test-noise combination was evaluated on {int(regime_count):,} held-out test images.")
        else:
            st.caption("The saved cross-noise results do not record their test-image count.")
        reg_df = pd.read_csv(regime_csv)

        label_map = {
            0.2: "Model σ_train = 0.20",
            0.4: "Model σ_train = 0.40",
            0.6: "Model σ_train = 0.60",
        }
        rows = []
        for _, r in reg_df.iterrows():
            rows.append(
                {
                    "Test Noise σ": float(r["test_noise_factor"]),
                    "Configuration": label_map.get(round(float(r["train_noise_factor"]), 1), str(r["train_noise_factor"])),
                    "PSNR": float(r["reconstructed_psnr"]),
                    "SSIM": float(r["reconstructed_ssim"]),
                }
            )
        for _, r in reg_df[np.isclose(reg_df["train_noise_factor"], 0.4)].iterrows():
            rows.append(
                {
                    "Test Noise σ": float(r["test_noise_factor"]),
                    "Configuration": "Noisy input",
                    "PSNR": float(r["noisy_psnr"]),
                    "SSIM": float(r["noisy_ssim"]),
                }
            )
        plot_df = pd.DataFrame(rows)

        dom = ["Model σ_train = 0.20", "Model σ_train = 0.40", "Model σ_train = 0.60", "Noisy input"]
        rng = [THEME["sky_deep"], THEME["coral"], THEME["text_navy"], THEME["slate_chart"]]

        rc1, rc2 = st.columns(2, gap="medium")
        with rc1:
            cp = (
                alt.Chart(plot_df, title="Cross-Regime PSNR (dB)")
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.8)
                .encode(
                    x=alt.X("Test Noise σ:Q", title="Test Noise Intensity (σ_test)"),
                    y=alt.Y("PSNR:Q", title="PSNR (dB)"),
                    color=alt.Color("Configuration:N", scale=alt.Scale(domain=dom, range=rng)),
                    tooltip=["Configuration:N", "Test Noise σ:Q", alt.Tooltip("PSNR:Q", format=".2f")],
                )
            )
            st.altair_chart(style_studio_altair(cp, height=305), width="stretch")

        with rc2:
            cs = (
                alt.Chart(plot_df, title="Cross-Regime SSIM")
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.8)
                .encode(
                    x=alt.X("Test Noise σ:Q", title="Test Noise Intensity (σ_test)"),
                    y=alt.Y("SSIM:Q", title="SSIM", scale=alt.Scale(domain=[0.15, 1.0])),
                    color=alt.Color("Configuration:N", scale=alt.Scale(domain=dom, range=rng)),
                    tooltip=["Configuration:N", "Test Noise σ:Q", alt.Tooltip("SSIM:Q", format=".4f")],
                )
            )
            st.altair_chart(style_studio_altair(cs, height=305), width="stretch")

        st.caption("Cross-noise chart values are derived from the saved evaluation rows shown below.")
        with st.expander("View Cross-Noise Generalization Data Table"):
            st.dataframe(reg_df.round(5), width="stretch", hide_index=True)
    else:
        st.info("Cross-noise comparison results are unavailable.")


# ---------------------------------------------------------------------------
# 6. About
# ---------------------------------------------------------------------------
def render_about(model) -> None:
    render_section_banner(
        "About PixelRestore AI",
        "Architecture, signal restoration methodology, and system health diagnostics.",
    )

    ds = cached_dataset_summary()
    col_a, col_b = st.columns([1.35, 1.0], gap="large")
    with col_a:
        st.markdown(
            """
            #### Product Overview
            **PixelRestore AI** is an intelligent image reconstruction studio powered by a from-scratch
            **Convolutional Denoising Autoencoder (CDAE)** trained on the official MNIST handwritten digit dataset.
            Given grayscale inputs degraded by additive Gaussian noise, the model suppresses stochastic corruption
            while preserving underlying stroke geometry and contrast.

            #### Restoration Pipeline
            1. **Intensity Normalization:** Grayscale `28 × 28` inputs are scaled to `float32` values in `[0, 1]`.
            2. **Noise Modeling:** Controlled zero-mean Gaussian corruption `x̃ = clip(x + σ·ε, 0, 1)` simulates sensor and channel degradation across intensities `σ`.
            3. **Latent Feature Encoding:** Two strided pooling blocks with `Conv2D`, `BatchNormalization`, and `LeakyReLU` project noisy inputs into a `7 × 7 × 64` latent representation.
            4. **Signal Reconstruction:** Transpose-convolutional upsampling and a final `Sigmoid` layer reconstruct clean pixel intensities optimized via Mean Squared Error (MSE), evaluated quantitatively using **MSE**, **PSNR**, and **SSIM**.

            #### Operating Boundaries
            - Pixel-wise MSE optimization estimates the conditional mean, producing subtle edge softening along high-contrast boundaries.
            - Under extreme noise clipping (`σ ≥ 0.70`), fine strokes erased in the input observation introduce natural structural ambiguity.
            """
        )

    with col_b:
        st.markdown("#### System Integrity Status")
        checks_df = pd.DataFrame(
            [
                {"Component": "Dataset Cache", "Status": "Verified" if MNIST_CACHE_PATH.exists() else "Missing"},
                {"Component": "Partition Split", "Status": f"{ds['train_samples']:,} / {ds['val_samples']:,} / {ds['test_samples']:,}"},
                {"Component": "Primary CDAE Engine", "Status": "Loaded" if DEFAULT_MODEL_PATH.exists() else "Missing"},
                {"Component": "Multi-Noise Checkpoints", "Status": "Verified" if (MODELS_DIR / "dae_sigma_02.keras").exists() else "Missing"},
                {"Component": "10k Unseen Test Benchmark", "Status": "Verified" if (RESULTS_DIR / "test_evaluation_metrics.json").exists() else "Missing"},
                {"Component": "Output Activation", "Status": model.layers[-1].activation.__name__.capitalize()},
            ]
        )
        st.dataframe(checks_df, width="stretch", hide_index=True)

        st.markdown("#### Local CLI Commands")
        st.code(
            "streamlit run app.py\n"
            "python -m src.evaluate\n"
            "python -m experiments.run_experiments\n"
            "python -m pytest -v",
            language="bash",
        )


# ---------------------------------------------------------------------------
# Main Application Entrypoint with Top-Level Error Boundary
# ---------------------------------------------------------------------------
def main() -> None:
    inject_studio_css()
    section = render_top_navbar()

    model, is_trained, load_err = get_active_model()
    if load_err:
        st.error(load_err)
        return

    try:
        if section == "Studio":
            render_studio_landing(model, is_trained)
        elif section == "Reconstruction":
            render_reconstruction_workspace(model, is_trained)
        elif section == "Model Lab":
            render_model_lab(model, is_trained)
        elif section == "Performance":
            render_performance(model, is_trained)
        elif section == "Experiments":
            render_experiments(model, is_trained)
        elif section == "About":
            render_about(model)
    except Exception as exc:
        logger.exception("An error occurred while rendering section %s", section)
        st.error(f"An error occurred while rendering {section}: {exc}")


if __name__ == "__main__":
    main()

from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Image Classifier",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Project constants (verbatim from Proposal.docx & Weather_Classification_Final.ipynb)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

CLASSES = ["Cloudy", "Rain", "Shine", "Sunrise"]
IMG_SIZE = (224, 224)

CLASS_META = {
    "Cloudy": {
        "icon": "☁️",
        "color": "#475569",
        "bg": "#e2e8f0",
        "desc": "Sky dominated by clouds, overcast light",
        "count": 300,
        "share": "26.7%",
    },
    "Rain": {
        "icon": "🌧️",
        "color": "#1d4ed8",
        "bg": "#dbeafe",
        "desc": "Dark, rainy skies and wet scenes",
        "count": 215,
        "share": "19.1%",
    },
    "Shine": {
        "icon": "☀️",
        "color": "#b45309",
        "bg": "#fef3c7",
        "desc": "Bright sun, clear or lightly clouded sky",
        "count": 253,
        "share": "22.5%",
    },
    "Sunrise": {
        "icon": "🌅",
        "color": "#c2410c",
        "bg": "#ffedd5",
        "desc": "Warm tones near the horizon",
        "count": 357,
        "share": "31.7%",
    },
}

MODEL_SPECS = [
    {
        "key": "cnn",
        "name": "Best CNN (V1)",
        "subtitle": "Custom 3-Block ConvNet",
        "filename": "best_cnn.keras",
        "preprocess": "rescale_01",
        "test_acc": 92.31,
        "cv_acc": 88.70,
        "cv_std": 1.79,
        "badge_color": "#0369a1",
        "params": "11.17M",
    },
    {
        "key": "resnet",
        "name": "ResNet50",
        "subtitle": "Transfer Learning (ImageNet)",
        "filename": "resnet50.keras",
        "preprocess": "resnet50",
        "test_acc": 97.63,
        "cv_acc": 97.38,
        "cv_std": 0.33,
        "badge_color": "#0f766e",
        "params": "24.11M (525K trainable)",
    },
    {
        "key": "densenet",
        "name": "DenseNet121",
        "subtitle": "Transfer Learning (ImageNet)",
        "filename": "densenet121.keras",
        "preprocess": "densenet121",
        "test_acc": 98.22,
        "cv_acc": 95.82,
        "cv_std": 1.10,
        "badge_color": "#4338ca",
        "params": "7.30M (263K trainable)",
    },
]

# Exact notebook results (Cells 21–119)
ALL_MODELS_RESULTS = pd.DataFrame(
    [
        {"Model": "CNN V1 (Saved)", "Test Accuracy (%)": 92.31, "5-Fold CV (%)": 88.70, "CV Std (±%)": 1.79},
        {"Model": "CNN V2 (Dropout)", "Test Accuracy (%)": 86.98, "5-Fold CV (%)": 87.97, "CV Std (±%)": 1.63},
        {"Model": "CNN V3 (Augmented)", "Test Accuracy (%)": 89.35, "5-Fold CV (%)": 85.25, "CV Std (±%)": 2.40},
        {"Model": "CNN V4 (Aug + 4th Conv)", "Test Accuracy (%)": 88.76, "5-Fold CV (%)": 87.55, "CV Std (±%)": 0.62},
        {"Model": "Base Paper CNN [1]", "Test Accuracy (%)": 88.17, "5-Fold CV (%)": 75.01, "CV Std (±%)": 9.77},
        {"Model": "ResNet50 (Saved)", "Test Accuracy (%)": 97.63, "5-Fold CV (%)": 97.38, "CV Std (±%)": 0.33},
        {"Model": "DenseNet121 (Saved)", "Test Accuracy (%)": 98.22, "5-Fold CV (%)": 95.82, "CV Std (±%)": 1.10},
        {"Model": "Ensemble (ResNet + DenseNet)", "Test Accuracy (%)": 98.22, "5-Fold CV (%)": 96.86, "CV Std (±%)": 0.93},
    ]
)

PER_CLASS_F1 = pd.DataFrame(
    [
        {"Model": "Best CNN (V1)", "Cloudy": 0.9070, "Rain": 0.8889, "Shine": 0.8947, "Sunrise": 0.9808, "Macro F1": 0.9178},
        {"Model": "ResNet50", "Cloudy": 0.9670, "Rain": 1.0000, "Shine": 0.9474, "Sunrise": 0.9905, "Macro F1": 0.9762},
        {"Model": "DenseNet121", "Cloudy": 0.9888, "Rain": 0.9851, "Shine": 0.9610, "Sunrise": 0.9905, "Macro F1": 0.9813},
        {"Model": "Ensemble (ResNet + DenseNet)", "Cloudy": 0.9778, "Rain": 1.0000, "Shine": 0.9610, "Sunrise": 0.9905, "Macro F1": 0.9823},
    ]
)

PAPER_COMPARISON = pd.DataFrame(
    [
        {"Model / Study": "[1] Sihite & Yo (2026) — Custom CNN", "Accuracy (%)": 90.00, "Reported On": "Test (val: 90.22%)"},
        {"Model / Study": "[2] Front. Environ. Sci. (2026) — ResNet152V2", "Accuracy (%)": 97.60, "Reported On": "Test"},
        {"Model / Study": "[4] PREDATECS — Plain CNN", "Accuracy (%)": 80.53, "Reported On": "Test"},
        {"Model / Study": "[4] PREDATECS — DenseNet169", "Accuracy (%)": 92.33, "Reported On": "Test (val: 88.46%)"},
        {"Model / Study": "[5] JINACS — ResNet50 (860 images)", "Accuracy (%)": 94.00, "Reported On": "Validation"},
        {"Model / Study": "[9] Gupta & Goel (2023) — DenseNet-161 features", "Accuracy (%)": 98.20, "Reported On": "Approx. (via [2])"},
        {"Model / Study": "Ours: Best CNN (V1)", "Accuracy (%)": 92.31, "Reported On": "Test (n=169)"},
        {"Model / Study": "Ours: ResNet50", "Accuracy (%)": 97.63, "Reported On": "Test (n=169)"},
        {"Model / Study": "Ours: DenseNet121", "Accuracy (%)": 98.22, "Reported On": "Test (n=169)"},
        {"Model / Study": "Ours: Ensemble (ResNet50 + DenseNet121)", "Accuracy (%)": 98.22, "Reported On": "Test (n=169)"},
    ]
)

NAV_PAGES = ["Welcome", "Predict Weather", "Model Results & Papers"]

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0c4a6e 0%, #0284c7 55%, #38bdf8 100%);
        border-radius: 18px;
        padding: 2.6rem 2.4rem;
        color: #ffffff;
        box-shadow: 0 12px 30px rgba(2, 132, 199, 0.22);
        margin-bottom: 1.6rem;
    }
    .hero-eyebrow {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.32);
        border-radius: 999px;
        padding: 0.25rem 0.85rem;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 0.7rem 0;
    }
    .hero-sub {
        font-size: 1.05rem;
        line-height: 1.55;
        opacity: 0.94;
        max-width: 720px;
        margin: 0;
    }
    .info-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.2rem 1.25rem;
        height: 100%;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .weather-pill-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.1rem 1rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .pred-card {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 16px;
        padding: 1.25rem 1.3rem 1.15rem 1.3rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .ensemble-card {
        background: linear-gradient(180deg, #f0f9ff 0%, #ffffff 100%);
        border: 2px solid #0284c7;
        border-radius: 16px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 6px 20px rgba(2, 132, 199, 0.12);
        margin-top: 0.4rem;
        margin-bottom: 1.2rem;
    }
    .model-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        color: #ffffff;
        margin-bottom: 0.45rem;
    }
    .pred-headline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        padding: 0.75rem 0.9rem;
        border-radius: 12px;
        margin: 0.75rem 0 0.95rem 0;
    }
    .pred-class-text {
        font-size: 1.28rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .pred-pct-text {
        font-size: 1.35rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
    }
    .prob-row {
        margin-bottom: 0.55rem;
    }
    .prob-label-line {
        display: flex;
        justify-content: space-between;
        font-size: 0.86rem;
        margin-bottom: 0.2rem;
        color: #334155;
    }
    .prob-track {
        width: 100%;
        height: 9px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }
    .consensus-banner {
        border-radius: 12px;
        padding: 0.85rem 1rem;
        font-size: 0.95rem;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Lazy TensorFlow / Keras loading & preprocessing
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading saved Keras model...")
def load_keras_model(model_path_str: str) -> Any:
    """Load a single saved .keras model for inference."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path_str, compile=False)


def get_model_statuses() -> dict[str, dict[str, Any]]:
    """Check which model files exist in models/ without importing TensorFlow yet."""
    statuses: dict[str, dict[str, Any]] = {}
    for spec in MODEL_SPECS:
        path = MODELS_DIR / spec["filename"]
        statuses[spec["key"]] = {
            "spec": spec,
            "path": path,
            "exists": path.is_file(),
        }
    return statuses


def preprocess_for_model(image: Image.Image, mode: str) -> np.ndarray:
    """
    Match the exact preprocessing used in Weather_Classification_Final.ipynb:
      - RGB, resized to 224x224
      - Best CNN: pixels scaled to [0, 1]
      - ResNet50: resnet50.preprocess_input on [0, 255]
      - DenseNet121: densenet.preprocess_input on [0, 255]
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE)
    arr_255 = np.asarray(rgb, dtype=np.float32)
    batch_255 = np.expand_dims(arr_255.copy(), axis=0)

    if mode == "rescale_01":
        return batch_255 / 255.0
    if mode == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

        return resnet_preprocess(batch_255)
    if mode == "densenet121":
        from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess

        return densenet_preprocess(batch_255)

    raise ValueError(f"Unsupported preprocessing mode: {mode}")


def predict_single(model: Any, image: Image.Image, preprocess_mode: str) -> np.ndarray:
    """Return a 1D float array of 4 softmax probabilities summing to ~1."""
    x = preprocess_for_model(image, preprocess_mode)
    preds = np.asarray(model.predict(x, verbose=0)[0], dtype=np.float64)
    total = float(preds.sum())
    if total > 0:
        preds = preds / total
    return preds


def render_html(html: str) -> None:
    """Render HTML cleanly without indentation or blank lines (prevents Markdown code blocks)."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_prediction_card(
    title: str,
    subtitle: str,
    badge_text: str,
    badge_color: str,
    probs: np.ndarray,
    card_class: str = "pred-card",
    footer_note: str | None = None,
) -> None:
    """Render a model prediction card with top class, %, and all 4 class bars."""
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_label = CLASSES[top_idx]
    top_pct = float(probs[top_idx]) * 100.0
    meta = CLASS_META[top_label]

    rows_html = []
    for idx in order:
        cls_name = CLASSES[int(idx)]
        pct = float(probs[int(idx)]) * 100.0
        cls_meta = CLASS_META[cls_name]
        is_top = int(idx) == top_idx
        weight = "700" if is_top else "500"
        bar_color = cls_meta["color"] if is_top else "#94a3b8"
        rows_html.append(
            f'<div class="prob-row">'
            f'<div class="prob-label-line">'
            f'<span style="font-weight:{weight};">{cls_meta["icon"]} {escape(cls_name)}</span>'
            f'<span style="font-weight:{weight}; font-variant-numeric: tabular-nums;">{pct:.2f}%</span>'
            f"</div>"
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width:{max(pct, 0.0):.2f}%; background:{bar_color};"></div>'
            f"</div>"
            f"</div>"
        )

    footer_html = (
        f'<div style="margin-top:0.75rem; font-size:0.8rem; color:#475569;">{escape(footer_note)}</div>'
        if footer_note
        else ""
    )

    render_html(
        f"""
        <div class="{card_class}">
          <span class="model-tag" style="background:{badge_color};">{escape(badge_text)}</span>
          <div style="font-size:1.18rem; font-weight:800; color:#0f172a; margin-top:0.1rem;">{escape(title)}</div>
          <div style="font-size:0.84rem; color:#64748b;">{escape(subtitle)}</div>
          <div class="pred-headline" style="background:{meta['bg']}; color:{meta['color']};">
            <span class="pred-class-text">{meta['icon']} {escape(top_label)}</span>
            <span class="pred-pct-text">{top_pct:.2f}%</span>
          </div>
          {''.join(rows_html)}
          {footer_html}
        </div>
        """
    )


def go_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name


# ---------------------------------------------------------------------------
# Sidebar navigation & model status
# ---------------------------------------------------------------------------
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Welcome"

statuses = get_model_statuses()

with st.sidebar:
    st.markdown("## 🌤️ Weather Classifier")
    st.caption("AIC-380 ANN & DL · COMSATS Lahore")

    selected = st.radio(
        "Navigation",
        NAV_PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Saved Models (`models/`)**")
    for key, info in statuses.items():
        spec = info["spec"]
        icon = "🟢" if info["exists"] else "⚪"
        status_label = "Ready" if info["exists"] else "Missing"
        st.markdown(f"{icon} **{spec['name']}** — {status_label}")
        st.caption(f"`models/{spec['filename']}`")

    if st.button("Reload Models", width="stretch", help="Clear cache and re-check models/ folder"):
        load_keras_model.clear()
        st.rerun()

    st.divider()
    st.caption(
        "**Prepared by**\n\n"
        "Aimen Munir (`FA23-BCS-027`)\n\n"
        "Sufyan Ahmad (`FA23-BCS-161`)\n\n"
        "Instructor: Ms. Gull Bano Anwar"
    )


# ---------------------------------------------------------------------------
# PAGE 1: Welcome
# ---------------------------------------------------------------------------
def render_welcome_page() -> None:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-eyebrow">COMSATS University Islamabad, Lahore Campus · AIC-380</div>
          <h1 class="hero-title">Weather Image Classification</h1>
          <p class="hero-sub">
            Upload any outdoor sky photo from your computer and compare predictions from
            three trained deep learning models — <strong>Best CNN (V1)</strong>,
            <strong>ResNet50</strong>, and <strong>DenseNet121</strong> — plus the
            <strong>ResNet50 + DenseNet121 Ensemble</strong>, each with per-class confidence percentages.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, _ = st.columns([1.15, 1.15, 2.7])
    with c1:
        st.button(
            "Start Classifying →",
            type="primary",
            width="stretch",
            on_click=go_to,
            args=("Predict Weather",),
        )
    with c2:
        st.button(
            "View Model Results",
            width="stretch",
            on_click=go_to,
            args=("Model Results & Papers",),
        )

    st.markdown("### Supported Weather Classes")
    cls_cols = st.columns(4)
    for col, cls_name in zip(cls_cols, CLASSES):
        m = CLASS_META[cls_name]
        with col:
            st.markdown(
                f"""
                <div class="weather-pill-card">
                  <div style="font-size:2rem; margin-bottom:0.25rem;">{m['icon']}</div>
                  <div style="font-weight:800; font-size:1.08rem; color:{m['color']};">{cls_name}</div>
                  <div style="font-size:0.82rem; color:#475569; margin:0.3rem 0 0.45rem 0; min-height:2.4rem;">{m['desc']}</div>
                  <div style="font-size:0.78rem; color:#64748b; font-weight:600;">{m['count']} images · {m['share']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Models Used for Prediction")
    m_cols = st.columns(4)
    for col, spec in zip(m_cols[:3], MODEL_SPECS):
        exists = statuses[spec["key"]]["exists"]
        dot = "🟢 Ready" if exists else "⚪ Awaiting file"
        with col:
            st.markdown(
                f"""
                <div class="info-card">
                  <span class="model-tag" style="background:{spec['badge_color']};">{dot}</span>
                  <div style="font-size:1.05rem; font-weight:800; color:#0f172a;">{spec['name']}</div>
                  <div style="font-size:0.82rem; color:#64748b; margin-bottom:0.65rem;">{spec['subtitle']}</div>
                  <div style="font-size:0.88rem; color:#1e293b;">
                    <strong>Test Acc:</strong> {spec['test_acc']:.2f}%<br>
                    <strong>5-Fold CV:</strong> {spec['cv_acc']:.2f}% (±{spec['cv_std']:.2f}%)<br>
                    <strong>File:</strong> <code>{spec['filename']}</code>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with m_cols[3]:
        ens_ready = statuses["resnet"]["exists"] and statuses["densenet"]["exists"]
        dot = "🟢 Ready" if ens_ready else "⚪ Needs 2 models"
        st.markdown(
            f"""
            <div class="info-card" style="border-color:#0284c7; background:#f0f9ff;">
              <span class="model-tag" style="background:#0284c7;">{dot}</span>
              <div style="font-size:1.05rem; font-weight:800; color:#0c4a6e;">Ensemble</div>
              <div style="font-size:0.82rem; color:#475569; margin-bottom:0.65rem;">ResNet50 + DenseNet121 Avg</div>
              <div style="font-size:0.88rem; color:#1e293b;">
                <strong>Test Acc:</strong> 98.22%<br>
                <strong>5-Fold CV:</strong> 96.86% (±0.93%)<br>
                <strong>Method:</strong> Avg probabilities
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### How It Works")
    st.markdown(
        """
        1. Open **Predict Weather** and select a `.jpg`, `.jpeg`, or `.png` weather image from your PC.
        2. The image is converted to RGB, resized to `224×224`, and preprocessed separately for each model (`[0, 1]` scaling for Best CNN, ImageNet `preprocess_input` for ResNet50 and DenseNet121).
        3. All 3 saved models run independently and display their **top predicted class with confidence %** plus a **full 4-class breakdown**.
        4. When both ResNet50 and DenseNet121 are loaded, their probabilities are averaged to produce the **Ensemble** prediction.
        """
    )


# ---------------------------------------------------------------------------
# PAGE 2: Predict Weather
# ---------------------------------------------------------------------------
def render_predict_page() -> None:
    st.markdown("## Predict Weather from Image")
    st.caption(
        "Select an outdoor sky image from your computer. Each saved model uses its exact training preprocessing and shows its output separately with percentages."
    )

    missing_files = [
        info["spec"]["filename"] for info in statuses.values() if not info["exists"]
    ]
    if missing_files:
        file_list = ", ".join(f"`models/{f}`" for f in missing_files)
        st.warning(
            f"**Missing model file(s):** {file_list}. "
            "Copy the `.keras` files exported from Kaggle into the `models/` folder and click **Reload Models** in the sidebar."
        )

    uploaded_file = st.file_uploader(
        "Choose a weather image from your PC (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        st.info("Upload an image above to run predictions across Best CNN (V1), ResNet50, DenseNet121, and the Ensemble.")
        return

    try:
        raw_image = Image.open(uploaded_file)
        display_image = ImageOps.exif_transpose(raw_image).convert("RGB")
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    preview_col, summary_col = st.columns([1.0, 1.35], gap="large")
    with preview_col:
        st.image(display_image, caption=f"{uploaded_file.name}", width="stretch")
        st.caption(f"Original size: `{raw_image.width} × {raw_image.height}` px · Resized to `224 × 224` RGB for inference")

    predictions: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}

    if len(missing_files) < len(MODEL_SPECS):
        with st.spinner("Running predictions on available models..."):
            for spec in MODEL_SPECS:
                info = statuses[spec["key"]]
                if not info["exists"]:
                    continue
                try:
                    model = load_keras_model(str(info["path"]))
                    predictions[spec["key"]] = predict_single(model, raw_image, spec["preprocess"])
                except Exception as exc:
                    errors[spec["key"]] = str(exc)

    # Compute ensemble if both pretrained models predicted cleanly
    ensemble_probs: np.ndarray | None = None
    if "resnet" in predictions and "densenet" in predictions:
        ensemble_probs = (predictions["resnet"] + predictions["densenet"]) / 2.0

    with summary_col:
        st.markdown("### Prediction Summary")
        if not predictions:
            st.error("No models are currently loaded, so predictions cannot be generated yet.")
            if errors:
                for k, msg in errors.items():
                    st.caption(f"Error loading `{k}`: {msg}")
        else:
            top_votes = {
                spec["name"]: CLASSES[int(np.argmax(predictions[spec["key"]]))]
                for spec in MODEL_SPECS
                if spec["key"] in predictions
            }
            unique_votes = set(top_votes.values())
            if len(top_votes) >= 2 and len(unique_votes) == 1:
                consensus_cls = next(iter(unique_votes))
                meta = CLASS_META[consensus_cls]
                st.markdown(
                    f"""
                    <div class="consensus-banner" style="background:{meta['bg']}; color:{meta['color']}; border:1px solid {meta['color']}44;">
                      <strong>{meta['icon']} All {len(top_votes)} loaded models agree: {consensus_cls}</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif len(top_votes) >= 2:
                st.markdown(
                    """
                    <div class="consensus-banner" style="background:#fff7ed; color:#9a3412; border:1px solid #fdba74;">
                      <strong>Models disagree on the top class.</strong> Compare the confidence percentages below (ResNet50 and DenseNet121 achieved the highest test & CV accuracies).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            summary_rows = []
            for spec in MODEL_SPECS:
                key = spec["key"]
                if key in predictions:
                    p = predictions[key]
                    idx = int(np.argmax(p))
                    summary_rows.append(
                        {
                            "Model": spec["name"],
                            "Predicted Class": f"{CLASS_META[CLASSES[idx]]['icon']} {CLASSES[idx]}",
                            "Confidence (%)": round(float(p[idx]) * 100.0, 2),
                        }
                    )
            if ensemble_probs is not None:
                e_idx = int(np.argmax(ensemble_probs))
                summary_rows.append(
                    {
                        "Model": "Ensemble (ResNet50 + DenseNet121)",
                        "Predicted Class": f"{CLASS_META[CLASSES[e_idx]]['icon']} {CLASSES[e_idx]}",
                        "Confidence (%)": round(float(ensemble_probs[e_idx]) * 100.0, 2),
                    }
                )
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

            if errors:
                for key, msg in errors.items():
                    st.error(f"Failed to run `{key}` model: {msg}")

    st.divider()
    st.markdown("### Individual Model Predictions")

    cols = st.columns(3, gap="medium")
    for col, spec in zip(cols, MODEL_SPECS):
        key = spec["key"]
        with col:
            if key in predictions:
                render_prediction_card(
                    title=spec["name"],
                    subtitle=spec["subtitle"],
                    badge_text=f"Test {spec['test_acc']:.2f}% · CV {spec['cv_acc']:.2f}%",
                    badge_color=spec["badge_color"],
                    probs=predictions[key],
                    card_class="pred-card",
                )
            elif key in errors:
                st.error(f"**{spec['name']}** failed to load/predict.\n\n`{errors[key]}`")
            else:
                st.markdown(
                    f"""
                    <div class="pred-card" style="border-style:dashed; background:#f8fafc;">
                      <span class="model-tag" style="background:#64748b;">Not Loaded</span>
                      <div style="font-size:1.15rem; font-weight:800; color:#334155;">{spec['name']}</div>
                      <div style="font-size:0.84rem; color:#64748b; margin-bottom:0.8rem;">{spec['subtitle']}</div>
                      <div style="font-size:0.88rem; color:#475569;">
                        Place <code>models/{spec['filename']}</code> and click <strong>Reload Models</strong>.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("### Ensemble Prediction (Bonus — Project Innovation)")
    if ensemble_probs is not None:
        render_prediction_card(
            title="ResNet50 + DenseNet121 Ensemble",
            subtitle="Equal-weight average of ResNet50 and DenseNet121 softmax probabilities",
            badge_text="Test 98.22% · CV 96.86%",
            badge_color="#0284c7",
            probs=ensemble_probs,
            card_class="ensemble-card",
            footer_note="Computed as (P_ResNet50 + P_DenseNet121) / 2, matching Cell 111 of Weather_Classification_Final.ipynb.",
        )
    else:
        st.info(
            "Ensemble prediction requires both `models/resnet50.keras` and `models/densenet121.keras` to be loaded."
        )

    if predictions:
        with st.expander("Compare All Class Probabilities Side by Side"):
            chart_data: dict[str, list[float]] = {}
            for spec in MODEL_SPECS:
                if spec["key"] in predictions:
                    chart_data[spec["name"]] = [round(float(v) * 100.0, 2) for v in predictions[spec["key"]]]
            if ensemble_probs is not None:
                chart_data["Ensemble"] = [round(float(v) * 100.0, 2) for v in ensemble_probs]

            comp_df = pd.DataFrame(chart_data, index=CLASSES)
            st.bar_chart(comp_df, height=300)
            st.dataframe(comp_df.style.format("{:.2f}%"), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3: Model Results & Papers
# ---------------------------------------------------------------------------
def render_results_page() -> None:
    st.markdown("## Model Results & Research Paper Comparison")
    st.caption(
        "All metrics below are taken directly from the executed outputs of Weather_Classification_Final.ipynb and Proposal.docx."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Images", "1,125")
    m2.metric("Split (70 / 15 / 15)", "787 / 169 / 169")
    m3.metric("Best Single Test Acc", "98.22%", "DenseNet121")
    m4.metric("Best 5-Fold CV Acc", "97.38%", "ResNet50 (±0.33%)")

    st.divider()
    st.markdown("### 1. All 8 Models — Test vs. 5-Fold Cross-Validation Accuracy")
    st.bar_chart(
        ALL_MODELS_RESULTS.set_index("Model")[["Test Accuracy (%)", "5-Fold CV (%)"]],
        height=340,
    )
    st.dataframe(
        ALL_MODELS_RESULTS.style.format(
            {"Test Accuracy (%)": "{:.2f}%", "5-Fold CV (%)": "{:.2f}%", "CV Std (±%)": "±{:.2f}%"}
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### 2. Per-Class F1-Scores (Saved Models & Ensemble, Test Set n=169)")
    st.dataframe(
        PER_CLASS_F1.style.format(
            {
                "Cloudy": "{:.4f}",
                "Rain": "{:.4f}",
                "Shine": "{:.4f}",
                "Sunrise": "{:.4f}",
                "Macro F1": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### 3. Comparison with Published Studies")
    st.dataframe(
        PAPER_COMPARISON.style.format({"Accuracy (%)": "{:.2f}%"}),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Notes: Published numbers are shown as reported by their authors (split ratios and test/validation protocols differ across studies). "
        "References correspond to Proposal.docx Table 3."
    )

    st.markdown("### 4. Dataset Class Distribution (Multi-class Weather Dataset)")
    dist_df = pd.DataFrame(
        [
            {
                "Class": cls_name,
                "Images": CLASS_META[cls_name]["count"],
                "Share": CLASS_META[cls_name]["share"],
                "Train": t,
                "Val": v,
                "Test": te,
            }
            for cls_name, t, v, te in [
                ("Cloudy", 210, 45, 45),
                ("Rain", 150, 32, 33),
                ("Shine", 177, 38, 38),
                ("Sunrise", 250, 54, 53),
            ]
        ]
    )
    left, right = st.columns([1.2, 1.0])
    with left:
        st.bar_chart(dist_df.set_index("Class")[["Images"]], height=260)
    with right:
        st.dataframe(dist_df, width="stretch", hide_index=True)

    with st.expander("Notes on Proposal vs. Final Notebook Implementation"):
        st.markdown(
            """
            - **CNN V2**: Proposal planned Batch Normalization + Dropout; final notebook uses Dropout (`0.2` / `0.5`) only.
            - **ResNet50 & DenseNet121**: Proposal planned two-phase fine-tuning (unfreezing last block) + `ReduceLROnPlateau`; final notebook keeps both ImageNet backbones frozen for 15 epochs with Adam (`1e-3`).
            - **Added in Notebook**: 5-Fold Stratified Cross-Validation on train+val (`956` images) and the **ResNet50 + DenseNet121 probability-averaging Ensemble** as the project innovation.
            """
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if selected == "Welcome":
    render_welcome_page()
elif selected == "Predict Weather":
    render_predict_page()
else:
    render_results_page()

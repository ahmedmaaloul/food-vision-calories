from __future__ import annotations
import io, json, time
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional
import os
import streamlit as st
import requests
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Local inference (FoodClassifier) — used in "Local (Python)" mode
try:
    from app.models.infer import FoodClassifier
except Exception:
    FoodClassifier = None  # UI still loads for API-only mode


# --------------------------- Page Config ---------------------------
st.set_page_config(
    page_title="🍽️ Food Vision Calories",
    page_icon="🍽️",
    layout="wide",
    menu_items={
        "About": "Food recognition with calories estimate. Built by Ahmed in a 1-day personal hackathon."
    }
)

# Small CSS touch for cleaner look
st.markdown("""
<style>
/* Tighten things a little */
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
/* Metric cards */
.css-1xarl3l, .stMetric {text-align: center;}
/* Hide Streamlit footer */
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --------------------------- Sidebar ---------------------------
st.sidebar.title("⚙️ Settings")

mode = st.sidebar.radio("Inference Mode", ["Local (Python)", "FastAPI (HTTP)"], index=0)
default_api = os.getenv("API_URL", "http://localhost:8000/predict")
if mode == "FastAPI (HTTP)":
    api_url = st.sidebar.text_input("API endpoint (if HTTP)", default_api)
else:
    # In Local mode we still keep a value (used if you switch modes)
    api_url = default_api
    st.sidebar.caption(f"API_URL default: {default_api}")
show_topk = st.sidebar.slider("Top-K classes", min_value=1, max_value=5, value=5, step=1)
conf_threshold = st.sidebar.slider("Min confidence to accept", 0.0, 1.0, 0.0, 0.01)
calories_unit = st.sidebar.selectbox("Calories unit", ["kcal"], index=0)
st.sidebar.caption("Tip: switch to *FastAPI (HTTP)* when you run the backend, "
                   "or keep *Local (Python)* for an all-in-one demo.")

st.sidebar.markdown("---")
with st.sidebar.expander("📸 Input options"):
    cam = st.checkbox("Enable camera input", value=False)
    multi = st.checkbox("Allow multiple files", value=True)


# --------------------------- Helpers ---------------------------
@dataclass
class PredictionRecord:
    filename: str
    label: str
    confidence: float
    calories: int
    topk: List[Tuple[str, float]]
    mode: str

def burn_minutes(calories: int, rate_kcal_per_min: float = 8.0) -> int:
    """Very rough estimate of minutes of jogging to burn the calories."""
    return int(np.ceil(calories / max(rate_kcal_per_min, 1.0)))

def nutrition_note(label: str) -> str:
    l = label.lower()
    if any(k in l for k in ["salad", "salmon", "sushi", "omelette"]):
        return "✅ comparatively lighter choice."
    if any(k in l for k in ["cake", "donut", "fries", "burger", "rib", "baklava", "bread_pudding"]):
        return "⚠️ energy-dense; consider portion size."
    return "ℹ️ calories depend a lot on portion and recipe."

def topk_local_probs(clf: FoodClassifier, img: Image.Image, k: int) -> List[Tuple[str, float]]:
    """Use classifier internals to compute top-K without extra API call."""
    import torch
    x = clf.tf(img.convert("RGB")).unsqueeze(0).to(clf.device)
    with torch.no_grad():
        logits = clf.model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idxs = np.argsort(probs)[::-1][:k]
    return [(clf.classes[i], float(probs[i])) for i in idxs]


# --------------------------- Title ---------------------------
c1, c2 = st.columns([1, 2], vertical_alignment="center")
with c1:
    st.markdown("## 🍽️ Food Vision Calories")
with c2:
    st.caption("Upload a food image to get label, confidence, and an estimated calorie value. "
               "This demo uses a fine-tuned ResNet and a class→calorie mapping. "
               "Portion size varies in real life — treat results as indicative only.")

st.markdown("---")


# --------------------------- Model (cached) ---------------------------
if mode == "Local (Python)":
    if FoodClassifier is None:
        st.error("Local mode unavailable: `app.models.infer.FoodClassifier` not importable. "
                 "Run from project root and ensure training created `artifacts/best.pt`.")
        st.stop()

    @st.cache_resource(show_spinner=False)
    def load_classifier() -> FoodClassifier:
        return FoodClassifier()

    clf = load_classifier()


# --------------------------- Inputs ---------------------------
left, right = st.columns([1.1, 1.0])

with left:
    uploaded_files = st.file_uploader(
        "Drag & drop food image(s)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=multi,
        help="You can select multiple files if enabled."
    )

    if cam:
        cam_img = st.camera_input("or take a photo", help="Use your webcam to snap a dish")
        if cam_img:
            uploaded_files = list(uploaded_files or [])
            uploaded_files.append(cam_img)

with right:
    st.info("**Pro tip:** For the best demo, try diverse dishes like *pizza, sushi, ramen, apple pie, "
            "ice cream, hot dog, hamburger, caesar salad, waffles, omelette* "
            "(especially if you trained on the 10-class subset).")

st.markdown("")


# --------------------------- Process & Display ---------------------------
results: List[PredictionRecord] = st.session_state.get("results", [])

def render_topk_chart(topk_pairs: List[Tuple[str, float]]):
    labels = [p[0] for p in topk_pairs]
    values = [p[1] for p in topk_pairs]
    fig = plt.figure(figsize=(5.5, 2.8))
    y = np.arange(len(labels))
    plt.barh(y, values)  # Do not set colors (Streamlit/tooling requirement)
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Probability")
    plt.xlim(0, 1)
    st.pyplot(fig, use_container_width=True)

def predict_one_pil(img: Image.Image, filename: str) -> Optional[PredictionRecord]:
    try:
        if mode == "Local (Python)":
            topk_pairs = topk_local_probs(clf, img, show_topk)
            label, conf = topk_pairs[0]
            # Map calories via classifier (internally uses calories_map.csv)
            one = clf.predict_pil(img)
            calories = one["calories"]
        else:
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            files = {"file": (filename, buf.getvalue(), "image/jpeg")}
            r = requests.post(api_url, files=files, timeout=60)
            if not r.ok:
                st.error(f"API error {r.status_code}: {r.text}")
                return None
            out = r.json()
            label = out["label"]
            conf = float(out["confidence"])
            calories = int(out["calories"])
            # No API for top-K; show only top-1 in HTTP mode
            topk_pairs = [(label, conf)]

        if conf < conf_threshold:
            st.warning(f"Low confidence ({conf:.2%}). Consider a clearer photo.")
        rec = PredictionRecord(
            filename=filename or "camera.jpg",
            label=label,
            confidence=conf,
            calories=calories,
            topk=topk_pairs,
            mode=mode,
        )
        return rec
    except Exception as e:
        st.error(f"Inference failed: {e}")
        return None


if uploaded_files:
    for uf in uploaded_files:
        try:
            img = Image.open(uf).convert("RGB")
        except Exception:
            st.error(f"Could not read image: {getattr(uf, 'name', 'image')}")
            continue

        st.markdown("---")
        col_img, col_pred = st.columns([1.1, 1.2])
        with col_img:
            st.image(img, caption=uf.name if hasattr(uf, "name") else "camera", use_container_width=True)

        with col_pred:
            with st.spinner("Analyzing..."):
                time.sleep(0.2)  # tiny UX pause
                rec = predict_one_pil(img, getattr(uf, "name", "camera.jpg"))
            if rec:
                # Metrics
                cA, cB, cC = st.columns([1, 1, 1])
                cA.metric("Class", rec.label)
                cB.metric("Confidence", f"{rec.confidence:.2%}")
                cC.metric("Estimated Calories", f"{rec.calories} {calories_unit}")

                # Top-K chart
                if len(rec.topk) > 1:
                    st.caption("Top-5 probabilities")
                    render_topk_chart(rec.topk)

                # Notes
                mins = burn_minutes(rec.calories)
                st.caption(f"🏃 ~{mins} min jogging to burn this • {nutrition_note(rec.label)}")

                # Keep in session history
                results.append(rec)

st.session_state["results"] = results


# --------------------------- History & Export ---------------------------
st.markdown("### 📜 Session History")
if not results:
    st.caption("No predictions yet. Upload a photo to get started.")
else:
    # Show a small table
    import pandas as pd
    df = pd.DataFrame([{
        "file": r.filename,
        "label": r.label,
        "confidence": round(r.confidence, 4),
        "calories": r.calories,
        "mode": r.mode,
    } for r in results])
    st.dataframe(df, use_container_width=True, hide_index=True)

    col_dl, col_clear = st.columns([1, 1])
    with col_dl:
        json_bytes = io.BytesIO(json.dumps([asdict(r) for r in results], indent=2).encode("utf-8"))
        st.download_button("⬇️ Download results (JSON)", data=json_bytes,
                           file_name="food_calories_results.json",
                           mime="application/json", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Clear session", use_container_width=True):
            st.session_state["results"] = []
            try:
                st.rerun()
            except AttributeError:
                st.experimental_rerun()



# --------------------------- Footer ---------------------------
st.markdown("---")
st.caption("Built by Ahmed — FastAPI • Streamlit • MLflow • PyTorch (ResNet). "
           "Calories are class averages; portion size and recipe matter in reality.")

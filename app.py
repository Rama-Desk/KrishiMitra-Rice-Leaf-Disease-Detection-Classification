import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

st.set_page_config(
    page_title="KrishiMitra | Rice Leaf Disease Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASS_NAMES = [
    "bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight",
    "blast", "brown_spot", "dead_heart", "downy_mildew", "hispa", "normal", "tungro",
]
DISPLAY = {
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "bacterial_panicle_blight": "Bacterial Panicle Blight",
    "blast": "Blast", "brown_spot": "Brown Spot", "dead_heart": "Dead Heart",
    "downy_mildew": "Downy Mildew", "hispa": "Hispa", "normal": "Healthy / Normal",
    "tungro": "Tungro",
}
GUIDE = {
    "Bacterial Leaf Blight": "Yellowing and drying may appear along the edges of the leaves.",
    "Bacterial Leaf Streak": "Thin, streak-like marks may develop along the leaf.",
    "Bacterial Panicle Blight": "The panicle may become discoloured and grains may not develop properly.",
    "Blast": "Look for spindle-shaped spots or lesions on the leaf.",
    "Brown Spot": "Brown spots or patches may appear across the leaf surface.",
    "Dead Heart": "The central shoot may dry out or become discoloured.",
    "Downy Mildew": "Pale or yellowish streaks may appear on the leaves.",
    "Hispa": "The leaf may show scraped or whitish areas caused by feeding damage.",
    "Healthy / Normal": "The model did not identify one of the ten target disease patterns.",
    "Tungro": "Plants may show yellowing, stunted growth or leaf discolouration.",
}
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Original KrishiMitra green-and-white styling; no sidebar.
st.markdown("""
<style>
.stApp {background:#fbfdfb;color:#153322}
.block-container {max-width:1180px;padding-top:1.1rem;padding-bottom:2.5rem}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important}
.hero {padding:2.2rem 2rem;border-radius:24px;background:linear-gradient(115deg,#edf8ef,#f9fcf8);border:1px solid #dcefe1}
.eyebrow {color:#237344;font-size:12px;font-weight:800;letter-spacing:2px}
.hero h1 {font-size:clamp(32px,4vw,52px);line-height:1.12;color:#123d25;margin:.5rem 0}
.hero h1 span {color:#21834a}
.hero p {color:#63766a;font-size:16px}
.feature {padding:17px;border:1px solid #e2ece4;border-radius:15px;background:white;min-height:118px}
.feature h4 {color:#17472a;margin:0 0 8px;font-size:16px}
.feature p {color:#718074;font-size:13px;margin:0}
div[data-testid="stFileUploader"],div[data-testid="stCameraInput"] {background:#f7fcf8;border:1px dashed #9ac9a5;padding:14px;border-radius:14px}
div.stButton>button {border-radius:10px;min-height:2.6rem;font-weight:600}
div.stButton>button[kind="primary"] {background:#21834a;border-color:#21834a;color:white}
div[role="radiogroup"] {display:flex;gap:8px;padding:7px;background:#edf5ef;border:1px solid #dcefe1;border-radius:13px;width:fit-content}
div[role="radiogroup"] label {padding:8px 18px;border-radius:9px}
div[role="radiogroup"] label:has(input:checked) {background:#21834a;color:white}
div[role="radiogroup"] label:has(input:checked) p {color:white !important}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained MobileNetV3 model...")
def load_model(path_str, mtime):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
    state = torch.load(path_str, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()
    return model


def run_prediction(image, model):
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probs, 5)
        entropy = -(probs * torch.log(probs.clamp_min(1e-10))).sum()
    top = [(CLASS_NAMES[int(i)], float(v)) for v, i in zip(values, indices)]
    return tensor, probs, int(indices[0]), float(entropy), top


def render_prediction(image):
    if not MODEL_PATH.is_file():
        st.error(
            f"Model checkpoint not found: `{MODEL_PATH}`. "
            "Please check that your trained model is inside the models folder."
        )
        return
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        with st.spinner("Checking the leaf image..."):
            tensor, probs, pred_idx, entropy, top = run_prediction(image, model)

        pred = CLASS_NAMES[pred_idx]
        a, b, c = st.columns(3)
        st.success("Image analysis is complete.")
        a.metric("Most likely result", DISPLAY[pred])
        b.metric("Model confidence", f"{float(probs[pred_idx]) * 100:.2f}%")
        c.metric("Normalized entropy", f"{entropy / np.log(10):.4f}")

        st.subheader("What the model found")
        for slug, score in sorted(
            [(CLASS_NAMES[i], float(probs[i])) for i in range(10)],
            key=lambda item: item[1],
            reverse=True,
        ):
            st.write(f"**{DISPLAY[slug]}** — {score * 100:.2f}%")
            st.progress(score)

        with st.expander("See the top five results"):
            for slug, score in top:
                st.write(f"{DISPLAY[slug]} — {score * 100:.2f}%")

        st.subheader("Visual explanation — Grad-CAM")
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
            from pytorch_grad_cam.utils.image import show_cam_on_image

            cam = GradCAM(model=model, target_layers=[model.features[-1]])
            try:
                heatmap = cam(
                    input_tensor=tensor,
                    targets=[ClassifierOutputTarget(pred_idx)],
                )[0]
            finally:
                cam.activations_and_grads.release()

            rgb = np.asarray(image.resize((224, 224))).astype(np.float32) / 255.0
            overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)
            st.image(
                overlay,
                caption=f"Areas that influenced the {DISPLAY[pred]} prediction",
                use_container_width=True,
            )
        except Exception as error:
            st.warning(f"The visual explanation could not be created: {error}")

        st.subheader("A little more about this result")
        st.write(GUIDE[DISPLAY[pred]])
        st.info(
            "This result is an AI-assisted first check, not a confirmed diagnosis. "
            "If your crop looks unhealthy, show the plant to a local agriculture "
            "expert before deciding how to treat it."
        )
    except Exception as error:
        st.error(f"Could not complete the analysis: {error}")


def home_page():
    # Keep the original homepage hero, feature cards and supported-class section.
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">✳ AI-POWERED RICE HEALTH ASSISTANT</div>
      <h1>Identify and Classify<br><span>Rice Leaf Diseases</span></h1>
      <p>Have a rice leaf photo? Upload it or take a new one to see what the AI model finds, along with its confidence and a visual explanation.</p>
      <p><b>KrishiMitra</b> · Research-powered · Explainable · Farmer-focused</p>
    </div>
    """, unsafe_allow_html=True)

    nav = st.columns(4)
    for col, (symbol, label) in zip(
        nav,
        [("⌂", "Home"), ("◎", "Detect Disease"), ("▤", "Disease Guide"), ("ⓘ", "About")],
    ):
        col.caption(f"{symbol}  {label}")

    st.write("")
    feature_cols = st.columns(4)
    features = [
        ("◎ Accurate Classification", "Checks the image against 10 rice leaf categories."),
        ("▱ Lightweight & Efficient", "Uses the MobileNetV3-Small model."),
        ("◉ Explainable Result", "Grad-CAM helps show which leaf areas influenced the result."),
        ("♧ Prediction Confidence", "See the model's confidence and uncertainty."),
    ]
    for col, (title, desc) in zip(feature_cols, features):
        col.markdown(
            f'<div class="feature"><h4>{title}</h4><p>{desc}</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.header("🌾 10 Supported Classes")
    guide_cols = st.columns(5)
    for index, name in enumerate(DISPLAY.values()):
        with guide_cols[index % 5]:
            st.markdown(f"**{name}**")
            st.caption(GUIDE[name])


def detection_page():
    st.header("🌿 Detect Rice Leaf Disease")
    st.caption(
        "Choose one way to add your rice leaf photo. The camera stays off unless you choose to open it."
    )

    method = st.radio(
        "Choose image source",
        ["Browse Photo", "Take Photo"],
        horizontal=True,
        key="km_image_source",
        label_visibility="collapsed",
        format_func=lambda value: "📁  Browse Photo" if value == "Browse Photo" else "📷  Take Photo",
    )
    st.write("")

    if method == "Browse Photo":
        uploaded = st.file_uploader(
            "Choose a photo from your device",
            type=["jpg", "jpeg", "png", "webp"],
            key="km_browse_upload",
        )
        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert("RGB")
                left, right = st.columns([1, 1])
                with left:
                    st.image(image, caption="Your selected rice leaf photo", use_container_width=True)
                with right:
                    st.markdown("**Photo details**")
                    st.write(f"Image size: {image.width} × {image.height} pixels")
                    if st.button("Analyze Photo", type="primary", use_container_width=True, key="km_analyze_browse"):
                        render_prediction(image)
            except Exception as error:
                st.error(f"Could not open this photo: {error}")
        else:
            st.info("Choose a photo from your phone or computer to get started.")

    else:
        st.markdown("**Take a new photo**")
        st.write("When you're ready, click Open Camera. Your browser may ask for permission.")
        if "km_camera_open" not in st.session_state:
            st.session_state["km_camera_open"] = False

        if not st.session_state["km_camera_open"]:
            if st.button("📷 Open Camera", type="primary", key="km_open_camera"):
                st.session_state["km_camera_open"] = True
                st.rerun()
            st.caption("Your camera is currently off.")
        else:
            if st.button("Close Camera", key="km_close_camera"):
                st.session_state["km_camera_open"] = False
                st.session_state.pop("km_camera_photo", None)
                st.rerun()

            camera_photo = st.camera_input("Take a rice leaf photo", key="km_camera_photo")
            if camera_photo is not None:
                try:
                    image = Image.open(camera_photo).convert("RGB")
                    left, right = st.columns([1, 1])
                    with left:
                        st.image(image, caption="Your captured rice leaf photo", use_container_width=True)
                    with right:
                        st.markdown("**Photo details**")
                        st.write(f"Image size: {image.width} × {image.height} pixels")
                        if st.button("Analyze Photo", type="primary", use_container_width=True, key="km_analyze_camera"):
                            render_prediction(image)
                except Exception as error:
                    st.error(f"Could not process this photo: {error}")


def guide_page():
    st.header("🌾 Disease Guide")
    st.write("Choose a rice leaf category to read a short description of signs you may notice.")
    selected = st.selectbox("Choose a category", list(DISPLAY.values()))
    st.subheader(selected)
    st.write(GUIDE[selected])
    st.divider()
    st.subheader("All 10 supported categories")
    cols = st.columns(2)
    for index, name in enumerate(DISPLAY.values()):
        with cols[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(GUIDE[name])


def about_page():
    st.header("About KrishiMitra")
    st.write(
        "KrishiMitra brings the FedRice-XAI research model into a simple interface "
        "for exploring rice leaf images. It uses MobileNetV3-Small to classify images "
        "into ten supported categories."
    )
    st.subheader("What is included")
    st.markdown(
        """
        - Rice leaf image classification with MobileNetV3-Small.
        - Grad-CAM visual explanations, when available.
        - Prediction confidence and predictive entropy.
        - Research experiments with FedAvg, FedProx and personalized federated learning.
        """
    )
    st.warning(
        "This website currently uses the centralized ten-class model. The federated "
        "learning experiments are research results; a live federated client/server "
        "system is not part of this deployment."
    )


# Clickable top navigation; no left-side panel.
PAGES = ["Home", "Detect Disease", "Disease Guide", "About"]
if "km_page" not in st.session_state:
    st.session_state["km_page"] = "Home"

selected_page = st.radio(
    "Main navigation",
    PAGES,
    horizontal=True,
    key="km_page",
    label_visibility="collapsed",
    format_func=lambda page: {
        "Home": "⌂  Home",
        "Detect Disease": "◎  Detect Disease",
        "Disease Guide": "▤  Disease Guide",
        "About": "ⓘ  About",
    }[page],
)

st.divider()

if selected_page == "Home":
    home_page()
elif selected_page == "Detect Disease":
    detection_page()
elif selected_page == "Disease Guide":
    guide_page()
else:
    about_page()

st.divider()
st.caption("KrishiMitra · FedRice-XAI research prototype")

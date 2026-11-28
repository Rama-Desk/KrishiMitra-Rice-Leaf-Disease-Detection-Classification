import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

# ------------------------------------------------------------
# KrishiMitra - interactive Streamlit research prototype
# ------------------------------------------------------------
st.set_page_config(
    page_title="KrishiMitra | Rice Leaf Health",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASS_NAMES = [
    "bacterial_leaf_blight", "bacterial_leaf_streak",
    "bacterial_panicle_blight", "blast", "brown_spot",
    "dead_heart", "downy_mildew", "hispa", "normal", "tungro",
]
DISPLAY = {
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "bacterial_panicle_blight": "Bacterial Panicle Blight",
    "blast": "Blast", "brown_spot": "Brown Spot",
    "dead_heart": "Dead Heart", "downy_mildew": "Downy Mildew",
    "hispa": "Hispa", "normal": "Healthy / Normal", "tungro": "Tungro",
}
GUIDE = {
    "Bacterial Leaf Blight": "Yellowing and drying patterns may occur along leaf margins.",
    "Bacterial Leaf Streak": "Narrow streak-like lesions may appear on leaf blades.",
    "Bacterial Panicle Blight": "Panicle symptoms can include discoloration and poor grain development.",
    "Blast": "Lesions may have characteristic spindle-shaped patterns.",
    "Brown Spot": "Brown lesions or spots may appear on leaf surfaces.",
    "Dead Heart": "The central shoot may dry or become discolored.",
    "Downy Mildew": "Pale or yellowish streaking can appear on leaves.",
    "Hispa": "Feeding damage can produce scraped or whitish leaf areas.",
    "Healthy / Normal": "No target disease pattern is identified by the model.",
    "Tungro": "Plants may show yellowing, stunting or leaf discoloration.",
}

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.markdown("""
<style>
.stApp {background:#f7faf7; color:#173b27;}
.block-container {max-width:1200px; padding-top:1.1rem; padding-bottom:3rem;}
header[data-testid="stHeader"] {background:rgba(247,250,247,.9);}
.hero {
  padding:2.3rem 2.1rem; border-radius:25px;
  background:linear-gradient(115deg,#e8f5eb 0%,#f7fbf7 65%,#edf7ef 100%);
  border:1px solid #d7e9da; margin-bottom:1.2rem;
}
.eyebrow {color:#287746;font-size:12px;font-weight:800;letter-spacing:2px;}
.hero h1 {font-size:clamp(34px,4vw,54px);line-height:1.12;color:#143c25;margin:.55rem 0;}
.hero h1 span {color:#27844b;}
.hero p {color:#607568;font-size:16px;max-width:760px;}
.feature {
  padding:18px;border:1px solid #dfebe1;border-radius:17px;
  background:#fff;min-height:122px;box-shadow:0 3px 12px rgba(25,70,40,.035);
}
.feature h4 {color:#19492d;margin:0 0 8px;font-size:16px;}
.feature p {color:#718176;font-size:13px;margin:0;}
div[data-testid="stFileUploader"], div[data-testid="stCameraInput"] {
  background:#f5fbf6;border:1px dashed #9cc9a7;padding:13px;border-radius:15px;
}
div.stButton > button {
  border-radius:12px; min-height:2.8rem; font-weight:650;
  border:1px solid #cfe2d2;
}
div.stButton > button[kind="primary"] {
  background:#237b45;border-color:#237b45;color:white;
}
div.stButton > button[kind="primary"]:hover {background:#195f35;border-color:#195f35;}
div[role="radiogroup"] {
  gap:8px; padding:8px; background:#edf5ef;
  border:1px solid #dce9df; border-radius:16px;
}
div[role="radiogroup"] label {
  background:transparent; border-radius:11px; padding:8px 15px;
}
div[role="radiogroup"] label:has(input:checked) {
  background:#237b45; color:white;
}
div[role="radiogroup"] label:has(input:checked) p {color:white !important;}
div[data-testid="stMetric"] {
  background:#fff;border:1px solid #e0ebe2;border-radius:14px;padding:14px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained MobileNetV3 model...")
def load_model(path_str: str, modified_time: float):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
    checkpoint = torch.load(path_str, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        checkpoint = {k.removeprefix("module."): v for k, v in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    model.to(DEVICE).eval()
    return model


def predict(image: Image.Image, model):
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probabilities, 5)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-10))).sum()
    top_five = [(CLASS_NAMES[int(i)], float(v)) for v, i in zip(values, indices)]
    return tensor, probabilities, int(indices[0]), float(entropy), top_five


def gradcam_overlay(model, tensor, image, target_index):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image

    cam = GradCAM(model=model, target_layers=[model.features[-1]])
    try:
        grayscale = cam(
            input_tensor=tensor,
            targets=[ClassifierOutputTarget(target_index)],
        )[0]
    finally:
        cam.activations_and_grads.release()
    rgb = np.asarray(image.resize((224, 224))).astype(np.float32) / 255.0
    return show_cam_on_image(rgb, grayscale, use_rgb=True)


def show_home():
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">AI-POWERED RICE HEALTH ASSISTANT</div>
      <h1>Smarter Rice Care,<br><span>Powered by AI</span></h1>
      <p>Screen rice leaf images with an explainable deep-learning model.
      Upload a photo or capture one with your camera to get started.</p>
      <p><b>KrishiMitra</b> · Research-powered · Explainable · Farmer-focused</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Welcome to KrishiMitra")
    st.write("A farmer-oriented research prototype for screening ten rice leaf categories.")
    cols = st.columns(4)
    cards = [
        ("🌿 Disease screening", "Classifies ten supported rice leaf categories."),
        ("⚡ Lightweight model", "Uses MobileNetV3-Small for image classification."),
        ("🔎 Visual explanation", "Grad-CAM highlights influential image regions."),
        ("📊 Reliability indicators", "Shows confidence and predictive entropy."),
    ]
    for col, (heading, description) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="feature"><h4>{heading}</h4><p>{description}</p></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    if st.button("📷 Start disease detection", type="primary", use_container_width=False):
        st.session_state["main_navigation"] = "Detect Disease"
        st.rerun()


def render_prediction(image: Image.Image):
    if not MODEL_PATH.is_file():
        st.error(
            f"Model checkpoint not found: `{MODEL_PATH}`. "
            "Check that models/centralized_dataset2_best.pth exists in your repository."
        )
        return

    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        with st.spinner("Analyzing the rice leaf image..."):
            tensor, probs, pred_index, entropy, top_five = predict(image, model)

        pred_slug = CLASS_NAMES[pred_index]
        confidence = float(probs[pred_index]) * 100
        normalized_entropy = entropy / float(np.log(len(CLASS_NAMES)))

        st.success("Image analysis completed")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted category", DISPLAY[pred_slug])
        m2.metric("Confidence", f"{confidence:.2f}%")
        m3.metric("Normalized entropy", f"{normalized_entropy:.4f}")

        st.subheader("Class probability analysis")
        for slug, probability in sorted(
            [(CLASS_NAMES[i], float(probs[i])) for i in range(10)],
            key=lambda item: item[1], reverse=True
        ):
            st.write(f"**{DISPLAY[slug]}** — {probability * 100:.2f}%")
            st.progress(probability)

        with st.expander("View top five predictions"):
            for slug, probability in top_five:
                st.write(f"{DISPLAY[slug]}: {probability * 100:.2f}%")

        st.subheader("Explainable AI — Grad-CAM")
        try:
            overlay = gradcam_overlay(model, tensor, image, pred_index)
            st.image(overlay, caption=f"Grad-CAM for {DISPLAY[pred_slug]}", use_container_width=True)
        except Exception as error:
            st.warning(f"Grad-CAM could not be generated: {error}")

        st.subheader("About the predicted category")
        st.write(GUIDE[DISPLAY[pred_slug]])
        st.warning(
            "This is an AI-assisted research screening result, not a confirmed diagnosis. "
            "Predictions may be wrong. Verify symptoms with a qualified agricultural "
            "expert before making crop-treatment decisions."
        )
    except Exception as error:
        st.error(f"Model loading or prediction failed: {error}")


def show_detection():
    st.header("📷 Detect Rice Leaf Disease")
    st.write("Choose how you want to provide the rice leaf image.")

    upload_tab, camera_tab = st.tabs(["📁 Upload a photo", "📸 Capture with camera"])

    with upload_tab:
        st.subheader("Upload from your device")
        uploaded = st.file_uploader(
            "Choose a rice leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            key="upload_rice_image",
            help="Use a clear, well-lit image showing one rice leaf.",
        )
        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Selected rice leaf image", use_container_width=True)
                st.caption(f"Image dimensions: {image.width} × {image.height}")
                if st.button("🔍 Analyze uploaded image", type="primary", key="analyze_upload"):
                    render_prediction(image)
            except Exception as error:
                st.error(f"Could not read the uploaded image: {error}")

    with camera_tab:
        st.subheader("Capture a photo using your camera")
        st.caption(
            "Allow camera access when your browser asks. Position one rice leaf clearly "
            "inside the camera view, then capture the photo."
        )
        camera_photo = st.camera_input(
            "Open camera and capture rice leaf",
            key="rice_leaf_camera",
        )
        if camera_photo is not None:
            try:
                image = Image.open(camera_photo).convert("RGB")
                st.image(image, caption="Captured rice leaf image", use_container_width=True)
                st.caption(f"Image dimensions: {image.width} × {image.height}")
                if st.button("🔍 Analyze captured image", type="primary", key="analyze_camera"):
                    render_prediction(image)
            except Exception as error:
                st.error(f"Could not process the camera image: {error}")


def show_guide():
    st.header("🌾 Rice Disease Guide")
    st.write("Choose a category to view its general symptom description.")
    selected = st.selectbox("Select disease or category", list(DISPLAY.values()))
    st.markdown(f"### {selected}")
    st.write(GUIDE[selected])
    st.divider()
    st.subheader("All ten supported categories")
    cols = st.columns(2)
    for index, (_, name) in enumerate(DISPLAY.items()):
        with cols[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(GUIDE[name])


def show_about():
    st.header("ℹ️ About KrishiMitra")
    st.write(
        "KrishiMitra presents the FedRice-XAI research workflow through a "
        "farmer-oriented interface. The image classifier uses MobileNetV3-Small "
        "to screen rice leaf images across ten supported classes."
    )
    st.subheader("Research components")
    st.markdown("""
    - **Image classification:** MobileNetV3-Small.
    - **Federated learning experiments:** FedAvg and FedProx under IID and Non-IID settings.
    - **Personalization research:** client-specific model experiments.
    - **Explainability:** Grad-CAM visual explanations.
    - **Uncertainty analysis:** predictive entropy.
    """)
    st.warning(
        "This deployment runs the centralized ten-class checkpoint. The federated "
        "experiments are research results; a live federated client/server network "
        "is not included in this application."
    )


# Sidebar navigation and prominent interactive navigation bar
PAGES = ["Home", "Detect Disease", "Disease Guide", "About"]
if "main_navigation" not in st.session_state:
    st.session_state["main_navigation"] = "Home"

with st.sidebar:
    st.markdown("## 🌾 KrishiMitra")
    st.caption("Rice leaf health assistant")
    st.markdown("**Quick navigation**")
    st.caption("Use the interactive menu at the top of the page to switch sections.")
    st.divider()
    st.caption("Model status")
    st.write("🟢 Checkpoint found" if MODEL_PATH.is_file() else "🟠 Checkpoint not found")
    st.caption(f"Device: {DEVICE}")

st.markdown("""
<div class="hero">
  <div class="eyebrow">KRISHIMITRA • RICE HEALTH ASSISTANT</div>
  <h1>Welcome to <span>KrishiMitra</span></h1>
  <p>AI-assisted rice leaf disease screening and explainable predictions.</p>
</div>
""", unsafe_allow_html=True)

page = st.radio(
    "Main navigation",
    PAGES,
    horizontal=True,
    key="main_navigation",
    label_visibility="collapsed",
    format_func=lambda p: {
        "Home": "🏠 Home",
        "Detect Disease": "📷 Detect Disease",
        "Disease Guide": "🌿 Disease Guide",
        "About": "ℹ️ About",
    }[p],
)

st.divider()

if page == "Home":
    show_home()
elif page == "Detect Disease":
    show_detection()
elif page == "Disease Guide":
    show_guide()
else:
    show_about()

st.divider()
st.caption(
    "KrishiMitra · FedRice-XAI research prototype · "
    "AI predictions should be verified by an agricultural expert."
)

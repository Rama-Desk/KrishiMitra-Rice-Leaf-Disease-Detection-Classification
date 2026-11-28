import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

st.set_page_config(
    page_title="FedRice-XAI | Rice Leaf Disease Classification",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------- Model setup -----------------------------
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
    "hispa": "Hispa", "normal": "Normal", "tungro": "Tungro",
}
GUIDE = {
    "Bacterial Leaf Blight": "Yellowing and drying may appear along leaf edges.",
    "Bacterial Leaf Streak": "Thin, streak-like marks may develop along the leaf.",
    "Bacterial Panicle Blight": "Panicles may become discoloured and grains may develop poorly.",
    "Blast": "Look for spindle-shaped spots or lesions on the leaf.",
    "Brown Spot": "Brown spots or patches may appear across the leaf surface.",
    "Dead Heart": "The central shoot may dry out or become discoloured.",
    "Downy Mildew": "Pale or yellowish streaks may appear on the leaves.",
    "Hispa": "Feeding damage may leave scraped or whitish areas.",
    "Normal": "The model did not identify one of the target disease patterns.",
    "Tungro": "Plants may show yellowing, stunted growth or leaf discolouration.",
}
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
ASSET_DIR = Path(__file__).parent / "assets"
HERO_IMAGE = ASSET_DIR / "rice_field_hero.jpg"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ----------------------------- Exact reference styling -----------------------------
st.markdown("""
<style>
:root { --green:#08743b; --dark:#073d2d; --light:#eaf6eb; --line:#e2eee6; }
.stApp { background:#f6faf7; color:var(--dark); }
.block-container { max-width:1600px; padding:0 2.2rem 2.5rem; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none !important; }
header[data-testid="stHeader"] { background:transparent; }
.topbar {
  display:flex; align-items:center; justify-content:space-between; gap:22px;
  background:#fff; padding:14px 2.8rem; margin:0 -2.2rem 0;
  border-bottom:1px solid #e8eee9;
}
.brand { display:flex; align-items:center; gap:12px; min-width:330px; }
.brand-leaf { font-size:36px; line-height:1; }
.brand-title { font-size:27px; font-weight:850; letter-spacing:-1px; color:#073d2d; }
.brand-sub { border-left:2px solid #c9d8cf; padding-left:18px; margin-left:8px;
  font-size:15px; color:#173e31; white-space:nowrap; }
.hero-wrap {
  display:grid; grid-template-columns: 1fr 1.16fr; min-height:395px;
  background:linear-gradient(110deg,#fbfdfb 0%,#eef8ef 100%);
  border-bottom:1px solid #e6eee8; overflow:hidden;
}
.hero-copy { padding:42px 34px 32px 3rem; align-self:center; }
.hero-pill { display:inline-block; background:#dff2e1; color:#07542f; padding:10px 20px;
  border-radius:24px; font-weight:750; font-size:15px; margin-bottom:16px; }
.hero-title { font-size:clamp(36px,4vw,56px); line-height:1.04; letter-spacing:-1.7px;
  font-weight:850; color:#063b2b; margin:0 0 16px; }
.hero-underline { width:275px; height:5px; border-radius:6px; background:#79c84e; margin:0 0 18px; }
.hero-description { font-size:18px; line-height:1.5; color:#173e31; max-width:620px; }
.hero-photo { min-height:395px; background-size:cover; background-position:center; }
.feature-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:18px; padding:22px 0 26px; }
.feature-card { background:#fff; border:1px solid #edf2ee; border-radius:21px; padding:22px;
  min-height:120px; display:flex; align-items:flex-start; gap:16px;
  box-shadow:0 8px 22px rgba(11,65,37,.045); }
.feature-icon { background:#edf7ee; border-radius:17px; width:68px; height:68px; flex:none;
  display:flex; align-items:center; justify-content:center; font-size:31px; color:#08743b; }
.feature-card h3 { margin:0 0 6px; font-size:17px; color:#073d2d; font-weight:800; }
.feature-card p { margin:0; color:#59685f; font-size:14px; line-height:1.45; }
.classes-panel { background:#fff; border:1px solid #dfebe3; border-radius:24px; padding:22px 26px;
  box-shadow:0 8px 22px rgba(11,65,37,.035); }
.classes-heading { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:18px; }
.classes-heading h2 { margin:0; color:#073d2d; font-size:27px; font-weight:850; }
.class-grid { display:grid; grid-template-columns:repeat(10, minmax(0,1fr)); gap:12px; }
.class-tile { border:1px solid #e0e9e3; border-radius:14px; overflow:hidden; background:#fff; text-align:center; }
.class-tile .leaf-band { height:65px; background:linear-gradient(135deg,#75b900,#1c710e 55%,#a6c933); }
.class-tile .class-name { min-height:54px; display:flex; align-items:center; justify-content:center;
  padding:7px 4px; color:#0b2f23; font-size:12px; font-weight:750; line-height:1.2; }
.section-nav { background:#fff; padding:12px 0 10px; border-bottom:1px solid #e8eee9; }
div[data-testid="stRadio"] > label { display:none; }
div[role="radiogroup"] { display:flex; justify-content:flex-end; gap:8px; flex-wrap:wrap; }
div[role="radiogroup"] label { padding:8px 16px; border-radius:12px; color:#0a3426; font-weight:700; }
div[role="radiogroup"] label:has(input:checked) { background:#18864b; color:white; }
div[role="radiogroup"] label:has(input:checked) p { color:white !important; }
div[data-testid="stFileUploader"], div[data-testid="stCameraInput"] {
  background:#f8fcf8; border:1px dashed #a7cdb0; border-radius:15px; padding:14px;
}
div.stButton>button { border-radius:12px; min-height:2.8rem; font-weight:700; }
div.stButton>button[kind="primary"] { background:#08743b; border-color:#08743b; color:white; }
div[data-testid="stMetric"] { background:white; border:1px solid #e1ebe4; border-radius:14px; padding:14px; }
@media(max-width:950px) {
 .topbar { flex-wrap:wrap; padding:14px 1rem; }
 .brand { min-width:0; flex-wrap:wrap; }
 .hero-wrap { grid-template-columns:1fr; }
 .hero-copy { padding:30px 24px; }
 .hero-photo { min-height:240px; }
 .feature-grid { grid-template-columns:repeat(2,1fr); }
 .class-grid { grid-template-columns:repeat(5,1fr); }
 .block-container { padding-left:1rem; padding-right:1rem; }
}
@media(max-width:560px) {
 .feature-grid { grid-template-columns:1fr; }
 .class-grid { grid-template-columns:repeat(2,1fr); }
 .brand-sub { border:0; padding:0; margin:0; }
}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Navigation -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"

st.markdown("""
<div class="topbar">
  <div class="brand">
    <div class="brand-leaf">🌾</div>
    <div class="brand-title">FedRice-XAI</div>
    <div class="brand-sub">Rice Leaf Disease Classification</div>
  </div>
</div>
""", unsafe_allow_html=True)

selected_page = st.radio(
    "Navigation",
    ["Home", "Detect Disease", "Disease Guide", "About"],
    horizontal=True,
    key="page",
    label_visibility="collapsed",
    format_func=lambda p: {
        "Home":"⌂  Home",
        "Detect Disease":"▣  Detect Disease",
        "Disease Guide":"▤  Disease Guide",
        "About":"ⓘ  About",
    }[p],
)

# ----------------------------- Inference helpers -----------------------------
@st.cache_resource(show_spinner="Loading the trained rice-leaf model...")
def load_model(path_str, mtime):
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

def analyse_image(image):
    if not MODEL_PATH.is_file():
        st.error(f"Model file not found: `{MODEL_PATH}`. Check the models folder in your repository.")
        return
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        x = PREPROCESS(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        with st.spinner("Analysing your rice leaf photo..."):
            with torch.no_grad():
                logits = model(x)
                probabilities = torch.softmax(logits, dim=1)[0]
                entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-10))).sum()
                top_values, top_indices = torch.topk(probabilities, 5)

        predicted = CLASS_NAMES[int(top_indices[0])]
        confidence = float(probabilities[int(top_indices[0])]) * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Most likely result", DISPLAY[predicted.replace("_", " ").title()] if False else {
            "bacterial_leaf_blight":"Bacterial Leaf Blight",
            "bacterial_leaf_streak":"Bacterial Leaf Streak",
            "bacterial_panicle_blight":"Bacterial Panicle Blight",
            "blast":"Blast","brown_spot":"Brown Spot","dead_heart":"Dead Heart",
            "downy_mildew":"Downy Mildew","hispa":"Hispa","normal":"Normal","tungro":"Tungro"
        }[predicted])
        m2.metric("Model confidence", f"{confidence:.2f}%")
        m3.metric("Normalized entropy", f"{float(entropy / np.log(10)):.4f}")

        st.subheader("Prediction details")
        for idx in torch.argsort(probabilities, descending=True):
            score = float(probabilities[int(idx)])
            st.write(f"**{CLASS_NAMES[int(idx)].replace('_',' ').title()}** · {score*100:.2f}%")
            st.progress(score)

        with st.expander("View top five predictions"):
            for value, idx in zip(top_values, top_indices):
                st.write(f"{CLASS_NAMES[int(idx)].replace('_',' ').title()} — {float(value)*100:.2f}%")

        st.subheader("Visual explanation — Grad-CAM")
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
            from pytorch_grad_cam.utils.image import show_cam_on_image
            cam = GradCAM(model=model, target_layers=[model.features[-1]])
            try:
                heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(top_indices[0]))])[0]
            finally:
                cam.activations_and_grads.release()
            rgb = np.asarray(image.resize((224,224))).astype(np.float32)/255.0
            st.image(show_cam_on_image(rgb, heatmap, use_rgb=True),
                     caption="Leaf regions that influenced the model's result", use_container_width=True)
        except Exception as exc:
            st.warning(f"Grad-CAM is not available for this image: {exc}")

        st.info("This is an AI-assisted screening result, not a confirmed diagnosis. Please check the plant with a qualified agriculture expert before deciding on crop treatment.")
    except Exception as exc:
        st.error(f"Unable to analyse this image: {exc}")

# ----------------------------- Pages -----------------------------
if selected_page == "Home":
    hero_bg = ""
    if HERO_IMAGE.exists():
        hero_bg = f"background-image:linear-gradient(90deg,rgba(255,255,255,.02),rgba(255,255,255,0)),url('data:image/jpeg;base64,{__import__('base64').b64encode(HERO_IMAGE.read_bytes()).decode()}');"
    st.markdown(f"""
    <div class="hero-wrap">
      <div class="hero-copy">
        <div class="hero-pill">⚙ AI-Powered Education Tool</div>
        <div class="hero-title">Identify and Classify<br>Rice Leaf Diseases</div>
        <div class="hero-underline"></div>
        <div class="hero-description">Upload a rice leaf image and explore the model's disease prediction, confidence score and visual explanation.</div>
      </div>
      <div class="hero-photo" style="{hero_bg}"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="feature-grid">
      <div class="feature-card"><div class="feature-icon">◎</div><div><h3>Accurate Classification</h3><p>Identify one of 10 rice leaf categories.</p></div></div>
      <div class="feature-card"><div class="feature-icon">▱</div><div><h3>Lightweight &amp; Efficient</h3><p>Fast and resource-friendly MobileNetV3 model.</p></div></div>
      <div class="feature-card"><div class="feature-icon">◉</div><div><h3>Explainable Result</h3><p>See important leaf areas with Grad-CAM.</p></div></div>
      <div class="feature-card"><div class="feature-icon">♧</div><div><h3>Reliable Prediction</h3><p>Review prediction confidence and uncertainty.</p></div></div>
    </div>
    """, unsafe_allow_html=True)

    names = list(DISPLAY.values())
    st.markdown('<div class="classes-panel"><div class="classes-heading"><h2>🌿 10 Supported Classes</h2></div><div class="class-grid">', unsafe_allow_html=True)
    tiles = ""
    for name in names:
        tiles += f'<div class="class-tile"><div class="leaf-band"></div><div class="class-name">{name}</div></div>'
    st.markdown(tiles + "</div></div>", unsafe_allow_html=True)
    st.write("")
    if st.button("Detect Disease Now  →", type="primary"):
        st.session_state.page = "Detect Disease"
        st.rerun()

elif selected_page == "Detect Disease":
    st.title("Detect Rice Leaf Disease")
    st.write("Choose how you would like to add your rice leaf image.")
    source = st.radio(
        "Image source",
        ["Browse Photo", "Take Photo"],
        horizontal=True,
        key="image_source",
        label_visibility="collapsed",
        format_func=lambda x: "📁  Browse Photo" if x == "Browse Photo" else "📷  Take Photo",
    )
    st.write("")
    if source == "Browse Photo":
        photo = st.file_uploader("Browse a rice leaf photo", type=["jpg","jpeg","png","webp"], key="browse_photo")
        if photo:
            image = Image.open(photo).convert("RGB")
            left, right = st.columns([1,1])
            with left:
                st.image(image, caption="Selected rice leaf photo", use_container_width=True)
            with right:
                st.write(f"Image dimensions: {image.width} × {image.height}")
                if st.button("Analyse Photo", type="primary", key="analyse_browse", use_container_width=True):
                    analyse_image(image)
    else:
        st.write("Your camera stays off until you choose to open it.")
        if "camera_enabled" not in st.session_state:
            st.session_state.camera_enabled = False
        if not st.session_state.camera_enabled:
            if st.button("Open Camera", type="primary", key="open_camera"):
                st.session_state.camera_enabled = True
                st.rerun()
        else:
            if st.button("Close Camera", key="close_camera"):
                st.session_state.camera_enabled = False
                st.session_state.pop("camera_photo", None)
                st.rerun()
            photo = st.camera_input("Take a rice leaf photo", key="camera_photo")
            if photo:
                image = Image.open(photo).convert("RGB")
                left, right = st.columns([1,1])
                with left:
                    st.image(image, caption="Captured rice leaf photo", use_container_width=True)
                with right:
                    st.write(f"Image dimensions: {image.width} × {image.height}")
                    if st.button("Analyse Photo", type="primary", key="analyse_camera", use_container_width=True):
                        analyse_image(image)

elif selected_page == "Disease Guide":
    st.title("Rice Leaf Disease Guide")
    st.write("Choose a category to read a short description of symptoms that may be seen.")
    for slug in CLASS_NAMES:
        label = DISPLAY[slug]
        with st.expander(label):
            st.write(GUIDE[label])

else:
    st.title("About FedRice-XAI")
    st.write("FedRice-XAI is a research framework for rice leaf disease classification using deep learning, federated learning experiments and explainable AI.")
    st.write("This application currently serves the centralized ten-class model. Federated experiments are research results; a live federated client/server service is not included in this deployment.")
    st.caption("Research prototype · Verify predictions with an agriculture expert.")

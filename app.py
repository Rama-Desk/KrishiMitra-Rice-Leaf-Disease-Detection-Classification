import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

# ============================================================
# KrishiMitra | Rice Leaf Health Assistant
# ============================================================
st.set_page_config(
    page_title="KrishiMitra | Rice Leaf Health Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASS_NAMES = [
    "bacterial_leaf_blight", "bacterial_leaf_streak",
    "bacterial_panicle_blight", "blast", "brown_spot",
    "dead_heart", "downy_mildew", "hispa", "normal", "tungro",
]
DISPLAY_NAMES = {
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "bacterial_panicle_blight": "Bacterial Panicle Blight",
    "blast": "Blast", "brown_spot": "Brown Spot",
    "dead_heart": "Dead Heart", "downy_mildew": "Downy Mildew",
    "hispa": "Hispa", "normal": "Healthy / Normal", "tungro": "Tungro",
}
DISEASE_GUIDE = {
    "Bacterial Leaf Blight": "Yellowing and drying patterns may occur along leaf margins.",
    "Bacterial Leaf Streak": "Narrow streak-like lesions may appear on leaf blades.",
    "Bacterial Panicle Blight": "Panicle symptoms can include discoloration and poor grain development.",
    "Blast": "Lesions may have characteristic spindle-shaped patterns.",
    "Brown Spot": "Brown lesions or spots may appear on leaf surfaces.",
    "Dead Heart": "The central shoot may dry or become discolored.",
    "Downy Mildew": "Pale or yellowish streaking can appear on leaves.",
    "Hispa": "Feeding damage can produce scraped or whitish leaf areas.",
    "Healthy / Normal": "The model did not identify one of its ten target disease patterns.",
    "Tungro": "Plants may show yellowing, stunting or leaf discoloration.",
}
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --------------------------- Visual style ---------------------------
st.markdown("""
<style>
.stApp {background:#f7f9f7;color:#20352a}
.block-container {max-width:1220px;padding-top:1rem;padding-bottom:2.5rem}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"] {display:none !important}
header[data-testid="stHeader"] {background:transparent}
.km-header {display:flex;align-items:center;gap:12px;padding:8px 0 15px;border-bottom:1px solid #e3e9e4;margin-bottom:12px}
.km-logo {font-size:30px}
.km-brand {font-size:25px;font-weight:800;color:#173c29;letter-spacing:-.5px}
.km-sub {font-size:13px;color:#68766c;margin-left:8px;padding-left:14px;border-left:1px solid #cfd9d1}
.hero {background:#eef4ef;border:1px solid #dfe8e0;border-radius:18px;padding:32px 34px;margin:12px 0 22px}
.hero-kicker {font-size:11px;font-weight:750;letter-spacing:1.5px;color:#4f765b;text-transform:uppercase}
.hero h1 {font-size:clamp(34px,4vw,50px);line-height:1.12;color:#173c29;margin:10px 0}
.hero p {font-size:16px;line-height:1.6;color:#5e6d62;max-width:760px;margin-bottom:0}
.section-note {color:#68766c;font-size:14px}
.feature-card {height:100%;min-height:125px;background:#fff;border:1px solid #e3e9e4;border-radius:14px;padding:17px}
.feature-card h4 {font-size:16px;color:#234532;margin:0 0 8px}
.feature-card p {font-size:13px;color:#68766c;line-height:1.5;margin:0}
div[role="radiogroup"] {display:flex;gap:8px;padding:7px;background:#edf2ed;border:1px solid #e0e7e1;border-radius:12px;width:fit-content}
div[role="radiogroup"] label {padding:8px 18px;border-radius:9px}
div[role="radiogroup"] label:has(input:checked) {background:#315d3d;color:white}
div[role="radiogroup"] label:has(input:checked) p {color:white !important}
div[data-testid="stFileUploader"],div[data-testid="stCameraInput"] {background:#fff;border:1px dashed #b9c8bb;border-radius:12px;padding:12px}
div.stButton>button {border-radius:9px;min-height:2.6rem;font-weight:650;border:1px solid #d6dfd7}
div.stButton>button[kind="primary"] {background:#315d3d;border-color:#315d3d;color:white}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e2e8e3;border-radius:12px;padding:13px}
.km-step {background:#fff;border:1px solid #e2e8e3;border-radius:12px;padding:16px;margin:7px 0}
.km-step strong {color:#315d3d}
.km-footer {border-top:1px solid #e3e9e4;padding-top:14px;color:#778178;font-size:12px;text-align:center}
</style>
""", unsafe_allow_html=True)

# --------------------------- Model and prediction ---------------------------
@st.cache_resource(show_spinner="Loading the trained rice-leaf model...")
def load_model(checkpoint_path: str, checkpoint_mtime: float):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        checkpoint = {k.removeprefix("module."): v for k, v in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    model.to(DEVICE).eval()
    return model


def predict_image(image, model):
    tensor = IMAGE_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probabilities, 5)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-10))).sum()
    top_five = [(CLASS_NAMES[int(i)], float(v)) for v, i in zip(values, indices)]
    return tensor, probabilities, int(indices[0]), float(entropy), top_five


def show_prediction(image):
    if not MODEL_PATH.is_file():
        st.error(
            f"Model checkpoint not found at `{MODEL_PATH}`. "
            "Check that models/centralized_dataset2_best.pth is in your repository."
        )
        return
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        with st.spinner("Analysing the photo. This may take a moment..."):
            tensor, probabilities, pred_idx, entropy, top_five = predict_image(image, model)

        slug = CLASS_NAMES[pred_idx]
        name = DISPLAY_NAMES[slug]
        confidence = float(probabilities[pred_idx]) * 100
        normalized_entropy = entropy / float(np.log(len(CLASS_NAMES)))

        st.success("The image analysis is complete.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Most likely category", name)
        c2.metric("Model confidence", f"{confidence:.2f}%")
        c3.metric("Normalized entropy", f"{normalized_entropy:.4f}")

        st.subheader("Prediction breakdown")
        st.caption("The bars show how the model distributed its scores across the ten categories.")
        for idx in np.argsort([float(probabilities[i]) for i in range(10)])[::-1]:
            score = float(probabilities[idx])
            st.write(f"**{DISPLAY_NAMES[CLASS_NAMES[idx]]}** · {score * 100:.2f}%")
            st.progress(score)

        with st.expander("View the top five predictions"):
            for class_slug, score in top_five:
                st.write(f"{DISPLAY_NAMES[class_slug]}: {score * 100:.2f}%")

        st.subheader("Visual explanation")
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.image import show_cam_on_image
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

            cam = GradCAM(model=model, target_layers=[model.features[-1]])
            try:
                grayscale = cam(
                    input_tensor=tensor,
                    targets=[ClassifierOutputTarget(pred_idx)],
                )[0]
            finally:
                cam.activations_and_grads.release()
            rgb = np.asarray(image.resize((224, 224))).astype(np.float32) / 255.0
            overlay = show_cam_on_image(rgb, grayscale, use_rgb=True)
            st.image(overlay, caption="Grad-CAM view of image regions that influenced the prediction.", use_container_width=True)
        except Exception as error:
            st.warning(f"The visual explanation could not be generated: {error}")

        st.subheader("What this category can look like")
        st.write(DISEASE_GUIDE[name])
        st.warning(
            "Disclaimer: This is an AI-assisted screening result, not a confirmed agricultural diagnosis. "
            "The model can make mistakes, especially with unclear images or symptoms outside its training data. "
            "Please consult a qualified agriculture officer or plant-health expert before taking crop-treatment decisions."
        )
    except Exception as error:
        st.error(f"Could not complete the analysis: {error}")


# --------------------------- Header and navigation ---------------------------
st.markdown("""
<div class="km-header">
  <div class="km-logo">🌾</div>
  <div class="km-brand">KrishiMitra</div>
  <div class="km-sub">Rice Leaf Health Assistant</div>
</div>
""", unsafe_allow_html=True)

PAGES = ["Home", "Detect Disease", "User Guide", "About KrishiMitra"]
if "km_page" not in st.session_state:
    st.session_state.km_page = "Home"

page = st.radio(
    "Main navigation",
    PAGES,
    horizontal=True,
    key="km_page",
    label_visibility="collapsed",
    format_func=lambda p: {
        "Home": "⌂  Home",
        "Detect Disease": "◎  Detect Disease",
        "User Guide": "▤  User Guide",
        "About KrishiMitra": "ⓘ  About",
    }[p],
)
st.divider()

# --------------------------- Home ---------------------------
if page == "Home":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">AI-assisted rice leaf screening</div>
      <h1>Understand Your Rice Leaf.<br>Take the Next Step with Care.</h1>
      <p>Choose a clear photo of a rice leaf or take a new one. KrishiMitra will compare it with ten supported categories and show the model's result, confidence and an optional visual explanation.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("What you can do with KrishiMitra")
    feature_cols = st.columns(4)
    feature_data = [
        ("Add a leaf photo", "Browse an image from your device or take a photo with your camera."),
        ("Check 10 categories", "Screen for nine disease categories and one healthy category."),
        ("Understand the result", "Review the leading prediction and the scores for each category."),
        ("See an explanation", "View a Grad-CAM image showing regions that influenced the model, when available."),
    ]
    for col, (heading, desc) in zip(feature_cols, feature_data):
        with col:
            st.markdown(f'<div class="feature-card"><h4>{heading}</h4><p>{desc}</p></div>', unsafe_allow_html=True)

    st.write("")
    if st.button("Start checking a rice leaf  →", type="primary"):
        st.session_state.km_page = "Detect Disease"
        st.rerun()

    st.subheader("Categories supported by the model")
    class_cols = st.columns(5)
    for i, label in enumerate(DISPLAY_NAMES.values()):
        with class_cols[i % 5]:
            st.caption(label)

# --------------------------- Detect Disease ---------------------------
elif page == "Detect Disease":
    st.title("Check a rice leaf photo")
    st.write("Choose one of the two options. The camera will stay closed unless you select Take Photo and then press Open Camera.")

    source = st.radio(
        "Choose how to add your photo",
        ["Browse Photo", "Take Photo"],
        horizontal=True,
        key="km_photo_source",
        label_visibility="collapsed",
        format_func=lambda x: "📁  Browse Photo" if x == "Browse Photo" else "📷  Take Photo",
    )
    st.write("")

    if source == "Browse Photo":
        st.subheader("Browse a photo from your device")
        photo = st.file_uploader(
            "Choose a rice leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            help="For a clearer result, use a well-lit photo with one leaf in focus.",
            key="km_upload",
        )
        if photo is not None:
            try:
                image = Image.open(photo).convert("RGB")
                left, right = st.columns([1.1, 0.9])
                with left:
                    st.image(image, caption="Photo selected for analysis", use_container_width=True)
                with right:
                    st.markdown("**Photo details**")
                    st.write(f"Size: {image.width} × {image.height} pixels")
                    st.write(f"File type: {photo.type or 'Image'}")
                    if st.button("Analyse this photo", type="primary", use_container_width=True, key="km_analyse_upload"):
                        show_prediction(image)
            except Exception as error:
                st.error(f"This file could not be opened as an image: {error}")
        else:
            st.info("Select Browse files to choose a photo. Nothing is analysed until you press the Analyse button.")

    else:
        st.subheader("Take a new photo")
        st.write("When you are ready, press Open Camera. Your browser may ask you to allow camera access.")
        if "km_camera_is_open" not in st.session_state:
            st.session_state.km_camera_is_open = False

        if not st.session_state.km_camera_is_open:
            if st.button("Open Camera", type="primary", key="km_open_camera"):
                st.session_state.km_camera_is_open = True
                st.rerun()
            st.caption("Camera status: closed")
        else:
            if st.button("Close Camera", key="km_close_camera"):
                st.session_state.km_camera_is_open = False
                st.session_state.pop("km_camera_photo", None)
                st.rerun()

            photo = st.camera_input("Capture a rice leaf photo", key="km_camera_photo")
            if photo is not None:
                try:
                    image = Image.open(photo).convert("RGB")
                    left, right = st.columns([1.1, 0.9])
                    with left:
                        st.image(image, caption="Captured photo", use_container_width=True)
                    with right:
                        st.markdown("**Photo details**")
                        st.write(f"Size: {image.width} × {image.height} pixels")
                        st.write("Source: device camera")
                        if st.button("Analyse this photo", type="primary", use_container_width=True, key="km_analyse_camera"):
                            show_prediction(image)
                except Exception as error:
                    st.error(f"The captured photo could not be processed: {error}")

# --------------------------- User Guide ---------------------------
elif page == "User Guide":
    st.title("How to use KrishiMitra")
    st.write("Follow these steps to check a rice leaf photo. You can move through the guide at your own pace.")

    guide_steps = [
        ("Step 1 — Choose a photo", "Open Detect Disease. Select Browse Photo to choose an existing JPG, JPEG, PNG or WEBP image. For a new photo, select Take Photo, press Open Camera, allow camera access if asked, and capture the leaf."),
        ("Step 2 — Check the preview", "Look at the preview before continuing. Use a clear, well-lit image where the rice leaf is visible and in focus. Avoid blurry photos, very dark images or pictures with several leaves overlapping."),
        ("Step 3 — Start the analysis", "Press Analyse this photo. KrishiMitra loads the trained MobileNetV3-Small model and processes the image. Wait for the result to appear; do not refresh the page while it is running."),
        ("Step 4 — Read the result", "The most likely category is shown with a model confidence score. The probability breakdown shows scores for all ten categories. These scores describe the model's output; they are not a guarantee that the prediction is correct."),
        ("Step 5 — View the explanation", "If Grad-CAM is available, an overlay highlights image regions that influenced the model's prediction. Use it as a visual aid, not as proof that a particular symptom is present."),
        ("Step 6 — Decide what to do next", "Compare the result with the actual plant and seek advice from a local agriculture officer or qualified plant-health expert before applying any treatment."),
    ]

    for title, detail in guide_steps:
        with st.expander(title, expanded=False):
            st.write(detail)

    st.divider()
    st.subheader("Important disclaimer")
    st.warning(
        "KrishiMitra is a research prototype for AI-assisted image screening. It does not provide a confirmed diagnosis, "
        "guarantee disease detection, or prescribe pesticides or other treatments. Image quality, lighting, crop variety, "
        "field conditions and diseases not represented in the training data can affect results. Always verify with a qualified "
        "agricultural expert before taking crop-protection decisions."
    )

# --------------------------- About ---------------------------
else:
    st.title("About KrishiMitra")
    st.write(
        "KrishiMitra is a farmer-oriented interface developed to make the FedRice-XAI rice leaf disease research easier to explore. "
        "A user can provide a rice leaf image, receive a ten-category model prediction and inspect supporting model information."
    )

    st.subheader("Why KrishiMitra was developed")
    st.write(
        "Rice diseases can affect crop health and yield. Image-based machine-learning research can help screen visible leaf patterns. "
        "KrishiMitra presents this research in a simple workflow so users can try an image and understand what the model predicts."
    )

    st.subheader("How the system works")
    st.markdown("""
    1. **Image input:** The user browses a photo or captures one using the device camera.
    2. **Preprocessing:** The image is converted to RGB, resized to 224 × 224 pixels and normalized using ImageNet mean and standard deviation.
    3. **Classification:** A trained MobileNetV3-Small model produces scores for ten categories.
    4. **Prediction display:** The app shows the leading category, confidence, class probability scores and predictive entropy.
    5. **Explainability:** Grad-CAM is used to create a visual explanation of image regions that influenced the prediction, when the dependency and runtime support it.
    """)

    st.subheader("Supported categories")
    for category in DISPLAY_NAMES.values():
        st.markdown(f"- {category}")

    st.subheader("Research foundation — FedRice-XAI")
    st.write(
        "The wider research project studies rice leaf disease classification and explores federated learning methods such as FedAvg and FedProx "
        "under IID and Non-IID data settings, personalized federated learning, explainable AI and uncertainty analysis."
    )
    st.info(
        "Deployment scope: this Streamlit application currently performs inference with the centralized ten-class checkpoint. "
        "The federated-learning experiments are research work; a live federated client/server network is not included in this deployment."
    )

    st.subheader("Technology used")
    st.markdown("""
    - **Python** — application and model code.
    - **Streamlit** — interactive web interface.
    - **PyTorch and Torchvision** — model inference and image preprocessing.
    - **MobileNetV3-Small** — trained image-classification architecture.
    - **Pillow and NumPy** — image handling and numerical operations.
    - **pytorch-grad-cam** — Grad-CAM visual explanation.
    """)

st.divider()
st.markdown(
    '<div class="km-footer">KrishiMitra · FedRice-XAI research prototype · '
    'AI results should be verified by a qualified agricultural expert.</div>',
    unsafe_allow_html=True,
)

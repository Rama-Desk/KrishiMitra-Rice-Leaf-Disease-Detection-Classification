import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

# ============================================================
# KrishiMitra | AI-assisted rice leaf health screening
# ============================================================
st.set_page_config(
    page_title="KrishiMitra | Rice Leaf Health Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------- Configuration ---------------------------
CLASS_NAMES = [
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
]

DISPLAY_NAMES = {
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "bacterial_leaf_streak": "Bacterial Leaf Streak",
    "bacterial_panicle_blight": "Bacterial Panicle Blight",
    "blast": "Blast",
    "brown_spot": "Brown Spot",
    "dead_heart": "Dead Heart",
    "downy_mildew": "Downy Mildew",
    "hispa": "Hispa",
    "normal": "Healthy / Normal",
    "tungro": "Tungro",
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
    "Healthy / Normal": "No target disease pattern is identified by the model.",
    "Tungro": "Plants may show yellowing, stunting or leaf discoloration.",
}

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# --------------------------- Styling ---------------------------
st.markdown(
    """
    <style>
    :root {
        --km-green: #176b3a;
        --km-green-dark: #104d2a;
        --km-green-soft: #eaf4ed;
        --km-border: #dce8df;
        --km-text: #193629;
        --km-muted: #66786d;
    }
    .stApp {
        background: #f7faf7;
        color: var(--km-text);
    }
    .block-container {
        max-width: 1240px;
        padding-top: 1.25rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #f0f6f1;
        border-right: 1px solid #dce8df;
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 5px 0 15px 0;
    }
    .brand-mark {
        width: 46px;
        height: 46px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #176b3a;
        color: white;
        font-size: 25px;
    }
    .brand-name {
        color: #153d27;
        font-size: 22px;
        font-weight: 800;
        line-height: 1.1;
    }
    .brand-sub {
        color: #6b7c70;
        font-size: 11px;
        margin-top: 4px;
        letter-spacing: .5px;
    }
    .hero {
        background: linear-gradient(115deg, #e7f3e9 0%, #f6faf6 58%, #edf6ef 100%);
        border: 1px solid #d9e9dc;
        border-radius: 24px;
        padding: 36px 38px;
        margin: 5px 0 22px 0;
    }
    .hero-kicker {
        color: #287746;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    .hero-title {
        color: #153d27;
        font-size: clamp(34px, 4.4vw, 55px);
        font-weight: 800;
        line-height: 1.08;
        margin: 12px 0;
    }
    .hero-title span { color: #25814a; }
    .hero-copy {
        color: #627568;
        font-size: 16px;
        max-width: 720px;
        line-height: 1.65;
    }
    .section-eyebrow {
        color: #287746;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }
    .feature-card {
        background: white;
        border: 1px solid var(--km-border);
        border-radius: 17px;
        padding: 19px;
        min-height: 132px;
        box-shadow: 0 3px 12px rgba(20, 65, 35, .035);
    }
    .feature-card h4 {
        color: #19492d;
        font-size: 16px;
        margin: 8px 0 7px 0;
    }
    .feature-card p {
        color: #718176;
        font-size: 13px;
        line-height: 1.5;
        margin: 0;
    }
    .feature-icon { font-size: 23px; }
    .info-panel {
        background: #ffffff;
        border: 1px solid var(--km-border);
        border-radius: 17px;
        padding: 18px 20px;
    }
    div[data-testid="stFileUploader"],
    div[data-testid="stCameraInput"] {
        background: #f5faf6;
        border: 1px dashed #9fc8a9;
        border-radius: 15px;
        padding: 14px;
    }
    div.stButton > button {
        border-radius: 11px;
        min-height: 2.75rem;
        font-weight: 650;
        border: 1px solid #cfe1d2;
    }
    div.stButton > button[kind="primary"] {
        background: #176b3a;
        color: white;
        border-color: #176b3a;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #104d2a;
        border-color: #104d2a;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e0eae2;
        border-radius: 14px;
        padding: 14px 15px;
    }
    div[role="radiogroup"] {
        display: flex;
        gap: 8px;
        padding: 8px;
        background: #edf4ee;
        border: 1px solid #dce8df;
        border-radius: 15px;
        width: fit-content;
    }
    div[role="radiogroup"] label {
        padding: 9px 22px;
        border-radius: 10px;
        background: #ffffff;
        border: 1px solid #dce8df;
    }
    div[role="radiogroup"] label:has(input:checked) {
        background: #176b3a;
        border-color: #176b3a;
        color: #ffffff;
    }
    div[role="radiogroup"] label:has(input:checked) p {
        color: #ffffff !important;
    }
    .footer-note {
        color: #78877d;
        font-size: 12px;
        text-align: center;
        padding-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------- Model ---------------------------
@st.cache_resource(show_spinner="Loading the trained MobileNetV3 model...")
def load_model(checkpoint_path: str, checkpoint_mtime: float):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        checkpoint = {
            key.removeprefix("module."): value
            for key, value in checkpoint.items()
        }

    model.load_state_dict(checkpoint, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


def predict_image(image: Image.Image, model):
    tensor = IMAGE_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        top_values, top_indices = torch.topk(probabilities, k=5)
        entropy = -(
            probabilities * torch.log(probabilities.clamp_min(1e-10))
        ).sum()

    top_five = [
        (CLASS_NAMES[int(index)], float(value))
        for value, index in zip(top_values, top_indices)
    ]
    return tensor, probabilities, int(top_indices[0]), float(entropy), top_five


def create_gradcam(model, tensor, image, target_index):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cam = GradCAM(model=model, target_layers=[model.features[-1]])
    try:
        grayscale_cam = cam(
            input_tensor=tensor,
            targets=[ClassifierOutputTarget(target_index)],
        )[0]
    finally:
        cam.activations_and_grads.release()

    rgb = np.asarray(image.resize((224, 224))).astype(np.float32) / 255.0
    return show_cam_on_image(rgb, grayscale_cam, use_rgb=True)


# --------------------------- Page content ---------------------------
def render_home():
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">AI-powered rice health assistant</div>
          <div class="hero-title">Smarter Rice Care,<br><span>Powered by AI</span></div>
          <div class="hero-copy">
            Screen rice leaf images with an explainable deep-learning model.
            Upload a photograph or capture one directly using your device camera.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-eyebrow">Welcome to KrishiMitra</div>', unsafe_allow_html=True)
    st.subheader("A simple way to screen rice leaf images")
    st.write(
        "KrishiMitra is a research prototype designed to make rice leaf image "
        "classification easier to explore. It supports ten disease and healthy categories."
    )

    feature_data = [
        ("📷", "Upload or capture", "Choose an existing photo or take a new picture with your camera."),
        ("🌿", "10-class screening", "Classifies supported rice leaf disease and healthy categories."),
        ("🔎", "Visual explanation", "Grad-CAM can highlight image regions that influence the prediction."),
        ("📊", "Prediction indicators", "Review model confidence, class probabilities and predictive entropy."),
    ]
    columns = st.columns(4)
    for column, (icon, title, description) in zip(columns, feature_data):
        with column:
            st.markdown(
                f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
                f'<h4>{title}</h4><p>{description}</p></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown(
        '<div class="info-panel"><b>Getting started</b><br>'
        'Open <b>Detect Disease</b> from the navigation menu. Select Upload Photo '
        'or Live Camera, preview your image, and press Analyze.</div>',
        unsafe_allow_html=True,
    )


def render_results(image: Image.Image):
    if not MODEL_PATH.is_file():
        st.error(
            f"Model checkpoint not found: `{MODEL_PATH}`. "
            "Confirm that `models/centralized_dataset2_best.pth` is present in your GitHub repository."
        )
        return

    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        with st.spinner("Analyzing the rice leaf image..."):
            tensor, probabilities, predicted_index, entropy, top_five = predict_image(
                image, model
            )

        predicted_slug = CLASS_NAMES[predicted_index]
        predicted_name = DISPLAY_NAMES[predicted_slug]
        confidence = float(probabilities[predicted_index]) * 100
        normalized_entropy = entropy / float(np.log(len(CLASS_NAMES)))

        st.success("Image analysis completed")
        metric_columns = st.columns(3)
        metric_columns[0].metric("Predicted category", predicted_name)
        metric_columns[1].metric("Confidence", f"{confidence:.2f}%")
        metric_columns[2].metric("Normalized entropy", f"{normalized_entropy:.4f}")

        st.subheader("Class probability analysis")
        for index in np.argsort(
            [float(probabilities[i]) for i in range(len(CLASS_NAMES))]
        )[::-1]:
            score = float(probabilities[index])
            st.write(f"**{DISPLAY_NAMES[CLASS_NAMES[index]]}** — {score * 100:.2f}%")
            st.progress(score)

        with st.expander("View top five predictions"):
            for slug, score in top_five:
                st.write(f"{DISPLAY_NAMES[slug]} — {score * 100:.2f}%")

        st.subheader("Explainable AI | Grad-CAM")
        try:
            overlay = create_gradcam(model, tensor, image, predicted_index)
            st.image(
                overlay,
                caption=f"Grad-CAM visualization for {predicted_name}",
                use_container_width=True,
            )
        except Exception as error:
            st.warning(f"Grad-CAM could not be generated: {error}")

        st.subheader("About this predicted category")
        st.write(DISEASE_GUIDE[predicted_name])
        st.warning(
            "This is an AI-assisted research screening result, not a confirmed "
            "agricultural diagnosis. The model can make mistakes. Verify symptoms "
            "with a qualified agricultural expert before making crop-treatment decisions."
        )
    except Exception as error:
        st.error(f"Model loading or prediction failed: {error}")


def render_detection():
    st.markdown('<div class="section-eyebrow">Image analysis</div>', unsafe_allow_html=True)
    st.title("Detect Rice Leaf Disease")
    st.write(
        "Choose how you want to provide your rice leaf image. "
        "You can browse an existing photo or take a new photo."
    )

    # A single horizontal choice bar, matching the original KrishiMitra green UI.
    image_method = st.radio(
        "Choose image source",
        ["Browse Photo", "Take Photo"],
        horizontal=True,
        key="km_image_method",
        label_visibility="collapsed",
        format_func=lambda option: (
            "📁  Browse Photo" if option == "Browse Photo"
            else "📷  Take Photo"
        ),
    )

    st.write("")

    if image_method == "Browse Photo":
        st.markdown("#### Browse a photo from your device")
        uploaded_file = st.file_uploader(
            "Select a rice leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            key="km_upload",
            help="Choose a clear, well-lit photo of one rice leaf.",
        )

        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                preview_col, details_col = st.columns([1.15, 0.85])
                with preview_col:
                    st.image(
                        image,
                        caption="Selected rice leaf photo",
                        use_container_width=True,
                    )
                with details_col:
                    st.markdown("#### Photo details")
                    st.write(f"**Dimensions:** {image.width} × {image.height}")
                    st.write(f"**Format:** {uploaded_file.type or 'Image'}")
                    if st.button(
                        "Analyze Photo",
                        type="primary",
                        use_container_width=True,
                        key="km_analyze_upload",
                    ):
                        render_results(image)
            except Exception as error:
                st.error(f"Could not open the selected photo: {error}")
        else:
            st.info("Browse and select a photo to continue.")

    else:
        st.markdown("#### Take a photo with your device camera")
        st.caption(
            "The camera will remain closed until you click Open Camera. "
            "Your browser may ask you to allow camera access."
        )

        if "km_camera_enabled" not in st.session_state:
            st.session_state["km_camera_enabled"] = False

        if not st.session_state["km_camera_enabled"]:
            if st.button(
                "📷  Open Camera",
                type="primary",
                use_container_width=False,
                key="km_open_camera",
            ):
                st.session_state["km_camera_enabled"] = True
                st.rerun()
            st.info("Camera is closed. Click Open Camera when you are ready.")
        else:
            if st.button(
                "Close Camera",
                use_container_width=False,
                key="km_close_camera",
            ):
                st.session_state["km_camera_enabled"] = False
                st.session_state.pop("km_camera_capture", None)
                st.rerun()

            camera_photo = st.camera_input(
                "Capture a rice leaf photo",
                key="km_camera_capture",
            )

            if camera_photo is not None:
                try:
                    image = Image.open(camera_photo).convert("RGB")
                    preview_col, details_col = st.columns([1.15, 0.85])
                    with preview_col:
                        st.image(
                            image,
                            caption="Captured rice leaf photo",
                            use_container_width=True,
                        )
                    with details_col:
                        st.markdown("#### Photo details")
                        st.write(f"**Dimensions:** {image.width} × {image.height}")
                        st.write("**Source:** Device camera")
                        if st.button(
                            "Analyze Photo",
                            type="primary",
                            use_container_width=True,
                            key="km_analyze_camera",
                        ):
                            render_results(image)
                except Exception as error:
                    st.error(f"Could not process the captured photo: {error}")


def render_disease_guide():
    st.markdown('<div class="section-eyebrow">Reference information</div>', unsafe_allow_html=True)
    st.title("Rice Disease Guide")
    st.write(
        "Select a category to view a short general symptom description. "
        "These descriptions are informational and are not a diagnosis."
    )
    selected = st.selectbox("Choose a disease or category", list(DISPLAY_NAMES.values()))
    st.markdown(f"### {selected}")
    st.write(DISEASE_GUIDE[selected])

    st.divider()
    st.subheader("All supported categories")
    columns = st.columns(2)
    for index, name in enumerate(DISPLAY_NAMES.values()):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(DISEASE_GUIDE[name])


def render_about():
    st.markdown('<div class="section-eyebrow">Project information</div>', unsafe_allow_html=True)
    st.title("About KrishiMitra")
    st.write(
        "KrishiMitra presents the FedRice-XAI research workflow through a "
        "farmer-oriented interface. The deployed image classifier uses MobileNetV3-Small "
        "to screen rice leaf images across ten supported classes."
    )
    st.subheader("Research components")
    st.markdown(
        """
        - **Image classification:** MobileNetV3-Small.
        - **Federated learning experiments:** FedAvg and FedProx under IID and Non-IID settings.
        - **Personalization research:** client-specific model experiments.
        - **Explainability:** Grad-CAM visual explanations.
        - **Uncertainty analysis:** predictive entropy.
        """
    )
    st.warning(
        "This deployment currently runs the centralized ten-class checkpoint. "
        "The federated experiments are research results; a live federated "
        "client/server network is not included in this application."
    )


# --------------------------- Navigation and app shell ---------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">🌾</div>
          <div>
            <div class="brand-name">KrishiMitra</div>
            <div class="brand-sub">RICE LEAF HEALTH ASSISTANT</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**Application status**")
    if MODEL_PATH.is_file():
        st.success("Model checkpoint found", icon="✅")
    else:
        st.error("Model checkpoint missing", icon="⚠️")
    st.caption(f"Compute device: {DEVICE}")
    st.divider()
    st.caption("Research prototype powered by FedRice-XAI.")

st.markdown(
    """
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
      <div>
        <div style="font-size:13px;color:#6a7b70;font-weight:700;letter-spacing:1px;">KRISHIMITRA</div>
        <div style="font-size:25px;font-weight:800;color:#173d28;">Rice Health Assistant</div>
      </div>
      <div style="font-size:12px;color:#627568;background:#edf5ef;border:1px solid #dce8df;padding:8px 13px;border-radius:20px;">
        AI-assisted screening
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = ["Home", "Detect Disease", "Disease Guide", "About"]
if "km_page" not in st.session_state:
    st.session_state["km_page"] = "Home"

selected_page = st.radio(
    "Main menu",
    PAGES,
    horizontal=True,
    key="km_page",
    label_visibility="collapsed",
    format_func=lambda page: {
        "Home": "🏠  Home",
        "Detect Disease": "📷  Detect Disease",
        "Disease Guide": "🌿  Disease Guide",
        "About": "ℹ️  About",
    }[page],
)

st.divider()

if selected_page == "Home":
    render_home()
elif selected_page == "Detect Disease":
    render_detection()
elif selected_page == "Disease Guide":
    render_disease_guide()
else:
    render_about()

st.divider()
st.markdown(
    '<div class="footer-note">KrishiMitra · FedRice-XAI research prototype · '
    'AI predictions should be verified by an agricultural expert.</div>',
    unsafe_allow_html=True,
)

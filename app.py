import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

# ------------------------------------------------------------
# KrishiMitra - Streamlit application
# ------------------------------------------------------------
st.set_page_config(
    page_title="KrishiMitra | Rice Leaf Disease Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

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

DISPLAY = {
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

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        ),
    ]
)

st.markdown(
    """
    <style>
    .stApp { background: #fbfdfb; color: #153322; }
    .block-container { max-width: 1180px; padding-top: 1.4rem; padding-bottom: 3rem; }
    .hero {
        padding: 2.2rem 2rem; border-radius: 24px;
        background: linear-gradient(115deg,#edf8ef,#f9fcf8);
        border: 1px solid #dcefe1; margin-bottom: 1.2rem;
    }
    .eyebrow { color:#237344; font-size:12px; font-weight:800; letter-spacing:2px; }
    .hero h1 { font-size:clamp(32px,4vw,52px); line-height:1.12; color:#123d25; margin:.5rem 0; }
    .hero h1 span { color:#21834a; }
    .hero p { color:#63766a; font-size:16px; }
    .feature {
        padding:17px; border:1px solid #e2ece4; border-radius:15px;
        background:white; min-height:118px; margin-bottom: .5rem;
    }
    .feature h4 { color:#17472a; margin:0 0 8px; font-size:16px; }
    .feature p { color:#718074; font-size:13px; margin:0; }
    div[data-testid="stFileUploader"] {
        background:#f7fcf8; border:1px dashed #9ac9a5;
        padding:14px; border-radius:14px;
    }
    .result {
        background:#f1f9f3; padding:18px; border-radius:14px;
        border:1px solid #dcefe1;
    }
    div.stButton > button[kind="primary"] {
        background:#21834a; border-color:#21834a; color:white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained MobileNetV3 model...")
def load_model(path_str: str, modified_time: float):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)

    checkpoint = torch.load(
        path_str,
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


def run_prediction(image: Image.Image, model):
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probabilities, 5)
        entropy = -(
            probabilities * torch.log(probabilities.clamp_min(1e-10))
        ).sum()

    top_five = [
        (CLASS_NAMES[int(index)], float(value))
        for value, index in zip(values, indices)
    ]
    return tensor, probabilities, int(indices[0]), float(entropy), top_five


def make_gradcam(model, tensor, target_index):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cam = GradCAM(
        model=model,
        target_layers=[model.features[-1]],
    )
    try:
        grayscale = cam(
            input_tensor=tensor,
            targets=[ClassifierOutputTarget(target_index)],
        )[0]
    finally:
        cam.activations_and_grads.release()
    return grayscale


def show_home():
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">AI-POWERED RICE HEALTH ASSISTANT</div>
            <h1>Identify and Classify<br><span>Rice Leaf Diseases</span></h1>
            <p>Upload a rice leaf image to receive an AI-assisted classification,
            prediction confidence and a visual explanation.</p>
            <p><b>KrishiMitra</b> · Research-powered · Explainable · Farmer-focused</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Welcome to KrishiMitra")
    st.write(
        "KrishiMitra is a research prototype that helps screen rice leaf images "
        "for ten supported disease and healthy categories."
    )

    feature_columns = st.columns(4)
    features = [
        ("10-class detection", "Classifies supported rice leaf categories."),
        ("MobileNetV3-Small", "Uses a lightweight deep-learning architecture."),
        ("Grad-CAM explanation", "Highlights image regions that influence a prediction."),
        ("Prediction indicators", "Displays confidence and predictive entropy."),
    ]
    for column, (title, description) in zip(feature_columns, features):
        with column:
            st.markdown(
                f'<div class="feature"><h4>{title}</h4><p>{description}</p></div>',
                unsafe_allow_html=True,
            )

    st.info("Use the menu above to open Detect Disease, Disease Guide or About.")


def show_detection():
    st.header("🌿 Detect Rice Leaf Disease")
    st.write(
        "Upload a clear image of one rice leaf. For best results, use a well-lit "
        "photo with the leaf clearly visible."
    )
    st.caption(f"Compute device: {DEVICE}")

    uploaded_file = st.file_uploader(
        "Select a rice leaf image",
        type=["jpg", "jpeg", "png", "webp"],
        key="rice_leaf_upload",
    )

    if uploaded_file is None:
        st.info("Choose an image to begin. Supported formats: JPG, JPEG, PNG and WEBP.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as error:
        st.error(f"The uploaded file could not be opened as an image: {error}")
        return

    image_column, details_column = st.columns([1.15, 0.85])
    with image_column:
        st.image(image, caption="Uploaded rice leaf", use_container_width=True)
    with details_column:
        st.subheader("Image details")
        st.write(f"**Dimensions:** {image.width} × {image.height}")
        st.write(f"**Format:** {uploaded_file.type or 'Image'}")
        st.write(f"**Model file:** `{MODEL_PATH.as_posix()}`")

    if st.button(
        "🔍 Analyze Rice Leaf",
        type="primary",
        use_container_width=True,
        key="analyze_rice_leaf",
    ):
        if not MODEL_PATH.is_file():
            st.error(
                f"Model checkpoint not found at `{MODEL_PATH}`. "
                "Confirm that models/centralized_dataset2_best.pth is committed "
                "to your GitHub repository."
            )
            return

        try:
            model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
            with st.spinner("Analyzing the image..."):
                tensor, probabilities, prediction_index, entropy, top_five = (
                    run_prediction(image, model)
                )

            predicted_class = CLASS_NAMES[prediction_index]
            confidence = float(probabilities[prediction_index]) * 100
            normalized_entropy = entropy / float(np.log(len(CLASS_NAMES)))

            st.success("Analysis completed")
            metric_columns = st.columns(3)
            metric_columns[0].metric(
                "Predicted category", DISPLAY[predicted_class]
            )
            metric_columns[1].metric("Confidence", f"{confidence:.2f}%")
            metric_columns[2].metric(
                "Normalized entropy", f"{normalized_entropy:.4f}"
            )

            st.subheader("Class probability analysis")
            for class_name, probability in sorted(
                [
                    (CLASS_NAMES[index], float(probabilities[index]))
                    for index in range(len(CLASS_NAMES))
                ],
                key=lambda item: item[1],
                reverse=True,
            ):
                st.write(f"**{DISPLAY[class_name]}** — {probability * 100:.2f}%")
                st.progress(probability)

            with st.expander("View top five predictions"):
                for class_name, probability in top_five:
                    st.write(f"{DISPLAY[class_name]}: {probability * 100:.2f}%")

            st.subheader("Explainable AI — Grad-CAM")
            try:
                heatmap = make_gradcam(model, tensor, prediction_index)
                from pytorch_grad_cam.utils.image import show_cam_on_image

                resized_rgb = (
                    np.asarray(image.resize((224, 224))).astype(np.float32) / 255.0
                )
                overlay = show_cam_on_image(
                    resized_rgb,
                    heatmap,
                    use_rgb=True,
                )
                st.image(
                    overlay,
                    caption=f"Grad-CAM explanation for {DISPLAY[predicted_class]}",
                    use_container_width=True,
                )
            except Exception as error:
                st.warning(f"Grad-CAM could not be generated: {error}")

            st.subheader("What this result means")
            st.write(GUIDE[DISPLAY[predicted_class]])
            st.warning(
                "This is an AI-assisted research screening result, not a confirmed "
                "agricultural diagnosis. Image predictions can be wrong. Verify "
                "symptoms with a qualified local agricultural expert before making "
                "crop-treatment decisions."
            )

        except Exception as error:
            st.error(f"Model loading or prediction failed: {error}")


def show_disease_guide():
    st.header("🌾 Rice Disease Guide")
    st.write(
        "Select a category to view a short symptom description. These descriptions "
        "are general guidance and are not a substitute for expert diagnosis."
    )

    selected_name = st.selectbox(
        "Choose a disease or category",
        list(DISPLAY.values()),
        key="disease_guide_select",
    )
    st.subheader(selected_name)
    st.write(GUIDE[selected_name])

    st.divider()
    st.subheader("All supported categories")
    guide_columns = st.columns(2)
    for index, (slug, name) in enumerate(DISPLAY.items()):
        with guide_columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.write(GUIDE[name])


def show_about():
    st.header("About KrishiMitra")
    st.write(
        "KrishiMitra presents the FedRice-XAI research workflow through a "
        "farmer-oriented interface. The classification model uses MobileNetV3-Small "
        "to analyze rice leaf images across ten supported classes."
    )
    st.subheader("Research components")
    st.markdown(
        """
        - **Image classification:** MobileNetV3-Small.
        - **Federated learning research:** FedAvg and FedProx under IID and Non-IID settings.
        - **Personalization research:** client-specific model experiments.
        - **Explainability:** Grad-CAM visual explanations.
        - **Uncertainty analysis:** predictive entropy.
        """
    )
    st.warning(
        "This deployment currently runs the centralized ten-class checkpoint. "
        "The FedAvg, FedProx and personalized federated-learning experiments are "
        "research results; a live federated client/server network is not included."
    )
    st.caption("KrishiMitra · FedRice-XAI research prototype")


# Functional navigation: each radio option is clickable and switches page content.
st.markdown("### 🌾 KrishiMitra")
selected_page = st.radio(
    "Main menu",
    ["Home", "Detect Disease", "Disease Guide", "About"],
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)

st.divider()

if selected_page == "Home":
    show_home()
elif selected_page == "Detect Disease":
    show_detection()
elif selected_page == "Disease Guide":
    show_disease_guide()
elif selected_page == "About":
    show_about()

st.divider()
st.caption(
    "KrishiMitra is a research prototype. Predictions should be verified by an "
    "agricultural expert."
)

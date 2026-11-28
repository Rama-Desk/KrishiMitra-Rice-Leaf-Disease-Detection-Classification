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

# ---------------------------------------------------------------
# Disease guidance (general, non-prescriptive field information)
# ---------------------------------------------------------------
GUIDE = {
    "bacterial_leaf_blight": dict(
        kind="Bacterial",
        summary="Leaves dry out from the tip and edges, turning yellow and then straw-coloured.",
        signs=[
            "Water-soaked, yellowish stripes starting at the leaf tip or edges and running down the blade",
            "Wavy yellow-to-white margins as the stripe widens",
            "Milky or yellow droplets on young lesions early in the morning",
            "Whole leaves may wilt and roll in young plants",
        ],
        favours="Warm, humid weather, heavy rain and wind, leaf wounds, and too much nitrogen fertiliser.",
        care=[
            "Split nitrogen into smaller doses instead of one heavy application",
            "Drain fields that stay flooded for long periods",
            "Keep bunds and channels free of weeds and diseased straw",
            "Use clean seed and ask about resistant varieties for the next season",
        ],
        expert="Stripes are spreading quickly, or young plants are wilting.",
        lookalike="Bacterial Leaf Streak, and leaf drying caused by water or nutrient stress.",
    ),
    "bacterial_leaf_streak": dict(
        kind="Bacterial",
        summary="Thin, dark, water-soaked streaks run between the leaf veins.",
        signs=[
            "Narrow, dark-green streaks between veins that turn yellow-brown",
            "Small amber droplets on the streaks in humid mornings",
            "Streaks can join together, giving the leaf a scorched look",
        ],
        favours="Warm, wet weather, dense crops and heavy nitrogen use.",
        care=[
            "Avoid excess nitrogen and very dense planting",
            "Remove weeds and volunteer rice that can carry the bacteria",
            "Use healthy seed and avoid moving water from affected plots",
        ],
        expert="Streaks cover many leaves, or you are unsure whether it is blight or streak.",
        lookalike="Bacterial Leaf Blight, which starts at the leaf tip and edges rather than between veins.",
    ),
    "bacterial_panicle_blight": dict(
        kind="Bacterial",
        summary="Grains in the panicle turn pale or discoloured and fail to fill properly.",
        signs=[
            "Grains turn grey-white to straw colour, often starting at the base",
            "Panicles stay upright because grains are empty or poorly filled",
            "The leaves and stem usually look green and healthy",
        ],
        favours="High night temperatures during flowering, seed carrying the bacteria, and excess nitrogen.",
        care=[
            "Choose clean, healthy seed from a trusted source",
            "Avoid excess nitrogen",
            "Ask your local office about planting dates that avoid the hottest flowering period",
        ],
        expert="Many panicles are empty or discoloured at flowering or grain filling.",
        lookalike="Damage from heat, drought, insects or other grain problems.",
    ),
    "blast": dict(
        kind="Fungal",
        summary="Diamond-shaped spots with grey centres appear on leaves, and the disease can reach the neck of the panicle.",
        signs=[
            "Spindle or diamond-shaped spots with a grey-white centre and brown edge",
            "Spots that grow and join, drying whole leaves",
            "Dark, broken neck below the panicle (neck blast), causing empty grains",
        ],
        favours="Long periods of leaf wetness, heavy dew, cool nights, and high nitrogen.",
        care=[
            "Apply nitrogen in balanced, split doses",
            "Avoid dense planting and keep the field well ventilated",
            "Use resistant varieties and healthy seed where available",
            "Scout often, since blast can move fast in humid spells",
        ],
        expert="Spots are spreading, or the crop is nearing flowering and weather is damp.",
        lookalike="Brown Spot, which has rounder spots, usually without the pointed diamond shape.",
    ),
    "brown_spot": dict(
        kind="Fungal",
        summary="Round to oval brown spots appear on leaves, often when plants are short of nutrients.",
        signs=[
            "Small, round to oval brown spots, often with a yellow halo",
            "Spots with a darker brown border and lighter centre as they age",
            "Dark spots on grains in heavier infections",
        ],
        favours="Nutrient-poor soil, especially low potassium or nitrogen, drought stress and infected seed.",
        care=[
            "Improve soil nutrition with locally advised fertiliser rates",
            "Keep water supply steady, avoiding repeated drought stress",
            "Use clean seed and remove infected crop residue after harvest",
        ],
        expert="Many leaves are affected, or the crop looks stunted overall.",
        lookalike="Blast, whose spots are more pointed and diamond-shaped.",
    ),
    "dead_heart": dict(
        kind="Insect damage",
        summary="The central shoot dries out and turns brown. This is commonly caused by stem borer larvae feeding inside the stem.",
        signs=[
            "The central whorl leaf dries and turns brown while outer leaves stay green",
            "The dry shoot pulls out easily from the plant",
            "A small tunnel or larva inside the stem base",
        ],
        favours="Young crops in the vegetative stage, especially where stem borers are active.",
        care=[
            "Gently test a dried shoot: if it pulls out easily, look for tunnels or larvae",
            "Remove and destroy affected tillers early",
            "Keep fields weed-free and plough in stubble after harvest",
            "Walk the field regularly to count how many tillers are affected",
        ],
        expert="More than a few tillers are affected. Ask about the right insect-control step and timing.",
        lookalike="Drying from water shortage, root problems or other stem diseases.",
    ),
    "downy_mildew": dict(
        kind="Fungus-like",
        summary="Pale yellow streaks and stunted, twisted plants, often in waterlogged fields.",
        signs=[
            "Pale yellow or whitish streaks and patches on young leaves",
            "Stunted plants with twisted or crinkled leaf tips",
            "Plants may look like they have 'crazy top' growth",
        ],
        favours="Waterlogged or flooded fields, especially early in the season.",
        care=[
            "Improve drainage so water does not stand for long periods",
            "Level fields well to avoid low, wet patches",
            "Keep weeds, especially grassy ones, under control",
        ],
        expert="Patches are growing, or many plants are stunted or distorted.",
        lookalike="Nutrient deficiency yellowing, and Tungro.",
    ),
    "hispa": dict(
        kind="Insect pest",
        summary="A small beetle and its larvae scrape the leaf surface, leaving white streaks.",
        signs=[
            "Narrow white or silvery streaks running along the leaf",
            "Leaf tips that look papery, whitish and dried",
            "Small blue-black spiny beetles on leaves, and larvae mining inside",
        ],
        favours="Young crops with dense, lush growth and heavy nitrogen use.",
        care=[
            "Look for adult beetles on the leaves, especially in the early morning",
            "Remove weeds and grasses around the field",
            "Avoid excess nitrogen that makes growth very soft and lush",
            "Hand-picking or clipping damaged leaf tips can help in small plots",
        ],
        expert="Damage covers many plants. Ask about the right insect-control step.",
        lookalike="Leaf drying from sun scorch or other leaf-feeding insects.",
    ),
    "normal": dict(
        kind="Healthy",
        summary="No sign of the nine target patterns was found in this photo.",
        signs=[
            "Even green colour with no streaks, spots or patches",
            "Firm, upright leaves with no scraping, tunnels or twisting",
        ],
        favours="Steady water, balanced nutrition and regular field walks.",
        care=[
            "Keep scouting the field every few days, especially after rain",
            "Check plants in different parts of the field, not just one spot",
            "If anything changes, take another photo and check again",
        ],
        expert="You see damage in the field that the photo does not show.",
        lookalike="Early symptoms may not be visible yet, and the model only knows ten categories.",
    ),
    "tungro": dict(
        kind="Viral",
        summary="A virus spread by green leafhoppers turns leaves yellow-orange and stunts the plant.",
        signs=[
            "Leaves turn yellow to orange, starting from the tip",
            "Plants are shorter than neighbours and produce fewer tillers",
            "Leaves may have rust-coloured speckles",
        ],
        favours="Leafhopper activity, staggered planting dates and nearby infected plants.",
        care=[
            "Remove and destroy infected plants early, away from the field",
            "Plant at the same time as neighbouring farms where possible",
            "Ask about resistant varieties and leafhopper control",
        ],
        expert="Yellowing is spreading. Tungro cannot be cured once a plant is infected, so early advice matters.",
        lookalike="Nutrient deficiency yellowing, and Downy Mildew.",
    ),
}

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

KIND_CLASS = {
    "Bacterial": "k-bact", "Fungal": "k-fung", "Insect damage": "k-pest",
    "Insect pest": "k-pest", "Fungus-like": "k-fung", "Viral": "k-viral",
    "Healthy": "k-ok",
}

# --------------------------- Visual style ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Figtree:wght@400;500;600;700&display=swap');
:root{--paddy:#1e4d36;--leaf:#3d7a50;--mist:#f2f6f1;--straw:#e3b94a;--ink:#1b2b22;--muted:#5d6e63;--line:#dbe5da;--card:#ffffff;--warn:#fff4d9;--warn-line:#ecd28b}
html,body,.stApp,[class*="css"]{font-family:'Figtree',system-ui,-apple-system,'Segoe UI',sans-serif}
.stApp{background:var(--mist);color:var(--ink)}
.block-container{max-width:1160px;padding-top:1.1rem;padding-bottom:2rem}
#MainMenu,footer,[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stToolbar"]{display:none !important}
header[data-testid="stHeader"]{background:transparent;height:0}
h1,h2,h3{font-family:'Fraunces',Georgia,serif !important;color:var(--paddy);letter-spacing:-.01em;font-weight:600}
h1{font-size:2.1rem !important}
h2,h3{font-size:1.4rem !important}
p,li{line-height:1.65}
a:focus-visible,button:focus-visible,input:focus-visible,label:focus-within{outline:3px solid var(--straw) !important;outline-offset:2px}

/* brand bar */
.km-top{display:flex;align-items:center;gap:12px;padding:6px 0 14px}
.km-top svg{flex:none}
.km-brand{font-family:'Fraunces',Georgia,serif;font-size:1.6rem;font-weight:600;color:var(--paddy)}
.km-tag{font-size:.88rem;color:var(--muted);padding-left:14px;margin-left:4px;border-left:1px solid var(--line)}

/* navigation (segmented radio) */
div[role="radiogroup"]{display:flex;flex-wrap:wrap;gap:4px;padding:5px;background:#e6eee5;border-radius:14px;width:fit-content;max-width:100%}
div[role="radiogroup"] label{margin:0;padding:8px 18px;border-radius:10px;cursor:pointer}
div[role="radiogroup"] label[data-baseweb="radio"]>div:first-child{display:none}
div[role="radiogroup"] label p{font-weight:600;font-size:.95rem;color:#3b4f42}
div[role="radiogroup"] label:has(input:checked){background:var(--paddy)}
div[role="radiogroup"] label:has(input:checked) p{color:#fff !important}
hr{border-color:var(--line) !important}

/* hero */
.hero{display:grid;grid-template-columns:1.35fr 1fr;gap:0;border-radius:22px;overflow:hidden;margin:18px 0 18px;background:var(--paddy)}
.hero-main{padding:44px 44px 40px;color:#eaf3ec;background:repeating-linear-gradient(100deg,rgba(255,255,255,.035) 0 2px,transparent 2px 22px),var(--paddy)}
.hero-main h1{color:#fff !important;font-size:clamp(2rem,4vw,3rem) !important;line-height:1.12;margin:0 0 14px;padding:0}
.hero-main p{font-size:1.06rem;max-width:520px;color:#d3e4d8;margin:0}
.hero-side{background:#f7faf5;padding:34px 34px}
.hero-side h4{font-family:'Fraunces',Georgia,serif;color:var(--paddy);font-size:1.15rem;margin:0 0 14px}
.mini{display:flex;gap:12px;margin-bottom:14px;align-items:flex-start}
.mini b{flex:none;width:28px;height:28px;border-radius:50%;background:var(--straw);color:var(--paddy);display:flex;align-items:center;justify-content:center;font-size:.9rem}
.mini span{font-size:.95rem;color:#2f4338;line-height:1.5}
@media(max-width:820px){.hero{grid-template-columns:1fr}.hero-main{padding:30px 24px}.hero-side{padding:24px}}

/* buttons */
div.stButton>button{border-radius:11px;min-height:2.8rem;font-weight:700;border:1px solid #cddacc;background:#fff;color:var(--paddy);padding:0 22px;width:100%}
div.stButton>button:hover{border-color:var(--leaf);color:var(--paddy)}
div.stButton>button[kind="primary"]{background:var(--paddy);border-color:var(--paddy);color:#fff}
div.stButton>button[kind="primary"]:hover{background:#17402c;color:#fff}
.home-cta div.stButton>button{width:auto}

/* plain columns */
.plain{border-top:3px solid var(--straw);padding-top:12px}
.plain h4{font-family:'Fraunces',Georgia,serif;color:var(--paddy);font-size:1.1rem;margin:0 0 6px}
.plain p{font-size:.95rem;color:var(--muted);margin:0}

/* chips and tags */
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}
.chip{background:#fff;border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:.88rem;color:#2d4236;font-weight:500}
.tag{display:inline-block;border-radius:999px;padding:3px 12px;font-size:.8rem;font-weight:700}
.k-bact{background:#e5eefb;color:#25508f}.k-fung{background:#f1e8fa;color:#69409a}.k-pest{background:#fbeadb;color:#9a5416}.k-viral{background:#fbe3e3;color:#9a2f2f}.k-ok{background:#dff2e3;color:#24663a}

/* panels */
.panel{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px 24px;margin-bottom:14px}
.panel h4{font-family:'Fraunces',Georgia,serif;color:var(--paddy);font-size:1.12rem;margin:0 0 10px}
.panel ul{margin:0;padding-left:1.1rem}
.panel li{margin-bottom:6px;color:#2f4338;font-size:.96rem}
.panel p{margin:0 0 8px;color:#2f4338;font-size:.96rem}
.soft{background:#eaf2e8;border:none}
.note{background:var(--warn);border:1px solid var(--warn-line);border-radius:14px;padding:14px 18px;color:#5b4710;font-size:.92rem;line-height:1.6}

/* tips */
.tip{display:flex;gap:10px;margin-bottom:10px;font-size:.94rem;color:#2f4338;line-height:1.5}
.tip i{flex:none;width:22px;height:22px;border-radius:50%;background:#dff2e3;color:var(--leaf);font-style:normal;font-weight:800;text-align:center;line-height:22px;font-size:.8rem}

/* uploader and camera */
div[data-testid="stFileUploader"] section,div[data-testid="stCameraInput"]{background:#fff;border:1.5px dashed #aac2ac;border-radius:14px}
div[data-testid="stImage"] img{border-radius:12px}

/* result */
.result{border-radius:20px;padding:26px 30px;display:grid;grid-template-columns:1fr auto;gap:18px;align-items:center;margin:8px 0 18px;border:1px solid var(--line);background:#fff}
.result.ok{border-left:8px solid var(--leaf)}.result.watch{border-left:8px solid var(--straw)}.result.unsure{border-left:8px solid #b9b9b9}
.result small{color:var(--muted);font-size:.85rem;font-weight:600}
.result h2{margin:2px 0 6px !important;font-size:2rem !important;padding:0}
.result p{margin:0;color:#3b4f42;max-width:620px}
.conf{text-align:center;min-width:130px}
.conf b{display:block;font-family:'Fraunces',Georgia,serif;font-size:2.4rem;color:var(--paddy);line-height:1}
.conf span{font-size:.85rem;font-weight:700;color:var(--muted)}
@media(max-width:700px){.result{grid-template-columns:1fr}.conf{text-align:left}}
.bar{margin-bottom:11px}
.bar-top{display:flex;justify-content:space-between;font-size:.92rem;color:#2f4338;margin-bottom:4px}
.bar-top.first{font-weight:700}
.bar-track{height:9px;background:#e8efe7;border-radius:6px;overflow:hidden}
.bar-fill{height:100%;background:#b8cdb9;border-radius:6px}
.bar-fill.first{background:var(--leaf)}

/* about */
.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:6px 0 14px}
.fact{background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.fact b{display:block;color:var(--paddy);font-size:1rem;margin-bottom:4px}
.fact span{font-size:.9rem;color:var(--muted);line-height:1.5}
@media(max-width:820px){.facts{grid-template-columns:1fr}}
.km-footer{border-top:1px solid var(--line);padding-top:14px;margin-top:18px;color:#77857b;font-size:.82rem;text-align:center}
@media(prefers-reduced-motion:reduce){*{transition:none !important;animation:none !important}}
</style>
""", unsafe_allow_html=True)


def h(markup: str):
    """Render a block of HTML safely on one line (avoids markdown code-block parsing)."""
    st.markdown(" ".join(line.strip() for line in markup.strip().splitlines()), unsafe_allow_html=True)


def li(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


LOGO = """
<svg width="38" height="38" viewBox="0 0 48 48" fill="none" aria-hidden="true">
<rect width="48" height="48" rx="12" fill="#1e4d36"/>
<path d="M24 41V15" stroke="#e3b94a" stroke-width="2.4" stroke-linecap="round"/>
<path d="M24 15c-3-1-4.5-4-4-7 3 1 4.500 4 4 7Zm0 0c3-1 4.500-4 4-7-3 1-4.500 4-4 7Z" fill="#e3b94a"/>
<path d="M24 24c-3.500-.5-6-3-6.500-6.500 3.500.5 6 3 6.500 6.500Zm0 0c3.500-.5 6-3 6.500-6.500-3.500.5-6 3-6.500 6.500Z" fill="#cfe6d3"/>
<path d="M24 33c-3.500-.5-6-3-6.500-6.500 3.500.5 6 3 6.500 6.500Zm0 0c3.500-.5 6-3 6.500-6.500-3.500.5-6 3-6.500 6.500Z" fill="#8cc29a"/>
</svg>
"""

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


def confidence_band(confidence: float):
    if confidence >= 85:
        return "High confidence"
    if confidence >= 60:
        return "Moderate confidence"
    return "Low confidence"


def go(page, guide=None):
    """Navigation callback (safe to change widget state here)."""
    st.session_state.km_page = page
    if guide:
        st.session_state.km_guide_choice = guide


def show_prediction(image):
    if not MODEL_PATH.is_file():
        st.error(
            f"The model file was not found at `{MODEL_PATH}`. "
            "Place `centralized_dataset2_best.pth` inside a `models` folder next to app.py."
        )
        return
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        with st.spinner("Looking closely at your photo..."):
            tensor, probabilities, pred_idx, entropy, top_five = predict_image(image, model)

        slug = CLASS_NAMES[pred_idx]
        name = DISPLAY_NAMES[slug]
        info = GUIDE[slug]
        confidence = float(probabilities[pred_idx]) * 100
        normalized_entropy = entropy / float(np.log(len(CLASS_NAMES)))
        band = confidence_band(confidence)

        # ---- Headline result
        if confidence < 60:
            tone, lead = "unsure", (
                "The model is not sure about this photo. Try again in daylight with one leaf filling the frame, "
                "and treat the result below as a rough hint only."
            )
        elif slug == "normal":
            tone, lead = "ok", (
                "This leaf looks healthy to the model. Keep checking your field regularly, "
                "since early symptoms may not show in a photo."
            )
        else:
            tone, lead = "watch", info["summary"]

        h(f"""
        <div class="result {tone}">
          <div>
            <small>Most likely result</small>
            <h2>{name}</h2>
            <p>{lead}</p>
          </div>
          <div class="conf"><b>{confidence:.0f}%</b><span>{band}</span></div>
        </div>
        """)

        # ---- Scores and visual explanation
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown("### What the model saw")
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
                a, b = st.columns(2)
                a.image(rgb, caption="Your photo")
                b.image(overlay, caption="Areas that mattered most")
                st.caption("Warmer colours (red and yellow) mark the parts of the leaf that influenced the result most.")
            except Exception as error:
                st.info(f"The highlight map could not be generated for this photo ({error}).")

        with right:
            st.markdown("### How the scores are spread")
            order = np.argsort([float(probabilities[i]) for i in range(10)])[::-1]
            bars = ""
            for rank, idx in enumerate(order[:5]):
                score = float(probabilities[idx]) * 100
                first = " first" if rank == 0 else ""
                bars += (
                    f'<div class="bar"><div class="bar-top{first}"><span>{DISPLAY_NAMES[CLASS_NAMES[idx]]}</span>'
                    f'<span>{score:.1f}%</span></div><div class="bar-track">'
                    f'<div class="bar-fill{first}" style="width:{max(score, 1):.1f}%"></div></div></div>'
                )
            h(bars)
            with st.expander("See all ten scores and technical detail"):
                for idx in order:
                    st.write(f"{DISPLAY_NAMES[CLASS_NAMES[idx]]}: {float(probabilities[idx]) * 100:.2f}%")
                st.caption(f"Normalized entropy: {normalized_entropy:.4f} (closer to 0 means the model is more decided).")

        # ---- Explain in plain words
        st.markdown("### How to read this result")
        c1, c2, c3 = st.columns(3)
        c1.markdown(
            f'<div class="panel soft"><h4>The confidence</h4><p>{confidence:.0f}% is how strongly the model leans '
            "towards this answer. It describes the model, not a guarantee about your plant.</p></div>",
            unsafe_allow_html=True,
        )
        c2.markdown(
            '<div class="panel soft"><h4>The highlight map</h4><p>It shows where the model looked. '
            "If it highlights the damaged area, that is a good sign. If it highlights the background, retake the photo.</p></div>",
            unsafe_allow_html=True,
        )
        c3.markdown(
            '<div class="panel soft"><h4>Your next step</h4><p>Compare the signs below with your real plant, '
            "then check with an agriculture officer before treating.</p></div>",
            unsafe_allow_html=True,
        )

        # ---- Guidance for this result
        st.markdown(f"### Guidance for {name}")
        g1, g2 = st.columns(2, gap="large")
        g1.markdown(
            f'<div class="panel"><h4>Check these signs on the plant</h4>{li(info["signs"])}</div>',
            unsafe_allow_html=True,
        )
        g2.markdown(
            f'<div class="panel"><h4>General care steps</h4>{li(info["care"][:3])}</div>',
            unsafe_allow_html=True,
        )
        st.button(
            f"Open the full guide for {name}",
            key="km_open_guide",
            on_click=go,
            args=("Disease Guide", slug),
        )

        h(
            '<div class="note"><b>Please verify.</b> This is an AI-assisted screening, not a confirmed diagnosis. '
            "The model can be wrong, especially with unclear photos or problems outside its ten categories. "
            "Speak with a qualified agriculture officer or plant-health expert before applying any treatment.</div>"
        )
    except Exception as error:
        st.error(f"The analysis could not be completed: {error}")


# --------------------------- Header and navigation ---------------------------
h(f"""
<div class="km-top">{LOGO}<div class="km-brand">KrishiMitra</div><div class="km-tag">Rice Leaf Health Assistant</div></div>
""")

PAGES = ["Home", "Detect Disease", "Disease Guide", "User Guide", "About KrishiMitra"]
LABELS = {
    "Home": "Home", "Detect Disease": "Check a leaf", "Disease Guide": "Disease guide",
    "User Guide": "User guide", "About KrishiMitra": "About",
}
if "km_page" not in st.session_state:
    st.session_state.km_page = "Home"
if "km_guide_choice" not in st.session_state:
    st.session_state.km_guide_choice = CLASS_NAMES[0]

page = st.radio(
    "Main navigation", PAGES, horizontal=True, key="km_page",
    label_visibility="collapsed", format_func=lambda p: LABELS[p],
)

# --------------------------- Home ---------------------------
if page == "Home":
    h("""
    <div class="hero">
      <div class="hero-main">
        <h1>A second pair of eyes for your rice field.</h1>
        <p>Take or upload a photo of a rice leaf. KrishiMitra compares it with ten common conditions,
        explains what it found in plain words, and tells you what to check next.</p>
      </div>
      <div class="hero-side">
        <h4>How it works</h4>
        <div class="mini"><b>1</b><span>Add a clear photo of one rice leaf, from your gallery or camera.</span></div>
        <div class="mini"><b>2</b><span>Press analyse and get the most likely result with a confidence level.</span></div>
        <div class="mini"><b>3</b><span>Read the guidance, then confirm with an agriculture expert.</span></div>
      </div>
    </div>
    """)
    st.markdown('<div class="home-cta">', unsafe_allow_html=True)
    st.button("Check a rice leaf", type="primary", on_click=go, args=("Detect Disease",), key="km_home_cta")
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    cols = st.columns(3, gap="large")
    for col, (t, d) in zip(cols, [
        ("Simple to use", "No sign-up. Choose a photo or open your camera and press one button."),
        ("Explained clearly", "You see the result, how sure the model is, and which part of the leaf it looked at."),
        ("Practical guidance", "Each condition comes with signs to confirm, general care steps and when to ask an expert."),
    ]):
        col.markdown(f'<div class="plain"><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)

    st.markdown("### What KrishiMitra can recognise")
    chips = "".join(f'<span class="chip">{n}</span>' for n in DISPLAY_NAMES.values())
    h(f'<div class="chips">{chips}</div>')
    st.write("")
    h('<div class="note">KrishiMitra is a screening aid. It supports, but never replaces, advice from a qualified agriculture officer.</div>')

# --------------------------- Detect Disease ---------------------------
elif page == "Detect Disease":
    st.title("Check a rice leaf")
    st.write("Add one photo, look at the preview, then press Analyse. Nothing is checked until you do.")

    source = st.radio(
        "Choose how to add your photo", ["Upload a photo", "Use camera"],
        horizontal=True, key="km_photo_source", label_visibility="collapsed",
    )
    st.write("")

    image, source_label, analyse_key = None, "", ""
    left, right = st.columns([1, 1], gap="large")

    with left:
        if source == "Upload a photo":
            photo = st.file_uploader(
                "Choose a rice leaf image", type=["jpg", "jpeg", "png", "webp"],
                help="Use a well-lit photo with one leaf in focus.", key="km_upload",
            )
            if photo is not None:
                try:
                    image = Image.open(photo).convert("RGB")
                    source_label, analyse_key = photo.type or "Image", "km_analyse_upload"
                except Exception as error:
                    st.error(f"This file could not be opened as an image: {error}")
        else:
            if "km_camera_is_open" not in st.session_state:
                st.session_state.km_camera_is_open = False
            if not st.session_state.km_camera_is_open:
                st.write("Your browser will ask for permission to use the camera.")
                if st.button("Open camera", type="primary", key="km_open_camera"):
                    st.session_state.km_camera_is_open = True
                    st.rerun()
            else:
                if st.button("Close camera", key="km_close_camera"):
                    st.session_state.km_camera_is_open = False
                    st.session_state.pop("km_camera_photo", None)
                    st.rerun()
                photo = st.camera_input("Capture a rice leaf photo", key="km_camera_photo")
                if photo is not None:
                    try:
                        image = Image.open(photo).convert("RGB")
                        source_label, analyse_key = "Device camera", "km_analyse_camera"
                    except Exception as error:
                        st.error(f"The captured photo could not be processed: {error}")

    with right:
        if image is None:
            h("""
            <div class="panel">
              <h4>For the clearest result</h4>
              <div class="tip"><i>✓</i><span>Fill the frame with one leaf, with the affected part clearly visible.</span></div>
              <div class="tip"><i>✓</i><span>Use daylight and avoid flash glare or deep shadows.</span></div>
              <div class="tip"><i>✓</i><span>Hold steady so the photo is sharp, not blurred.</span></div>
              <div class="tip"><i>✓</i><span>Plain background works best. Avoid overlapping leaves.</span></div>
            </div>
            """)
        else:
            st.image(image, caption="Your photo")
            st.caption(f"{image.width} × {image.height} pixels · {source_label}")

    if image is not None:
        st.write("")
        analyse = st.button("Analyse this photo", type="primary", key=analyse_key)
        if analyse:
            st.divider()
            show_prediction(image)

# --------------------------- Disease Guide ---------------------------
elif page == "Disease Guide":
    st.title("Disease guide")
    st.write("Learn what each condition looks like in the field and what general steps can help. Choose one to read more.")

    slug = st.selectbox(
        "Choose a condition", CLASS_NAMES, key="km_guide_choice",
        format_func=lambda s: DISPLAY_NAMES[s],
    )
    info = GUIDE[slug]
    kind_cls = KIND_CLASS[info["kind"]]
    h(f"""
    <div class="panel">
      <span class="tag {kind_cls}">{info["kind"]}</span>
      <h2 style="margin:10px 0 6px !important">{DISPLAY_NAMES[slug]}</h2>
      <p style="font-size:1.04rem">{info["summary"]}</p>
    </div>
    """)
    a, b = st.columns(2, gap="large")
    a.markdown(f'<div class="panel"><h4>What you may see</h4>{li(info["signs"])}</div>', unsafe_allow_html=True)
    b.markdown(f'<div class="panel"><h4>General care steps</h4>{li(info["care"])}</div>', unsafe_allow_html=True)
    c, d = st.columns(2, gap="large")
    c.markdown(f'<div class="panel soft"><h4>What makes it more likely</h4><p>{info["favours"]}</p></div>', unsafe_allow_html=True)
    d.markdown(f'<div class="panel soft"><h4>Easily confused with</h4><p>{info["lookalike"]}</p></div>', unsafe_allow_html=True)
    h(f'<div class="note"><b>Ask an expert when:</b> {info["expert"]} '
      "Always check with a local agriculture officer before choosing any spray or treatment.</div>")
    st.write("")
    st.button("Check a leaf photo", type="primary", on_click=go, args=("Detect Disease",), key="km_guide_cta")

# --------------------------- User Guide ---------------------------
elif page == "User Guide":
    st.title("How to use KrishiMitra")
    st.write("Four short steps from photo to guidance.")

    steps = [
        ("Add a photo", "Open Check a leaf. Upload a JPG, PNG or WEBP image, or choose Use camera and allow access when asked."),
        ("Check the preview", "Make sure the leaf is sharp, well lit and fills most of the picture. Retake it if it is blurry or dark."),
        ("Press Analyse", "KrishiMitra loads the trained model and studies the photo. This takes a few moments, so please keep the page open."),
        ("Read and verify", "Read the result, the confidence and the highlight map, then compare the guidance with your real plant and ask an expert."),
    ]
    for i, (t, dsc) in enumerate(steps, 1):
        h(f'<div class="mini panel"><b>{i}</b><span><strong>{t}.</strong> {dsc}</span></div>')

    st.markdown("### Reading the confidence level")
    k1, k2, k3 = st.columns(3)
    k1.markdown('<div class="panel soft"><h4>High (85% and above)</h4><p>The model leans strongly to one answer. Still verify on the plant.</p></div>', unsafe_allow_html=True)
    k2.markdown('<div class="panel soft"><h4>Moderate (60% to 85%)</h4><p>A reasonable lead, but another condition may be close. Compare the top scores.</p></div>', unsafe_allow_html=True)
    k3.markdown('<div class="panel soft"><h4>Low (below 60%)</h4><p>The model is unsure. Retake the photo or ask an expert directly.</p></div>', unsafe_allow_html=True)

    h('<div class="note"><b>Important:</b> KrishiMitra is a research prototype for AI-assisted screening. It does not give a confirmed diagnosis '
      "or recommend pesticides. Photo quality, lighting, crop variety and conditions outside its training data can affect results.</div>")

# --------------------------- About ---------------------------
else:
    st.title("About KrishiMitra")
    st.write(
        "KrishiMitra is a farmer-friendly interface for the FedRice-XAI research project. It helps people screen a rice leaf photo "
        "for ten categories and understand the result in plain language."
    )
    h("""
    <div class="facts">
      <div class="fact"><b>Purpose</b><span>Make rice leaf disease research easy to try and easy to understand.</span></div>
      <div class="fact"><b>How it works</b><span>A MobileNetV3-Small model scores the photo, and Grad-CAM highlights what influenced the result.</span></div>
      <div class="fact"><b>Scope</b><span>Nine disease categories and one healthy category. A screening aid, not a diagnosis.</span></div>
    </div>
    """)

    st.markdown("### Research foundation")
    st.write(
        "FedRice-XAI studies rice leaf disease classification with federated learning methods (FedAvg and FedProx) under IID and "
        "Non-IID data, along with personalised federated learning, explainable AI and uncertainty analysis."
    )
    st.info(
        "This app runs the centralised ten-class checkpoint. The federated experiments are research work, "
        "and a live federated client/server network is not part of this deployment."
    )

    st.markdown("### Built with")
    tech = ["Python", "Streamlit", "PyTorch", "Torchvision", "MobileNetV3-Small", "Pillow", "NumPy", "pytorch-grad-cam"]
    h('<div class="chips">' + "".join(f'<span class="chip">{t}</span>' for t in tech) + "</div>")

st.markdown(
    '<div class="km-footer">KrishiMitra · FedRice-XAI research prototype · '
    "Results should be verified by a qualified agricultural expert.</div>",
    unsafe_allow_html=True,
)

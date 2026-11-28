import io, os
from pathlib import Path
import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

st.set_page_config(page_title="KrishiMitra | Rice Leaf Disease Detection", page_icon="🌾", layout="wide")

CLASS_NAMES = [
    "bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight",
    "blast", "brown_spot", "dead_heart", "downy_mildew", "hispa", "normal", "tungro"
]
DISPLAY = {
    "bacterial_leaf_blight":"Bacterial Leaf Blight",
    "bacterial_leaf_streak":"Bacterial Leaf Streak",
    "bacterial_panicle_blight":"Bacterial Panicle Blight",
    "blast":"Blast", "brown_spot":"Brown Spot", "dead_heart":"Dead Heart",
    "downy_mildew":"Downy Mildew", "hispa":"Hispa", "normal":"Healthy / Normal",
    "tungro":"Tungro"
}
GUIDE = {
 "Bacterial Leaf Blight":"Yellowing and drying patterns may occur along leaf margins.",
 "Bacterial Leaf Streak":"Narrow streak-like lesions may appear on leaf blades.",
 "Bacterial Panicle Blight":"Panicle symptoms can include discoloration and poor grain development.",
 "Blast":"Lesions may have characteristic spindle-shaped patterns.",
 "Brown Spot":"Brown lesions or spots may appear on leaf surfaces.",
 "Dead Heart":"The central shoot may dry or become discolored.",
 "Downy Mildew":"Pale or yellowish streaking can appear on leaves.",
 "Hispa":"Feeding damage can produce scraped or whitish leaf areas.",
 "Healthy / Normal":"No target disease pattern is identified by the model.",
 "Tungro":"Plants may show yellowing, stunting or leaf discoloration."
}
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/centralized_dataset2_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

st.markdown("""
<style>
.stApp{background:#fbfdfb;color:#153322}
.block-container{max-width:1180px;padding-top:1.4rem}
.hero{padding:2.2rem 2rem;border-radius:24px;background:linear-gradient(115deg,#edf8ef,#f9fcf8);border:1px solid #dcefe1}
.eyebrow{color:#237344;font-size:12px;font-weight:800;letter-spacing:2px}
.hero h1{font-size:clamp(32px,4vw,52px);line-height:1.12;color:#123d25;margin:.5rem 0}
.hero h1 span{color:#21834a}
.hero p{color:#63766a;font-size:16px}
.feature{padding:17px;border:1px solid #e2ece4;border-radius:15px;background:white;min-height:118px}
.feature h4{color:#17472a;margin:0 0 8px;font-size:16px}
.feature p{color:#718074;font-size:13px;margin:0}
div[data-testid="stFileUploader"]{background:#f7fcf8;border:1px dashed #9ac9a5;padding:14px;border-radius:14px}
.result{background:#f1f9f3;padding:18px;border-radius:14px;border:1px solid #dcefe1}
.small{color:#728477;font-size:12px}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the trained MobileNetV3 model...")
def load_model(path_str, mtime):
    model=models.mobilenet_v3_small(weights=None)
    model.classifier[3]=nn.Linear(model.classifier[3].in_features,10)
    state=torch.load(path_str,map_location=DEVICE,weights_only=False)
    if isinstance(state,dict) and "state_dict" in state: state=state["state_dict"]
    if isinstance(state,dict): state={k.removeprefix("module."):v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    model.to(DEVICE).eval()
    return model

def run_prediction(img, model):
    x=TRANSFORM(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits=model(x)
        probs=torch.softmax(logits,dim=1)[0]
        vals,inds=torch.topk(probs,5)
        entropy=-(probs*torch.log(probs.clamp_min(1e-10))).sum()
    return x, probs, int(inds[0]), float(entropy), [(CLASS_NAMES[int(i)],float(v)) for v,i in zip(vals,inds)]

def make_gradcam(model, tensor, target_idx):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    cam=GradCAM(model=model,target_layers=[model.features[-1]])
    grayscale=cam(input_tensor=tensor,targets=[ClassifierOutputTarget(target_idx)])[0]
    # Original resized RGB is passed separately from UI image below.
    cam.activations_and_grads.release()
    return grayscale

st.markdown("""
<div class="hero">
 <div class="eyebrow">✳ AI-POWERED RICE HEALTH ASSISTANT</div>
 <h1>Identify and Classify<br><span>Rice Leaf Diseases</span></h1>
 <p>Upload a rice leaf image and explore an AI-assisted classification, prediction confidence and a visual Grad-CAM explanation.</p>
 <p><b>KrishiMitra</b> · Research-powered · Explainable · Farmer-focused</p>
</div>
""",unsafe_allow_html=True)

nav=st.columns(4)
for c,(symbol,label) in zip(nav,[("⌂","Home"),("◎","Detect Disease"),("▤","Disease Guide"),("ⓘ","About")]):
    c.markdown(f"**{symbol} &nbsp; {label}**")

st.write("")
fcols=st.columns(4)
features=[
 ("◎ Accurate Classification","Identify one of 10 rice leaf categories."),
 ("▱ Lightweight & Efficient","MobileNetV3-Small architecture."),
 ("◉ Explainable Result","Explore important regions using Grad-CAM."),
 ("♧ Prediction Reliability","View confidence and predictive entropy.")
]
for c,(title,desc) in zip(fcols,features):
    c.markdown(f'<div class="feature"><h4>{title}</h4><p>{desc}</p></div>',unsafe_allow_html=True)

st.write("")
st.header("🌿 Detect Rice Leaf Disease")
st.caption("Upload a clear photo of a single rice leaf. The model expects the same ten-class order used during training.")
uploaded=st.file_uploader("Select Rice Leaf Image",type=["jpg","jpeg","png","webp"])
if uploaded:
    try:
        image=Image.open(uploaded).convert("RGB")
        left,right=st.columns([1,1])
        with left:
            st.image(image,caption="Uploaded rice leaf image",use_container_width=True)
        with right:
            st.markdown("**Image information**")
            st.write(f"Image size: {image.width} × {image.height}")
            st.write(f"Device: `{DEVICE}`")
            st.write(f"Checkpoint: `{MODEL_PATH}`")
        if st.button("🔍 Analyze Rice Leaf",type="primary",use_container_width=True):
            if not MODEL_PATH.exists():
                st.error(f"Model checkpoint not found: `{MODEL_PATH}`. Add your trained 10-class checkpoint to the models folder.")
            else:
                try:
                    model=load_model(str(MODEL_PATH),MODEL_PATH.stat().st_mtime)
                    with st.spinner("Analyzing image..."):
                        tensor,probs,pred_idx,entropy,top=run_prediction(image,model)
                    pred=CLASS_NAMES[pred_idx]
                    st.success("Analysis completed")
                    a,b,c=st.columns(3)
                    a.metric("Predicted Disease",DISPLAY[pred])
                    a.metric("Confidence",f"{float(probs[pred_idx])*100:.2f}%")
                    a.metric("Normalized Entropy",f"{float(entropy/np.log(10)):.4f}")
                    st.subheader("Class probability analysis")
                    for name,p in sorted([(CLASS_NAMES[i],float(probs[i])) for i in range(10)],key=lambda x:x[1],reverse=True):
                        st.write(f"**{DISPLAY[name]}** — {p*100:.2f}%")
                        st.progress(p)
                    st.subheader("Explainable AI — Grad-CAM")
                    try:
                        heat=make_gradcam(model,tensor,pred_idx)
                        rgb=np.asarray(image.resize((224,224))).astype(np.float32)/255.0
                        from pytorch_grad_cam.utils.image import show_cam_on_image
                        overlay=show_cam_on_image(rgb,heat,use_rgb=True)
                        st.image(overlay,caption=f"Grad-CAM overlay for {DISPLAY[pred]}",use_container_width=True)
                    except Exception as e:
                        st.warning(f"Grad-CAM could not be generated: {e}")
                    st.info("This is an AI-assisted research screening result, not a confirmed agricultural diagnosis. Verify symptoms with a qualified local agricultural expert before making crop-treatment decisions.")
                except Exception as e:
                    st.error(f"Model loading or inference failed: {e}")

    except Exception as e:
        st.error(f"Could not read or process the uploaded image: {e}")

st.divider()
st.header("🌾 10 Supported Classes")
guide_cols=st.columns(5)
for i,(slug,name) in enumerate(DISPLAY.items()):
    with guide_cols[i%5]:
        st.markdown(f"**{name}**")
        st.caption(GUIDE[name])

st.divider()
st.header("About KrishiMitra")
st.write("KrishiMitra presents the FedRice-XAI research workflow through a farmer-oriented interface. The research uses MobileNetV3-Small for rice leaf classification, studies federated optimization under IID and Non-IID data distributions, and investigates explainability with Grad-CAM.")
st.warning("This Streamlit release serves the centralized ten-class checkpoint. FedAvg, FedProx and personalized federated learning experiments are research results; a live federated client/server network is not included in this deployment.")
st.caption("KrishiMitra · FedRice-XAI research prototype")

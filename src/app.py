import os
import sys
import io
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.cm as cm
from PIL import Image
import streamlit as st
from torchvision import transforms

sys.path.insert(0, os.path.dirname(__file__))
from model import build_resnet18
from data.dataloader import CLASS_NAMES, NORM_MEAN, NORM_STD

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "saved_models", "best_resnet18.pth")

_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((232, 232)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])
_TF_DISPLAY = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((232, 232)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No Tumor", "pituitary": "Pituitary Tumor"}
COLORS = {"glioma": "#ef4444", "meningioma": "#f59e0b",
          "notumor": "#22c55e", "pituitary": "#8b5cf6"}


@st.cache_resource
def load_model():
    model = build_resnet18(num_classes=4, pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_and_cam(model, pil_img):
    activations, gradients = {}, {}
    target = model.layer4[-1]
    h1 = target.register_forward_hook(lambda m, i, o: activations.update(value=o))
    h2 = target.register_full_backward_hook(lambda m, gi, go: gradients.update(value=go[0]))

    x = _TF(pil_img).unsqueeze(0)
    out = model(x)
    probs = F.softmax(out, dim=1).squeeze().detach().numpy()
    pred = int(out.argmax(1).item())

    model.zero_grad()
    out[0, pred].backward()
    grads = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((grads * activations["value"]).sum(1)).squeeze().detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()

    base = _TF_DISPLAY(pil_img).permute(1, 2, 0).numpy()
    cam_img = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224))) / 255.0
    heat = cm.jet(cam_img)[..., :3]
    overlay = np.clip(0.55 * base + 0.45 * heat, 0, 1)
    return pred, probs, base, overlay


# ---------------- PAGE CONFIG + CSS ----------------
st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    .stApp { background: #0b0f1a; }
    .main-header {
        font-size: 2.3rem; font-weight: 800; color: #f8fafc;
        margin-bottom: 0.2rem; letter-spacing: -0.02em;
    }
    .sub-header { color: #94a3b8; font-size: 0.95rem; margin-bottom: 1.5rem; }
    .pred-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155; border-radius: 16px;
        padding: 1.5rem 2rem; margin: 1rem 0;
    }
    .pred-label { font-size: 2rem; font-weight: 800; margin: 0; }
    .pred-conf { color: #94a3b8; font-size: 1rem; margin-top: 0.2rem; }
    .img-title { color: #cbd5e1; font-weight: 600; font-size: 0.95rem;
                 margin-bottom: 0.4rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .prob-row { display: flex; justify-content: space-between; color: #e2e8f0;
                font-size: 0.9rem; margin-bottom: 0.2rem; }
    .bar-bg { background: #1e293b; border-radius: 8px; height: 10px; overflow: hidden; margin-bottom: 0.9rem; }
    .bar-fill { height: 100%; border-radius: 8px; }
    .disclaimer { color: #64748b; font-size: 0.8rem; border-top: 1px solid #1e293b;
                  padding-top: 1rem; margin-top: 2rem; }
    img { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### 🧠 About")
    st.markdown(
        "ResNet18 (transfer learning) classifying brain MRI into four classes, "
        "with **Grad-CAM** showing where the model looked."
    )
    st.markdown("---")
    st.markdown("**Test accuracy** · 95.75%")
    st.markdown("**Macro ROC-AUC** · 0.99")
    st.markdown("**Classes** · glioma · meningioma · no tumor · pituitary")
    st.markdown("---")
    st.caption("Educational/research use only. Not a medical device.")

# ---------------- MAIN ----------------
st.markdown('<div class="main-header">Brain Tumor MRI Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload a brain MRI for an instant classification and a Grad-CAM heatmap explaining the prediction.</div>', unsafe_allow_html=True)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found at {MODEL_PATH}. Train it first with `python src/train.py`.")
    st.stop()

model = load_model()
uploaded = st.file_uploader("Upload an MRI image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if uploaded:
    pil_img = Image.open(io.BytesIO(uploaded.read()))
    pred, probs, base, overlay = predict_and_cam(model, pil_img)
    pred_cls = CLASS_NAMES[pred]
    color = COLORS[pred_cls]

    st.markdown(f"""
    <div class="pred-card">
        <div class="pred-label" style="color:{color};">{LABELS[pred_cls]}</div>
        <div class="pred-conf">{probs[pred]*100:.1f}% confidence</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="img-title">Input MRI</div>', unsafe_allow_html=True)
        st.image(base, use_container_width=True)
    with c2:
        st.markdown('<div class="img-title">Grad-CAM · Model Attention</div>', unsafe_allow_html=True)
        st.image(overlay, use_container_width=True)

    st.markdown('<div class="img-title" style="margin-top:1.5rem;">Class Probabilities</div>', unsafe_allow_html=True)
    order = np.argsort(probs)[::-1]
    for i in order:
        cls = CLASS_NAMES[i]
        pct = probs[i] * 100
        st.markdown(f"""
        <div class="prob-row"><span>{LABELS[cls]}</span><span>{pct:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{pct}%; background:{COLORS[cls]};"></div></div>
        """, unsafe_allow_html=True)
else:
    st.info("⬆️ Upload an MRI image to see the prediction and Grad-CAM heatmap. Try a sample from `dataset/Testing/`.")

st.markdown('<div class="disclaimer">This tool is for educational and research purposes only and must not be used for clinical diagnosis.</div>', unsafe_allow_html=True)
import os
import sys
import io
import base64
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.cm as cm
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms

sys.path.insert(0, os.path.dirname(__file__))
from model import build_resnet18
from data.dataloader import CLASS_NAMES, NORM_MEAN, NORM_STD

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "saved_models", "best_resnet18.pth")

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No Tumor", "pituitary": "Pituitary Tumor"}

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

app = FastAPI(title="Brain Tumor MRI Classifier API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # for local dev; lock down in production
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = build_resnet18(num_classes=4, pretrained=False)
        _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        _model.eval()
    return _model


def _to_b64(arr_float):
    """numpy HxWx3 in [0,1] -> base64 PNG data URI."""
    img = Image.fromarray((arr_float * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    pil_img = Image.open(io.BytesIO(raw))

    model = get_model()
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

    return {
        "prediction": LABELS[CLASS_NAMES[pred]],
        "prediction_key": CLASS_NAMES[pred],
        "confidence": float(probs[pred]),
        "probabilities": [
            {"label": LABELS[CLASS_NAMES[i]], "key": CLASS_NAMES[i], "value": float(probs[i])}
            for i in range(len(CLASS_NAMES))
        ],
        "input_image": _to_b64(base),
        "gradcam_image": _to_b64(overlay),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
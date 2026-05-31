import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from model import build_resnet18
from data.dataloader import CLASS_NAMES, NORM_MEAN, NORM_STD

ROOT = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(ROOT, "saved_models", "best_resnet18.pth")

# must match eval_tf in dataloader.py
_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((232, 232)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

# for display we want the un-normalized image
_TF_DISPLAY = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((232, 232)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


def _compute_cam(model, image_path, device):
    activations, gradients = {}, {}
    target_layer = model.layer4[-1]
    h1 = target_layer.register_forward_hook(lambda m, i, o: activations.update(value=o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.update(value=go[0]))

    img = Image.open(image_path)
    x = _TF(img).unsqueeze(0).to(device)

    out = model(x)
    pred = out.argmax(1).item()
    model.zero_grad()
    out[0, pred].backward()

    grads = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((grads * activations["value"]).sum(1)).squeeze().cpu().detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    base = _TF_DISPLAY(img).permute(1, 2, 0).numpy()   # un-normalized, for viewing
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224))) / 255.0

    h1.remove(); h2.remove()
    return base, cam_resized, pred


def gradcam_examples(device="cpu"):
    model = build_resnet18(num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for col, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(ROOT, "dataset", "Testing", cls)
        files = sorted(os.listdir(folder))
        base = cam = pred = None
        for f in files[:30]:
            b, c, p = _compute_cam(model, os.path.join(folder, f), device)
            if CLASS_NAMES[p] == cls:
                base, cam, pred = b, c, p
                break
        if base is None:
            base, cam, pred = _compute_cam(model, os.path.join(folder, files[0]), device)

        axes[0, col].imshow(base); axes[0, col].axis("off")
        axes[0, col].set_title(f"True: {cls}\nPred: {CLASS_NAMES[pred]}")
        axes[1, col].imshow(base); axes[1, col].imshow(cam, cmap="jet", alpha=0.5)
        axes[1, col].axis("off")

    out_path = os.path.join(ROOT, "assets", "gradcam_grid.png")
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
    print(f"Saved grid: {out_path}")


if __name__ == "__main__":
    gradcam_examples()
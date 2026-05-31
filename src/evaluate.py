import os
import sys
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from data.dataloader import get_dataloaders, CLASS_NAMES
from model import build_resnet18

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_ROOT = os.path.join(ROOT, "dataset")
MODEL_PATH = os.path.join(ROOT, "saved_models", "best_resnet18.pth")


def evaluate(device="cuda" if torch.cuda.is_available() else "cpu"):
    _, _, test_loader = get_dataloaders(DATA_ROOT, batch_size=32)

    model = build_resnet18(num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            probs = torch.softmax(out, dim=1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(out.argmax(1).cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    y_true = np.array(y_true); y_pred = np.array(y_pred); y_prob = np.array(y_prob)

    print("\n=== HELD-OUT TEST SET RESULTS ===")
    print(f"Accuracy: {(y_pred == y_true).mean():.4f}\n")
    print("Confusion matrix (rows=true, cols=pred):")
    print("classes:", CLASS_NAMES)
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
        print(f"Macro ROC-AUC (one-vs-rest): {auc:.4f}")
    except ValueError as e:
        print("AUC error:", e)


if __name__ == "__main__":
    evaluate()
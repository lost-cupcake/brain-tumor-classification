import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(__file__))
from data.dataloader import get_dataloaders
from model import build_resnet18

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_ROOT = os.path.join(ROOT, "dataset")
MODEL_PATH = os.path.join(ROOT, "saved_models", "best_resnet18.pth")


def train(epochs=20, batch_size=32, lr=1e-4, weight_decay=1e-4,
          patience=4, device="cuda" if torch.cuda.is_available() else "cpu"):
    train_loader, val_loader, _ = get_dataloaders(DATA_ROOT, batch_size=batch_size)

    model = build_resnet18(num_classes=4, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    best_val_acc, no_improve = 0.0, 0

    print(f"[train] device: {device}")
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * imgs.size(0)
        train_loss = running / len(train_loader.dataset)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch}/{epochs} - Loss: {train_loss:.4f} - Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc, no_improve = val_acc, 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"[INFO] New best saved: {best_val_acc:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[STOP] Early stopping after {patience} stale epochs.")
                break

    print(f"[DONE] Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
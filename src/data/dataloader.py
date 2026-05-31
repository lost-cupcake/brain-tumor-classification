import os
from typing import Tuple
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

# class folders map alphabetically to indices:
# 0=glioma, 1=meningioma, 2=notumor, 3=pituitary
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# ImageNet normalization (ResNet18 was pretrained with these stats).
# Normalizing also reduces the "bright T2 vs dim T1 = different class" shortcut.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def get_dataloaders(
    data_root: str,          # path to the folder containing Training/ and Testing/
    batch_size: int = 32,
    img_size: int = 224,
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Returns train, val, test loaders.
    - train/val are carved out of Training/ (stratified by class)
    - test is the untouched Testing/ folder (true held-out set)

    Transforms are designed to reduce source-distribution shortcuts:
    cropping drops borders/watermarks, normalization standardizes intensity
    across MRI sequences, and jitter/random-crop break framing/contrast cues.
    """
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),          # unify to 3ch for ResNet
        transforms.Resize((232, 232)),
        transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),  # focus on brain, vary framing
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # break contrast/sequence shortcut
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((232, 232)),
        transforms.CenterCrop(img_size),                      # consistent crop, drops borders/banners
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    train_dir = os.path.join(data_root, "Training")
    test_dir = os.path.join(data_root, "Testing")

    # build Training twice so train gets augmentation, val stays clean
    train_full = datasets.ImageFolder(train_dir, transform=train_tf)
    val_full = datasets.ImageFolder(train_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    # stratified split of Training indices into train / val
    labels = [label for _, label in train_full.samples]
    train_idx, val_idx = train_test_split(
        range(len(train_full)), test_size=val_split,
        stratify=labels, random_state=seed,
    )
    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(val_full, val_idx)

    print(f"[data] classes: {train_full.classes}")
    print(f"[data] train: {len(train_idx)} | val: {len(val_idx)} | test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # quick smoke test
    root = os.path.join(os.path.dirname(__file__), "..", "..", "dataset")
    get_dataloaders(root)
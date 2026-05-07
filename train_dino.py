#!/usr/bin/env python3
"""
Train DINOv2-based UI component detector for mini-program screenshots.

Uses DINOv2-small (ViT-S/14) as frozen backbone + trainable detection head.
VRAM: ~1.5GB (fits comfortably in 6GB).

Training data: screenshot images + bounding box annotations for 14 UI component classes.
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config.settings import settings
from modules.ui_automation.dino_detector import UIComponentDetector
from utils import logger


class UIComponentDataset(Dataset):
    """Dataset for UI component detection training."""

    COMPONENT_CLASSES = UIComponentDetector.COMPONENT_CLASSES
    CLASS_TO_IDX = {name: i for i, name in enumerate(COMPONENT_CLASSES)}

    def __init__(self, data_dir: str, split: str = "train", augment: bool = True):
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment and split == "train"

        # Load annotations
        ann_file = self.data_dir / f"{split}.json"
        if ann_file.exists():
            with open(ann_file, "r", encoding="utf-8") as f:
                self.annotations = json.load(f)
        else:
            # Auto-discover from directory structure
            self.annotations = self._discover_annotations()

        self.samples = list(self.annotations.items()) if isinstance(self.annotations, dict) else self.annotations
        logger.info(f"Loaded {len(self.samples)} samples for {split}")

        # Transforms
        self.base_transform = transforms.Compose([
            transforms.Resize((settings.dino_image_size, settings.dino_image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.augment_transform = transforms.Compose([
            transforms.Resize((settings.dino_image_size + 32, settings.dino_image_size + 32)),
            transforms.RandomCrop((settings.dino_image_size, settings.dino_image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _discover_annotations(self):
        """Auto-discover data from directory structure: images/ and labels/."""
        anns = {}
        img_dir = self.data_dir / "images"
        lbl_dir = self.data_dir / "labels"
        if img_dir.exists():
            for img_path in img_dir.glob("*.png"):
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    anns[str(img_path)] = self._parse_yolo_label(lbl_path)
        return anns

    def _parse_yolo_label(self, path: Path) -> list:
        boxes = []
        for line in path.read_text().strip().split("\n"):
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                boxes.append({"class_id": class_id, "bbox": [x, y, w, h]})
        return boxes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if isinstance(self.samples[idx], tuple):
            img_path, ann = self.samples[idx]
        else:
            ann = self.samples[idx]
            img_path = ann.get("image", "")

        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        if self.augment:
            pixel_values = self.augment_transform(image)
        else:
            pixel_values = self.base_transform(image)

        # Build target: class map (C, H_p, W_p) and bbox map (4, H_p, W_p)
        patch_size = 14  # DINOv2 patch size
        feat_h = settings.dino_image_size // patch_size
        feat_w = settings.dino_image_size // patch_size

        class_target = torch.zeros(len(self.COMPONENT_CLASSES), feat_h, feat_w)
        bbox_target = torch.zeros(4, feat_h, feat_w)
        mask = torch.zeros(feat_h, feat_w, dtype=torch.bool)

        for obj in (ann if isinstance(ann, list) else [ann]):
            class_id = obj.get("class_id", 0)
            bbox = obj.get("bbox", [0, 0, 0, 0])

            if len(bbox) == 4:
                # Convert bbox to feature grid coordinates
                if bbox[2] < 1 and bbox[3] < 1:  # Normalized (YOLO format)
                    cx, cy, bw, bh = bbox
                    x1 = int((cx - bw / 2) * feat_w)
                    y1 = int((cy - bh / 2) * feat_h)
                    x2 = int((cx + bw / 2) * feat_w)
                    y2 = int((cy + bh / 2) * feat_h)
                else:  # Pixel coordinates
                    x1 = int(bbox[0] * feat_w / orig_w)
                    y1 = int(bbox[1] * feat_h / orig_h)
                    x2 = int(bbox[2] * feat_w / orig_w)
                    y2 = int(bbox[3] * feat_h / orig_h)

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(feat_w - 1, x2), min(feat_h - 1, y2)

                class_target[class_id, y1:y2 + 1, x1:x2 + 1] = 1.0
                bbox_target[0, y1:y2 + 1, x1:x2 + 1] = obj.get("dx", 0)
                bbox_target[1, y1:y2 + 1, x1:x2 + 1] = obj.get("dy", 0)
                bbox_target[2, y1:y2 + 1, x1:x2 + 1] = obj.get("dw", 0)
                bbox_target[3, y1:y2 + 1, x1:x2 + 1] = obj.get("dh", 0)
                mask[y1:y2 + 1, x1:x2 + 1] = True

        return pixel_values, class_target, bbox_target, mask


def train(args):
    device = torch.device(settings.device)
    logger.info(f"Using device: {device}")

    # Data
    train_dataset = UIComponentDataset(args.data_dir, "train", augment=True)
    val_dataset = UIComponentDataset(args.data_dir, "val", augment=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                               shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=2, pin_memory=True)

    # Model
    model = UIComponentDetector(num_classes=len(UIComponentDetector.COMPONENT_CLASSES),
                                 freeze_backbone=True)
    model.to(device)
    logger.info(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Optimizer & scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    cls_criterion = nn.BCEWithLogitsLoss()
    bbox_criterion = nn.SmoothL1Loss()

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(args.epochs):
        # Training
        model.train()
        train_loss = 0.0
        for pixel_values, cls_target, bbox_target, mask in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            pixel_values = pixel_values.to(device)
            cls_target = cls_target.to(device)
            bbox_target = bbox_target.to(device)
            mask = mask.to(device)

            cls_pred, bbox_pred = model(pixel_values)

            cls_loss = cls_criterion(cls_pred, cls_target)
            bbox_loss = bbox_criterion(bbox_pred * mask.unsqueeze(1), bbox_target * mask.unsqueeze(1))
            loss = cls_loss + bbox_loss * 0.5

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for pixel_values, cls_target, bbox_target, mask in val_loader:
                pixel_values = pixel_values.to(device)
                cls_target = cls_target.to(device)
                bbox_target = bbox_target.to(device)
                mask = mask.to(device)

                cls_pred, bbox_pred = model(pixel_values)
                cls_loss = cls_criterion(cls_pred, cls_target)
                bbox_loss = bbox_criterion(bbox_pred * mask.unsqueeze(1), bbox_target * mask.unsqueeze(1))
                val_loss += (cls_loss + bbox_loss * 0.5).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        logger.info(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, "dino_detector_best.pt"))
            logger.info(f"  Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    logger.info(f"Training complete. Best val_loss: {best_val_loss:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train DINOv2 UI component detector")
    parser.add_argument("--data-dir", type=str, required=True, help="Training data directory")
    parser.add_argument("--output-dir", type=str, default="models", help="Model output directory")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (small for 6GB VRAM)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--early-stop", type=int, default=10, help="Early stopping patience")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)

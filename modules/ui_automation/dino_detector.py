"""DINOv2-based UI component detection for mini-program screenshots.

Uses DINOv2 ViT-S/14 as a visual feature extractor with a lightweight detection head.
Adapted for mini-programs: works on screenshots without needing DOM access.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional
from transformers import Dinov2Model, Dinov2Config
from config.settings import settings
from utils import logger


class UIComponentDetector(nn.Module):
    """
    DINOv2-based UI component detector for mini-program screenshots.

    Uses DINOv2 backbone + lightweight detection head to identify 14 types
    of interactive UI components from pixel-level screenshots only.
    """

    COMPONENT_CLASSES = [
        "background",    # 0
        "button",        # 1 - clickable button
        "card",          # 2 - card container
        "checkbox",      # 3 - checkbox
        "drawer",        # 4 - drawer/sidebar
        "edit_text",     # 5 - text input field
        "icon",          # 6 - icon
        "modal",         # 7 - modal/popup
        "page_indicator",# 8 - page indicator dots
        "progress_bar",  # 9 - progress bar
        "radio_button",  # 10 - radio button
        "seek_bar",      # 11 - slider/seekbar
        "switch_btn",    # 12 - toggle switch
        "toolbar",       # 13 - toolbar
        "top_bar",       # 14 - status/top bar
    ]
    INTERACTIVE_CLASSES = {1, 3, 5, 7, 10, 11, 12}  # Actually clickable/interactable

    def __init__(self, num_classes: int = 15, freeze_backbone: bool = True):
        super().__init__()
        self.num_classes = num_classes

        # Load DINOv2-small backbone (~21M params, ~1GB VRAM)
        logger.info(f"Loading DINOv2 backbone: {settings.dino_model_name}")
        self.backbone = Dinov2Model.from_pretrained(settings.dino_model_name)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        hidden_dim = self.backbone.config.hidden_size  # 384 for dinov2-small

        # Lightweight detection head
        self.detection_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )

        # Bounding box regression head
        self.bbox_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 4, kernel_size=1),
        )

        self._warmup_done = False

    def _warmup(self, device: torch.device):
        """Run a warmup forward pass to initialize lazy modules."""
        if self._warmup_done:
            return
        dummy = torch.randn(1, 3, settings.dino_image_size, settings.dino_image_size).to(device)
        with torch.no_grad():
            _ = self.forward(dummy)
        self._warmup_done = True
        logger.info("DINOv2 detector warmup complete")

    def forward(self, pixel_values: torch.Tensor):
        """
        Args:
            pixel_values: (B, 3, H, W) normalized images

        Returns:
            class_logits: (B, num_classes, H_p, W_p)
            bbox_preds: (B, 4, H_p, W_p)
        """
        # Extract patch features from DINOv2
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        # Use last hidden state: (B, N_patches + 1, hidden_dim)
        # Remove CLS token, reshape to spatial
        last_hidden = outputs.last_hidden_state  # (B, N+1, D)

        B = last_hidden.shape[0]
        D = last_hidden.shape[-1]
        # Number of patches per side
        patch_size = self.backbone.config.patch_size  # 14
        img_size = settings.dino_image_size  # 518
        n_patches = img_size // patch_size  # 37

        # Remove CLS token and reshape
        patch_features = last_hidden[:, 1:, :]  # (B, N, D)
        patch_features = patch_features.transpose(1, 2)  # (B, D, N)
        patch_features = patch_features.reshape(B, D, n_patches, n_patches)

        class_logits = self.detection_head(patch_features)  # (B, C, 37, 37)
        bbox_preds = self.bbox_head(patch_features)  # (B, 4, 37, 37)

        return class_logits, bbox_preds


class DinoDetector:
    """
    High-level interface for UI component detection on mini-program screenshots.

    Provides: detect(image) -> List of detected components with bbox, class, confidence.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.device = torch.device(settings.device)
        self.model = UIComponentDetector().to(self.device)
        self.model.eval()

        if model_path and Path(model_path).exists():
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            logger.info(f"Loaded detector weights from {model_path}")

        self.model._warmup(self.device)

    @torch.no_grad()
    def detect(self, image, threshold: float = None) -> List[Dict]:
        """
        Detect UI components in a mini-program screenshot.

        Args:
            image: PIL Image, numpy array, or file path
            threshold: confidence threshold (default from settings)

        Returns:
            List of dicts with keys: bbox, class_name, class_id, confidence, center, is_interactive
        """
        if threshold is None:
            threshold = settings.dino_confidence_threshold

        # Preprocess
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")

        img_w, img_h = image.size
        pixel_values = self._preprocess(image)

        # Forward pass
        class_logits, bbox_preds = self.model(pixel_values)
        # Upsample to original image size
        class_logits = F.interpolate(class_logits, size=(img_h, img_w), mode="bilinear", align_corners=False)
        bbox_preds = F.interpolate(bbox_preds, size=(img_h, img_w), mode="bilinear", align_corners=False)

        probs = torch.softmax(class_logits[0], dim=0)  # (C, H, W)
        bbox = bbox_preds[0]  # (4, H, W)

        detections = self._extract_detections(probs, bbox, img_w, img_h, threshold)
        return detections

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for DINOv2 (normalized, resized)."""
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((settings.dino_image_size, settings.dino_image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return transform(image).unsqueeze(0).to(self.device)

    def _extract_detections(self, probs: torch.Tensor, bbox: torch.Tensor,
                            img_w: int, img_h: int, threshold: float) -> List[Dict]:
        """Extract detection results from model outputs with NMS."""
        probs_np = probs.cpu().numpy()  # (C, H, W)
        bbox_np = bbox.cpu().numpy()    # (4, H, W)

        detections = []
        for class_id in range(1, self.model.num_classes):  # Skip background
            class_prob = probs_np[class_id]
            # Find peaks (local maxima) as detection centers
            from scipy import ndimage
            peak_mask = (class_prob == ndimage.maximum_filter(class_prob, size=15))
            peak_mask &= (class_prob > threshold)
            peaks_y, peaks_x = np.where(peak_mask)

            for py, px in zip(peaks_y, peaks_x):
                conf = float(class_prob[py, px])
                # Get bbox offsets at this position
                dx, dy, dw, dh = bbox_np[:, py, px]
                # Convert to absolute coordinates
                cx = px + dx * 0.1 * img_w
                cy = py + dy * 0.1 * img_h
                bw = max(abs(dw) * 0.5 * img_w, 20)
                bh = max(abs(dh) * 0.5 * img_h, 20)
                x1 = max(0, int(cx - bw / 2))
                y1 = max(0, int(cy - bh / 2))
                x2 = min(img_w - 1, int(cx + bw / 2))
                y2 = min(img_h - 1, int(cy + bh / 2))

                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "center": (int(cx), int(cy)),
                    "class_name": UIComponentDetector.COMPONENT_CLASSES[class_id],
                    "class_id": class_id,
                    "confidence": conf,
                    "is_interactive": class_id in UIComponentDetector.INTERACTIVE_CLASSES,
                })

        # Simple distance-based NMS
        detections = self._nms(detections, iou_threshold=0.3)
        return detections

    def _nms(self, detections: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
        """Simple distance-based non-maximum suppression."""
        if not detections:
            return detections
        detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        kept = []
        while detections:
            best = detections.pop(0)
            kept.append(best)
            detections = [d for d in detections if self._iou(best["bbox"], d["bbox"]) < iou_threshold]
        return kept

    @staticmethod
    def _iou(bbox_a, bbox_b) -> float:
        x1 = max(bbox_a[0], bbox_b[0])
        y1 = max(bbox_a[1], bbox_b[1])
        x2 = min(bbox_a[2], bbox_b[2])
        y2 = min(bbox_a[3], bbox_b[3])
        if x1 >= x2 or y1 >= y2:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
        area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
        return inter / (area_a + area_b - inter)

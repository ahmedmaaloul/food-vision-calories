from __future__ import annotations
from pathlib import Path
from typing import Dict
import torch
from torchvision import models, transforms
from PIL import Image
from app.models.calories import CalorieTable
import os
_WEIGHTS = Path(os.getenv("FOOD_WEIGHTS", "artifacts/best.pt"))

class FoodClassifier:
    def __init__(self, weights_path: str | Path = _WEIGHTS, img_size: int = 224):
        ckpt = torch.load(weights_path, map_location="cpu")
        self.classes = ckpt["classes"]
        # model skeleton
        m = models.resnet50(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, len(self.classes))
        m.load_state_dict(ckpt["model"], strict=True)
        self.device = (
            "mps" if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = m.to(self.device).eval()
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
        self.cals = CalorieTable("data/calories_map.csv")

    @torch.no_grad()
    def predict_pil(self, img: Image.Image) -> Dict:
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
        label = self.classes[idx.item()]
        return {
            "label": label,
            "confidence": float(conf.item()),
            "calories": int(self.cals.get(label)),
        }
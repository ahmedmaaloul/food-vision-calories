from __future__ import annotations
import os, math, time
from pathlib import Path
from typing import List
import torch, torch.nn as nn, torch.optim as optim
from torchvision import models
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from app.models.data import get_loaders

ART_DIR = Path("artifacts")
ART_DIR.mkdir(parents=True, exist_ok=True)

def plot_confusion_matrix(cm: np.ndarray, classes: List[str], save_path: Path):
    fig = plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)

@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    all_y, all_p = [], []
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        loss_sum += loss.item() * x.size(0)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += x.size(0)
        all_y.append(y.cpu().numpy())
        all_p.append(pred.cpu().numpy())
    acc = correct / max(total, 1)
    loss_mean = loss_sum / max(total, 1)
    y_true = np.concatenate(all_y) if all_y else np.array([])
    y_pred = np.concatenate(all_p) if all_p else np.array([])
    return loss_mean, acc, y_true, y_pred

def train():
    # ---------- Config (env-overridable) ----------
    data_root = os.getenv("FOOD101_ROOT", "data/food-101")
    img_size  = int(os.getenv("IMG_SIZE", "224"))
    batch_sz  = int(os.getenv("BATCH_SIZE", "64"))
    workers   = int(os.getenv("WORKERS", "4"))
    epochs    = int(os.getenv("EPOCHS", "5"))
    lr        = float(os.getenv("LR", "2e-4"))
    wd        = float(os.getenv("WD", "1e-4"))

    # Speed-up option for hackathon 😉 : subset classes
    # Example: "pizza,sushi,ramen,apple_pie,ice_cream,hot_dog,hamburger,caesar_salad,waffles,omelette"
    subset_csv = os.getenv("CLASSES_SUBSET", "")
    classes_subset = [c.strip() for c in subset_csv.split(",") if c.strip()] or None

    limit_tr = int(os.getenv("LIMIT_PER_CLASS_TRAIN", "0")) or None
    limit_va = int(os.getenv("LIMIT_PER_CLASS_VAL", "0")) or None

    device = (
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # ---------- Data ----------
    train_dl, val_dl, classes = get_loaders(
        root=data_root,
        img_size=img_size,
        batch_size=batch_sz,
        workers=workers,
        classes_subset=classes_subset,
        limit_per_class_train=limit_tr,
        limit_per_class_val=limit_va,
    )

    # ---------- Model ----------
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # ---------- MLflow ----------
    mlflow.set_experiment("food101")
    with mlflow.start_run(run_name="resnet50-ft") as run:
        mlflow.log_params({
            "backbone": "resnet50",
            "img_size": img_size,
            "batch_size": batch_sz,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": wd,
            "device": device,
            "classes_subset": ",".join(classes) if classes_subset else "ALL",
            "limit_per_class_train": limit_tr or 0,
            "limit_per_class_val": limit_va or 0,
        })
        # Save class list as artifact
        (ART_DIR / "classes.txt").write_text("\n".join(classes))
        mlflow.log_artifact(str(ART_DIR / "classes.txt"))

        best_acc = -1.0
        for ep in range(1, epochs + 1):
            # --- Train epoch ---
            model.train()
            total, correct, loss_sum = 0, 0, 0.0
            for step, (x, y) in enumerate(train_dl):
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * x.size(0)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += x.size(0)

            train_loss = loss_sum / max(total, 1)
            train_acc  = correct / max(total, 1)

            # --- Validate ---
            val_loss, val_acc, y_true, y_pred = evaluate(model, val_dl, device)

            mlflow.log_metric("train_loss", train_loss, step=ep)
            mlflow.log_metric("train_acc",  train_acc,  step=ep)
            mlflow.log_metric("val_loss",   val_loss,   step=ep)
            mlflow.log_metric("val_acc",    val_acc,    step=ep)

            print(f"[ep {ep:02d}] train_acc={train_acc:.3f} val_acc={val_acc:.3f}")

            # Save best
            if val_acc > best_acc:
                best_acc = val_acc
                ckpt_path = ART_DIR / "best.pt"
                torch.save({"model": model.state_dict(), "classes": classes}, ckpt_path)
                mlflow.log_artifact(str(ckpt_path))

                # Confusion matrix artifact (on best)
                if y_true.size and y_pred.size and len(classes) <= 40:  # avoid giant images
                    cm = confusion_matrix(y_true, y_pred)
                    cm_path = ART_DIR / "confusion_matrix.png"
                    plot_confusion_matrix(cm, classes, cm_path)
                    mlflow.log_artifact(str(cm_path))

        mlflow.log_metric("best_val_acc", best_acc)

if __name__ == "__main__":
    train()

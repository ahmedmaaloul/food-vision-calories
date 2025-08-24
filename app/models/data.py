from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class Food101ListDataset(Dataset):
    """
    Food-101 original layout:
      food-101/
        images/<class>/<img>.jpg
        meta/train.txt         (lines like: "apple_pie/1005649")
        meta/test.txt
    This dataset reads the official lists and supports class subsetting.
    """
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        img_size: int = 224,
        classes_subset: Optional[List[str]] = None,
        limit_per_class: Optional[int] = None,
    ):
        root = Path(root)
        assert split in {"train", "test"}
        self.root = root
        self.images_root = root / "images"
        meta_file = root / "meta" / f"{split}.txt"
        if not meta_file.exists():
            raise FileNotFoundError(
                f"Couldn't find {meta_file}. Expected Food-101 at {root} "
                "(download from ETH Zurich link or Kaggle and extract here)."
            )

        # Read all items -> "class/imgid"
        items = [ln.strip() for ln in meta_file.read_text().splitlines() if ln.strip()]
        # Determine all classes from list
        all_classes = sorted({it.split("/")[0] for it in items})

        # Optional subset of classes
        if classes_subset:
            subset_set = {c.strip().lower().replace(" ", "_") for c in classes_subset}
            classes = [c for c in all_classes if c in subset_set]
        else:
            classes = all_classes

        # Build index map
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        # Filter items to selected classes, apply per-class limit if any
        per_class_counter = {c: 0 for c in classes}
        filtered: List[Tuple[Path, int]] = []
        for it in items:
            c = it.split("/")[0]
            if c not in self.class_to_idx:
                continue
            if limit_per_class is not None and per_class_counter[c] >= limit_per_class:
                continue
            img_path = self.images_root / f"{it}.jpg"
            if img_path.exists():
                filtered.append((img_path, self.class_to_idx[c]))
                per_class_counter[c] += 1

        self.samples = filtered
        self.classes = classes

        # Transforms
        if split == "train":
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return self.tf(img), y


def get_loaders(
    root: str | Path = "data/food-101",
    img_size: int = 224,
    batch_size: int = 64,
    workers: int = 4,
    classes_subset: Optional[List[str]] = None,
    limit_per_class_train: Optional[int] = None,
    limit_per_class_val: Optional[int] = None,
):
    train_ds = Food101ListDataset(
        root, "train", img_size=img_size,
        classes_subset=classes_subset,
        limit_per_class=limit_per_class_train
    )
    val_ds = Food101ListDataset(
        root, "test", img_size=img_size,
        classes_subset=train_ds.classes if classes_subset else None,
        limit_per_class=limit_per_class_val
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=workers)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_dl, val_dl, train_ds.classes

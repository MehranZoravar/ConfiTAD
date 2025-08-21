from pathlib import Path
from typing import List, Tuple
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms

# ---------- Basic dataset ----------

class ImagePathsDataset(Dataset):
    def __init__(self, paths: List[Path], transform=None):
        self.paths = [Path(p) for p in paths]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, str(p)

# ---------- Utilities ----------

def _list_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]

def _split_train_calib(train_good_paths: List[Path], calib_fraction: float, seed: int) -> Tuple[List[Path], List[Path]]:
    rng = random.Random(seed)
    paths = train_good_paths.copy()
    rng.shuffle(paths)
    n_calib = max(1, int(len(paths) * calib_fraction))
    calib = paths[:n_calib]
    train = paths[n_calib:]
    return train, calib

# ---------- Transforms ----------

def make_eval_transform(image_size: int):
    # Deterministic for calibration/test
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def make_strong_transform(image_size: int, aug_cfg: dict):
    cj = aug_cfg.get("color_jitter", [0.10, 0.10, 0.10, 0.05])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=aug_cfg.get("hflip_p", 0.5)),
        transforms.RandomRotation(aug_cfg.get("rotation_deg", 10)),
        transforms.RandomAffine(
            degrees=aug_cfg.get("affine_deg", 5),
            translate=(aug_cfg.get("translate", 0.05), aug_cfg.get("translate", 0.05))
        ),
        transforms.ColorJitter(*cj),   # brightness, contrast, saturation, hue
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

class AugmentedCopiesDataset(Dataset):
    """
    Repeat each image N times with a strong augmentation to create a denser nominal set.
    """
    def __init__(self, base_paths: List[Path], n_copies: int, transform):
        self.paths = [Path(p) for p in base_paths]
        self.n_copies = int(n_copies)
        self.transform = transform
        if self.n_copies <= 0:
            raise ValueError("n_copies must be > 0 for AugmentedCopiesDataset")

    def __len__(self):
        return len(self.paths) * self.n_copies

    def __getitem__(self, idx):
        base_idx = idx % len(self.paths)
        p = self.paths[base_idx]
        img = Image.open(p).convert("RGB")
        # Every access applies a fresh stochastic transform
        img = self.transform(img)
        return img, f"{p}#aug{idx//len(self.paths)}"

# ---------- Public builder ----------

def build_dataloaders(
    data_root: str,
    dataset_name: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    calib_fraction: float,
    seed: int,
    augment_cfg: dict | None = None,
    augment_ref_copies: int = 0,
):
    """
    Returns loaders: train_ref_loader, calib_loader, test_good_loader, test_bad_loader
    - train_ref_loader yields the nominal reference set (with optional augmentation)
    - calib/test loaders are deterministic (no augmentation)
    """
    root = Path(data_root) / dataset_name

    train_good = _list_images(root / "train" / "good")
    test_good = _list_images(root / "test" / "good")
    test_bad  = _list_images(root / "test" / "bad")

    if len(train_good) == 0:
        raise FileNotFoundError(f"No images found in {root/'train/good'}")
    if len(test_good) == 0:
        print(f"[WARN] No images in {root/'test/good'} — continuing.")
    if len(test_bad) == 0:
        print(f"[WARN] No images in {root/'test/bad'} — continuing.")

    train_good_split, calib_good_split = _split_train_calib(train_good, calib_fraction, seed)

    # Transforms
    eval_tfm = make_eval_transform(image_size)
    aug_cfg = augment_cfg or {}
    strong_tfm = make_strong_transform(image_size, aug_cfg) if aug_cfg.get("enable", True) else eval_tfm

    # Reference (train/good) — with optional augmentation strategy
    ref_ds_core = ImagePathsDataset(train_good_split, strong_tfm)  # on-the-fly aug by default
    if augment_ref_copies and augment_ref_copies > 0:
        # Add N stochastic copies per image (offline-style densification)
        ref_aug_ds = AugmentedCopiesDataset(train_good_split, n_copies=augment_ref_copies, transform=strong_tfm)
        ref_ds = ConcatDataset([ref_ds_core, ref_aug_ds])
    else:
        ref_ds = ref_ds_core

    # Calibration & Test — deterministic
    calib_ds = ImagePathsDataset(calib_good_split, eval_tfm)
    test_good_ds = ImagePathsDataset(test_good, eval_tfm)
    test_bad_ds  = ImagePathsDataset(test_bad,  eval_tfm)

    loader_args = dict(batch_size=batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
    train_ref_loader = DataLoader(ref_ds, **loader_args)
    calib_loader     = DataLoader(calib_ds, **loader_args)
    test_good_loader = DataLoader(test_good_ds, **loader_args)
    test_bad_loader  = DataLoader(test_bad_ds, **loader_args)

    return train_ref_loader, calib_loader, test_good_loader, test_bad_loader

import argparse, yaml
from pathlib import Path
import torch

from data_loader import build_dataloaders
from models import build_embedders, get_device, deep_svdd_train

def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path, "r"))
    device = get_device(cfg["model"]["device"])
    backbones = cfg["model"]["backbones"]
    pretrained = cfg["model"]["pretrained"]

    # Load only the reference (nominal) loader; no aug copies needed (but on-the-fly aug is fine)
    train_loader, _, _, _ = build_dataloaders(
        data_root=cfg["paths"]["data_root"],
        dataset_name=cfg["paths"]["dataset_name"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        calib_fraction=cfg["data"]["calib_fraction"],
        seed=cfg["conformal"]["seed"],
        augment_cfg=cfg.get("data", {}).get("augment", {}),
        augment_ref_copies=int(cfg.get("data", {}).get("augment_ref_copies", 0)),
    )

    embedders = build_embedders(backbones, pretrained=pretrained)

    tcfg = cfg["training"]
    save_dir = Path(tcfg["save_dir"])
    for spec in embedders:
        ckpt = save_dir / f"{spec.name.replace('/', '_')}_svdd.pth"
        deep_svdd_train(
            spec,
            train_loader=train_loader,
            device=device,
            epochs=int(tcfg["epochs"]),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
            adapter_dim=int(tcfg["adapter_dim"]),
            save_path=ckpt,
        )

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    main(args.config)

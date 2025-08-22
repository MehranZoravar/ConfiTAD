import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import build_dataloaders
from models import build_embedders, get_device, extract_embeddings, SVDDAdapter, EmbeddingModel
from conformal_utils import p_values_from_scores, vote, knn_scores, fit_threshold

warnings.filterwarnings("ignore", message="Unexpected keys .* norm.*")
warnings.filterwarnings("ignore", message="'pin_memory' argument is set as true.*")


def model_from_ckpt(spec, ckpt_path: Path, device: torch.device, adapter_dim_fallback: int = 256):
    """
    If an SVDD adapter checkpoint exists, load it; otherwise return frozen backbone-only.
    """
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        adim = int(ckpt.get("feat_dim", adapter_dim_fallback))
        adapter = SVDDAdapter(spec.feat_dim, hidden_dim=adim)
        adapter.load_state_dict(ckpt["adapter_state"])
        mdl = EmbeddingModel(spec.model, adapter=adapter, freeze_backbone=True)
        mdl.eval().to(device)
        print(f"[Eval] Loaded adapter for {spec.name} from {ckpt_path}")
        return mdl
    else:
        mdl = EmbeddingModel(spec.model, adapter=None, freeze_backbone=True)
        mdl.eval().to(device)
        print(f"[Eval] No adapter for {spec.name}; using pretrained-only features.")
        return mdl


def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path, "r"))

    # --- dataloaders ---
    train_loader, calib_loader, test_good_loader, test_bad_loader = build_dataloaders(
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

    # --- models ---
    device = get_device(cfg["model"]["device"])
    backbones = cfg["model"]["backbones"]
    embedders = build_embedders(backbones, pretrained=cfg["model"]["pretrained"])
    ckpt_dir = Path(cfg.get("training", {}).get("save_dir", "outputs/checkpoints"))
    metric = cfg["conformal"]["distance"]
    alpha = cfg["conformal"]["alpha"]
    k = cfg["conformal"]["knn_k"]

    per_model = {}
    print(f"Backbones: {backbones}")
    for spec in embedders:
        ckpt = ckpt_dir / f"{spec.name.replace('/', '_')}_svdd.pth"
        embed_model = model_from_ckpt(spec, ckpt, device)

        train_Z, _ = extract_embeddings(embed_model, train_loader, device)
        calib_Z, _ = extract_embeddings(embed_model, calib_loader, device)
        good_Z, _  = extract_embeddings(embed_model, test_good_loader, device)
        bad_Z,  _  = extract_embeddings(embed_model, test_bad_loader,  device)

        train_np, calib_np = train_Z.numpy(), calib_Z.numpy()
        good_np,  bad_np   = good_Z.numpy(),  bad_Z.numpy()

        # kNN scores
        calib_scores = knn_scores(calib_np, train_np, k=k, metric=metric)
        good_scores  = knn_scores(good_np,  train_np, k=k, metric=metric)
        bad_scores   = knn_scores(bad_np,   train_np, k=k, metric=metric)

        # conformal p-values
        good_p = p_values_from_scores(good_scores, calib_scores)
        bad_p  = p_values_from_scores(bad_scores,  calib_scores)

        # binary predictions (1=anomaly if p<alpha)
        good_pred = (good_p < alpha).astype(int)
        bad_pred  = (bad_p  < alpha).astype(int)

        per_model[spec.name] = dict(
            calib_scores=calib_scores,
            good_scores=good_scores,
            bad_scores=bad_scores,
            good_p=good_p,
            bad_p=bad_p,
            good_pred=good_pred,
            bad_pred=bad_pred,
        )

    # --- ensemble voting ---
    names = list(per_model.keys())
    good_pred_mat = np.stack([per_model[n]["good_pred"] for n in names], axis=0) if len(per_model[names[0]]["good_pred"]) else np.empty((len(names), 0))
    bad_pred_mat  = np.stack([per_model[n]["bad_pred"]  for n in names], axis=0) if len(per_model[names[0]]["bad_pred"])  else np.empty((len(names), 0))

    vcfg = cfg.get("voting", {})
    mode = vcfg.get("mode", "majority")
    weights = vcfg.get("weights", None)
    tie_breaker = vcfg.get("tie_breaker", "positive_if_any")

    good_ens = vote(good_pred_mat, mode=mode, weights=weights, tie_breaker=tie_breaker) if good_pred_mat.size else np.array([])
    bad_ens  = vote(bad_pred_mat,  mode=mode, weights=weights,  tie_breaker=tie_breaker) if bad_pred_mat.size  else np.array([])

    y_true = np.array([0]*len(good_ens) + [1]*len(bad_ens))
    y_pred = np.concatenate([good_ens, bad_ens]) if y_true.size else np.array([])

    # AUROC (using mean scores for reporting)
    mean_good_scores = np.stack([per_model[n]["good_scores"] for n in names], axis=1).mean(axis=1) if names else np.array([])
    mean_bad_scores  = np.stack([per_model[n]["bad_scores"]  for n in names], axis=1).mean(axis=1) if names else np.array([])
    all_scores = np.concatenate([mean_good_scores, mean_bad_scores]) if y_true.size else np.array([])

    try:
        auroc = float(roc_auc_score(y_true, all_scores)) if all_scores.size else None
    except Exception:
        auroc = None

    # --- report ---
    print("=== Evaluation (p-value voting) ===")
    if y_true.size:
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        rep = classification_report(y_true, y_pred, target_names=["good", "bad"], zero_division=0)
        print(f"Voting mode: {mode} | alpha={alpha}")
        print(f"AUROC (mean-score): {auroc}")
        print("Confusion matrix [[TN, FP], [FN, TP]]:\n", cm)
        print(rep)
    else:
        print("No test samples found.")

    # --- save ---
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "pvalue_voting_outputs.npz",
        names=np.array(names),
        voting_mode=mode,
        alpha=alpha,
        good_ens=good_ens, bad_ens=bad_ens,
    )
    with open(out_dir / "metrics.txt", "a") as f:
        f.write("\n=== P-Value Voting ===\n")
        f.write(f"mode={mode} alpha={alpha}\n")
        if y_true.size:
            f.write(f"AUROC_mean_score={auroc}\n")
            f.write(f"y_true={y_true.tolist()}\n")
            f.write(f"y_pred={y_pred.tolist()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    main(args.config)

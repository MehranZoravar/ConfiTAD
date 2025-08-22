from typing import List, Tuple, Optional
from dataclasses import dataclass
import torch
from torch import nn
import timm
from pathlib import Path

def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

@dataclass
class EmbedderSpec:
    name: str
    model: nn.Module
    feat_dim: int

def build_timm_embedder(name: str, pretrained: bool = True) -> EmbedderSpec:
    # Return feature vectors (num_classes=0 + global_pool='avg')
    model = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="avg")
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        z = model(dummy)
        feat_dim = int(z.shape[-1])
    return EmbedderSpec(name=name, model=model, feat_dim=feat_dim)

def build_embedders(backbones: List[str], pretrained: bool = True) -> List[EmbedderSpec]:
    return [build_timm_embedder(bb, pretrained=pretrained) for bb in backbones]

# ----------------- Optional SVDD Adapter -----------------

class SVDDAdapter(nn.Module):
    """
    A small projection head after the frozen backbone to learn a compact embedding
    for nominal data (Deep SVDD style).
    """
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: Optional[int] = None):
        super().__init__()
        odim = out_dim or hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, odim),
        )

    def forward(self, x):
        return self.net(x)

class EmbeddingModel(nn.Module):
    """
    backbone (frozen) -> optional adapter (trained).
    """
    def __init__(self, backbone: nn.Module, adapter: Optional[nn.Module] = None, freeze_backbone: bool = True):
        super().__init__()
        self.backbone = backbone
        self.adapter = adapter
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x):
        z = self.backbone(x)                 # [B, D]
        if self.adapter is not None:
            z = self.adapter(z)              # [B, D']
        return z

# ----------------- Training utilities -----------------

@torch.no_grad()
def extract_embeddings(model: nn.Module, loader, device: torch.device):
    model.eval().to(device)
    embs, paths = [], []
    for x, p in loader:
        x = x.to(device, non_blocking=True)
        z = model(x)
        embs.append(z.cpu())
        paths.extend(p)
    return torch.cat(embs, dim=0), paths

def deep_svdd_train(
    spec: EmbedderSpec,
    train_loader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    adapter_dim: int,
    save_path: Path,
):
    """
    Train an SVDD adapter on nominal data only. Objective:
    minimize || adapter(backbone(x)) - c ||^2 where c is a center in the *adapter* space.
    """
    backbone = spec.model
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    # Build adapter + combined embedding model
    adapter = SVDDAdapter(spec.feat_dim, hidden_dim=adapter_dim).to(device)
    model = EmbeddingModel(backbone, adapter=adapter, freeze_backbone=True).to(device)

    # ---- compute center in the ADAPTER space ----
    with torch.no_grad():
        feats_list = []
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            z = model(x)                    # passes through backbone -> adapter
            feats_list.append(z)
        Z = torch.cat(feats_list, dim=0)     # [N, adapter_dim]
        c = Z.mean(dim=0).detach()           # [adapter_dim]
    c = c.to(device)

    optim = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        n = 0
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            z = model(x)                    # [B, adapter_dim]
            loss = ((z - c) ** 2).sum(dim=1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.item()) * x.size(0)
            n += x.size(0)
        print(f"[SVDD][{spec.name}] epoch {epoch}/{epochs} loss={total / max(n,1):.6f}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"adapter_state": adapter.state_dict(),
         "center": c.detach().cpu(),
         "feat_dim": adapter_dim},
        save_path
    )
    print(f"[SVDD] Saved adapter → {save_path}")

def maybe_load_adapter(spec: EmbedderSpec, ckpt_path: Path, device: torch.device) -> EmbeddingModel:
    """
    If a checkpoint exists, load adapter + center and return combined embedding model.
    Otherwise, return just the backbone (pretrained, frozen).
    """
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        adapter = SVDDAdapter(spec.feat_dim, hidden_dim=ckpt.get("feat_dim", 256))
        adapter.load_state_dict(ckpt["adapter_state"])
        model = EmbeddingModel(spec.model, adapter=adapter, freeze_backbone=True)
        model.eval().to(device)
        model.center = ckpt.get("center", None)  # optional for scoring; stored on CPU
        print(f"[Eval] Loaded adapter for {spec.name} from {ckpt_path}")
        return model
    else:
        print(f"[Eval] No adapter for {spec.name}; using pretrained features only.")
        return EmbeddingModel(spec.model, adapter=None, freeze_backbone=True)

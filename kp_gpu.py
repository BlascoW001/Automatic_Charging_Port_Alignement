import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from keypoint_lib import EVCIKeypoints, make_heatmaps, decode, photometric_aug, dev, mean, std, SCALE


def make_backbone(name):
    if name in ("resnet18", "resnet34", "resnet50"):
        m = getattr(tvm, name)(weights="DEFAULT")
        return nn.Sequential(*list(m.children())[:-2]), (2048 if name == "resnet50" else 512)
    if name == "mobilenet_v3_large":
        return tvm.mobilenet_v3_large(weights="DEFAULT").features, 960
    if name == "efficientnet_b0":
        return tvm.efficientnet_b0(weights="DEFAULT").features, 1280
    if name == "convnext_tiny":
        return tvm.convnext_tiny(weights="DEFAULT").features, 768
    raise ValueError(name)


class HeatmapNetG(nn.Module):
    """Same head as HeatmapNet (stride-32 features upsampled to 64x64 heatmaps), any backbone."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone, c = make_backbone(backbone)
        up = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.head = nn.Sequential(up(c, 256), up(256, 128), up(128, 64), nn.Conv2d(64, 3, 1))

    def forward(self, x):
        return self.head(self.backbone(x))


def load_gpu(split, img_dir=None):
    """Whole split as uint8 tensors on the GPU, with the keypoints and a DC_Off mask."""
    ds = EVCIKeypoints(split, img_dir=img_dir)
    X = torch.stack([(ds[i][0] * 255).round().to(torch.uint8) for i in range(len(ds))]).to(dev)
    Kp = torch.stack([ds[i][1] for i in range(len(ds))]).to(dev)
    off = torch.tensor(ds.df["orig_file_name"].str.contains("_DC_Off").to_numpy(), device=dev)
    return X, Kp, off


@torch.no_grad()
def eval_gpu(model, X, Kp, bs=64):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].float().div(255)
        pred = decode(model((x - mean) / std))
        out.append(((pred - Kp[i:i + bs]) * SCALE).norm(dim=-1))
    return torch.cat(out)                                   # (N, 3), original pixels


def train_model(backbone, seed, data, epochs=30, lr=3e-4, bs=16, aug=True, suffix=""):
    tag = f"{backbone}_s{seed}"
    torch.manual_seed(seed)
    Xtr, Ktr, _ = data["train"]
    Xva, Kva, Ova = data["val"]
    model = HeatmapNetG(backbone).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    best, hist, t_ep = float("inf"), [], []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr), device=dev)
        for b in range(0, len(Xtr), bs):
            idx = perm[b:b + bs]
            if len(idx) < 2:
                continue                                    # BatchNorm needs more than one sample
            x = Xtr[idx].float().div(255)
            if aug:
                x = photometric_aug(x)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model((x - mean) / std)
            loss = F.mse_loss(out.float(), make_heatmaps(Ktr[idx]))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        torch.cuda.synchronize()
        t_ep.append(time.time() - t0)
        e = eval_gpu(model, Xva, Kva)
        val, val_off = e.mean().item(), e[Ova].mean().item()
        hist.append((ep + 1, val, val_off))
        if val < best:
            best, best_off, best_ep = val, val_off, ep + 1
            torch.save(model.state_dict(), f"checkpoints/{tag}_best.pt")
    return dict(tag=tag, backbone=backbone, seed=seed, best_val=best, val_dcoff=best_off, best_epoch=best_ep,
                sec_per_epoch=float(np.mean(t_ep)), params_M=sum(p.numel() for p in model.parameters()) / 1e6,
                hist=hist)
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torchvision
from PIL import Image
from torch.utils.data import Dataset

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "evci_repurposed" / "keypoints.csv"
IMG_DIR = BASE_DIR / "evci_repurposed" / "images_256"
ORIG_W, ORIG_H = 2048, 1536
KP_COLS = ["hl_x", "hl_y", "hr_x", "hr_y", "ac_x", "ac_y"]

dev = "cuda" if torch.cuda.is_available() else "cpu"

mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
SCALE = torch.tensor([2048 / 256, 1536 / 256], device=dev)   # 256-px space -> original pixels


class EVCIKeypoints(Dataset):
    def __init__(self, split, size=(256, 256)):
        df = pd.read_csv(CSV_PATH)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.W, self.H = size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(IMG_DIR / row["image_file"]).convert("RGB")
        kps = row[KP_COLS].to_numpy(dtype=np.float32).reshape(3, 2)
        kps[:, 0] *= self.W / ORIG_W
        kps[:, 1] *= self.H / ORIG_H
        img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        return img_t, torch.from_numpy(kps)


class HeatmapNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(r.children())[:-2])      # 256x256 -> (512, 8, 8)
        up = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1),
                                        nn.BatchNorm2d(o), nn.ReLU(True))
        self.head = nn.Sequential(up(512, 256), up(256, 128), up(128, 64),
                                  nn.Conv2d(64, 3, 1))               # -> (3, 64, 64)

    def forward(self, x):
        return self.head(self.backbone(x))


def make_heatmaps(kps, size=64, stride=4, sigma=2.0):
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    xs, ys = xs.to(kps), ys.to(kps)
    cx = (kps[..., 0] / stride)[..., None, None]
    cy = (kps[..., 1] / stride)[..., None, None]
    return torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))


def decode(hm, stride=4, beta=50.0):                 # soft-argmax -> coords in 256-px space
    B, K, H, W = hm.shape
    p = torch.softmax(beta * hm.flatten(2), dim=-1).view(B, K, H, W)
    xs = torch.arange(W, device=hm.device, dtype=hm.dtype)
    ys = torch.arange(H, device=hm.device, dtype=hm.dtype)
    return torch.stack([(p.sum(2) * xs).sum(-1) * stride,
                        (p.sum(3) * ys).sum(-1) * stride], -1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    errs = []
    for x, k in loader:
        x, k = x.to(dev), k.to(dev)
        pred = decode(model((x - mean) / std))
        errs.append(((pred - k) * SCALE).norm(dim=-1).cpu())          # (B, 3) in px
    return torch.cat(errs).mean().item()
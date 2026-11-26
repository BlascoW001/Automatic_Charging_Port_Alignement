import json
import sys
from pathlib import Path

import torch

from kp_gpu import load_gpu, train_model

torch.backends.cudnn.benchmark = True
Path("checkpoints").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

DEFAULT = "resnet18,resnet34,resnet50,mobilenet_v3_large,efficientnet_b0,convnext_tiny"
backbones = (sys.argv[1] if len(sys.argv) > 1 else DEFAULT).split(",")
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
fname = f"results/sweep{suffix}.jsonl" if epochs >= 10 else "results/sweep_smoke.jsonl"

print("device:", torch.cuda.get_device_name(0))
data = {s: load_gpu(s) for s in ("train", "val")}
for bb in backbones:
    for seed in range(n_seeds):
        r = train_model(bb, seed, data, epochs=epochs)
        print(f"{bb:20s} seed {seed} | val {r['best_val']:.1f} px | DC_Off {r['val_dcoff']:.1f} | "
              f"best epoch {r['best_epoch']} | {r['sec_per_epoch']:.1f} s/epoch | {r['params_M']:.1f} M params",
              flush=True)
        with open(fname, "a") as f:
            f.write(json.dumps(r) + "\n")
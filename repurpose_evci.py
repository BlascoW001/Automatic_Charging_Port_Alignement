"""
Re-split the already-repurposed EVCI-A dataset by scene.

Starting point (produced earlier from the raw EVCI-A Validation + Test sets):
  evci_repurposed/
    images/          -- the 1,842 usable images (flat)
    keypoints.csv    -- image_file, split, hl_x, hl_y, hr_x, hr_y, ac_x, ac_y,
                        orig_source, orig_file_name  (+ scene, added/updated here)

This script does NOT need the raw EVCI folders. It:
  1. derives each image's scene from its original filename,
  2. assigns train/val/test per scene (SPLIT_BY_SCENE, everything else -> train),
  3. rewrites keypoints.csv and manifest.json,
  4. verifies that no scene appears in more than one split.

Keypoints: hl = HolePairLeft, hr = HolePairRight, ac = ACHole
(centers of the original COCO bounding boxes).

USAGE:  python repurpose_evci.py
"""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Anchored to this script's folder, independent of the terminal's working directory.
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "evci_repurposed"
IMG_DIR = OUT_DIR / "images"
CSV_PATH = OUT_DIR / "keypoints.csv"
MANIFEST_PATH = OUT_DIR / "manifest.json"

# Scene-level split. A scene = vehicle + date + time of day + location, with the
# DC_On/DC_Off variants merged, so near-duplicate frames never end up on both
# sides of the train/test boundary.
SPLIT_BY_SCENE = {
    "Niro_White_2018_Sunny_Time(20200716)_Night_OutsideB": "test",
    "BoltEV_White_2019_Sunny_Time(20200721)_Daytime_InsideB": "test",
    "BoltEV_White_2019_Sunny_Time(20200721)_Sunset_OutsideB": "val",
    "Niro_White_2018_Sunny_Time(20200716)_Daytime_OutsideB": "val",
    # every other scene -> train
}


def scene_of(orig_file_name):
    s = re.sub(r"_color\d+\.\w+$", "", orig_file_name)   # drop frame index
    return re.sub(r"_DC(_On|_Off)?$", "", s)              # merge DC On/Off


def main():
    # --- 1. sanity checks on inputs -------------------------------------
    for label, p in [("images folder", IMG_DIR), ("keypoints.csv", CSV_PATH)]:
        if not p.exists():
            raise SystemExit(f"MISSING {label}: {p}")

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    print(f"Read {len(rows)} rows from {CSV_PATH.name}")

    missing = [r["image_file"] for r in rows if not (IMG_DIR / r["image_file"]).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} images listed in the CSV are not in {IMG_DIR}. "
            f"First few: {missing[:3]}"
        )

    # --- 2. scene + split ------------------------------------------------
    for r in rows:
        r["scene"] = scene_of(r["orig_file_name"])

    unknown = set(SPLIT_BY_SCENE) - {r["scene"] for r in rows}
    assert not unknown, f"Scene names not found in the data (typo?): {unknown}"

    for r in rows:
        r["split"] = SPLIT_BY_SCENE.get(r["scene"], "train")

    # --- 3. write keypoints.csv and manifest.json -----------------------
    if "scene" not in fieldnames:
        fieldnames.append("scene")

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest = [
        {
            "file_name": r["image_file"],
            "split": r["split"],
            "orig_source": r["orig_source"],
            "orig_file_name": r["orig_file_name"],
            "scene": r["scene"],
        }
        for r in rows
    ]
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # --- 4. report + leakage check ---------------------------------------
    counts = Counter(r["split"] for r in rows)
    print(f"\nDone. {counts['train']} train / {counts['val']} val / {counts['test']} test images")

    splits_of_scene = defaultdict(set)
    for r in rows:
        splits_of_scene[r["scene"]].add(r["split"])
    leaky = [s for s, sp in splits_of_scene.items() if len(sp) > 1]
    print(f"{len(splits_of_scene)} scenes, {len(leaky)} appear in more than one split")

    for split in ("train", "val", "test"):
        scenes = sorted({r["scene"] for r in rows if r["split"] == split})
        print(f"\n[{split}] {len(scenes)} scenes")
        for s in scenes:
            print("   ", s)


if __name__ == "__main__":
    main()
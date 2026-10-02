"""
Repurpose EVCI-A (Validation + Test only) into your own train/val/test split,
with 3-point pose keypoints (top, bottom-left, bottom-right) derived from
each category's bounding-box center.

USAGE
-----
1. Put this script next to your two extracted folders, e.g.:

   Charging Port Detection/
     EVCI_A_set_Test/
       img/...
       instances_Test.json
     EVCI_A_set_Validation/
       img/...
       instances_Validate.json
     repurpose_evci.py   <-- this file

2. pip install pillow   (only needed if you want image-size fallback; usually not required)
3. python repurpose_evci.py

OUTPUT
------
A new folder `evci_repurposed/` containing:
  images/                  -- all usable images, copied, flat
  keypoints.csv            -- image_file, split, top_x, top_y, bl_x, bl_y, br_x, br_y
  manifest.json            -- which original set (test/validation) + original filename
                              each image came from, for your report's dataset section
  coco_train.json / coco_val.json / coco_test.json
                            -- same images re-split, still in COCO box format, in case
                              you end up wanting a detector (not just keypoints) later
"""

import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

random.seed(42)  # reproducible split -- report this seed in your methodology

# ---- 1. Point these at your extracted folders -----------------------------
# Anchored to this script's own folder, so it works regardless of the
# terminal's current working directory when you launch it.
BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "EVCI_A_set_Test"
VAL_DIR = BASE_DIR / "EVCI_A_set_Validation"
TEST_JSON = TEST_DIR / "instances_Test.json"
VAL_JSON = VAL_DIR / "instances_Validate.json"

OUT_DIR = BASE_DIR / "evci_repurposed"
OUT_IMG_DIR = OUT_DIR / "images"

# New split ratios (of the ~1,900 merged images)
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15


def load_coco(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def detect_category_roles(categories):
    """Map category_id -> our internal role name, by matching the real EVCI
    category names: HolePairLeft, HolePairRight, ACHole (the three labeled
    parts of the AC charging inlet)."""
    roles = {}
    for cat in categories:
        name = cat["name"].lower().replace("-", "").replace("_", "").replace(" ", "")
        if "holepairleft" in name:
            roles[cat["id"]] = "hole_left"
        elif "holepairright" in name:
            roles[cat["id"]] = "hole_right"
        elif "achole" in name:
            roles[cat["id"]] = "ac_hole"
    return roles


REQUIRED_ROLES = {"hole_left", "hole_right", "ac_hole"}


def bbox_center(bbox):
    # COCO bbox format: [x, y, width, height]
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def process_set(json_path, img_dir, source_label, merged, id_offset):
    """Load one COCO json, extract per-image 3-point keypoints, return records."""
    data = load_coco(json_path)
    roles = detect_category_roles(data["categories"])

    print(f"\n[{source_label}] categories found:")
    for cat in data["categories"]:
        role = roles.get(cat["id"], "UNMATCHED -- edit detect_category_roles() if wrong")
        print(f"  id={cat['id']:<3} name={cat['name']!r:<25} -> {role}")

    anns_by_image = defaultdict(dict)  # image_id -> {role: (cx, cy)}
    for ann in data["annotations"]:
        role = roles.get(ann["category_id"])
        if role is None:
            continue
        cx, cy = bbox_center(ann["bbox"])
        anns_by_image[ann["image_id"]][role] = (cx, cy)

    images_by_id = {img["id"]: img for img in data["images"]}

    kept, skipped = 0, 0
    for image_id, kp in anns_by_image.items():
        if not REQUIRED_ROLES <= kp.keys():
            skipped += 1
            continue  # need all three points for a usable pose
        img_info = images_by_id[image_id]
        src_path = img_dir / "img" / img_info["file_name"]
        if not src_path.exists():
            skipped += 1
            continue

        new_id = id_offset + image_id
        new_filename = f"{source_label}_{img_info['file_name']}"
        merged["records"].append({
            "new_image_id": new_id,
            "file_name": new_filename,
            "orig_file_name": img_info["file_name"],
            "orig_source": source_label,
            "width": img_info.get("width"),
            "height": img_info.get("height"),
            "hole_left": kp["hole_left"],
            "hole_right": kp["hole_right"],
            "ac_hole": kp["ac_hole"],
            "src_path": str(src_path),
        })
        kept += 1

    print(f"[{source_label}] kept {kept} images with all 3 parts, skipped {skipped}")
    return id_offset + len(data["images"]) + 1  # next offset, avoids id collisions


def write_coco_subset(records, out_path, categories=("hole_left", "hole_right", "ac_hole")):
    cat_list = [{"id": i + 1, "name": name} for i, name in enumerate(categories)]
    cat_id = {name: i + 1 for i, name in enumerate(categories)}

    images, annotations = [], []
    ann_id = 1
    for rec in records:
        images.append({
            "id": rec["new_image_id"],
            "file_name": rec["file_name"],
            "width": rec.get("width"),
            "height": rec.get("height"),
        })
        for role in categories:
            cx, cy = rec[role]
            # small fixed-size box around the point since original box isn't kept here;
            # replace with the real bbox if you decide you need it later
            annotations.append({
                "id": ann_id,
                "image_id": rec["new_image_id"],
                "category_id": cat_id[role],
                "bbox": [cx - 5, cy - 5, 10, 10],
                "keypoint_center": [cx, cy],
            })
            ann_id += 1

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations, "categories": cat_list}, f, indent=2)


def check_paths():
    problems = []
    for label, p in [("TEST_DIR", TEST_DIR), ("VAL_DIR", VAL_DIR),
                      ("TEST_JSON", TEST_JSON), ("VAL_JSON", VAL_JSON)]:
        if not p.exists():
            problems.append(f"  MISSING: {label} -> {p}")
    if problems:
        print("Path check failed before doing anything else:")
        print("\n".join(problems))
        print(
            "\nScript folder detected as:", BASE_DIR,
            "\nMake sure EVCI_A_set_Test/ and EVCI_A_set_Validation/ sit directly "
            "inside that same folder (next to this .py file).\n"
            "If this is a OneDrive-synced folder, right-click each folder in "
            "File Explorer and choose 'Always keep on this device' -- OneDrive "
            "'Files On-Demand' can show files in Explorer that aren't actually "
            "downloaded yet, which also causes this exact error."
        )
        raise SystemExit(1)


def main():
    check_paths()
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    merged = {"records": []}
    offset = 0
    offset = process_set(TEST_JSON, TEST_DIR, "test", merged, offset)
    offset = process_set(VAL_JSON, VAL_DIR, "val", merged, offset)

    records = merged["records"]
    print(f"\nTotal usable images (all 3 parts present): {len(records)}")

    random.shuffle(records)
    n = len(records)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    train_recs = records[:n_train]
    val_recs = records[n_train:n_train + n_val]
    test_recs = records[n_train + n_val:]

    split_of = {}
    for split_name, recs in (("train", train_recs), ("val", val_recs), ("test", test_recs)):
        for r in recs:
            split_of[r["new_image_id"]] = split_name

    # Copy images + write keypoints.csv + manifest.json
    csv_lines = ["image_file,split,hl_x,hl_y,hr_x,hr_y,ac_x,ac_y,orig_source,orig_file_name"]
    manifest = []
    for rec in records:
        shutil.copy(rec["src_path"], OUT_IMG_DIR / rec["file_name"])
        split = split_of[rec["new_image_id"]]
        (hlx, hly), (hrx, hry), (acx, acy) = rec["hole_left"], rec["hole_right"], rec["ac_hole"]
        csv_lines.append(
            f"{rec['file_name']},{split},{hlx:.1f},{hly:.1f},{hrx:.1f},{hry:.1f},{acx:.1f},{acy:.1f},"
            f"{rec['orig_source']},{rec['orig_file_name']}"
        )
        manifest.append({
            "file_name": rec["file_name"],
            "split": split,
            "orig_source": rec["orig_source"],
            "orig_file_name": rec["orig_file_name"],
        })

    (OUT_DIR / "keypoints.csv").write_text("\n".join(csv_lines), encoding="utf-8")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    write_coco_subset(train_recs, OUT_DIR / "coco_train.json")
    write_coco_subset(val_recs, OUT_DIR / "coco_val.json")
    write_coco_subset(test_recs, OUT_DIR / "coco_test.json")

    print(f"\nDone. {len(train_recs)} train / {len(val_recs)} val / {len(test_recs)} test images")
    print(f"Output written to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
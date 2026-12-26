"""SoccerNet-GSR train clips -> YOLO dataset for fine-tuning the ball detector.

Only games 4 and 6 are used. Game 9 is the holdout for registration and must stay unseen,
valid (games 2, 3, 5) is what bench.py measures, test is never touched.

    python train/ball_dataset.py                      # -> data/ball_yolo/ (+ data.yaml)
    python train/ball_dataset.py --step 3 --width 1280

Every --step-th labelled frame becomes an image; frames without a visible ball stay in as
negatives (empty label file), so the model does not learn to fire on every white spot.
Images are downscaled to --width (YOLO letterboxes to imgsz=1280 anyway), which keeps the
upload to the rented GPU small. Labels are normalised, so the scale does not change them.
Clips of game 6 listed in VAL_CLIPS are used for early stopping only.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2

GAMES = {"4", "6"}
FORBIDDEN = {"9"}                       # holdout game, never train on it
VAL_CLIPS = {"SNGS-112", "SNGS-113", "SNGS-114", "SNGS-115"}   # last 4 clips of game 6


def clip_items(clip_dir):
    d = json.loads((clip_dir / "Labels-GameState.json").read_text())
    info = d["info"]
    imgs = {im["image_id"]: im for im in d["images"] if im.get("is_labeled", True)}
    balls = {}
    for a in d["annotations"]:
        if a.get("attributes", {}).get("role") == "ball" and a["image_id"] in imgs and a.get("bbox_image"):
            balls.setdefault(a["image_id"], []).append(a["bbox_image"])
    return info, imgs, balls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gsr/train")
    ap.add_argument("--out", default="data/ball_yolo")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    stats = {"train": [0, 0, 0], "val": [0, 0, 0]}          # images, with ball, boxes
    clips = []
    for clip_dir in sorted(Path(a.src).glob("SNGS-*")):
        info, imgs, balls = clip_items(clip_dir)
        g = str(info["game_id"])
        if g in FORBIDDEN or g not in GAMES:
            continue
        split = "val" if info["name"] in VAL_CLIPS else "train"
        clips.append((info["name"], g, split))
        order = sorted(imgs.values(), key=lambda im: im["file_name"])
        for im in order[::a.step]:
            W, H = im["width"], im["height"]
            frame = cv2.imread(str(clip_dir / info.get("im_dir", "img1") / im["file_name"]))
            if frame is None:
                continue
            h = round(H * a.width / W)
            frame = cv2.resize(frame, (a.width, h), interpolation=cv2.INTER_AREA)
            stem = f"{info['name']}_{Path(im['file_name']).stem}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            lines = []
            for b in balls.get(im["image_id"], []):
                x1, y1 = max(b["x"], 0), max(b["y"], 0)
                x2, y2 = min(b["x"] + b["w"], W), min(b["y"] + b["h"], H)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            st = stats[split]
            st[0] += 1
            st[1] += bool(lines)
            st[2] += len(lines)

    assert not any(g in FORBIDDEN for _, g, _ in clips)
    (out / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n")
    (out / "clips.txt").write_text("\n".join(f"{n} game {g} {s}" for n, g, s in clips) + "\n")
    for s, (n, wb, nb) in stats.items():
        print(f"{s}: {n} images, {wb} with ball ({wb / max(n, 1):.0%}), {nb} boxes")
    print(f"{len(clips)} clips, games {sorted({g for _, g, _ in clips})} -> {out}")


if __name__ == "__main__":
    main()

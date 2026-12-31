from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

from utils import IMAGE_EXTS, PROJECT_ROOT, resolve_project_path

TASK_DIRS = {
    "plate": "차량번호판인식",
    "vehicle": "차종외관인식",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Hub 차량번호판인식/차종외관인식 JSON -> YOLO 변환 및 분할")
    parser.add_argument("--src", default=r"C:\Users\kjh55\Downloads\Sample", help="AI-Hub 원본 폴더 경로")
    parser.add_argument("--task", choices=["plate", "vehicle"], default="plate", help="작업 종류 (기본: plate)")
    parser.add_argument("--out", default="data", help="YOLO 데이터셋 출력 폴더 (기본: data)")
    parser.add_argument("--train-n", type=int, default=1000, help="train 목표 장수 (기본: 1000)")
    parser.add_argument("--val-n", type=int, default=1000, help="val 목표 장수 (기본: 1000)")
    parser.add_argument("--test-n", type=int, default=1000, help="test 목표 장수 (기본: 1000)")
    parser.add_argument("--max-side", type=int, default=1280, help="긴 변 최대 픽셀 리사이즈 (0이면 원본 유지)")
    parser.add_argument("--seed", type=int, default=42, help="분할 랜덤 시드")
    parser.add_argument("--preview", default="runs/dataset_preview.jpg", help="박스 미리보기 저장 경로")
    return parser.parse_args()


def find_task_dirs(src_root: Path, task_name: str) -> tuple[Path, Path]:
    img_candidates = [p for p in src_root.rglob(task_name) if p.is_dir() and "01.원천데이터" in str(p)]
    lbl_candidates = [p for p in src_root.rglob(task_name) if p.is_dir() and "02.라벨링데이터" in str(p)]
    if not img_candidates or not lbl_candidates:
        raise FileNotFoundError(
            f"'{src_root}' 안에서 01.원천데이터/{task_name} 또는 02.라벨링데이터/{task_name} 폴더를 찾을 수 없습니다."
        )
    return img_candidates[0], lbl_candidates[0]


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, val))


def xywh_to_yolo(bbox: list[float] | tuple[float, ...], img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    if len(bbox) < 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = [float(v) for v in bbox[:4]]
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None
    return (
        clamp01((x1 + x2) / 2.0 / img_w),
        clamp01((y1 + y2) / 2.0 / img_h),
        clamp01(bw / img_w),
        clamp01(bh / img_h),
    )


def parse_json_annotations(data: dict, task: str, img_w: int, img_h: int) -> list[tuple[str, tuple[float, float, float, float]]]:
    learn = data.get("Learning_Data_Info") or data.get("Learning Data Info") or {}
    anns = learn.get("annotations") or []
    items: list[tuple[str, tuple[float, float, float, float]]] = []

    if task == "plate":
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            for lp in ann.get("license_plate") or []:
                if not isinstance(lp, dict):
                    continue
                bbox = lp.get("bbox")
                if not isinstance(bbox, (list, tuple)):
                    continue
                box = xywh_to_yolo(bbox, img_w, img_h)
                if box is not None:
                    items.append(("license_plate", box))
    else:
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            coord = ann.get("coord") or ann.get("bbox")
            if not isinstance(coord, (list, tuple)):
                continue
            box = xywh_to_yolo(coord, img_w, img_h)
            if box is not None:
                cls_name = str(ann.get("class_id") or ann.get("class_ID") or "vehicle").strip()
                items.append((cls_name, box))

    return items


def save_preview_grid(
    samples: list[tuple[Path, Path]],
    names: dict[int, str],
    out_path: Path,
    seed: int = 42,
) -> None:
    mpl_dir = PROJECT_ROOT / "runs" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    chosen = rng.sample(samples, min(6, len(samples)))
    cols = min(3, len(chosen))
    rows = (len(chosen) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 3.8 * rows))
    axes_list = [axes] if rows * cols == 1 else list(axes.flat)

    for ax, (img_path, lbl_path) in zip(axes_list, chosen):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            ax.imshow(rgb)

        if lbl_path.exists():
            for ln in lbl_path.read_text(encoding="utf-8-sig").splitlines():
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                rect = patches.Rectangle(
                    (x1, y1), bw * w, bh * h, linewidth=2.0, edgecolor="#00ff66", facecolor="none"
                )
                ax.add_patch(rect)
                ax.text(
                    x1,
                    max(10, y1 - 4),
                    names.get(cid, str(cid)),
                    color="black",
                    fontsize=8,
                    bbox={"facecolor": "#00ff66", "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
                )

        ax.set_title(img_path.name, fontsize=8)
        ax.axis("off")

    for ax in axes_list[len(chosen):]:
        ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    src_root = Path(args.src)
    task_dir_name = TASK_DIRS[args.task]
    img_root, lbl_root = find_task_dirs(src_root, task_dir_name)
    out_dir = resolve_project_path(args.out)

    print(f"원본 이미지 폴더 : {img_root}")
    print(f"원본 라벨 폴더   : {lbl_root}")
    print(f"출력 YOLO 폴더   : {out_dir}")
    print(f"작업 종류        : {args.task} ({task_dir_name})")

    imgs_by_stem = {
        p.stem: p for p in sorted(img_root.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    jsons_by_stem = {p.stem: p for p in sorted(lbl_root.rglob("*.json")) if p.is_file()}
    matched_stems = sorted(set(imgs_by_stem) & set(jsons_by_stem))

    print(f"이미지={len(imgs_by_stem)}장 / JSON={len(jsons_by_stem)}개 / 매칭={len(matched_stems)}쌍")
    if not matched_stems:
        raise RuntimeError("매칭된 (이미지, JSON) 쌍이 없습니다.")

    records: list[tuple[Path, int, int, list[tuple[str, tuple[float, float, float, float]]]]] = []
    all_class_names: set[str] = set()
    skipped_empty = 0

    for stem in matched_stems:
        img_path = imgs_by_stem[stem]
        json_path = jsons_by_stem[stem]
        data = json.loads(json_path.read_text(encoding="utf-8-sig"))
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        parsed = parse_json_annotations(data, args.task, img_w, img_h)
        if not parsed:
            skipped_empty += 1
            continue
        for cname, _ in parsed:
            all_class_names.add(cname)
        records.append((img_path, img_w, img_h, parsed))

    total = len(records)
    if total == 0:
        raise RuntimeError("유효한 바운딩 박스가 있는 이미지가 0장입니다.")

    sorted_classes = sorted(all_class_names)
    class_to_id = {name: idx for idx, name in enumerate(sorted_classes)}
    names_dict = {idx: name for idx, name in enumerate(sorted_classes)}

    rng = random.Random(args.seed)
    rng.shuffle(records)

    requested = args.train_n + args.val_n + args.test_n
    if total >= requested:
        n_train, n_val, n_test = args.train_n, args.val_n, args.test_n
    else:
        n_train = max(1, int(round(total * 0.70)))
        n_val = max(1, int(round(total * 0.15))) if total >= 3 else 0
        n_test = total - n_train - n_val
        print(
            f"\n[안내] 전체 유효 이미지({total}장)가 요청량({requested}장)보다 적어 "
            f"70% / 15% / 15% 비율로 분할합니다: train={n_train}, val={n_val}, test={n_test}"
        )

    splits = {
        "train": records[:n_train],
        "val": records[n_train : n_train + n_val],
        "test": records[n_train + n_val : n_train + n_val + n_test],
    }

    if out_dir.exists():
        shutil.rmtree(out_dir)

    cls_counter: Counter[str] = Counter()
    resized_count = 0
    train_pairs_for_preview: list[tuple[Path, Path]] = []

    for split_name, items in splits.items():
        img_out_dir = out_dir / "images" / split_name
        lbl_out_dir = out_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path, img_w, img_h, parsed in items:
            dst_img = img_out_dir / f"{img_path.stem}.jpg"
            dst_lbl = lbl_out_dir / f"{img_path.stem}.txt"

            if args.max_side > 0 and max(img_w, img_h) > args.max_side:
                scale = args.max_side / float(max(img_w, img_h))
                new_w = max(1, int(round(img_w * scale)))
                new_h = max(1, int(round(img_h * scale)))
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    rgb.save(dst_img, format="JPEG", quality=92)
                resized_count += 1
            else:
                if img_path.suffix.lower() in (".jpg", ".jpeg"):
                    shutil.copy2(img_path, dst_img)
                else:
                    with Image.open(img_path) as im:
                        im.convert("RGB").save(dst_img, format="JPEG", quality=92)

            lines = []
            for cname, (xc, yc, wn, hn) in parsed:
                cid = class_to_id[cname]
                cls_counter[cname] += 1
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")

            if split_name == "train":
                train_pairs_for_preview.append((dst_img, dst_lbl))

    yaml_cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(sorted_classes),
        "names": names_dict,
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print("\n=== 변환 및 분할 완료 ===")
    print(f"- 빈 라벨 제외   : {skipped_empty}장")
    print(f"- 리사이즈 적용  : {resized_count}장 (max_side={args.max_side})")
    for split_name, items in splits.items():
        print(f"- {split_name:5s}          : {len(items)}장")
    print(f"- 총 박스 수     : {sum(cls_counter.values())}개")
    for cname, cnt in cls_counter.most_common():
        print(f"  * [{class_to_id[cname]}] {cname}: {cnt}개")
    print(f"- data.yaml      : {yaml_path}")

    preview_path = resolve_project_path(args.preview)
    if train_pairs_for_preview:
        save_preview_grid(train_pairs_for_preview, names_dict, preview_path, seed=args.seed)
        print(f"- 박스 미리보기  : {preview_path}")


if __name__ == "__main__":
    main()

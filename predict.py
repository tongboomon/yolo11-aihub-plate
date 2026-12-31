from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from utils import (
    IMAGE_EXTS,
    PROJECT_ROOT,
    configure_cpu_threads,
    find_best_weights,
    load_config,
    resolve_project_path,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습된 번호판 탐지 모델 추론 스크립트")
    parser.add_argument("--config", default=None, help="설정 YAML 경로 (기본: config.yaml)")
    parser.add_argument("--weights", default=None, help="모델 가중치 경로")
    parser.add_argument("--source", default="data/images/test", help="이미지/폴더/영상 경로 (기본: data/images/test)")
    parser.add_argument("--conf", type=float, default=None, help="탐지 신뢰도 임계값")
    parser.add_argument("--imgsz", type=int, default=None, help="입력 이미지 크기")
    parser.add_argument("--limit", type=int, default=6, help="폴더 추론 시 최대 이미지 수 (0=전체)")
    parser.add_argument("--name", default=None, help="추론 결과 저장 이름")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    device = select_device(cfg.get("device", "auto"))
    configure_cpu_threads(cfg.get("threads", 0), device)

    project_dir = resolve_project_path(cfg.get("project", "runs/detect"))
    run_name = str(cfg.get("name", "plate_yolo11n_e5"))
    pred_name = args.name if args.name is not None else f"{run_name}_pred"

    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.is_absolute():
            weights_path = (PROJECT_ROOT / weights_path).resolve()
    else:
        weights_path = find_best_weights(project_dir, run_name, cfg.get("model", "weights/yolo11n.pt"))

    if not weights_path.exists():
        raise FileNotFoundError(f"가중치 파일을 찾을 수 없습니다: {weights_path}")

    src_path = Path(args.source)
    if not src_path.is_absolute():
        src_path = (PROJECT_ROOT / src_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"추론 대상을 찾을 수 없습니다: {src_path}")

    if src_path.is_dir() and args.limit > 0:
        imgs = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)[: args.limit]
        if not imgs:
            raise FileNotFoundError(f"폴더에 이미지 파일이 없습니다: {src_path}")
        source: str | list[str] = [str(p) for p in imgs]
    else:
        source = str(src_path)

    conf = float(args.conf) if args.conf is not None else float(cfg.get("conf", 0.25))
    imgsz = int(args.imgsz) if args.imgsz is not None else int(cfg.get("imgsz", 512))

    print(f"사용 모델    : {weights_path}")
    print(f"추론 대상    : {src_path} (limit={args.limit})")
    print(f"디바이스     : {device} | conf={conf} | imgsz={imgsz}\n")

    model = YOLO(str(weights_path))
    results = model.predict(
        source=source,
        conf=conf,
        imgsz=imgsz,
        device=device,
        save=True,
        project=str(project_dir),
        name=pred_name,
        exist_ok=True,
    )

    for r in results:
        image_name = Path(r.path).name
        if r.boxes is None or len(r.boxes) == 0:
            print(f"- {image_name}: 탐지된 객체 없음")
            continue
        cls_ids = [int(c) for c in r.boxes.cls.tolist()]
        counts = Counter(model.names[i] for i in cls_ids)
        summary = ", ".join(f"{name}({cnt})" for name, cnt in counts.items())
        print(f"- {image_name}: 총 {len(cls_ids)}개 탐지 -> {summary}")

    if results:
        print(f"\n추론 결과 저장 폴더: {results[0].save_dir}")


if __name__ == "__main__":
    main()

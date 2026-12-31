from __future__ import annotations

import argparse
import os
from pathlib import Path

from ultralytics import YOLO

from utils import (
    PROJECT_ROOT,
    configure_cpu_threads,
    find_best_weights,
    load_config,
    resolve_data_yaml,
    resolve_project_path,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습된 번호판 탐지 모델 평가 스크립트")
    parser.add_argument("--config", default=None, help="설정 YAML 경로 (기본: config.yaml)")
    parser.add_argument("--weights", default=None, help="모델 가중치 경로")
    parser.add_argument("--data", default=None, help="data.yaml 경로")
    parser.add_argument("--split", default="test", help="평가 split (기본: test)")
    parser.add_argument("--imgsz", type=int, default=None, help="입력 이미지 크기")
    parser.add_argument("--batch", type=int, default=None, help="배치 크기")
    parser.add_argument("--device", default=None, help="auto | cpu | 0")
    parser.add_argument("--name", default=None, help="실험 이름")
    return parser.parse_args()


def main() -> None:
    mpl_dir = PROJECT_ROOT / "runs" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    args = parse_args()
    cfg = load_config(args.config)

    device = select_device(args.device if args.device is not None else cfg.get("device", "auto"))
    configure_cpu_threads(cfg.get("threads", 0), device)

    project_dir = resolve_project_path(cfg.get("project", "runs/detect"))
    run_name = args.name if args.name is not None else str(cfg.get("name", "plate_yolo11n_e5"))

    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.is_absolute():
            weights_path = (PROJECT_ROOT / weights_path).resolve()
    else:
        weights_path = find_best_weights(project_dir, run_name, cfg.get("model", "weights/yolo11n.pt"))

    if not weights_path.exists():
        raise FileNotFoundError(f"가중치 파일을 찾을 수 없습니다: {weights_path}")

    data_arg = args.data if args.data is not None else str(cfg.get("data", "data/data.yaml"))
    data_yaml, resolved = resolve_data_yaml(data_arg, runtime_dir=PROJECT_ROOT)

    split = args.split
    if resolved is not None and split == "test" and "test" not in resolved:
        split = "val"

    imgsz = int(args.imgsz) if args.imgsz is not None else int(cfg.get("imgsz", 512))
    batch = int(args.batch) if args.batch is not None else int(cfg.get("batch", 8))

    print(f"사용 모델    : {weights_path}")
    print(f"데이터셋     : {data_yaml} (split={split})")
    print(f"디바이스     : {device} | imgsz={imgsz} | batch={batch}\n")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=int(cfg.get("workers", 0)),
        project=str(project_dir),
        name=f"{run_name}_eval_{split}",
        exist_ok=True,
    )

    print(f"\n=== 평가 결과 ({split}) ===")
    print(f"- Precision : {metrics.box.mp:.4f}")
    print(f"- Recall    : {metrics.box.mr:.4f}")
    print(f"- mAP50     : {metrics.box.map50:.4f}")
    print(f"- mAP50-95  : {metrics.box.map:.4f}")
    print(f"- 결과 폴더 : {metrics.save_dir}")


if __name__ == "__main__":
    main()

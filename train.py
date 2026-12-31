from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from utils import (
    PROJECT_ROOT,
    configure_cpu_threads,
    load_config,
    resolve_data_yaml,
    resolve_project_path,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Hub YOLO11 학습 스크립트 (uv + CPU/GPU 자동 감지)")
    parser.add_argument("--config", default=None, help="설정 YAML 경로 (기본: config.yaml)")
    parser.add_argument("--data", default=None, help="data.yaml 경로")
    parser.add_argument("--model", default=None, help="사전학습 가중치 경로")
    parser.add_argument("--epochs", type=int, default=None, help="에포크 수")
    parser.add_argument("--imgsz", type=int, default=None, help="입력 이미지 크기")
    parser.add_argument("--batch", type=int, default=None, help="배치 크기")
    parser.add_argument("--device", default=None, help="auto | cpu | 0")
    parser.add_argument("--threads", type=int, default=None, help="CPU 스레드 수 (0=자동)")
    parser.add_argument("--name", default=None, help="runs/detect/<name> 실험 이름")
    parser.add_argument("--resume", action="store_true", help="중단된 학습 이어하기")
    return parser.parse_args()


def main() -> None:
    mpl_dir = PROJECT_ROOT / "runs" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    args = parse_args()
    cfg = load_config(args.config)

    device = select_device(args.device if args.device is not None else cfg.get("device", "auto"))
    threads_cfg = args.threads if args.threads is not None else cfg.get("threads", 0)
    cpu_threads = configure_cpu_threads(threads_cfg, device)

    project_dir = resolve_project_path(cfg.get("project", "runs/detect"))
    run_name = args.name if args.name is not None else str(cfg.get("name", "plate_yolo11n_e5"))

    print(f"Python 버전      : {sys.version.split()[0]}")
    print(f"PyTorch 버전     : {torch.__version__}")
    print(f"Ultralytics 버전 : {ultralytics.__version__}")
    print(f"CUDA 사용 가능   : {torch.cuda.is_available()} (선택 디바이스: {device})")
    if cpu_threads is not None:
        print(f"CPU 스레드 수    : {cpu_threads}")

    if args.resume:
        last_pt = project_dir / run_name / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"이어할 체크포인트(last.pt)를 찾을 수 없습니다: {last_pt}")
        print(f"\n학습 이어하기: {last_pt}")
        results = YOLO(str(last_pt)).train(resume=True)
        print(f"\n학습 완료! best.pt: {Path(results.save_dir) / 'weights' / 'best.pt'}")
        return

    data_arg = args.data if args.data is not None else str(cfg.get("data", "data/data.yaml"))
    data_yaml, _ = resolve_data_yaml(data_arg, runtime_dir=PROJECT_ROOT)

    model_arg = args.model if args.model is not None else str(cfg.get("model", "weights/yolo11n.pt"))
    model_path = Path(model_arg)
    if not model_path.is_absolute():
        local_model = PROJECT_ROOT / model_path
        if local_model.exists():
            model_path = local_model

    epochs = int(args.epochs) if args.epochs is not None else int(cfg.get("epochs", 5))
    imgsz = int(args.imgsz) if args.imgsz is not None else int(cfg.get("imgsz", 512))
    batch = int(args.batch) if args.batch is not None else int(cfg.get("batch", 8))
    patience = int(cfg.get("patience", 10))
    workers = int(cfg.get("workers", 0))
    cache = bool(cfg.get("cache", False))
    fraction = float(cfg.get("fraction", 1.0))

    print(f"\n데이터셋 YAML    : {data_yaml}")
    print(f"모델 가중치      : {model_path}")
    print(f"실험 이름        : {run_name}")
    print(f"설정             : epochs={epochs}, imgsz={imgsz}, batch={batch}, workers={workers}\n")

    model = YOLO(str(model_path))
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        fraction=fraction,
        device=device,
        workers=workers,
        cache=cache,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    print("\n=== 학습 완료 ===")
    print(f"- best.pt 경로   : {save_dir / 'weights' / 'best.pt'}")
    for fname in ("results.png", "results.svg", "confusion_matrix.png", "confusion_matrix.svg", "val_batch0_pred.jpg"):
        p = save_dir / fname
        if p.exists():
            print(f"- 결과 파일      : {p}")


if __name__ == "__main__":
    main()

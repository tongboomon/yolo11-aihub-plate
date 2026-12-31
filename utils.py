from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일 형식이 올바르지 않습니다: {path}")
    return data


def resolve_project_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def select_device(device_opt: str | int | None = "auto") -> int | str:
    if device_opt is None:
        return 0 if torch.cuda.is_available() else "cpu"
    if isinstance(device_opt, int):
        return device_opt
    opt = str(device_opt).strip().lower()
    if opt in ("", "auto"):
        return 0 if torch.cuda.is_available() else "cpu"
    if opt.isdigit():
        return int(opt)
    return str(device_opt).strip()


def configure_cpu_threads(threads: int | None, device: int | str) -> int | None:
    if device != "cpu":
        return None
    cpu_total = os.cpu_count() or 4
    if threads is None or int(threads) <= 0:
        num_threads = max(1, cpu_total - 2)
    else:
        num_threads = max(1, min(int(threads), cpu_total))
    torch.set_num_threads(num_threads)
    return num_threads


def resolve_data_yaml(data_arg: str, runtime_dir: Path | None = None) -> tuple[Path | str, dict[str, Any] | None]:
    raw = str(data_arg).strip()
    candidate = Path(raw)
    if not candidate.is_absolute():
        local_candidate = (PROJECT_ROOT / candidate).resolve()
        if local_candidate.exists():
            candidate = local_candidate
        elif not candidate.exists():
            return raw, None

    yaml_path = candidate.resolve()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"data.yaml 형식이 올바르지 않습니다: {yaml_path}")

    yaml_dir = yaml_path.parent
    raw_path = cfg.get("path")
    if raw_path:
        p = Path(str(raw_path))
        dataset_root = p.resolve() if p.is_absolute() else (yaml_dir / p).resolve()
        if not dataset_root.exists():
            dataset_root = yaml_dir
    else:
        dataset_root = yaml_dir

    resolved_cfg: dict[str, Any] = {"path": str(dataset_root)}
    for split_key in ("train", "val", "test"):
        if split_key not in cfg or not cfg[split_key]:
            continue
        split_path = Path(str(cfg[split_key]))
        target = split_path.resolve() if split_path.is_absolute() else (dataset_root / split_path).resolve()
        if not target.exists():
            if split_key == "test":
                continue
            raise FileNotFoundError(f"data.yaml의 '{split_key}' 경로를 찾을 수 없습니다: {target}")
        try:
            resolved_cfg[split_key] = target.relative_to(dataset_root).as_posix()
        except ValueError:
            resolved_cfg[split_key] = str(target)

    if "names" in cfg:
        names = cfg["names"]
        if isinstance(names, list):
            resolved_cfg["names"] = names
            resolved_cfg["nc"] = len(names)
        elif isinstance(names, dict):
            resolved_cfg["names"] = {int(k): v for k, v in names.items()}
            resolved_cfg["nc"] = len(resolved_cfg["names"])

    out_dir = runtime_dir if runtime_dir is not None else PROJECT_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_yaml = out_dir / ".runtime_data.yaml"
    runtime_yaml.write_text(
        yaml.safe_dump(resolved_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return runtime_yaml, resolved_cfg


def find_best_weights(project_dir: Path, run_name: str, fallback_model: str | Path) -> Path:
    best_path = project_dir / run_name / "weights" / "best.pt"
    if best_path.exists():
        return best_path
    fallback = Path(fallback_model)
    if not fallback.is_absolute():
        local_fb = PROJECT_ROOT / fallback
        if local_fb.exists():
            return local_fb
    return fallback

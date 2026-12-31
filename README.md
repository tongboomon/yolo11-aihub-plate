# AI-Hub 차량번호판인식 YOLO11 작업공간 (`uv`)

`uv` 기반으로 관리하는 AI-Hub 객체탐지(`차량번호판인식` / `차종외관인식`) 변환·학습·평가·추론 작업공간입니다.

## 1. 주요 명령어 (`uv run`)

```powershell
# 1) AI-Hub 원본 JSON -> YOLO 포맷 변환 + 분할 + 박스 미리보기 저장
uv run prepare_dataset.py --src "C:\Users\kjh55\Downloads\Sample" --task plate

# 2) 학습 실행 (기본: epochs=5, imgsz=512, batch=8, CPU 자동 최적화)
uv run train.py

# 3) test 세트 최종 평가
uv run evaluate.py --name plate_yolo11n_e5

# 4) test 이미지 추론 결과 저장 (기본 6장)
uv run predict.py --weights runs/detect/plate_yolo11n_e5/weights/best.pt --limit 6
```

## 2. 대용량 전체 데이터셋(3,000장: 1000 / 1000 / 1000) 적용하기

원본 데이터가 3,000장 이상이면 `--train-n`, `--val-n`, `--test-n` 기본값(`1000 / 1000 / 1000`)이 그대로 적용됩니다.

```powershell
uv run prepare_dataset.py --src "전체_AIHUB_폴더_경로" --task plate --train-n 1000 --val-n 1000 --test-n 1000
uv run train.py --epochs 30 --imgsz 640 --batch 16 --name plate_full_e30
```

## 3. `차종외관인식` 데이터셋으로 바꾸기

```powershell
uv run prepare_dataset.py --src "C:\Users\kjh55\Downloads\Sample" --task vehicle --out data_vehicle
uv run train.py --data data_vehicle/data.yaml --name vehicle_yolo11n_e5
```

# 학습 및 평가 결과 검산 절차

[개발 기록](../README.md) · [신준하 담당 결과보고서](../field-report/README.md) · [데이터셋별 장수·해상도와 라벨](../datasets.md)

저장소 루트에서 Python 3.11 이상으로 아래 명령을 실행한다. 저장된 CSV를 이용하여 학습 이미지 수, 정탐 및 오탐 수, 추가 학습 후보별 선정 에폭을 검산한다. 또한 선행차의 경로 진입 시점과 접근속도 오차, 연속 추정 전후의 TTC 표시 횟수, 처리 속도 비교에 사용한 프레임별 입력 박스 수를 확인한다.

```sh
python3 - <<'PY'
import csv
from pathlib import Path
from statistics import mean

base = Path("docs/object-detection/handoffs/logs/night-evaluation")

def read(name):
    with (base / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def totals(rows, keys):
    return tuple(sum(int(row[k]) for row in rows) for k in keys.split())

sources = read("training/sources.csv")
sizes = read("training/dataset-sizes.csv")
columns = "images vehicle pedestrian motorcycle bicycle"
for row in sources:
    group = [r for r in sizes if (r["stage"], r["source"]) == (row["stage"], row["source"])]
    assert totals(group, columns) == totals([row], columns)

def stages(*names):
    return [r for r in sizes if r["stage"] in names]

# 재사용한 사진을 빼고 새로 추가된 묶음만 합친다.
unique = stages("v15_full", "recovered597", "front_train")
assert totals(unique, columns) == (38211, 131826, 32489, 3841, 8482)
assert sum(totals(unique, "image_bytes label_bytes")) == 21150272833
assert totals(stages("v11_train","add12","add13","add14"), "images") == (6023,)
for group, expected in [(("v11_val_night","internal_night"), (409,674)),
                        (("v11_test_night","front_dark"), (502,801))]:
    images, *boxes = totals(stages(*group), "images pedestrian motorcycle bicycle")
    assert (images, sum(boxes)) == expected

for run in read("training/expansion.csv"):
    group = stages(run["stage"])
    if run["stage"] == "v11_val":
        night = stages("v11_val_night")
        expected = totals(night, columns)
        if run["light"] == "day":
            expected = tuple(a-b for a,b in zip(totals(group, columns), expected))
    else:
        expected = totals(group, columns)
    assert totals([run], "images gt_vehicle gt_pedestrian gt_motorcycle gt_bicycle") == expected
print("확대 학습", totals(unique, columns), "야간 검증기 학습 409장 / 평가 502장")

epochs = read("training/epochs.csv")
for run in read("training/settings.csv"):
    name = run["stage"]
    dataset = "v15_full" if name in ("v15", "full") else name
    selected = [r for r in sources if r["stage"] == dataset]
    assert totals(selected, "images") == (int(run["images"]),)
    assert sum(r["stage"] == name for r in epochs) == int(run["epochs"])
assert totals(read("training/crops.csv"), "predictions gt_crops skipped") == (3537, 674, 323)

scores = read("scores/verification.csv")
for name, expected in [("최종 모델", (801,509,5005)), ("최종 모델 + 검증기", (801,479,1937))]:
    rows = [r for r in scores if r["모델"] == name and r["평가셋"] in ("고정 야간","외부 야간")
            and r["구분"] in ("보행자","이륜차","자전거")]
    assert len(rows) == 6 and totals(rows, "GT TP FP") == expected
    gt, tp, fp = expected
    print(name, "합산 F1", round(200*tp/(gt+tp+fp), 2))

screen = read("cases/approach-screen.csv")
depth = read("cases/approach-depth.csv")
assert len(screen) == len(depth) == 86
for j, (s, d) in enumerate(zip(screen, depth, strict=True)):
    assert int(s["frame"]) == int(d["frame"]) == j
    assert s["track_id"] == d["track_id"] == "4"
    assert min(float(s["iou"]), float(d["iou"])) >= 0.5
    x, y = float(s["foot_x"]), float(s["foot_y"])
    half_width = 49.68 + (y-233.12)*198.72/142.88
    inside = 233.12 <= y <= 376 and abs(x-621) <= half_width
    assert inside == (s["display"] == "in_path") == (j >= 17)
    assert not s["risk"] and bool(s["ttc_s"]) == inside

for key in ("m","mps"):
    errors = [abs(float(r["C_"+key])-float(r["A_"+key])) for r in depth if r["C_"+key]]
    print(key, len(errors), "MAE", round(mean(errors), 4))

for row in read("cases/videos.csv"):
    assert sum(int(row[k]) for k in ("observed","held","fallback")) == int(row["frames"])
assert totals(read("cases/rounding.csv"), "added rounded_zero zero_inside zero_ttc zero_warning") == (2565,1120,277,11,0)
raw, verified = [read(f"speed/{mode}-frames.csv") for mode in ("raw","verified")]
assert len(raw) == len(verified) == 691
for a, b in zip(raw, verified, strict=True):
    assert all(a[k] == b[k] for k in ("video","frame","input"))
    assert int(b["input"]) == int(b["kept"]) + int(b["rejected"])
assert totals(verified, "input kept rejected") == (4676,1947,2729)
# 추가 학습과 고정 개발 평가
def report(name):
    return read(f"field-report/{name}.csv")

logs, scores, gates = map(report, ("epochs", "selection", "criteria"))
assert (len(logs), len(scores), len(gates)) == (48, 50, 26)
for row in report("development"):
    arm = row["arm"]
    assert int(row["tp"]) + int(row["fn"]) == 2011
    if arm == "current":
        continue
    records = [r for r in logs if r["arm"] == arm]
    assert [int(r["epoch"]) for r in records] == list(range(1, 13))
    choices = [r for r in scores if r["arm"] == arm]
    best = max(choices, key=lambda r: (float(r["selection_ap"]),
               float(r["selection_f1"]), -int(r["epoch"])))
    assert best["epoch"] == row["epoch"]
    assert any(r["passed"] == "False" for r in gates if r["arm"] == arm)
    print(arm, "선정 에폭", best["epoch"], "개발 mAP", round(100*float(row["map50_95"]), 2))

# 패딩을 제외한 375행 실행은 위의 376행 실행과 따로 계산한다.
car = report("approach-375")
assert len(car) == 86 and all(r["track_id"] == "4" for r in car)
depth = [abs(float(r["detector_box_estimated_z_m"]) - float(r["kitti_reference_z_m"]))
         for r in car]
speed = [abs(float(r["diagnostic_closing_speed_mps"]) - float(r["reference_closing_mps_same_window"]))
         for r in car if r["diagnostic_closing_speed_mps"]]
assert (len(speed), round(mean(depth), 3), round(mean(speed), 3)) == (81, 2.494, 0.332)
driving = [r for r in report("ttc-replay") if r["group"] == "driving"]
assert len(driving) == 17
assert totals(driving, "frames denominator off_numeric on_numeric lost") == (2932,1259,806,806,0)
focus = [r for r in report("ttc-trace") if r["scene"] == "target" and 112 <= int(r["frame"]) <= 124]
assert len(focus) == 13 and all(not r["off"] and
    abs(float(r["on"]) - float(r["distance_m"]) / float(r["closing_mps"])) < 1e-8 for r in focus)
print("OK")
PY
```

야간 502장에서 세 클래스의 합산 F1 점수는 검증 전 16.12%, 검증 후 29.78%이다. KITTI 0011의 1242×376 입력에서 예측 박스 추정값(C)과 정답(A)의 평균 절대 오차는 깊이 2.4619 m(86개), 접근속도 0.3672 m/s(81개)이다. 검산에는 CSV에 기록된 자릿수를 사용한다.

## 원본 자료를 활용한 실험 재현

- 학습은 [초기 학습 명령](../../../issue-18.md), [확대 모델 설정](../training/settings.csv), [학습 단계별 설명](../training.md)을 참고한다. settings의 해시는 원본 results.csv 바이트 기준이다. epochs.csv는 단계를 표시해 합친 파일이다. 원본 학습 자료와 저장 특징은 별도로 관리한다.
- KITTI 0011의 왼쪽 카메라 150~235번을 10 FPS로 사용하였다. 화면 실험과 깊이 실험의 설정은 [추적 사례](../tracking.md)에 구분해 기록하였다. 화면 좌표는 두 실험에서 약간 다를 수 있다. cases 폴더의 CSV에서 숫자 칸이 비어 있으면 해당 프레임에 계산값이 없었다는 뜻이다.
- [처리량 재측정](../benchmark.md)은 실제 앱 경로에서 원본과 검증 후의 후보를 대조하는 방법이다. night_4와 night_5의 전체 박스 수를 합치면 검증 전 4,676개, 검증 후 1,947개다. 검증기가 제외한 2,729개를 모두 오탐으로 셀 수는 없다. 두 영상의 모든 물체에 정답 라벨이 달려 있지 않기 때문이다.

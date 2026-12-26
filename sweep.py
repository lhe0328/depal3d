"""여러 장면(seed)과 조건으로 run.py를 반복 실행하고 결과를 한 표로 모은다.

예) python sweep.py --seeds 10 --tag v2
결과: outputs/sweep_<tag>.md
"""
import argparse
import re
import os
import subprocess
import sys

CONDITIONS = {
    "노이즈 없음": [],
    "noise 0.001 + dropout 0.02": ["--noise", "0.001", "--dropout", "0.02"],
    "noise 0.002 + dropout 0.02": ["--noise", "0.002", "--dropout", "0.02"],
}

PAT_COUNT = re.compile(r"집을 수 있는 박스: (\d+)개 / 검출: (\d+)개 / 매칭: (\d+)개 / 정답 없는 검출: (\d+)개")
PAT_ERR = re.compile(r"평균 위치 오차 ([\d.]+) mm, 최대 ([\d.]+) mm, 평균 방향 오차 ([\d.]+)°")


def run_once(seed, args, out):
    cmd = [sys.executable, "run.py", "--seed", str(seed), "--out", out] + args
    env = dict(os.environ, PYTHONIOENCODING="utf-8")  # 윈도우에서 한글 출력이 깨지지 않게
    text = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env).stdout
    c = PAT_COUNT.search(text)
    e = PAT_ERR.search(text)
    gt, det, match, false = map(int, c.groups())
    mean, mx, yaw = map(float, e.groups()) if e else (None, None, None)
    return dict(seed=seed, gt=gt, det=det, match=match, false=false, mean=mean, max=mx, yaw=yaw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="seed 0부터 몇 개")
    ap.add_argument("--tag", default="run", help="결과 파일 이름 (예: v1, v2)")
    a = ap.parse_args()

    lines = [f"# 여러 장면 평가 ({a.tag}, seed 0–{a.seeds - 1})", ""]
    summary = ["## 요약", "", "| 조건 | 매칭 합계 | 정답 없는 검출 합계 | 평균 위치 오차 (장면 평균) | 최대 위치 오차 (전체) |", "|---|---|---|---|---|"]
    for name, args in CONDITIONS.items():
        rows = []
        for s in range(a.seeds):
            out = f"outputs/sweep_{a.tag}/c{list(CONDITIONS).index(name)}_s{s}"
            r = run_once(s, args, out)
            rows.append(r)
            print(f"[{name}] seed {s}: 매칭 {r['match']}/{r['gt']}, 정답 없는 검출 {r['false']}, 평균 {r['mean']} mm, 최대 {r['max']} mm")
        lines += [f"## {name}", "", "| seed | 매칭 | 정답 없는 검출 | 평균 위치 [mm] | 최대 [mm] | 평균 방향 [°] |", "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['seed']} | {r['match']}/{r['gt']} | {r['false']} | {r['mean'] if r['mean'] is not None else '-'} | {r['max'] if r['max'] is not None else '-'} | {r['yaw'] if r['yaw'] is not None else '-'} |")
        lines.append("")
        m = sum(r["match"] for r in rows)
        g = sum(r["gt"] for r in rows)
        f = sum(r["false"] for r in rows)
        means = [r["mean"] for r in rows if r["mean"] is not None]
        maxes = [r["max"] for r in rows if r["max"] is not None]
        avg = f"{sum(means) / len(means):.1f} mm" if means else "-"
        worst = f"{max(maxes):.1f} mm" if maxes else "-"
        summary.append(f"| {name} | {m}/{g} | {f} | {avg} | {worst} |")

    text = "\n".join(lines[:2] + summary + [""] + lines[2:])
    path = f"outputs/sweep_{a.tag}.md"
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(text)
    print("\n" + "\n".join(summary))
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()

"""Buildability audit (single-component, grounded, HiGHS stability) over the
repaired DETR brick lists dumped by dump_detr_bricks.py. Produces the Table 1
buildability columns: Bricks mean, Single, Grnd, Stable, All three.

    uv run --with highspy --with numpy --with scipy --with networkx --with gurobipy \
        python3 scripts/audit_detr_buildability.py detr/baseline.json detr/aug.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines" / "third_party" / "mesh2brick"))
from brickbybrick.common.brick_audit import audit_bricks  # noqa: E402
from baselines.stability_highs import analyze_bricks  # noqa: E402

ZERO_REF = np.zeros((20, 20, 20), np.uint8)  # connectivity/grounding ignore the reference


def work(bricks):
    bricks = [dict(b, id=i) for i, b in enumerate(bricks)]
    s = audit_bricks(bricks, ZERO_REF)[0]
    single = bool(s["all_bricks_stud_connected"])
    grounded = s["bricks_without_path_to_baseplate"] == 0
    n = s["brick_count"]
    stable = bool(analyze_bricks(bricks).get("stable")) if bricks else False
    return (n, single, grounded, stable, single and grounded and stable)


def main():
    files = [Path(x) for x in sys.argv[1:]]
    print(f"{'model':>10} | {'Bricks':>7} | {'Single':>7} | {'Grnd':>7} | {'Stable':>7} | {'AllThree':>8}")
    for f in files:
        data = json.loads(f.read_text())
        lists = [it["bricks"] for it in data["items"]]
        with Pool(processes=8) as pool:
            res = pool.map(work, lists, chunksize=16)
        res = np.array(res, dtype=float)
        n = len(res)
        bricks_mean = res[:, 0].mean()
        single = 100 * res[:, 1].mean()
        grnd = 100 * res[:, 2].mean()
        stable = 100 * res[:, 3].mean()
        allthree = 100 * res[:, 4].mean()
        print(f"{f.stem:>10} | {bricks_mean:7.1f} | {single:6.1f}% | {grnd:6.1f}% | "
              f"{stable:6.1f}% | {allthree:7.1f}%  (n={n})")


if __name__ == "__main__":
    main()

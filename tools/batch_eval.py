"""批量评估一次连拍的图，输出一致性报告。

用法：
    python tools/batch_eval.py                 # 分析目录里最新的 10 张
    python tools/batch_eval.py 20              # 分析最新 20 张
    python tools/batch_eval.py --since 1700    # 只分析时间戳 >= 1700 的

关注点：
  1. 一致性：清晰度是否都落在同一区间（跨度倍数 < 2.0 算好）
  2. 每张是否在焦（达标格数）
  3. 是否有反光
  4. 有没有重复/近似相同的图（说明移动幅度不够）
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import micro_capture_simple as M  # noqa: E402

SRC = Path.home() / "Desktop" / "显微抓图"


def load(p: Path):
    raw = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def sobel_mean(g: np.ndarray) -> float:
    f = g.astype(np.float32)
    sx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(sx ** 2 + sy ** 2).mean())


def tile_grid(g: np.ndarray, gh=8, gw=12) -> np.ndarray:
    h, w = g.shape
    bh, bw = h // gh, w // gw
    f = g.astype(np.float32)
    mag = np.sqrt(
        cv2.Sobel(f, cv2.CV_32F, 1, 0, 3) ** 2 + cv2.Sobel(f, cv2.CV_32F, 0, 1, 3) ** 2
    )
    out = np.zeros((gh, gw), np.float32)
    for i in range(gh):
        for j in range(gw):
            out[i, j] = float(mag[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw].mean())
    return out


def fingerprint(g: np.ndarray, size: int = 32) -> np.ndarray:
    """极小缩略图作为内容指纹，用来查重。"""
    small = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = small.ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def evaluate(p: Path) -> dict | None:
    img = load(p)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = M.analyze(img)
    tiles = tile_grid(gray)
    good = int((tiles >= 15).sum())
    total = int(tiles.size)
    return dict(
        name=p.name,
        path=p,
        sh=r["sh_eff"],
        sh_raw=r["sh_raw"],
        dead=r["dead_pct"],
        dark=r["dark_pct"],
        bright=r["bright"],
        good=good,
        total=total,
        tmin=float(tiles.min()),
        tmax=float(tiles.max()),
        fp=fingerprint(gray),
        mtime=p.stat().st_mtime,
    )


def main() -> None:
    args = sys.argv[1:]
    n = 10
    since = None
    if args:
        if args[0].startswith("--since"):
            since = args[0].split("=")[-1] if "=" in args[0] else args[1]
        elif args[0].isdigit():
            n = int(args[0])

    files = sorted(SRC.glob("*.png"), key=lambda x: -x.stat().st_mtime)
    if since:
        files = [f for f in files if f.name >= since]
    files = files[:n]

    if not files:
        print(f"目录里没有图：{SRC}")
        return

    rows = [evaluate(f) for f in files]
    rows = [r for r in rows if r]
    rows.sort(key=lambda r: r["name"])

    print(f"目录：{SRC}")
    print(f"分析 {len(rows)} 张\n")

    hdr = (
        f"{'文件名':<28} {'清晰':>6} {'死白%':>6} {'暗区%':>6} {'亮度':>5} "
        f"{'达标格':>8} {'最低格':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        flag = ""
        if r["dead"] > 6:
            flag += " 反光"
        if r["good"] / r["total"] < 0.5:
            flag += " 不均"
        if r["sh"] < 15:
            flag += " 模糊"
        print(
            f"{r['name'][:28]:<28} {r['sh']:>6.2f} {r['dead']:>6.2f} "
            f"{r['dark']:>6.1f} {r['bright']:>5.0f} "
            f"{r['good']:>4}/{r['total']:<3} {r['tmin']:>6.1f}{flag}"
        )

    sh = [r["sh"] for r in rows]
    print("\n" + "=" * 76)
    print("一致性问题（同一批数据最该关心的）")
    print("=" * 76)
    lo, hi = min(sh), max(sh)
    mean = float(np.mean(sh))
    std = float(np.std(sh))
    print(f"  清晰度范围   {lo:.2f} ~ {hi:.2f}   均值 {mean:.2f}   标准差 {std:.2f}")
    print(f"  最大/最小    {hi / (lo + 1e-9):.2f} 倍")
    if hi / (lo + 1e-9) <= 1.5:
        print("  → 一致性优秀，这批可以整体进训练集")
    elif hi / (lo + 1e-9) <= 2.0:
        print("  → 一致性可接受，个别偏低的建议剔除")
    else:
        print("  → 一致性差，跨度太大。建议只保留中间那部分，两端的剔除")

    # 反光
    bad_glare = [r for r in rows if r["dead"] > 6]
    if bad_glare:
        print(f"\n  反光超标的 {len(bad_glare)} 张：")
        for r in bad_glare:
            print(f"    {r['name']}  死白 {r['dead']:.1f}%")
    else:
        print("\n  ✓ 全部没有反光问题")

    # 模糊
    bad_sharp = [r for r in rows if r["sh"] < 15]
    if bad_sharp:
        print(f"\n  清晰度不足的 {len(bad_sharp)} 张：")
        for r in bad_sharp:
            print(f"    {r['name']}  {r['sh']:.1f}")

    # 查重
    print("\n" + "=" * 76)
    print("重复检查（相似度 > 0.95 说明移动幅度太小，是同一块地方）")
    print("=" * 76)
    dups = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            sim = float(np.dot(rows[i]["fp"], rows[j]["fp"]))
            if sim > 0.95:
                dups.append((rows[i]["name"], rows[j]["name"], sim))
    if dups:
        for a, b, s in sorted(dups, key=lambda x: -x[2]):
            print(f"  {a}  ≈  {b}   相似度 {s:.3f}  ← 太像了")
        print(f"\n  → 有 {len(dups)} 对近似重复，下次移动幅度再大一些")
    else:
        print("  ✓ 没有近似重复，每个视野都是独立的")

    # 汇总
    print("\n" + "=" * 76)
    print("汇总")
    print("=" * 76)
    ok = [
        r for r in rows
        if r["sh"] >= 15 and r["dead"] <= 6 and r["good"] / r["total"] >= 0.5
    ]
    print(f"  合格 {len(ok)} 张 / 共 {len(rows)} 张")
    if ok:
        print(f"  合格图清晰度：{min(r['sh'] for r in ok):.1f} ~ {max(r['sh'] for r in ok):.1f}")
    rej = [r for r in rows if r not in ok]
    if rej:
        print(f"  建议剔除 {len(rej)} 张：")
        for r in rej:
            why = []
            if r["sh"] < 15:
                why.append(f"模糊 {r['sh']:.1f}")
            if r["dead"] > 6:
                why.append(f"反光 {r['dead']:.1f}%")
            if r["good"] / r["total"] < 0.5:
                why.append(f"清晰格仅 {r['good']}/{r['total']}")
            print(f"    {r['name']}  ({'，'.join(why)})")


if __name__ == "__main__":
    main()

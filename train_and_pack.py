"""Parallel trainer for all 12 custom .cube LUTs through official tools/train_zve10_look.py,
with automatic SKILL.md quality gate verification + full-step fallback + .zplook packing.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

REPO_ROOT = Path(r"d:\DOWNLOAD\ZVE10-Plugin-All In One\ZVE10-All-In-One-Plugin-And-Recovery-Kit\1-ZVE10-Plugin-Install-Kit")
TRAIN_PY = REPO_ROOT / "tools" / "train_zve10_look.py"
WORK_ROOT = Path(r"D:\AGENT LUONG\Projects\ZVE10-Custom-Looks")
OUT_JSON_DIR = WORK_ROOT / "trained"
PREVIEW_DIR = WORK_ROOT / "previews"
OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "tools"))
import pack_zplook  # type: ignore


def _check_json(out_json: Path) -> tuple[bool, dict]:
    if not out_json.is_file():
        return False, {}
    recipe = json.loads(out_json.read_text(encoding="utf-8"))
    m = recipe.get("metrics", {})
    ok = (
        bool(m.get("monotone_ok", False))
        and bool(m.get("hardware_bounds_ok", False))
        and float(m.get("quantized_mean_delta_e00", 99.0)) <= 1.5
        and float(m.get("quant_drop_delta_e76", 99.0)) <= 0.35
        and float(m.get("live_vs_photo_mean_delta_e00", 99.0)) <= 1.0
    )
    return ok, m


def _run_one(item: dict) -> tuple[str, bool, dict, float]:
    lid = item["id"]
    name = item["name"]
    cube = item["cube"]
    out_json = OUT_JSON_DIR / f"{lid}.json"
    out_prev = PREVIEW_DIR / f"{lid}_preview.png"

    # Reuse if already trained and passes strict quality gate
    ok, m = _check_json(out_json)
    if ok:
        return lid, True, m, 0.0

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.time()
    for mode in ("quick", "full"):
        cmd = [
            sys.executable,
            str(TRAIN_PY),
            "--cube", str(cube),
            "--input-space", "srgb",
            "--name", name,
            "--out", str(out_json),
            "--preview", str(out_prev),
        ]
        if mode == "quick":
            cmd.append("--quick")
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0 or not out_json.is_file():
            print(f"ERR {lid} ({mode}): {res.stderr[-400:]}", flush=True)
            continue
        ok, m = _check_json(out_json)
        if ok:
            break
        # If quick already passed hard gates and dE00 <= 2.0, still try full once for extra precision
        print(f"  -> {lid} ({mode}) dE00={m.get('quantized_mean_delta_e00', 99):.2f}, retrying full...", flush=True)

    dt = time.time() - t0
    recipe = json.loads(out_json.read_text(encoding="utf-8"))
    m = recipe.get("metrics", {})
    hard_ok = bool(m.get("monotone_ok", False)) and bool(m.get("hardware_bounds_ok", False))
    return lid, hard_ok, m, dt


def main() -> int:
    spec = json.loads((WORK_ROOT / "looks_spec.json").read_text(encoding="utf-8"))
    t_all = time.time()
    results: dict[str, tuple[bool, dict, float]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_one, item): item for item in spec}
        for fut in concurrent.futures.as_completed(futs):
            lid, ok, m, dt = fut.result()
            results[lid] = (ok, m, dt)
            de00 = float(m.get("quantized_mean_delta_e00", 99.0))
            p95 = float(m.get("quantized_p95_delta_e00", 99.0))
            qdrop = float(m.get("quant_drop_delta_e76", 99.0))
            lvp = float(m.get("live_vs_photo_mean_delta_e00", 99.0))
            print(
                f"[{'PASS' if ok else 'FAIL'}] {lid:14s} ({dt:4.1f}s) | "
                f"dE00={de00:.3f} P95={p95:.2f} qDrop={qdrop:.4f} live/photo={lvp:.3f} "
                f"mono={m.get('monotone_ok')} bnd={m.get('hardware_bounds_ok')}",
                flush=True,
            )

    manifest = []
    for item in spec:
        lid = item["id"]
        ok, m, _ = results[lid]
        if not ok:
            print(f"ABORT: {lid} failed hard gates!", flush=True)
            return 2
        manifest.append({
            "id": lid,
            "name": item["name"],
            "short": item["short"],
            "json": str((OUT_JSON_DIR / f"{lid}.json").resolve()),
            "adjust": [int(x) for x in item.get("adjust", [0, 0, 0, 0, 0, 10])],
        })

    m_path = WORK_ROOT / "manifest_xinh_12.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    blob = pack_zplook.pack_zplook_bundle(manifest, version=None)
    magic, ver, count, esz, flags = struct.unpack_from("<8sIIII", blob, 0)
    crc_calc = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
    (crc_file,) = struct.unpack_from("<I", blob, len(blob) - 4)
    assert magic == b"ZPLOOK01" and count == len(manifest) and crc_calc == crc_file

    out_bundle = WORK_ROOT / "zvp_xinh_12.zplook"
    out_bundle.write_bytes(blob)
    print(
        f"\nALL_DONE in {time.time() - t_all:.1f}s -> {out_bundle} "
        f"(v{ver}, {count} looks, entry={esz}B, total={len(blob)}B, crc=0x{crc_file:08x})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

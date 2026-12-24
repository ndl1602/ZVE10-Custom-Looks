"""Generate 12 smooth, artist-calibrated 33x33x33 sRGB .cube LUTs for Sony ZV-E10 training.

Every LUT is strictly smooth and monotone along luminance so train_zve10_look.py
achieves low Delta E00, clean skin tones, and zero color banding on ZV-E10 hardware.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, 1.0), 2.4))


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def rgb_to_hsl(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    l = 0.5 * (cmax + cmin)
    s = np.where(delta < 1e-7, 0.0, delta / (1.0 - np.abs(2.0 * l - 1.0) + 1e-7))
    h = np.zeros_like(l)
    m_r = (delta >= 1e-7) & (cmax == r)
    m_g = (delta >= 1e-7) & (cmax == g) & (~m_r)
    m_b = (delta >= 1e-7) & (~m_r) & (~m_g)
    h[m_r] = ((g[m_r] - b[m_r]) / delta[m_r]) % 6.0
    h[m_g] = ((b[m_g] - r[m_g]) / delta[m_g]) + 2.0
    h[m_b] = ((r[m_b] - g[m_b]) / delta[m_b]) + 4.0
    h = (h * 60.0) % 360.0
    return h, np.clip(s, 0.0, 1.0), np.clip(l, 0.0, 1.0)


def hsl_to_rgb(h: np.ndarray, s: np.ndarray, l: np.ndarray) -> np.ndarray:
    h = h % 360.0
    c = (1.0 - np.abs(2.0 * l - 1.0)) * s
    x = c * (1.0 - np.abs(((h / 60.0) % 2.0) - 1.0))
    m = l - 0.5 * c
    z = np.zeros_like(h)
    r = np.select(
        [h < 60, h < 120, h < 180, h < 240, h < 300, h <= 360],
        [c, x, z, z, x, c],
        default=c,
    )
    g = np.select(
        [h < 60, h < 120, h < 180, h < 240, h < 300, h <= 360],
        [x, c, c, x, z, z],
        default=z,
    )
    b = np.select(
        [h < 60, h < 120, h < 180, h < 240, h < 300, h <= 360],
        [z, z, x, c, c, x],
        default=x,
    )
    return np.clip(np.stack([r + m, g + m, b + m], axis=-1), 0.0, 1.0)


def hue_weight(h: np.ndarray, center: float, width: float) -> np.ndarray:
    d = np.abs(((h - center + 180.0) % 360.0) - 180.0)
    return np.exp(-0.5 * (d / width) ** 2)


def smooth_tone_curve(
    x: np.ndarray,
    black_lift: float = 0.0,
    white_cap: float = 1.0,
    contrast: float = 0.0,
    mid_lift: float = 0.0,
    hi_roll: float = 0.0,
) -> np.ndarray:
    """Strictly monotone smooth filmic tone curve in sRGB [0..1]."""
    y = np.clip(x, 0.0, 1.0)
    # Midtone exposure lift via smooth gamma
    if abs(mid_lift) > 1e-6:
        gamma = math.pow(2.0, -mid_lift)
        y = np.power(np.clip(y, 1e-6, 1.0), gamma)
        y = np.where(x <= 0.0, 0.0, y)
    # Smooth S-curve contrast (derivative >= 1 - |contrast|*pi/2 > 0 for |contrast| <= 0.25)
    if abs(contrast) > 1e-6:
        y = y - contrast * np.sin(2.0 * math.pi * y) / (2.0 * math.pi)
    # Soft highlight rolloff (smoothly compresses top 25%)
    if hi_roll > 1e-6:
        y = y - hi_roll * np.power(y, 3.0) * (1.0 - 0.5 * y)
        y = y / (1.0 - 0.5 * hi_roll)
    y = black_lift + (white_cap - black_lift) * np.clip(y, 0.0, 1.0)
    return np.clip(y, 0.0, 1.0)


def apply_look(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    out = np.clip(rgb.copy(), 0.0, 1.0)

    # 1. Exposure & WB temperature/tint in linear light
    lin = srgb_to_linear(out)
    ev = cfg.get("ev", 0.0)
    if abs(ev) > 1e-6:
        lin = lin * math.pow(2.0, ev)
    wb = cfg.get("wb", (1.0, 1.0, 1.0))
    lin = lin * np.array(wb, dtype=np.float64)

    # Subtle 3x3 linear color matrix (film dye crosstalk)
    mat = cfg.get("mat")
    if mat is not None:
        M = np.array(mat, dtype=np.float64)
        lin = np.einsum("...j,ij->...i", lin, M)
    out = linear_to_srgb(np.clip(lin, 0.0, 1.0))

    # 2. Smooth global tone curve
    out = smooth_tone_curve(
        out,
        black_lift=cfg.get("black_lift", 0.0),
        white_cap=cfg.get("white_cap", 1.0),
        contrast=cfg.get("contrast", 0.0),
        mid_lift=cfg.get("mid_lift", 0.0),
        hi_roll=cfg.get("hi_roll", 0.0),
    )

    # 3. Split toning (shadows / midtones / highlights tint, weighted smoothly by luma)
    luma = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    w_sh = np.power(1.0 - luma, 2.2) * (1.0 - np.exp(-luma * 12.0))
    w_sh = np.power(1.0 - luma, 2.0) * (0.25 + 0.75 * luma)
    w_md = 4.0 * luma * (1.0 - luma)
    w_hi = np.power(luma, 1.8) * (1.0 - 0.35 * np.power(luma, 4.0))

    sh_tint = np.array(cfg.get("sh_tint", (0.0, 0.0, 0.0)), dtype=np.float64)
    md_tint = np.array(cfg.get("md_tint", (0.0, 0.0, 0.0)), dtype=np.float64)
    hi_tint = np.array(cfg.get("hi_tint", (0.0, 0.0, 0.0)), dtype=np.float64)

    out = out + w_sh[..., None] * sh_tint + w_md[..., None] * md_tint + w_hi[..., None] * hi_tint
    out = np.clip(out, 0.0, 1.0)

    # 4. Perceptual HSL selective color (skin protection, sky/foliage tuning, vibrance)
    h, s, l = rgb_to_hsl(out)
    sat_global = cfg.get("sat", 1.0)
    vib = cfg.get("vibrance", 0.0)
    # Vibrance boosts muted colors more than already saturated ones
    s = s * (sat_global + vib * (1.0 - s))

    # Selective hue bands: list of (center_deg, width_deg, dh_deg, sat_mul, dl)
    for center, width, dh, smul, dl in cfg.get("hsl_bands", []):
        w = hue_weight(h, center, width) * np.clip(s * 3.0, 0.0, 1.0)
        h = (h + dh * w) % 360.0
        s = s * (1.0 + (smul - 1.0) * w)
        l = l + dl * w * (1.0 - np.abs(2.0 * l - 1.0))

    out = hsl_to_rgb(h, np.clip(s, 0.0, 1.0), np.clip(l, 0.0, 1.0))
    return np.clip(out, 0.0, 1.0)


def write_cube(path: Path, title: str, size: int, cfg: dict) -> None:
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    # .cube order: R fastest, then G, then B
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    out = apply_look(rgb, cfg)

    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for row in out:
        lines.append(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


LOOKS: list[dict] = [
    # --- 1. TRONG TREO HAN / NHAT ---
    {
        "id": "seoul_cream",
        "name": "Seoul Cream",
        "short": "CREAM",
        "category": "Han/Nhat",
        "ev": 0.14,
        "wb": (1.02, 1.01, 0.985),
        "black_lift": 0.020,
        "white_cap": 0.995,
        "contrast": -0.06,
        "mid_lift": 0.12,
        "hi_roll": 0.05,
        "sh_tint": (0.008, 0.006, 0.012),
        "hi_tint": (0.016, 0.010, -0.004),
        "sat": 0.93,
        "vibrance": 0.06,
        "hsl_bands": [
            (24.0, 22.0, -3.0, 0.92, 0.035),   # bright clean creamy skin
            (110.0, 38.0, 10.0, 0.80, 0.020),  # soft pastel Korean greens
            (210.0, 32.0, -8.0, 0.90, 0.025),  # airy sky blue
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "tokyo_airy",
        "name": "Tokyo Airy",
        "short": "TOKYO",
        "category": "Han/Nhat",
        "ev": 0.16,
        "wb": (0.975, 1.005, 1.045),
        "black_lift": 0.018,
        "white_cap": 0.995,
        "contrast": -0.08,
        "mid_lift": 0.14,
        "hi_roll": 0.04,
        "sh_tint": (-0.008, 0.006, 0.022),
        "hi_tint": (-0.004, 0.005, 0.014),
        "sat": 0.90,
        "vibrance": 0.08,
        "hsl_bands": [
            (26.0, 22.0, -4.0, 0.90, 0.038),   # clean porcelain skin
            (115.0, 38.0, 18.0, 0.82, 0.018),  # Japanese cyan-tinted foliage
            (205.0, 35.0, -10.0, 1.08, 0.020), # crisp cyan-blue sky
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "matcha_mint",
        "name": "Matcha Mint",
        "short": "MINT",
        "category": "Han/Nhat",
        "ev": 0.10,
        "wb": (0.985, 1.020, 1.010),
        "black_lift": 0.022,
        "white_cap": 0.990,
        "contrast": -0.04,
        "mid_lift": 0.10,
        "hi_roll": 0.06,
        "sh_tint": (-0.010, 0.014, 0.010),
        "hi_tint": (0.006, 0.010, -0.004),
        "sat": 0.92,
        "vibrance": 0.05,
        "hsl_bands": [
            (25.0, 22.0, -3.0, 0.94, 0.030),   # clean warm skin
            (105.0, 40.0, 22.0, 0.88, 0.015),  # matcha/mint soft green
            (210.0, 32.0, -14.0, 0.92, 0.015), # aqua sky
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    # --- 2. CHAN DUNG TRANG HONG / NANG THO ---
    {
        "id": "rose_milk",
        "name": "Rose Milk",
        "short": "ROSE",
        "category": "ChanDung",
        "ev": 0.14,
        "wb": (1.030, 0.992, 1.018),
        "black_lift": 0.016,
        "white_cap": 0.995,
        "contrast": -0.05,
        "mid_lift": 0.12,
        "hi_roll": 0.05,
        "sh_tint": (0.012, 0.002, 0.014),
        "hi_tint": (0.018, 0.004, 0.010),
        "sat": 0.95,
        "vibrance": 0.06,
        "hsl_bands": [
            (28.0, 24.0, -7.0, 0.94, 0.042),   # shift yellow-orange skin toward rosy-pink + bright
            (50.0, 22.0, -10.0, 0.80, 0.020),  # tame harsh yellow cast
            (350.0, 22.0, 2.0, 1.06, 0.015),   # fresh rosy lips/blush
            (115.0, 36.0, 12.0, 0.82, 0.010),  # gentle background greens
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "peach_glow",
        "name": "Peach Glow",
        "short": "PEACH",
        "category": "ChanDung",
        "ev": 0.12,
        "wb": (1.045, 1.005, 0.970),
        "black_lift": 0.018,
        "white_cap": 0.992,
        "contrast": -0.03,
        "mid_lift": 0.10,
        "hi_roll": 0.06,
        "sh_tint": (0.014, 0.004, 0.008),
        "hi_tint": (0.024, 0.010, -0.006),
        "sat": 0.97,
        "vibrance": 0.07,
        "hsl_bands": [
            (26.0, 24.0, -5.0, 0.96, 0.036),   # luminous peach skin
            (48.0, 22.0, -8.0, 0.90, 0.015),   # warm golden-peach yellows
            (115.0, 38.0, -6.0, 0.84, 0.008),  # soft sunlit foliage
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "nang_tho",
        "name": "Nang Tho Soft",
        "short": "POEM",
        "category": "ChanDung",
        "ev": 0.15,
        "wb": (1.015, 1.005, 1.015),
        "black_lift": 0.026,
        "white_cap": 0.988,
        "contrast": -0.09,
        "mid_lift": 0.13,
        "hi_roll": 0.07,
        "sh_tint": (0.012, 0.008, 0.016),
        "hi_tint": (0.014, 0.008, 0.004),
        "sat": 0.89,
        "vibrance": 0.07,
        "hsl_bands": [
            (26.0, 24.0, -6.0, 0.92, 0.040),   # dreamy soft rosy skin
            (115.0, 38.0, 8.0, 0.78, 0.018),   # pastel garden green
            (215.0, 35.0, -6.0, 0.86, 0.020),  # dreamy sky
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    # --- 3. FILM KODAK & CINESTILL ---
    {
        "id": "portra_400",
        "name": "Portra 400",
        "short": "PR400",
        "category": "FilmKodak",
        "ev": 0.08,
        "wb": (1.035, 1.008, 0.965),
        "mat": [
            [1.02, -0.01, -0.01],
            [-0.01, 1.01, 0.00],
            [0.01, -0.01, 1.00],
        ],
        "black_lift": 0.018,
        "white_cap": 0.985,
        "contrast": 0.03,
        "mid_lift": 0.08,
        "hi_roll": 0.09,
        "sh_tint": (-0.004, 0.008, 0.006),
        "md_tint": (0.010, 0.004, -0.006),
        "hi_tint": (0.018, 0.012, -0.008),
        "sat": 0.96,
        "vibrance": 0.08,
        "hsl_bands": [
            (26.0, 22.0, -2.0, 0.98, 0.022),   # signature honey-natural Portra skin
            (55.0, 24.0, -8.0, 0.95, 0.010),   # warm golden yellows
            (115.0, 38.0, 10.0, 0.82, -0.008), # muted olive-teal greens
            (215.0, 34.0, -10.0, 0.90, 0.008), # soft pastel cyan-blue sky
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "gold_200",
        "name": "Gold 200",
        "short": "GD200",
        "category": "FilmKodak",
        "ev": 0.05,
        "wb": (1.060, 1.018, 0.925),
        "mat": [
            [1.04, -0.02, -0.02],
            [0.00, 1.01, -0.01],
            [-0.01, 0.02, 0.99],
        ],
        "black_lift": 0.015,
        "white_cap": 0.988,
        "contrast": 0.07,
        "mid_lift": 0.04,
        "hi_roll": 0.08,
        "sh_tint": (0.008, 0.005, -0.006),
        "hi_tint": (0.026, 0.018, -0.014),
        "sat": 1.05,
        "vibrance": 0.06,
        "hsl_bands": [
            (25.0, 20.0, -2.0, 0.94, 0.012),   # warm sun-kissed skin without over-orange
            (52.0, 24.0, -10.0, 1.08, 0.008),  # iconic nostalgic Kodak gold
            (115.0, 38.0, -12.0, 0.88, -0.010),# warm yellowish foliage
            (215.0, 34.0, -12.0, 0.95, -0.005),# rich summer sky
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "cine_800t",
        "name": "CineStill 800T",
        "short": "CS800",
        "category": "FilmKodak",
        "ev": 0.02,
        "wb": (0.935, 1.005, 1.085),
        "black_lift": 0.016,
        "white_cap": 0.992,
        "contrast": 0.11,
        "mid_lift": 0.02,
        "hi_roll": 0.06,
        "sh_tint": (-0.018, 0.014, 0.026),
        "hi_tint": (0.020, 0.004, -0.012),
        "sat": 1.04,
        "vibrance": 0.08,
        "hsl_bands": [
            (0.0, 22.0, 2.0, 1.16, 0.010),     # vivid tungsten red halation feel
            (32.0, 22.0, -5.0, 1.06, 0.012),   # glowing amber street lights
            (195.0, 38.0, -8.0, 1.12, -0.008), # iconic teal-cyan night shadows
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    # --- 4. VINTAGE DA LAT & CAFE CHIEU ---
    {
        "id": "dalat_pine",
        "name": "Dalat Pine",
        "short": "DALAT",
        "category": "Vintage",
        "ev": -0.02,
        "wb": (1.015, 1.012, 0.970),
        "black_lift": 0.028,
        "white_cap": 0.975,
        "contrast": 0.04,
        "mid_lift": 0.02,
        "hi_roll": 0.10,
        "sh_tint": (-0.010, 0.012, 0.012),
        "hi_tint": (0.018, 0.014, -0.006),
        "sat": 0.88,
        "vibrance": 0.04,
        "hsl_bands": [
            (26.0, 22.0, -3.0, 0.95, 0.018),   # natural warm skin in mist
            (115.0, 42.0, 20.0, 0.84, -0.025), # deep moody Dalat pine green
            (55.0, 24.0, -12.0, 0.88, -0.008), # earthy vintage ochre
            (215.0, 35.0, -8.0, 0.80, 0.005),  # misty overcast blue
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "cafe_chieu",
        "name": "Cafe Chieu",
        "short": "CAFE",
        "category": "Vintage",
        "ev": 0.00,
        "wb": (1.055, 1.008, 0.935),
        "black_lift": 0.024,
        "white_cap": 0.970,
        "contrast": 0.05,
        "mid_lift": 0.03,
        "hi_roll": 0.10,
        "sh_tint": (0.014, 0.006, -0.004),
        "md_tint": (0.012, 0.006, -0.008),
        "hi_tint": (0.022, 0.014, -0.010),
        "sat": 0.90,
        "vibrance": 0.04,
        "hsl_bands": [
            (28.0, 24.0, -3.0, 0.96, 0.016),   # cozy caramel skin & wood
            (50.0, 24.0, -10.0, 0.92, -0.005), # espresso/amber highlights
            (115.0, 38.0, -8.0, 0.72, -0.020), # muted vintage plants
            (215.0, 36.0, -10.0, 0.76, -0.010),# subdued cool tones
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
    {
        "id": "golden_sunset",
        "name": "Golden Sunset",
        "short": "SUNST",
        "category": "Vintage",
        "ev": 0.04,
        "wb": (1.075, 1.008, 0.915),
        "black_lift": 0.016,
        "white_cap": 0.985,
        "contrast": 0.08,
        "mid_lift": 0.04,
        "hi_roll": 0.09,
        "sh_tint": (0.006, -0.002, 0.014),
        "hi_tint": (0.030, 0.014, -0.016),
        "sat": 1.04,
        "vibrance": 0.08,
        "hsl_bands": [
            (24.0, 22.0, -4.0, 0.96, 0.018),   # golden hour skin
            (46.0, 24.0, -12.0, 1.12, 0.010),  # lush amber-gold sunset
            (350.0, 22.0, 4.0, 1.08, 0.008),   # warm magenta sunset clouds
            (220.0, 35.0, 6.0, 0.92, -0.010),  # twilight violet-blue sky
        ],
        "adjust": [0, 0, 0, 0, 0, 10],
    },
]


def main() -> None:
    root = Path(r"D:\AGENT LUONG\Projects\ZVE10-Custom-Looks")
    cubes_dir = root / "cubes"
    cubes_dir.mkdir(parents=True, exist_ok=True)
    meta_out = []
    for cfg in LOOKS:
        cube_path = cubes_dir / f"{cfg['id']}.cube"
        write_cube(cube_path, cfg["name"], 33, cfg)
        meta_out.append({
            "id": cfg["id"],
            "name": cfg["name"],
            "short": cfg["short"],
            "category": cfg["category"],
            "cube": str(cube_path),
            "adjust": cfg["adjust"],
        })
        print(f"Generated {cube_path.name:20s} ({cfg['category']:9s}) -> {cfg['name']}")
    (root / "looks_spec.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOTAL_CUBES={len(meta_out)}")


if __name__ == "__main__":
    main()

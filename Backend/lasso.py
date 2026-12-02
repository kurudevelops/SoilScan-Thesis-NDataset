#!/usr/bin/env python3
"""
STEP 2 - Isolate the soil (remove paper / container / desk / wood) and save one mask + isolated soil photo per image.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import disk
from skimage.segmentation import find_boundaries

try:
    from soil_common import (
        load_ann,
        load_plain,
        make_sheet,
        mask_path,
        poly_mask,
        save_ann,
        save_isolated,
        save_mask,
        set_scale,
    )
except ImportError:  # scripts kept inside a Backend/ package
    from Backend.soil_common import (
        load_ann,
        load_plain,
        make_sheet,
        mask_path,
        poly_mask,
        save_ann,
        save_isolated,
        save_mask,
        set_scale,
    )


# ------------------------------------------------------------------ preview
def make_iso_preview(rgb, m):
    """Create an RGB preview of the isolated soil on a clean dark-grey background for contact sheets."""
    bg = np.full_like(rgb, 0.15)
    bg[m > 0] = rgb[m > 0]
    ys, xs = np.where(m > 0)
    if len(ys) > 0 and len(xs) > 0:
        bg = bg[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    im = Image.fromarray((bg * 255).astype(np.uint8))
    im.thumbnail((300, 300))
    return im


# ------------------------------------------------------------------ segmentation
def soil_mask(rgb):
    """Dark, compact blob that is not cut by the frame edge. rgb: float 0..1, white-balanced."""
    h, w = rgb.shape[:2]
    L = gaussian(rgb2lab(rgb)[..., 0], sigma=2, preserve_range=True)
    try:
        t = threshold_otsu(L)
    except ValueError:
        return np.zeros((h, w), bool)
    m = L < t
    pad = 20                                           # pad with the edge value so morphology keeps frame contact
    m = np.pad(m, pad, mode="edge")
    m = ndi.binary_opening(m, structure=disk(5))       # remove specks and thin lines (paper edge, dust)
    m = ndi.binary_closing(m, structure=disk(7))       # reconnect soil crumbs
    m = m[pad:-pad, pad:-pad]
    lab = label(m)
    best, best_score = 0, 0.0
    for rp in regionprops(lab):
        y0, x0, y1, x1 = rp.bbox
        touches = y0 == 0 or x0 == 0 or y1 == h or x1 == w
        score = rp.area * (rp.solidity ** 2) * (0.15 if touches else 1.0)
        if score > best_score:
            best, best_score = rp.label, score
    if best == 0:
        return np.zeros((h, w), bool)
    m = ndi.binary_fill_holes(lab == best)
    # border_value=1: erosion must not pull the mask off the frame edge, or edge contact would go unnoticed
    return ndi.binary_erosion(m, structure=disk(6), border_value=1)    # trim the blurry rim / shadow halo


def auto_soil_hsv(rgb):
    """Kept under the old name so predict_api.py (which imports it) now uses the new detector."""
    return soil_mask(rgb)


# ------------------------------------------------------------------ quality checks
def measure(rgb, m):
    nan = float("nan")
    out = dict(area=float(m.mean()), soil_L=nan, L_spread=nan, bright_frac=nan, contrast=nan, edge_frac=nan)
    if m.sum() < 200:
        return out
    L = rgb2lab(rgb)[..., 0]
    soil = L[m]
    out["soil_L"] = float(np.median(soil))
    out["L_spread"] = float(np.percentile(soil, 95) - np.percentile(soil, 5))
    bg = L[~ndi.binary_dilation(m, iterations=15)]
    if bg.size:
        bg_L = float(np.median(bg))
        out["contrast"] = bg_L - out["soil_L"]
        out["bright_frac"] = float((soil > bg_L - 15).mean())   # share of mask pixels as light as the background
    border = m & ~ndi.binary_erosion(m)
    frame = np.zeros_like(m)
    frame[:3, :] = frame[-3:, :] = frame[:, :3] = frame[:, -3:] = True
    out["edge_frac"] = float((border & frame).sum() / max(border.sum(), 1))
    return out


def judge(ms, a):
    if not np.isfinite(ms["soil_L"]):
        return "no soil found"
    why = []
    if ms["area"] < a.min_area or ms["area"] > a.max_area:
        why.append("implausible soil area")
    if ms["edge_frac"] > a.max_edge:
        why.append("soil touches frame edge (table/wood?)")
    if ms["soil_L"] > a.max_median_L:
        why.append("mask too bright (background?)")
    if ms["contrast"] < a.min_contrast:
        why.append("low contrast with background")
    if ms["bright_frac"] > a.max_bright:
        why.append("mask contains background-coloured pixels")
    return "; ".join(why)


def save_qc(qcdir, pat, stem, rgb, m, flagged):
    ov = rgb.copy()
    if m.any():
        ov[find_boundaries(m, mode="thick")] = [1, 0.5, 0] if flagged else [0, 1, 0]
    im = Image.fromarray((ov * 255).astype(np.uint8))
    im.thumbnail((360, 640))
    im.save(qcdir / f"{pat}_{stem}.jpg", quality=80)
    return im


# ------------------------------------------------------------------ auto / audit
def run_checks(a, audit):
    rep_path = Path(a.standardized) / "wb_report.csv"
    if not rep_path.exists():
        raise SystemExit(f"Missing {rep_path}. Run white_balance.py first.")
    rep = pd.read_csv(rep_path, dtype=str).fillna("")
    if a.patterns:
        rep = rep[rep["pattern"].isin(a.patterns)]
    qcdir = Path(a.masks) / "_qc"
    qcdir.mkdir(parents=True, exist_ok=True)
    Path(a.isolated).mkdir(parents=True, exist_ok=True)

    rows, todo, tiles, iso_tiles = [], [], [], []
    for i, r in enumerate(rep.itertuples(), 1):
        sp = Path(a.standardized) / r.pattern / f"{r.stem}.png"
        if not sp.exists():
            continue
        set_scale(600)
        rgb = load_plain(sp)
        h, w = rgb.shape[:2]
        ann = load_ann(a.annotations, r.pattern, r.stem)
        manual = bool(ann and ann.get("soil"))
        row = dict(pattern=r.pattern, file=r.file, stem=r.stem, source="manual" if manual else "auto")

        if audit:
            mp = mask_path(a.masks, r.pattern, r.stem)
            if not mp.exists():
                rows.append({**row, "status": "no mask", "flag": "no mask yet"})
                todo.append({"pattern": r.pattern, "file": r.file, "stem": r.stem, "flag": "no mask yet"})
                continue
            m = np.asarray(Image.open(mp)) > 0
            if m.shape != (h, w):
                rows.append({**row, "status": "flagged", "flag": "mask size does not match photo"})
                todo.append({"pattern": r.pattern, "file": r.file, "stem": r.stem, "flag": "size mismatch"})
                continue
        else:
            m = poly_mask(ann["soil"], h, w) if manual else soil_mask(rgb)

        ms = measure(rgb, m)
        flag = "" if manual else judge(ms, a)           # a manual lasso is trusted
        rows.append({**row, **ms, "flag": flag, "status": "flagged" if flag else "ok"})
        print(f"[{i}/{len(rep)}] {r.pattern}/{r.file}  {row['source']}  {flag or 'ok'}")
        if flag:
            todo.append({"pattern": r.pattern, "file": r.file, "stem": r.stem, "flag": flag})

        if not audit:
            if flag and not a.keep_flagged:
                # a stale bad mask must not stay behind, or the photo would still be used for training
                mask_path(a.masks, r.pattern, r.stem).unlink(missing_ok=True)
                (Path(a.isolated) / r.pattern / f"{r.stem}.png").unlink(missing_ok=True)
            else:
                save_mask(a.masks, r.pattern, r.stem, m)
                save_isolated(a.isolated, r.pattern, r.stem, rgb, m)
                if a.sheet:
                    iso_tiles.append((r.pattern, make_iso_preview(rgb, m)))
        if not audit or flag:
            im = save_qc(qcdir, r.pattern, r.stem, rgb, m, bool(flag))
            if a.sheet:
                tiles.append((r.pattern, im))

    rpt = pd.DataFrame(rows)
    rpt.to_csv(Path(a.masks) / "mask_report.csv", index=False)
    pd.DataFrame(todo, columns=["pattern", "file", "stem", "flag"]).to_csv("lasso_todo.csv", index=False)
    if a.sheet:
        make_sheet(tiles, Path(a.masks) / "mask_sheet.jpg")
        make_sheet(iso_tiles, Path(a.isolated) / "isolated_sheet.jpg", tw=220, th=220)

    n = len(rpt)
    nf = int((rpt["status"] == "flagged").sum()) if n else 0
    nm = int((rpt["status"] == "no mask").sum()) if n else 0
    print(f"\n{n} photos checked: {n - nf - nm} ok, {nf} flagged, {nm} without a mask -> lasso_todo.csv")
    if not audit:
        print("Flagged photos have NO mask now, so they are left out of training until you lasso them:")
        print("  python lasso.py manual      (ENTER = save, X = skip the photo, e.g. a photo with no soil)")
    print("Measurements for every photo: masks/mask_report.csv. Outlines: masks/_qc/")
    if nf:
        print("\nMost frequent reasons:")
        print(rpt[rpt["status"] == "flagged"]["flag"].str.split("; ").explode().value_counts().to_string())


def cmd_auto(a):
    run_checks(a, audit=False)


def cmd_audit(a):
    run_checks(a, audit=True)


# ------------------------------------------------------------------ manual lasso
def draw_poly(rgb, title):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import PolygonSelector

    fig, ax = plt.subplots(figsize=(7, 9))
    ax.imshow(rgb)
    ax.axis("off")
    ax.set_title(title, fontsize=9)
    st = {"verts": None, "skip": False, "quit": False}

    try:
        sel = PolygonSelector(ax, lambda v: st.update(verts=v), props=dict(color="lime", linewidth=1.5))
    except TypeError:
        sel = PolygonSelector(ax, lambda v: st.update(verts=v), lineprops=dict(color="lime", linewidth=1.5))

    def on_key(e):
        if e.key in ("enter", "x", "q"):
            if e.key == "enter" and not st["verts"] and hasattr(sel, "verts") and len(sel.verts) >= 3:
                st["verts"] = list(sel.verts)
            st["skip"], st["quit"] = e.key == "x", e.key == "q"
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    if st["quit"]:
        raise KeyboardInterrupt
    if st["skip"] or not st["verts"] or len(st["verts"]) < 3:
        return None
    h, w = rgb.shape[:2]
    return [[float(x) / w, float(y) / h] for x, y in st["verts"]]


def cmd_manual(a):
    rep_path = Path(a.standardized) / "wb_report.csv"
    if not rep_path.exists():
        raise SystemExit(f"Missing {rep_path}. Run white_balance.py first.")
    rep = pd.read_csv(rep_path, dtype=str).fillna("")
    if a.all:
        todo = rep
    elif Path("lasso_todo.csv").exists():
        t = pd.read_csv("lasso_todo.csv", dtype=str)
        todo_pairs = set(zip(t["pattern"], t["stem"]))
        todo = rep[[(p, s) in todo_pairs for p, s in zip(rep["pattern"], rep["stem"])]]
    else:
        raise SystemExit("Run `python lasso.py auto` first (or use --all).")

    if not a.redo:
        todo = todo[[not (load_ann(a.annotations, r.pattern, r.stem) or {}).get("soil") for r in todo.itertuples()]]

    qcdir = Path(a.masks) / "_qc"
    qcdir.mkdir(parents=True, exist_ok=True)
    Path(a.isolated).mkdir(parents=True, exist_ok=True)

    print(f"{len(todo)} photo(s) to lasso. Click 3+ points around soil, then ENTER = save/next, X = skip, Q = quit.")
    try:
        for i, r in enumerate(todo.itertuples(), 1):
            rgb = load_plain(Path(a.standardized) / r.pattern / f"{r.stem}.png")
            soil = draw_poly(
                rgb,
                f"[{i}/{len(todo)}] {r.pattern}/{r.file}\nlasso the SOIL only, then ENTER (X = skip photo, Q = quit)",
            )
            if soil is None:
                continue
            white = None
            if a.white:
                white = draw_poly(
                    rgb,
                    f"{r.pattern}/{r.file}\nlasso a CLEAN patch of the white reference (paper, or container rim in direct light)\nthen ENTER (X = auto-detect)",
                )
            save_ann(a.annotations, r.pattern, r.stem, soil=[soil], white=[white] if white else None)
            h, w = rgb.shape[:2]
            m = poly_mask([soil], h, w)
            save_mask(a.masks, r.pattern, r.stem, m)
            save_isolated(a.isolated, r.pattern, r.stem, rgb, m)

            # Update QC overlay image with manual lasso boundary
            ov = rgb.copy()
            ov[find_boundaries(m, mode="thick")] = [0, 1, 0]
            im = Image.fromarray((ov * 255).astype(np.uint8))
            im.thumbnail((360, 640))
            im.save(qcdir / f"{r.pattern}_{r.stem}.jpg", quality=80)
    except KeyboardInterrupt:
        print("Stopped. Everything saved so far is kept.")
    if a.white:
        print("White patches saved: re-run white_balance.py so they are applied.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("auto", "audit", "manual"):
        p = sub.add_parser(name)
        p.add_argument("--standardized", default="standardized")
        p.add_argument("--masks", default="masks")
        p.add_argument("--isolated", default="isolated")
        p.add_argument("--annotations", default="annotations")
        if name in ("auto", "audit"):
            p.add_argument("--patterns", nargs="*", default=None, help="only these pattern folders")
            p.add_argument("--sheet", action="store_true", help="also write the contact sheets (slow with many photos)")
            p.add_argument("--min-area", type=float, default=0.04, help="min soil fraction of the photo")
            p.add_argument("--max-area", type=float, default=0.65, help="max soil fraction of the photo")
            p.add_argument("--max-edge", type=float, default=0.03, help="max share of the mask outline on the frame edge")
            p.add_argument("--max-median-L", type=float, default=65.0, help="soil median lightness above this = probably background")
            p.add_argument("--min-contrast", type=float, default=15.0, help="min lightness gap between background and soil")
            p.add_argument("--max-bright", type=float, default=0.05, help="max share of mask pixels as light as the background")
        if name == "auto":
            p.add_argument("--keep-flagged", action="store_true", help="save flagged masks too (not recommended)")
            p.set_defaults(fn=cmd_auto)
        elif name == "audit":
            p.set_defaults(fn=cmd_audit)
        else:
            p.add_argument("--white", action="store_true", help="also lasso a white reference patch")
            p.add_argument("--all", action="store_true", help="lasso every photo, not only the flagged ones")
            p.add_argument("--redo", action="store_true", help="redo photos that already have a lasso")
            p.set_defaults(fn=cmd_manual)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
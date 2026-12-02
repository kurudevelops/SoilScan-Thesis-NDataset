#!/usr/bin/env python3

import argparse
import csv
import random
import re
import shutil
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
PATTERN = re.compile(r"^[0-2]{3}$")


def exif_time(path):
    """DateTimeOriginal (or DateTime) as 'YYYY:MM:DD HH:MM:SS', '' if the photo has no EXIF."""
    try:
        ex = Image.open(path).getexif()
        return str(ex.get_ifd(0x8769).get(36867, "") or ex.get(306, "") or "")
    except Exception:
        return ""


def pick_even(files, n):
    """n photos at the middle of n equal slices of the list (all distinct, spread over the whole sequence)."""
    if len(files) <= n:
        return list(files)
    step = len(files) / n
    return [files[int(i * step + step / 2)] for i in range(n)]


def pick_random(files, n, seed, name):
    if len(files) <= n:
        return list(files)
    chosen = set(random.Random(f"{seed}-{name}").sample(range(len(files)), n))
    return [f for i, f in enumerate(files) if i in chosen]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder that contains one sub-folder per pattern (e.g. data)")
    ap.add_argument("--out", default=None, help="destination folder (default: <root>_<n>, e.g. data_20)")
    ap.add_argument("--n", type=int, default=20, help="photos to keep per pattern")
    ap.add_argument("--mode", choices=["even", "random"], default="even")
    ap.add_argument("--seed", type=int, default=42, help="seed for --mode random")
    ap.add_argument("--sort", choices=["name", "time"], default="name",
                    help="order of the photos before picking (time = EXIF capture time, filename as tie-break)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, copy nothing")
    a = ap.parse_args()

    root = Path(a.root)
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")
    out = Path(a.out) if a.out else root.parent / f"{root.name}_{a.n}"
    if out.resolve() == root.resolve():
        raise SystemExit("--out must be a different folder from the source.")

    folders = sorted(d for d in root.iterdir() if d.is_dir())
    skipped = [d.name for d in folders if not PATTERN.match(d.name)]
    folders = [d for d in folders if PATTERN.match(d.name)]
    if skipped:
        print(f"[note] ignored folders that are not a 3-digit 0/1/2 code: {', '.join(skipped)}")
    if not folders:
        raise SystemExit(f"No pattern folders (like 000, 001, ... 222) found in {root}")

    manifest, short = [], []
    for d in folders:
        files = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in EXTS]
        times = {f: exif_time(f) for f in files}
        files = sorted(files, key=(lambda f: (times[f] or "9999", f.name)) if a.sort == "time" else (lambda f: f.name))

        chosen = pick_even(files, a.n) if a.mode == "even" else pick_random(files, a.n, a.seed, d.name)
        chosen_set = set(chosen)
        if len(files) < a.n:
            short.append((d.name, len(files)))

        print(f"{d.name}: {len(files)} photos -> keeping {len(chosen)}")
        for f in files:
            manifest.append({
                "pattern": d.name,
                "file": f.name,
                "selected": "yes" if f in chosen_set else "no",
                "exif_time": times[f],
            })
        if not a.dry_run:
            (out / d.name).mkdir(parents=True, exist_ok=True)
            for f in chosen:
                shutil.copy2(f, out / d.name / f.name)

    if not a.dry_run:
        with open(out / "selected_manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["pattern", "file", "selected", "exif_time"])
            w.writeheader()
            w.writerows(manifest)

    total = sum(1 for m in manifest if m["selected"] == "yes")
    no_exif = sum(1 for m in manifest if m["selected"] == "yes" and not m["exif_time"])
    print(f"\n{len(folders)} patterns, {total} photos selected" + ("" if a.dry_run else f" -> {out}"))
    if short:
        print("[warning] fewer than %d photos (all of them were kept): %s" % (a.n, ", ".join(f"{p} ({c})" for p, c in short)))
    if no_exif:
        print(f"[note] {no_exif} selected photos have no EXIF time (probably sent through a chat app)")
    if a.dry_run:
        print("(dry run: nothing was copied)")


if __name__ == "__main__":
    main()
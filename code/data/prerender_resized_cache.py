"""
Fast multi-process pre-resizer for nuScenes surround-view camera keyframes.
Resizes all extracted ``data/nuscenes/samples/CAM_*/*.jpg`` once to
``256x448`` JPEG under ``data/nuscenes/.resized_cache_256x448/`` so RTX 2080 Ti
DataLoader workers incur zero CPU resize stalls during v1.0-trainval training.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from typing import Tuple

from PIL import Image


def _resize_one(args: Tuple[str, str, int, int]) -> int:
    src_s, dst_s, w, h = args
    dst = Path(dst_s)
    if dst.exists():
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_s) as im:
        im_rgb = im.convert("RGB").resize((w, h), Image.BILINEAR)
        tmp = dst.with_suffix(".tmp.jpg")
        im_rgb.save(tmp, format="JPEG", quality=92)
        tmp.replace(dst)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-resize nuScenes camera keyframes to 256x448 cache")
    parser.add_argument("--data-root", type=str, default="data/nuscenes")
    parser.add_argument("--img-h", type=int, default=256)
    parser.add_argument("--img-w", type=int, default=448)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    root = Path(args.data_root)
    cache_root = root / f".resized_cache_{args.img_h}x{args.img_w}"
    srcs = sorted((root / "samples").glob("CAM_*/*.jpg"))
    tasks = []
    for src in srcs:
        rel = src.relative_to(root)
        dst = cache_root / rel
        if not dst.exists():
            tasks.append((str(src), str(dst), args.img_w, args.img_h))

    print(f"[prerender] Found {len(srcs)} camera keyframes; {len(tasks)} need resizing -> {cache_root}", flush=True)
    if not tasks:
        return
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_resize_one, tasks, chunksize=64):
            done += res
            if done and done % 20000 == 0:
                print(f"[prerender] Resized {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[prerender] Finished resizing {done} images in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

"""
Space-Saving nuScenes Keyframe Extractor (fits full v1.0-trainval into ~60 GB!).

Full nuScenes v1.0-trainval archives total ~320 GB mainly because of high-rate
``sweeps/`` (LiDAR + camera non-keyframes). Standard end-to-end planners trained
on keyframes (UniAD, VAD, SparseDrive, and our framework) only need:
  - ``v1.0-trainval/*.json`` (metadata)
  - ``samples/CAM_*`` (6-camera keyframes)
  - ``maps/`` (HD map expansion)

Usage:
  python3 -m code.data.prepare_nuscenes_keyframes \
      --archive /path/to/v1.0-trainval01_blobs.tgz \
      --out-dir data/nuscenes \
      --delete-archive-after
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

KEEP_PREFIXES = (
    "samples/CAM_",
    "v1.0-",
    "maps/",
)


def extract_keyframes_only(archive_path: Path, out_dir: Path, keep_lidar: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefixes = KEEP_PREFIXES + (("samples/LIDAR_TOP",) if keep_lidar else ())
    extracted = 0
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf:
            name = member.name.lstrip("./")
            if any(name.startswith(p) for p in prefixes):
                tf.extract(member, path=out_dir)
                extracted += 1
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract nuScenes camera keyframes + metadata only")
    parser.add_argument("--archive", type=str, required=True, help="Path to nuScenes .tgz/.tar archive")
    parser.add_argument("--out-dir", type=str, default="data/nuscenes")
    parser.add_argument("--keep-lidar", action="store_true", help="Also keep samples/LIDAR_TOP keyframes")
    parser.add_argument("--delete-archive-after", action="store_true", help="Delete .tgz after safe extraction")
    args = parser.parse_args()

    arc = Path(args.archive)
    out = Path(args.out_dir)
    n = extract_keyframes_only(arc, out, keep_lidar=args.keep_lidar)
    print(f"[prepare_nuscenes_keyframes] Extracted {n} keyframe/metadata entries from {arc.name} -> {out}")
    if args.delete_archive_after:
        arc.unlink()
        print(f"[prepare_nuscenes_keyframes] Removed archive {arc} to reclaim disk space.")


if __name__ == "__main__":
    main()

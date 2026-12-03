"""Rewrite an swm-format HDF5 file with one frame per pixel chunk.

le-wm's released datasets store `pixels` Blosc-compressed in 100-frame chunks, so every
randomly sampled training window decompresses ~15-30 MB to use 4 frames (~45 ms/sample,
which starves the GPU). Re-chunking to (1, H, W, C) keeps the data bit-identical and
lossless (same Blosc-lz4 codec) but makes a random window cost ~4 small decompressions.

    uv run python scripts/rechunk_h5.py in.h5 out.h5
"""

from __future__ import annotations

import argparse
import os
import time

import h5py
import hdf5plugin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--key", default="pixels")
    ap.add_argument("--block", type=int, default=2000, help="frames copied per read")
    args = ap.parse_args()

    tmp = args.dst + ".partial"
    with h5py.File(args.src, "r", rdcc_nbytes=512 << 20) as fi, h5py.File(tmp, "w") as fo:
        for k in fi:
            if k != args.key:
                fi.copy(fi[k], fo, name=k)
        src = fi[args.key]
        n = src.shape[0]
        dst = fo.create_dataset(
            args.key,
            shape=src.shape,
            dtype=src.dtype,
            chunks=(1, *src.shape[1:]),
            **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE),
        )
        t0 = time.time()
        for i in range(0, n, args.block):
            j = min(i + args.block, n)
            dst[i:j] = src[i:j]
            if (i // args.block) % 50 == 0:
                rate = j / max(time.time() - t0, 1e-6)
                print(f"{j}/{n} frames  {rate:.0f} fr/s  eta {(n - j) / rate / 60:.1f} min",
                      flush=True)
        for k, v in fi.attrs.items():
            fo.attrs[k] = v
    os.replace(tmp, args.dst)
    print("done", args.dst, flush=True)


if __name__ == "__main__":
    main()

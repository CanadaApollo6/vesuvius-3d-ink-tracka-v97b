"""Download fixed inference artifacts and check them before use."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from . import ct_ink, reader
from .volume import GIB


@dataclass(frozen=True)
class Resource:
    name: str
    url: str
    size: int
    digest: str


SEEDS = {
    42: (138360039, "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"),
    43: (138360231, "2aeaa85a35ef28d7bc7bf3e848c4a6a91385e9132710927fdba41133c4ecb28f"),
}


def seed_source(seed):
    size, sha = SEEDS[seed]
    return Resource(
        f"mb9/hybrid_3d2d-seed{seed}_step-075000.pth",
        "https://huggingface.co/scrollprize/ink_9um/resolve/"
        f"7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed{seed}/step-075000.pth",
        size,
        sha,
    )


def sources(kind):
    m7 = Resource(
        "checkpoint_best.pth",
        "https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/"
        "cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth",
        820473701,
        ct_ink.M7_SHA,
    )
    v4 = Resource(
        "reader-v4.pth",
        "https://huggingface.co/domenicor046/reader-v4/resolve/"
        "56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth",
        138383307,
        reader.WEIGHTS["v4"],
    )
    if kind == "v4":
        return [m7, v4]
    if kind == "search":
        return [
            Resource(
                "reader-v3.pth",
                "https://huggingface.co/domenicor046/reader-v3/resolve/"
                "aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
                138379659,
                reader.WEIGHTS["v3"],
            ),
            v4,
        ]
    if kind in ("twin", "seeds", "four", "contrast"):
        files = [m7]
        if kind != "seeds":
            files.extend(sources("search"))
        if kind != "twin":
            files.extend(seed_source(i) for i in SEEDS)
        return files
    if kind != "studio":
        raise ValueError("Unknown reader")
    repo = "priyankaranke/vesuvius-studio-multiscroll-cpt"
    return [
        m7,
        Resource(
            "studio_model.py",
            f"https://raw.githubusercontent.com/{repo}/"
            "bf66f753176792a966bca17822629fb8821f20c8/studio-multiscroll-cpt-20261023/hf/model.py",
            4161,
            ct_ink.STUDIO_ARCH_SHA,
        ),
        Resource(
            ct_ink.STUDIO_NAME,
            f"https://github.com/{repo}/releases/download/studio-softloss-20261023/{ct_ink.STUDIO_NAME}",
            893443724,
            ct_ink.STUDIO_SHA,
        ),
    ]


def _open(url):
    return urlopen(url, timeout=90)


def fetch(src, folder, *, reserve, open_url=_open):
    path = folder / src.name
    if path.exists():
        with path.open("rb") as f:
            if (
                path.stat().st_size != src.size
                or hashlib.file_digest(f, "sha256").hexdigest() != src.digest
            ):
                raise ValueError(f"Unexpected file at {path}. Move it aside to download again.")
        return path
    if shutil.disk_usage(folder).free < src.size + reserve:
        raise OSError("Insufficient disk space to download " + src.name)
    digest = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=folder) as tmp:
        with open_url(src.url) as rep:
            while data := rep.read(1024**2):
                size += len(data)
                if size > src.size:
                    raise ValueError("Too many bytes for " + src.name)
                digest.update(data)
                tmp.write(data)
        if size != src.size or digest.hexdigest() != src.digest:
            raise ValueError("Bad size or digest for " + src.name)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--reader", choices=sorted([*ct_ink.MODEL_IDS, "search", "twin", "seeds", "four", "contrast"]),
        required=True,
    )
    parser.add_argument("--reserve-gib", type=float, default=10.0)
    args = parser.parse_args()
    if not math.isfinite(args.reserve_gib * GIB) or args.reserve_gib < 0:
        parser.error("Expected a nonnegative disk reserve")
    args.folder.mkdir(exist_ok=True, parents=True)
    for src in sources(args.reader):
        if src.name.startswith("mb9/"):
            (args.folder / "mb9").mkdir(exist_ok=True)
        path = fetch(src, args.folder, reserve=math.ceil(args.reserve_gib * GIB))
        print(src.digest, path, flush=True)
    if args.reader == "search":
        reader.weights(args.folder)
    elif args.reader in ct_ink.MODEL_IDS:
        ct_ink.verified_weights(args.folder, args.reader)


if __name__ == "__main__":
    main()

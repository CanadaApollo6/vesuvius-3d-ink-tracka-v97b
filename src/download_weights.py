#!/usr/bin/env python3
"""Download, reconstruct, and SHA-256-verify all weights required for Track A v9.7b inference.

Fetches exact commit-pinned public upstream checkpoints:
  - checkpoint_best.pth (Vesuvius m7 surface segmentation, Apache-2.0)
  - studio_model.py + studio-multiscroll-cpt-20261023-ema.safetensors (Studio-CPT base, MIT code / CC BY-NC 4.0 weights)
  - reader-pu-bhand.pth + reader-pu-deconly-soup50.pth (ScribblePU pair, MIT)

And our compliant submission checkpoints (from --release-repo on Hugging Face or --local-artifacts-dir):
  - snapnet_v3_best.pth (zero-umbilicus polarity classifier, MIT)
  - v97_studio_decsharp_decoder_only.safetensors (127 MB lossless decoder delta, CC BY-NC 4.0)

Then losslessly reconstructs v97_studio_decsharp.safetensors and verifies every file against
provenance/weights_allowlist.json before returning 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

STUDIO_ARCH_SHA = "efbb390b6208c480fa8e8681137690b7df897c3e406956b9e804fa66645316d7"
STUDIO_ARCH_SIZE = 4161

UPSTREAM_PUBLIC = [
    (
        "checkpoint_best.pth",
        "https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/"
        "cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth",
        820473701,
        "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e",
    ),
    (
        "studio_model.py",
        "https://raw.githubusercontent.com/priyankaranke/vesuvius-studio-multiscroll-cpt/"
        "bf66f753176792a966bca17822629fb8821f20c8/studio-multiscroll-cpt-20261023/hf/model.py",
        STUDIO_ARCH_SIZE,
        STUDIO_ARCH_SHA,
    ),
    (
        "studio-multiscroll-cpt-20261023-ema.safetensors",
        "https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/"
        "studio-multiscroll-cpt-20261023/studio-multiscroll-cpt-20261023-ema.safetensors",
        893443724,
        "ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5",
    ),
    (
        "reader-pu-bhand.pth",
        "https://huggingface.co/domenicor046/scribble-pu/resolve/"
        "5990815f6704d80bf65ddb0f9bd0d8d02fd95246/reader-pu-bhand.pth",
        272910951,
        "9abc43e04af97b1f575efd49cdf66230755f10f3b99618a3ef598a958cb743cc",
    ),
    (
        "reader-pu-deconly-soup50.pth",
        "https://huggingface.co/domenicor046/scribble-pu/resolve/"
        "5990815f6704d80bf65ddb0f9bd0d8d02fd95246/reader-pu-deconly-soup50.pth",
        272913521,
        "5a966b29ec5ff8eabc23315ac2bffa56525c575537f1b4dc807801ded569130b",
    ),
]

DEFAULT_RELEASE_REPO = "CanadaApollo6/vesuvius-3d-ink-tracka-v97b"
DEFAULT_RELEASE_REVISION = "423873e6861706419579d2a7b6abbaff73aa53b4"

SUBMISSION_WEIGHTS = [
    ("snapnet_v3_best.pth", "snapnet_v3_best.pth"),
    ("v97_studio_decsharp_decoder_only.safetensors", "v97_studio_decsharp_decoder_only.safetensors"),
]

REQUIRED_FINAL = [
    "checkpoint_best.pth",
    "studio_model.py",
    "studio-multiscroll-cpt-20261023-ema.safetensors",
    "reader-pu-bhand.pth",
    "reader-pu-deconly-soup50.pth",
    "snapnet_v3_best.pth",
    "v97_studio_decsharp_decoder_only.safetensors",
    "v97_studio_decsharp.safetensors",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: Path, expected_size: int | None, expected_sha: str | None) -> bool:
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if expected_sha is not None and sha256_file(path) != expected_sha:
        return False
    return True


def atomic_copy_verified(src: Path, dest: Path, expected_size: int, expected_sha: str) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Missing local artifact: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        if not verify_file(tmp_path, expected_size, expected_sha):
            raise ValueError(f"SHA-256 or size mismatch for local artifact {src}")
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def download_url_atomic(url: str, dest: Path, expected_size: int, expected_sha: str, retries: int = 3) -> None:
    if verify_file(dest, expected_size, expected_sha):
        print(f"[OK]   {dest.name} (already verified, {expected_size / 1e6:.1f} MB)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[GET]  {dest.name} ({expected_size / 1e6:.1f} MB, attempt {attempt}/{retries}) ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "tracka-v9-downloader/1.0"})
            h = hashlib.sha256()
            n_bytes = 0
            t0 = time.monotonic()
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            tmp.write(chunk)
                            h.update(chunk)
                            n_bytes += len(chunk)
                            if n_bytes > expected_size:
                                raise ValueError(f"Exceeded expected size {expected_size} for {dest.name}")
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    got_sha = h.hexdigest()
                    if n_bytes != expected_size or got_sha != expected_sha:
                        raise ValueError(
                            f"Verification failed for {dest.name}: size={n_bytes}/{expected_size} sha={got_sha}/{expected_sha}"
                        )
                    tmp_path.replace(dest)
                    dt = max(time.monotonic() - t0, 1e-3)
                    print(f"[PASS] {dest.name} ({n_bytes / 1e6:.1f} MB in {dt:.1f}s, {n_bytes / 1e6 / dt:.1f} MB/s)", flush=True)
                    return
                finally:
                    tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            last_err = exc
            print(f"[WARN] attempt {attempt} failed for {dest.name}: {exc}", flush=True)
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download verified {dest.name}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-dir", type=Path, default=Path("weights"))
    ap.add_argument(
        "--allowlist",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "provenance/weights_allowlist.json",
    )
    ap.add_argument(
        "--release-repo",
        type=str,
        default=DEFAULT_RELEASE_REPO,
        help="Hugging Face repo ID containing snapnet_v3_best.pth and v97_studio_decsharp_decoder_only.safetensors",
    )
    ap.add_argument("--repo-type", choices=("model", "dataset"), default="model")
    ap.add_argument("--revision", type=str, default=DEFAULT_RELEASE_REVISION)
    ap.add_argument(
        "--local-artifacts-dir",
        type=Path,
        default=None,
        help="Optional local directory containing snapnet_v3_best.pth and v97_studio_decsharp_decoder_only.safetensors",
    )
    ap.add_argument("--verify-only", action="store_true", help="Only verify existing files in --weights-dir")
    args = ap.parse_args()

    if not args.allowlist.is_file():
        raise FileNotFoundError(f"Required weights allowlist not found: {args.allowlist}")
    allow = json.loads(args.allowlist.read_text(encoding="utf-8"))
    wdir = args.weights_dir
    wdir.mkdir(parents=True, exist_ok=True)

    # Mandatory cross-check against allowlist (non-removable explicit checks)
    for name, _url, size, sha in UPSTREAM_PUBLIC:
        if name == "studio_model.py":
            continue
        if name not in allow:
            raise KeyError(f"Allowlist missing required upstream weight: {name}")
        if allow[name]["sha256"] != sha or allow[name]["size_bytes"] != size:
            raise ValueError(f"Allowlist mismatch vs pinned spec for {name}")
    for local_name, _ in SUBMISSION_WEIGHTS + [("v97_studio_decsharp.safetensors", "")]:
        if local_name not in allow:
            raise KeyError(f"Allowlist missing required submission weight: {local_name}")

    if args.verify_only:
        ok_all = True
        for name in REQUIRED_FINAL:
            p = wdir / name
            if name == "studio_model.py":
                exp_sz, exp_sha = STUDIO_ARCH_SIZE, STUDIO_ARCH_SHA
            else:
                exp_sz = allow[name]["size_bytes"]
                exp_sha = allow[name]["sha256"]
            ok = verify_file(p, exp_sz, exp_sha)
            print(f"[{'PASS' if ok else 'FAIL'}] {name} ({p})")
            ok_all = ok_all and ok
        if not ok_all:
            raise SystemExit(1)
        print(f"ALL {len(REQUIRED_FINAL)} REQUIRED WEIGHTS VERIFIED IN {wdir}!")
        return

    # 1. Fetch public upstream checkpoints
    for name, url, size, sha in UPSTREAM_PUBLIC:
        download_url_atomic(url, wdir / name, size, sha)

    # 2. Fetch submission-specific compliant checkpoints (SnapNet v3 + v9.7 Studio decoder delta)
    for local_name, remote_name in SUBMISSION_WEIGHTS:
        dest = wdir / local_name
        exp_sz = allow[local_name]["size_bytes"]
        exp_sha = allow[local_name]["sha256"]
        if verify_file(dest, exp_sz, exp_sha):
            print(f"[OK]   {local_name} (already verified, {exp_sz / 1e6:.1f} MB)", flush=True)
            continue
        if args.local_artifacts_dir is not None:
            atomic_copy_verified(args.local_artifacts_dir / local_name, dest, exp_sz, exp_sha)
            print(f"[COPY] {local_name} verified from {args.local_artifacts_dir / local_name}", flush=True)
        elif args.release_repo:
            prefix = "datasets/" if args.repo_type == "dataset" else ""
            url = f"https://huggingface.co/{prefix}{args.release_repo}/resolve/{args.revision}/{remote_name}"
            download_url_atomic(url, dest, exp_sz, exp_sha)
        else:
            raise SystemExit(
                f"Missing {dest}. Pass --release-repo <hf-repo> or --local-artifacts-dir <dir> to obtain {local_name}."
            )

    # 3. Losslessly reconstruct v97_studio_decsharp.safetensors if missing or unverified
    v97_stu = wdir / "v97_studio_decsharp.safetensors"
    if verify_file(v97_stu, allow["v97_studio_decsharp.safetensors"]["size_bytes"], allow["v97_studio_decsharp.safetensors"]["sha256"]):
        print(f"[OK]   {v97_stu.name} (already verified)", flush=True)
    else:
        recon_script = Path(__file__).resolve().parent / "reconstruct_studio_v97.py"
        subprocess.run(
            [
                sys.executable,
                str(recon_script),
                "--base", str(wdir / "studio-multiscroll-cpt-20261023-ema.safetensors"),
                "--delta", str(wdir / "v97_studio_decsharp_decoder_only.safetensors"),
                "--out", str(v97_stu),
                "--allowlist", str(args.allowlist),
            ],
            check=True,
        )

    print(f"\n[DONE] All {len(REQUIRED_FINAL)} Track A v9.7b weights ready and SHA-256 verified in {wdir}!", flush=True)


if __name__ == "__main__":
    main()

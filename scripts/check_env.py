#!/usr/bin/env python3
"""Verify local cross-platform environment setup (macOS, Ubuntu, Windows)."""

from __future__ import annotations

import importlib
import platform
import sys

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "yaml",
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "openai",
    "pydantic",
    "agent_risk_eval",
]


def main() -> None:
    print(f"OS       : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python   : {sys.version.split()[0]} ({sys.executable})")

    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "ok")
            print(f"  [OK] {pkg:18s} {version}")
        except ImportError as exc:
            print(f"  [MISSING] {pkg:15s} ({exc})")
            missing.append(pkg)

    try:
        import torch

        mps_avail = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        cuda_avail = torch.cuda.is_available()
        print("\nPyTorch Hardware Acceleration:")
        print(f"  CUDA available : {cuda_avail}")
        if cuda_avail:
            print(f"  CUDA device    : {torch.cuda.get_device_name(0)}")
        print(f"  MPS available  : {mps_avail}")
        from agent_risk_eval.utils import get_device

        print(f"  Selected device: {get_device('auto')}")
    except ImportError:
        pass

    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        sys.exit(1)
    print("\nEnvironment check passed.")


if __name__ == "__main__":
    main()

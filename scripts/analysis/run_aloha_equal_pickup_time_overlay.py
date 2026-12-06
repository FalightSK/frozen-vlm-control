"""Run the equal-time analysis with the existing VLA environment's Torch stack.

The current ``vla`` environment has Transformers 5.x, while this experiment's
Qwen patch is validated against 4.57.6. This launcher loads the already-present
pure-Python Transformers and Hugging Face Hub sources from ``vla_libero`` while
retaining the native Python 3.12 Torch/Gym/MuJoCo packages from ``vla``. It does
not install or modify either environment. The runner still verifies full saved
policy-prefix parity before accepting results.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "analysis" / "run_aloha_equal_pickup_time.py"
DEFAULT_PACKAGE_ROOT = Path(r"C:\Users\SK\miniconda3\envs\vla_libero\Lib\site-packages")


def load_package(package_root: Path, name: str):
    package = package_root / name
    spec = importlib.util.spec_from_file_location(
        name, package / "__init__.py", submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load existing package source: {package}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--transformers-site-packages", type=Path, default=DEFAULT_PACKAGE_ROOT)
    overlay_root, remaining = parser.parse_known_args(argv)
    package_root = overlay_root.transformers_site_packages
    if not package_root.is_dir():
        raise FileNotFoundError(f"Existing compatibility package directory not found: {package_root}")

    # The 4.57.6 Hub source is loaded from the same package set as Transformers.
    # Report that module's version to dependency checks instead of the unrelated
    # vla environment's Hub 1.7 metadata.
    metadata_version = importlib.metadata.version
    hub = load_package(package_root, "huggingface_hub")

    def selected_version(name: str) -> str:
        if name.lower().replace("_", "-") == "huggingface-hub":
            return str(hub.__version__)
        return metadata_version(name)

    importlib.metadata.version = selected_version
    transformers = load_package(package_root, "transformers")
    if transformers.__version__ != "4.57.6":
        raise RuntimeError(f"Expected existing Transformers 4.57.6, found {transformers.__version__}")

    import torch
    if torch.__version__ != "2.10.0":
        raise RuntimeError(f"Expected native VLA Torch 2.10.0, found {torch.__version__}")
    os.environ["ACTION_OMNI_HF_OVERLAY_ROOT"] = str(package_root)
    sys.path.insert(0, str(ROOT))
    sys.argv = [str(RUNNER), *remaining]
    runpy.run_path(str(RUNNER), run_name="__main__")


if __name__ == "__main__":
    main()

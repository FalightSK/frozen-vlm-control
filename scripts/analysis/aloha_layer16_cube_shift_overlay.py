"""Launch the layer-16 cube-shift probe with its existing HF compatibility overlay."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts/analysis/run_aloha_layer16_cube_shift_probe.py"
DEFAULT_PACKAGE_ROOT = Path(r"C:\Users\SK\miniconda3\envs\vla_libero\Lib\site-packages")


def load_package(package_root: Path, name: str):
    package = package_root / name
    spec = importlib.util.spec_from_file_location(
        name, package / "__init__.py", submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load existing overlay source: {package}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformers-site-packages", type=Path,
                        default=DEFAULT_PACKAGE_ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run-inference", action="store_true")
    parser.add_argument("--gpu-slot-approved", action="store_true")
    args = parser.parse_args()
    if args.run_inference and not args.gpu_slot_approved:
        raise RuntimeError("GPU inference is blocked until the parent authorizes the reviewed lock")
    package_root = args.transformers_site_packages
    if not package_root.is_dir():
        raise FileNotFoundError(f"Expected existing overlay directory: {package_root}")

    metadata_version = importlib.metadata.version
    hub = load_package(package_root, "huggingface_hub")

    def selected_version(name: str) -> str:
        if name.lower().replace("_", "-") == "huggingface-hub":
            return str(hub.__version__)
        return metadata_version(name)

    importlib.metadata.version = selected_version
    transformers = load_package(package_root, "transformers")
    import torch
    if (transformers.__version__ != "4.57.6" or hub.__version__ != "0.36.0"
            or torch.__version__ != "2.10.0"):
        raise RuntimeError(f"Unexpected overlay/runtime versions: Transformers {transformers.__version__}, "
                           f"Hub {hub.__version__}, Torch {torch.__version__}")
    os.environ["ACTION_OMNI_HF_OVERLAY_ROOT"] = str(package_root.resolve())
    sys.path.insert(0, str(ROOT))
    import models.backbones  # noqa: F401
    import models.vla  # noqa: F401
    import models.vla_train  # noqa: F401

    if args.check_only:
        print("Overlay accepted: Transformers 4.57.6, Hub 0.36.0, Torch 2.10.0; project VLA modules import")
    else:
        sys.argv = [str(RUNNER), "--run-inference", "--gpu-slot-approved"]
        runpy.run_path(str(RUNNER), run_name="__main__")


if __name__ == "__main__":
    main()

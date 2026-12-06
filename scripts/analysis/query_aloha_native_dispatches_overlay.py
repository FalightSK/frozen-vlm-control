"""Load the frozen ALOHA Transformers overlay before the native query producer."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[2]
PRODUCER = ROOT / "scripts/analysis/query_aloha_native_dispatches.py"


def load_package(package_root: Path, name: str):
    package = package_root / name
    spec = importlib.util.spec_from_file_location(
        name, package / "__init__.py", submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load locked overlay package: {package}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    lock_path = args.lock.resolve()
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    overlay = lock["model_asset_provenance"]["transformers_overlay"]
    package_root = Path(overlay["source_root"]).resolve()
    deterministic = lock.get("deterministic_inference_protocol", {})
    if deterministic.get("function") != "scripts.evaluate.deterministic_inference":
        raise ValueError("runnable lock lacks the pinned deterministic-inference recipe")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = deterministic["cublas_workspace_config"]
    if not package_root.is_dir():
        raise FileNotFoundError(f"Locked Transformers overlay is missing: {package_root}")

    metadata_version = importlib.metadata.version
    hub = load_package(package_root, "huggingface_hub")

    def selected_version(name: str) -> str:
        if name.lower().replace("_", "-") == "huggingface-hub":
            return str(hub.__version__)
        return metadata_version(name)

    importlib.metadata.version = selected_version
    transformers = load_package(package_root, "transformers")
    import torch
    expected_versions = {
        "transformers": overlay["transformers_version"],
        "huggingface_hub": overlay["huggingface_hub_version"],
        "torch": overlay["torch_version"],
    }
    observed_versions = {"transformers": str(transformers.__version__),
                         "huggingface_hub": str(hub.__version__), "torch": str(torch.__version__)}
    if observed_versions != expected_versions:
        raise RuntimeError(f"Locked model runtime versions differ: expected={expected_versions}, observed={observed_versions}")
    for module_path, package_name in ((transformers.__file__, "transformers"), (hub.__file__, "huggingface_hub")):
        if not Path(module_path).resolve().is_relative_to((package_root / package_name).resolve()):
            raise RuntimeError(f"{package_name} did not load from the locked overlay root")

    os.environ["ACTION_OMNI_HF_OVERLAY_ROOT"] = package_root.as_posix()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(ROOT))

    # Imported only after Transformers and Hub have been loaded from the pinned overlay.
    import aloha_same_state_branches as branch
    branch.verify_code_pins(lock)
    if args.check_only:
        verified_assets = branch.verify_model_asset_provenance(lock)
        import query_aloha_native_dispatches  # noqa: F401
        print(json.dumps({"status": "overlay_check_passed", "versions": observed_versions,
                          "overlay_root": package_root.as_posix(), "verified_files": verified_assets,
                          "native_query_module_imported": True}, indent=2), flush=True)
        return

    if not args.approval or not args.output:
        parser.error("query launch needs --approval and --output; use --check-only for a CPU-only preflight")
    sys.argv = [str(PRODUCER), "--lock", str(lock_path), "--approval", str(args.approval.resolve()),
                "--output", str(args.output.resolve()), "--device", args.device]
    runpy.run_path(str(PRODUCER), run_name="__main__")


if __name__ == "__main__":
    main()

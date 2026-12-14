"""Check local prerequisites and prepare writable runtime directories.

Install dependencies explicitly from requirements.txt after selecting a matching
PyTorch/torchvision build. This helper never installs packages or runs inference.
"""

import importlib.util
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REQUIRED_MODULES = ("fastapi", "uvicorn", "multipart", "jinja2", "torch", "torchvision", "cv2")
MODEL_FILES = ("detection_best.pt", "maskrcnn_sperm_latest.pth", "HNT_best.pt")


def main() -> int:
    if sys.version_info < (3, 10) or sys.version_info >= (3, 12):
        print(f"Use Python 3.10 or 3.11 (found {sys.version.split()[0]}).")
        return 1

    missing_modules = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    missing_models = [name for name in MODEL_FILES if not (BASE_DIR / name).is_file()]
    for directory in ("uploads", "outputs"):
        (BASE_DIR / directory).mkdir(parents=True, exist_ok=True)

    if missing_modules:
        print("Missing Python modules: " + ", ".join(missing_modules))
    if missing_models:
        print("Missing model files: " + ", ".join(missing_models))
    if missing_modules or missing_models:
        print("See README.md for installation and model configuration.")
        return 1

    print("Prerequisite files and imports are present. Configure .env and start with:")
    print("  uvicorn fastapi_app:app --env-file .env --host 127.0.0.1 --port 5002")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

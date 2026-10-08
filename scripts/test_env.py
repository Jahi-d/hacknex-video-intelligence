from __future__ import annotations

import shutil
import subprocess
import sys

from src import config


def check_python() -> None:
    version = sys.version_info
    print(f"Python: {version.major}.{version.minor}.{version.micro}")

    if (version.major, version.minor) != (3, 11):
        print("WARNING: Project requires Python 3.11 exactly.")


def check_ffmpeg() -> None:
    ffmpeg = shutil.which(config.FFMPEG_BIN)

    if ffmpeg is None:
        print("FFmpeg: NOT FOUND")
        return

    result = subprocess.run(
        [ffmpeg, "-version"],
        capture_output=True,
        text=True,
        check=False,
    )

    first_line = result.stdout.splitlines()[0] if result.stdout else "unknown"
    print(f"FFmpeg: {first_line}")


def check_imports() -> None:
    modules = ["cv2", "ultralytics", "torch"]

    for module_name in modules:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"{module_name}: OK ({version})")
        except ImportError:
            print(f"{module_name}: NOT INSTALLED")


def check_device() -> None:
    print(f"Device: {config.get_device()}")
    print(f"YOLO device: {config.yolo_device()}")


def check_folders() -> None:
    config.ensure_dirs()

    folders = [
        config.CONFIGS_DIR,
        config.DATA_DIR,
        config.VIDEOS_DIR,
        config.ANNOTATIONS_DIR,
        config.GOLDEN_DIR,
        config.FRAMES_DIR,
        config.CLIPS_DIR,
        config.DOCS_DIR,
    ]

    missing = [str(path) for path in folders if not path.is_dir()]

    if missing:
        print("Missing folders:")
        for path in missing:
            print(f"  - {path}")
    else:
        print("Folders: OK")


def main() -> None:
    print("=== HNX26EPS05 Environment Check ===")
    check_python()
    check_ffmpeg()
    check_imports()
    check_device()
    check_folders()


if __name__ == "__main__":
    main()
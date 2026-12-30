"""Copy the offline tracker into a Windows build without loading Torch in the UI"""

import shutil
import sys
from pathlib import Path

from ml.classifier import HEAD, MODEL, REVISION, encoder_files, model_folder

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "dist/Attune/engine"


def copy_tree(folder, target, *skip):
    shutil.copytree(folder, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", *skip))


def main():
    # An isolated interpreter uses only the folders listed in its path file
    base = Path(sys.base_prefix)
    packages = Path(sys.prefix) / "Lib/site-packages"
    model = Path(model_folder(MODEL, REVISION))
    DEST.mkdir(parents=True)
    for name in (
        "python.exe",
        "LICENSE.txt",
        "python312.dll",
        "python3.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ):
        shutil.copy2(base / name, DEST)
    copy_tree(base / "DLLs", DEST / "DLLs")
    copy_tree(base / "Lib", DEST / "Lib", "site-packages", "test", "idlelib")
    dependencies = """certifi charset_normalizer colorama filelock fsspec huggingface_hub idna jinja2
    markupsafe mpmath networkx numpy packaging psutil regex requests safetensors sympy threadpoolctl
    tokenizers torch tqdm transformers typing_extensions urllib3 pywin32 win32 winrt yaml _yaml pyyaml
    functorch pythoncom""".split()
    for line in [name + "*" for name in dependencies]:
        for item in packages.glob(line):
            if item.is_dir():
                copy_tree(item, DEST / "packages" / item.name)
            else:
                shutil.copy2(item, DEST / "packages" / item.name)
    (DEST / "python312._pth").write_text(
        ".\nLib\nDLLs\npackages\npackages/win32\npackages/win32/lib\npackages/pywin32_system32\n"
    )
    for file in (DEST / "packages/pywin32_system32").glob("*.dll"):
        shutil.copy2(file, DEST)
    for file in ("attune.py", "review.py"):
        shutil.copy2(ROOT / file, DEST)
    copy_tree(ROOT / "tracking", DEST / "tracking")
    copy_tree(ROOT / "ml", DEST / "ml", "weights", "data", "datasets")
    for file in [
        HEAD,
        *encoder_files(HEAD),
        HEAD.parent / "pair-v10/LICENSE",
        ROOT / "ml/datasets/audit.csv",
    ]:
        target = DEST / file.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    copy_tree(model, DEST / "encoder")


if __name__ == "__main__":
    main()

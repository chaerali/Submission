"""Inspect or load one of the exported TensorFlow SavedModels."""

import argparse
import tempfile
import zipfile
from pathlib import Path


def inspect_saved_model(zip_path: Path) -> None:
    import tensorflow as tf

    with tempfile.TemporaryDirectory(prefix="face-model-") as tmp:
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(tmp)

        root = Path(tmp)
        model_dir = next((p for p in root.rglob("saved_model.pb") if p.is_file()), None)
        if model_dir is None:
            raise FileNotFoundError(f"No saved_model.pb found inside {zip_path}")

        model_dir = model_dir.parent
        model = tf.saved_model.load(str(model_dir))
        print(f"Loaded: {zip_path.name}")
        print("SavedModel signatures:", list(model.signatures.keys()) if hasattr(model, "signatures") else "[none]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load an exported face-model ZIP")
    parser.add_argument("archive", type=Path, help="Age, beard, ethnicity, or hair model ZIP")
    args = parser.parse_args()
    inspect_saved_model(args.archive)

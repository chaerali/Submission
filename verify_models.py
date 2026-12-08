"""Verify that all four exported TensorFlow model archives are present."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
archives = (
    "Age Model-20231214T191025Z-001.zip",
    "Beard Model-20231214T190606Z-001.zip",
    "Ethnicity Model-20231214T190603Z-001.zip",
    "Hair Model-20231214T190600Z-001.zip",
)

missing = []
for name in archives:
    path = ROOT / name
    if not path.is_file():
        missing.append(name)
        continue
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        valid = any(n.endswith("saved_model.pb") for n in names)
    print(("FOUND" if valid else "INVALID") + ": " + name)

if missing:
    raise SystemExit("Missing model archives: " + ", ".join(missing))

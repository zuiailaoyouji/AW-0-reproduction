"""Extract the pinned RoboTwin assets and update their local URDF paths."""
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def prepare():
    manifest = json.loads((ROOT / "outputs/downloaded_models.json").read_text())
    archives = Path(manifest["TianxingChen/RoboTwin2.0"]["path"])
    robotwin = ROOT / "RoboTwin"
    assets = robotwin / "assets"
    for name in ("embodiments", "objects"):
        marker = assets / f".{name}.reproduction-extracted"
        if marker.exists() and (assets / name).is_dir():
            continue
        with ZipFile(archives / f"{name}.zip") as archive:
            for member in archive.infolist():
                if not (assets / member.filename).resolve().is_relative_to(assets.resolve()):
                    raise ValueError(f"Invalid archive member {member.filename!r}")
            archive.extractall(assets)
        marker.touch()
    subprocess.run([sys.executable, "script/update_embodiment_config_path.py"], cwd=robotwin, check=True)


if __name__ == "__main__":
    prepare()

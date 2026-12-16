"""Replay the frozen planar study in a new directory without running a fit or a solver."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parents[1]
REL = STUDY.relative_to(REPO)
PLANAR = Path("testing/dgtd/planar_interface")
INPUT_SHA256 = "cfced8ddda2b31344e7b38a8dddb0971efa524674abaad9d6d01a41c62cccc7e"
BASELINE = "b23258cc93f90d2bffd5da55ccd3a3de8de20a4b"


def prepare(dest):
    archive = STUDY / "planar_inputs.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError(f"Unexpected checksum for {archive}")
    dest.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as data:
        data.extractall(dest)

    for folder, names in (
        (REL, [p.name for p in STUDY.glob("*.py") if p.name != "replay.py"]),
        (PLANAR, ["audit_modes.py", "bloch.py", "planar.py", "verify.py"]),
        (Path("gprMax/dgtd"), ["coupling.py", "reference.py"]),
    ):
        (dest / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(REPO / folder / name, dest / folder / name)

    # A research checkout can now contain the opt-in three-row solver.
    # Keep the original Whitney source in the replay and verify its hash
    # against the unmodified radiation-map manifest.
    source = Path("gprMax/dgtd/coupling.py")
    manifest = json.loads((STUDY / "independent/manifest.json").read_bytes())
    expected = {key.replace("\\", "/"): value for key, value in manifest["sources"].items()}
    if hashlib.sha256((dest / source).read_bytes()).hexdigest() != expected[source.as_posix()]:
        data = subprocess.check_output(["git", "show", f"{BASELINE}:{source.as_posix()}"], cwd=REPO)
        if hashlib.sha256(data).hexdigest() != expected[source.as_posix()]:
            raise ValueError("Unexpected frozen Whitney source")
        (dest / source).write_bytes(data)

    # The original hashes cover Windows JSON bytes. Git stores these files with LF.
    for name in ("fits.json", "joint.json"):
        text = (STUDY / name).read_text(encoding="utf-8")
        (dest / REL / name).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    folders = [REL / name for name in ("azimuth", "clocks", "holdout", "independent", "transfer")]
    folders.extend([Path("runs/dgtd_filter_math/modes"), Path("runs/dgtd_planar_interface/scattering")])
    for folder in folders:
        path = folder / "manifest.json"
        record = json.loads((REPO / path).read_bytes())
        # Only the source path separators change. Preserve all recorded checksums.
        record["sources"] = {key.replace("\\", "/"): h for key, h in record["sources"].items()}
        (dest / path).write_text(json.dumps(record, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for inputs, logs and reports")
    dest = parser.parse_args().output.resolve()
    prepare(dest)
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO),
        PYTHONOPTIMIZE="",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    stages = ("evaluate", "assess", "fresh", "direct", "energy", "figures", "transferability", "clock_rule", "clock_check")
    for name in stages:
        log = dest / f"{name}.log"
        command = [sys.executable, str(REL / f"{name}.py")]
        if name in ("transferability", "clock_check"):
            command.append("--report")
        print(f"Running {name} with log {log}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(command, cwd=dest, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    import pandas as pd

    fresh = pd.read_csv(dest / REL / "fresh_reflection.csv")
    oblique = fresh[(fresh.model == "smaller_diagonal") & (fresh.theta > 0)]
    clocks = pd.read_csv(dest / REL / "clocks/clock_rule.csv")
    corrected = clocks[clocks.model == "Clock rule"]
    for group, size in ((oblique, 96), (corrected, 192)):
        if len(group) != size or not group.gain_total_dB.gt(0).all():
            raise ValueError("The replay differs from the frozen planar results")
    median = oblique.gain_total_dB.median()
    if abs(median - 9.44) > 0.005:
        raise ValueError(f"Unexpected oblique median reduction of {median} dB")
    print(f"Oblique median reduction {median:.2f} dB across {len(oblique)} cases")
    print(f"Clock sweep improved all {len(corrected)} cases. Reports in {dest / REL}")


if __name__ == "__main__":
    main()

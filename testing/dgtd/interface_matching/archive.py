"""Index raw runs, preserve paired mesh inputs and verify a portable results folder."""

import argparse
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tarfile

import numpy as np

from .sweep import REPO, digest, write_json

SUPPLEMENTARY = {
    "cost-cpu": "interrupted timing, replaced",
    "cost-cpu-v2": "timing under load",
    "double-all": "verified partial results retained",
    "r5-plan": "verified refinement cases retained, remainder in r5-plan-rest",
    "cpu-screen": "verified baseline and six pairs retained, matched graded case repeated",
    "long-b": "verified graded baseline retained, matched case repeated",
    "pulse-y219-d3072-a": "interrupted before first sector completed, repeated in full",
    "pulse-y219-d3072-a2": "two verified sectors retained, three repeated in a3",
    "mesh-probe-scan": "initial scan interrupted, all cases repeated",
    "spheres-gpu": "interrupted replication, repeated on the same frozen meshes",
    "face-controls": "initial controls, asymmetric interior excluded",
    "flux-smoke": "preliminary Bloch check",
    "flux-pilot": "preliminary Yee flux check",
    "impulse-smoke": "CPU impulse control",
    "pulse-smoke-gpu": "GPU impulse control",
    "timing-smoke": "preliminary timing",
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=REPO).strip()


def check_code(root, batch, manifest):
    """Identify every recorded source, including scripts used before later controls."""
    expected = dict(manifest.get("sources", {}))
    if "source" in manifest:
        module = Path(manifest["argv"][0]).name
        if module in ("clock_probe.py", "mesh_probe.py"):
            # The pair check records the independent solver used by the workers.
            module = "bloch_check.py"
        if module == "sparse_pulse.py":
            # The wrapped driver has its own digest in addition to the sparse sources.
            module = "transient.py"
        expected[f"testing/dgtd/interface_matching/{module}"] = manifest["source"]
    snapshots = set()
    for name, checksum in expected.items():
        if digest(REPO / name) == checksum:
            continue
        for archive in sorted((root / "solver-freeze").glob("*.tar")):
            if archive.name == "final.tar":
                continue
            with tarfile.open(archive) as f:
                if name in f.getnames():
                    data = f.extractfile(name).read()
                    if hashlib.sha256(data).hexdigest() == checksum:
                        snapshots.add(archive.name)
                        break
        else:
            raise ValueError(f"Unknown source revision {batch} {name}")
    return " ".join(sorted(snapshots))


def pulse_retry(root, old, replacements):
    """Check every restarted sector and any saved norms, including split replacements."""
    missing = old["jobs"].keys() - old["completed"].keys()
    compared = 0
    for name in replacements:
        folder = root / name
        new = json.loads((folder / "manifest.json").read_text())
        if (
            new["failed"]
            or new["jobs"].keys() != missing
            or not new["completed"].keys() <= missing
            or any(new[k] != old[k] for k in ("source", "case", "depth", "n", "h", "steps"))
        ):
            raise ValueError(f"Incompatible impulse replacement {name}")
        for key, result in new["completed"].items():
            job = old["jobs"][key]
            if any(new["jobs"][key][k] != job[k] for k in ("m", "l", "phase", "projection_norm")):
                raise ValueError(f"Different impulse sector {name}/{key}")
            if "fine_step" in job:
                file = folder / (key + ".npy")
                if result["sha256"] != digest(file):
                    raise ValueError(f"Impulse file changed in {name}/{key}")
                x = np.load(file, allow_pickle=False)
                measured = np.linalg.norm(x[job["fine_step"] - 1])
                np.testing.assert_allclose(measured, job["norm"], rtol=1e-10, atol=1e-14)
                compared += 1
        missing -= new["completed"].keys()
    if missing or not replacements or new["status"] != "complete":
        raise ValueError(f"Unfinished impulse replacement {replacements}")
    return f"{', '.join(replacements)} reproduced {compared} recorded impulse norm(s)"


def retry_control(root, name, old):
    """Verify overlapping data or the exact complement when a server run stopped."""
    chain = ("pulse-y219-d3072-a", "pulse-y219-d3072-a2", "pulse-y219-d3072-a3")
    if name in chain[:-1]:
        return pulse_retry(root, old, chain[chain.index(name) + 1 :])
    replacement = {
        "double-all": "double-rest",
        "r5-plan": "r5-plan-rest",
        "cpu-screen": "cpu-screen-rest",
        "long-b": "long-b-rest",
        "spheres-gpu": "spheres-gpu-v2",
        "mesh-probe-scan": "mesh-probe-scan-v2",
        "cost-cpu": "cost-quiet",
    }.get(name)
    if replacement is None:
        return ""
    new = json.loads((root / replacement / "manifest.json").read_text())
    if new["status"] != "complete" or new["failed"]:
        raise ValueError(f"Unfinished replacement {replacement}")
    missing = old["jobs"].keys() - old["completed"].keys()
    if name in {"double-all", "r5-plan"}:
        if {k: old["jobs"][k] for k in missing} != new["jobs"]:
            raise ValueError(f"Incorrect restart design in {replacement}")
        return f"{replacement} supplied the {len(missing)} missing cases"
    if name in {"cpu-screen", "long-b"}:
        if new["jobs"].keys() != missing:
            raise ValueError("Incomplete cavity restart")
        for key in missing:
            first, second = [
                (root / group / key / "dgtd_subgrid_p2.csv").read_bytes().splitlines()
                for group in (name, replacement)
            ]
            if len(first) < 3 or first != second[: len(first)]:
                raise ArithmeticError(f"Energy records disagree after restart {key}")
        return f"{replacement} reproduced all saved energy samples"
    if new["jobs"].keys() != old["jobs"].keys():
        raise ValueError(f"Unexpected jobs in {replacement}")
    for key, before in old["completed"].items():
        after = new["completed"][key]
        if name == "spheres-gpu":
            for f in ("fields.npz", "incident.npy"):
                if before["sha256"][f] != after["sha256"][f]:
                    raise ArithmeticError(f"Different {f} after restart")
        else:
            checks = (
                ("steps", "warmup", "n", "mesh", "final_norm", "method")
                if name == "cost-cpu"
                else ("csv_sha256", "raw_sha256")
            )
            if any(before[k] != after[k] for k in checks):
                raise ArithmeticError(f"Changed results for {key} in {replacement}")
    return f"{replacement} reproduced {len(old['completed'])} completed runs"


def index(root, dest, interrupted, stopped=frozenset()):
    if interrupted & stopped:
        raise ValueError("A stopped batch cannot also be a verified restart")
    rows = []
    for path in sorted(root.glob("*/manifest.json")):
        d = json.loads(path.read_text())
        if "jobs" not in d:  # A derived report, not a batch of simulations.
            continue
        folder = path.parent
        name = folder.name
        done, planned = set(d["completed"]), set(d["jobs"])
        failed = set(d["failed"])
        if not done <= planned or (failed and name not in stopped):
            raise ValueError(f"Invalid or failed jobs in {name}")
        status = d["status"]
        note = SUPPLEMENTARY.get(name, "")
        if name in stopped:
            if status != "failed" or not failed or failed != planned - done:
                raise ValueError(f"Inconsistent stopped batch {name}")
            status = "stopped"
            note = "Stopped before completing " + ", ".join(sorted(failed))
        elif name in interrupted:
            if done == planned:
                raise ValueError(f"Unexpected complete checkpoint {name}")
            status = "interrupted"
        elif status != "complete" or planned != done:
            raise ValueError(f"Unfinished batch {name}")
        for job in done:
            info = d["completed"][job]
            if info.get("invalid", 0) or not all(info.get("valid", [True])):
                raise ValueError(f"Invalid power mask in {name}/{job}")
        module = "testing.dgtd.interface_matching." + Path(d["argv"][0]).stem
        command = shlex.join(["python", "-m", module, *d["argv"][1:]])
        rows.append(
            dict(
                batch=name,
                status=status,
                note=note,
                retry=retry_control(root, name, d) if name in interrupted else "",
                planned=len(planned),
                complete=len(done),
                failed=len(failed),
                earlier_sources=check_code(root, name, d),
                manifest_sha256=digest(path),
                gpu=d.get("device"),
                command=command.replace(str(root), "$OUT"),
                log=f"{name}.log" if (root / f"{name}.log").is_file() else "",
            )
        )
    if not (interrupted | stopped) <= {r["batch"] for r in rows}:
        raise ValueError("Unknown interrupted or stopped group")
    with (dest / "batches.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_records(root, index):
    """Cross-check the new index against hashes recorded at measurement time."""

    def verify(path, expected):
        name = path.relative_to(root).as_posix()
        if name not in index or index[name] != expected:
            raise ValueError(f"Raw file differs from batch manifest {name}")

    count = 0
    for file in sorted(root.glob("*/manifest.json")):
        record = json.loads(file.read_text())
        if "file_sha256" in record:
            verify(file.parent / "fields.npz", record["file_sha256"])
        for key, result in record.get("completed", {}).items():
            path = file.parent / key
            if "csv_sha256" in result:
                verify(path.with_suffix(".csv"), result["csv_sha256"])
                verify(path.with_suffix(".npz"), result["raw_sha256"])
            elif "valid" in result:
                for filename, checksum in result["sha256"].items():
                    verify(path / filename, checksum)
                if result != json.loads((path / "result.json").read_text()):
                    raise ValueError(f"Changed scattering summary {path}")
                if result["mesh_file"]:
                    mesh = Path(result["mesh_file"])
                    if mesh.is_relative_to(root):
                        verify(mesh, result["mesh_file_sha256"])
                    elif digest(mesh) != result["mesh_file_sha256"]:
                        raise ValueError(f"Changed external mesh {mesh}")
            elif "max_drift" in result:
                for suffix, checksum in result["sha256"].items():
                    verify(path / ("dgtd_subgrid_p2" + suffix), checksum)
                if "flux_sha256" in result:
                    verify(path / "yee_flux.csv", result["flux_sha256"])
                if "mixed_sha256" in result:
                    verify(path / "mixed_flux.csv", result["mixed_sha256"])
            elif "shape" in result:
                verify(path.with_suffix(".npy"), result["sha256"])
            elif "step_ms" in result:
                mesh = file.parent / f"mesh-{result['cells']}.npz"
                verify(mesh, result["mesh_file_sha256"])
                if result != json.loads((path / "timing.json").read_text()):
                    raise ValueError(f"Changed timing summary {path}")
            else:
                raise ValueError(f"Unrecognized measurement {path}")
            count += 1
    print(count, "completed measurements checked against original manifests")


def raw_index(root, dest):
    """Sign the raw evidence, without indexing caches, environments or test temporaries."""
    files = set(root.glob("*.log"))
    files.update(root.glob("*.exit"))
    for manifest in root.glob("*/manifest.json"):
        files.update(manifest.parent.rglob("*"))
    for folder in (
        "baseline-vacuum",
        "yee-cavity",
        "operators",
        "planar-freeze",
        "solver-freeze",
        "replay",
        "replay-after",
        "stock-cli",
        "local-probe",
        "projection-none",
        "projection-three-row",
        "wheel",
    ):
        files.update((root / folder).rglob("*"))
    for name in (
        "environment.txt",
        "requirements-final.txt",
        "pulse-a3-overlap.json",
        "solver-only.patch",
    ):
        if (root / name).is_file():
            files.add(root / name)
    index = {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(files)
        if path.is_file() and "__pycache__" not in path.parts
    }
    check_records(root, index)
    data = json.dumps(index, indent=1).encode()
    (dest / "raw_checksums.json.gz").write_bytes(gzip.compress(data, mtime=0))


def meshes(root, dest, groups):
    bank = dest / "meshes"
    bank.mkdir(exist_ok=True)
    for group in groups:
        files = sorted((root / group / "meshes").glob("*.npz"))
        files.extend((root / group).glob("mesh-*.npz"))
        if not files:
            raise ValueError(f"No frozen inputs found in {group}")
        for file in files:
            target = bank / file.name
            with np.load(file, allow_pickle=False) as mesh:
                for k in mesh.files:
                    if mesh[k].dtype.kind in "fc" and not np.isfinite(mesh[k]).all():
                        raise ArithmeticError(f"Nonfinite mesh values in {file}")
            if target.exists() and digest(file) != digest(target):
                raise ValueError(f"Ambiguous mesh name {target.name}")
            shutil.copyfile(file, target)


def source_files():
    paths = [
        *git(
            "diff",
            "--name-only",
            "HEAD",
            "--",
            "gprMax",
            "docs/source",
            "tests/dgtd",
            "tests/grid/test_grid_arrays.py",
            "testing/dgtd",
            "runs/dgtd_interface_matching",
            "DGTD_HANDOVER.md",
            ".gitignore",
        ).splitlines(),
        "gprMax/dgtd/matching.py",
        "gprMax/dgtd/yee_storage.py",
        "tests/dgtd/test_interface_matching.py",
        "testing/dgtd/interface_matching/README.md",
        "testing/dgtd/interface_matching/_chain.pyx",
        *[f.relative_to(REPO).as_posix() for f in Path(__file__).parent.glob("*.py")],
    ]
    return sorted(set(paths))


def verify(dest, check_sources=False, raw=None):
    meta = json.loads((dest / "checksums.json").read_text())
    groups = [(dest, "artifacts"), (REPO, "sources")]
    if raw is not None:
        groups.append((raw, "raw files"))
    for base, key in groups:
        if key == "raw files":
            meta[key] = json.loads(gzip.decompress((dest / "raw_checksums.json.gz").read_bytes()))
        if key == "sources" and not check_sources:
            continue
        for name, sha in meta[key].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unexpected index path {name}")
            if digest(base / name) != sha:
                raise ValueError(f"Checksum mismatch {name}")
        print(len(meta[key]), key, "verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, help="Read finished batches and generate the index")
    parser.add_argument("--interrupted", nargs="*", default=[])
    parser.add_argument(
        "--stopped", nargs="+", default=[], help="Index unfinished batches stopped by the operator"
    )
    parser.add_argument("--meshes", nargs="+", default=["boxes", "spheres", "cost-gpu"])
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument(
        "--check-raw", type=Path, help="Re-read the archived evidence in this folder"
    )
    args = parser.parse_args()
    dest = args.dest
    if args.root is not None:
        root = args.root.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        index(root, dest, set(args.interrupted), set(args.stopped))
        meshes(root, dest, args.meshes)
        sources = {name: digest(REPO / name) for name in source_files()}
        archive = root / "solver-freeze"
        archive.mkdir(exist_ok=True)
        with tarfile.open(archive / "final.tar", "w") as tar:
            for name in sources:
                tar.add(REPO / name, arcname=name)
        raw_index(root, dest)
        files = {
            path.relative_to(dest).as_posix(): digest(path)
            for path in sorted(dest.rglob("*"))
            if path.is_file() and path.name != "checksums.json"
        }
        packages = ["gprMax", "gmsh", "numpy", "scipy", "matplotlib", "pandas", "h5py", "pycuda"]
        write_json(
            dest / "checksums.json",
            dict(
                revision=git("rev-parse", "HEAD"),
                branch=git("branch", "--show-current"),
                raw_directory=root.name,
                python=platform.python_version(),
                system=platform.platform(),
                packages={name: version(name) for name in packages},
                sources=sources,
                snapshot_sha256=digest(archive / "final.tar"),
                earlier_snapshots={
                    path.name: digest(path)
                    for path in sorted(archive.glob("*.tar"))
                    if path.name != "final.tar"
                },
                artifacts=files,
            ),
        )
    verify(dest, args.check_sources, args.check_raw)


if __name__ == "__main__":
    main()

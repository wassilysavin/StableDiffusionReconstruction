"""Run one original loader in a temporary directory, then audit its saved arrays."""

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np

from stimuli import audit_stimuli

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SUBJECT = {"nsd": "subj01", "laion": "sub-01"}


# Keep the plan and the outcome separate so a failed run still has a record.
def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


# Resolve all inputs before changing the loader's working directory.
def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=SUBJECT)
    p.add_argument("--data", type=Path, help="nsd/ or laion_fmri_data/")
    p.add_argument("--control", type=Path, help="Independent subj01_ses01_streams.npz")
    p.add_argument("--features", type=Path, help="Per-image init_latent/ and c/ parent")
    p.add_argument("--cache-root", type=Path, help="NSD workspace with data/ and runs/cvpr2023/")
    p.add_argument("--out", type=Path, help="New directory for plan, commands and report")
    args = p.parse_args()
    if args.cache_root:
        if args.dataset != "nsd" or args.data or args.control or args.features:
            p.error("Use --cache-root alone with nsd")
        args.data = args.cache_root / "data/nsd"
        args.control = args.cache_root / "runs/cvpr2023/subj01_ses01_streams.npz"
    if not args.data or (args.dataset == "nsd" and not args.control):
        p.error("Provide --data and, for NSD, --control (or use nsd --cache-root)")
    if args.dataset == "laion" and args.control:
        p.error("LAION reads the control from session NIfTI files")
    for key, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, key, path.expanduser().resolve())
    return args


# Record the exact loader, audit sources and environment before inspecting session 01.
def plan(args, folder, loader):
    packages = {}
    for package in ("numpy", "scipy", "nibabel", "pandas", "h5py", "laion-fmri"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    files = [*HERE.glob("*.py"), *loader.glob("*.py")]
    if args.dataset == "nsd":
        files.extend((REPO / "codes/utils/nsd_access").glob("*.py"))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True) if shutil.which("git") else None
    inputs = {}
    if args.control and args.control.is_file():
        inputs["control"] = hashlib.sha256(args.control.read_bytes()).hexdigest()
    if args.cache_root:
        metadata = args.cache_root / "runs/cvpr2023/mac_features/subj01/metadata.json"
        if metadata.is_file():
            inputs["cache_metadata"] = hashlib.sha256(metadata.read_bytes()).hexdigest()
    return dict(input_hashes=inputs, id=folder.name, date=datetime.now(timezone.utc).isoformat(),
                kind="Exploratory loader regression check", subject=SUBJECT[args.dataset], session=1,
                goal="Verify the loader inputs to codes/utils/ridge.py, lines 65–73.",
                hypothesis="Ordered beta and feature rows match their assigned stimulus IDs.",
                rationale="Use one session to isolate preprocessing before fitting.",
                control="NSD design + independent ROI archive or LAION TSV/CSV + NIfTI volumes.",
                split="Individual non-shared training trials and averaged shared test images. Exclude LAION OOD.",
                metric="Matches / expected rows or matrices, overlapping IDs. Exact NSD, LAION beta rtol=1e-5 and atol=1e-6.",
                success="All required comparisons match and overlap is zero. Missing checks stay pending.",
                stop="One session, or first loader or input error.", model=None, seed=None,
                features="Existing features only. No SD inference or training.",
                revision=revision.stdout.strip() if revision and revision.returncode == 0 else None,
                sha256={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                environment=[platform.platform(), sys.version], packages=packages, inputs=vars(args),
                command=[sys.executable, *sys.argv], measurements=["checks.json", "commands.log"])


# Recover per-image vectors using the one-based 73KIDs stored in the NSD feature cache.
def unpack(cache, dest, unique):
    keys = np.load(cache / "stimulus_ids.npy")
    ready = np.load(cache / "ready.npy")
    meta = json.loads((cache / "metadata.json").read_text())
    digest = hashlib.sha256(keys.astype("<i4", copy=False).tobytes()).hexdigest()
    if meta["stimulus_ids_sha256"] != digest or "subj01" not in meta["subjects"]:
        raise ValueError("Cache metadata does not match the subject or stimulus IDs")
    if len(set(keys.tolist())) != len(keys) or ready.shape != keys.shape:
        raise ValueError("Invalid cache IDs or readiness flags")
    index = {int(k) - 1: i for i, k in enumerate(keys) if ready[i]}
    for key, target in (("z", "init_latent"), ("c", "c")):
        data = np.load(cache / (key + ".npy"), mmap_mode="r")
        if len(data) != len(keys):
            raise ValueError(f"{key} cache length differs from the ID index")
        (dest / target).mkdir(parents=True)
        for stim in unique:
            if int(stim) not in index:
                raise ValueError(f"No cached features for 73KID {stim + 1}")
            np.save(dest / target / f"{stim:06}.npy", data[index[int(stim)]].reshape(-1))


# Keep generated MRI and feature matrices out of the user's existing dataset.
def collect(args, root, source, log):
    nsd = args.dataset == "nsd"
    subject = SUBJECT[args.dataset]
    loader = root / source.name
    loader.mkdir()
    for path in source.glob("*.py"):
        shutil.copyfile(path, loader / path.name)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if nsd:
        (root / "nsd").symlink_to(args.data, target_is_directory=True)
        (root / "codes/utils").mkdir(parents=True)
        (root / "codes/utils/nsd_access").symlink_to(REPO / "codes/utils/nsd_access", target_is_directory=True)
        mri, feat = root / "mrifeat" / subject, root / "nsdfeat"
        audit = ["--mri", mri, "--control", args.control, "--features", feat]
        extra = []
    else:
        (loader / "laion_fmri_data").symlink_to(args.data, target_is_directory=True)
        derived = loader / "derived"
        mri, feat = derived / "mrifeat" / subject, derived / "feat"
        audit = ["--derived", derived]
        extra = ["--rois", "laionEVC", "laionventral"]

    # Capture the original command and stderr without mixing logs into the JSON result.
    def invoke(script, *argv, capture=False):
        cmd = [sys.executable, "-B", str(script), *map(str, argv)]
        print(json.dumps(cmd), file=log, flush=True)
        result = subprocess.run(cmd, cwd=loader, stdout=subprocess.PIPE if capture else log,
                                stderr=log, text=True)
        print(f"exit={result.returncode}", file=log, flush=True)
        if result.returncode and not (capture and result.returncode == 1 and result.stdout):
            result.check_returncode()
        return result.stdout

    invoke("make_subjmri.py", "--subject", subject, "--sessions", 1, *extra)
    unique = np.load(mri / f"{subject}_stims_ave.npy")
    issue = None
    if args.cache_root or args.features:
        try:
            if args.cache_root:
                unpack(args.cache_root / "runs/cvpr2023/mac_features/subj01", feat, unique)
            else:
                feat.mkdir(exist_ok=True, parents=True)
                for target in ("init_latent", "c"):
                    (feat / target).symlink_to((args.features / target).resolve(strict=True), target_is_directory=True)
            for target in ("init_latent", "c"):
                for mode in ("each", "ave"):
                    invoke("make_subjstim.py", "--subject", subject, "--featname", target, "--use_stim", mode)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            issue = str(exc)
    raw = invoke(HERE / (args.dataset + ".py"), "--data", args.data, *audit, capture=True)
    report = json.loads(raw)
    if report["checks"].get("order") and "order" not in report["errors"]:
        audit_stimuli(report, args.data, nsd, unique)
    if issue:
        report["errors"]["pairing"] = issue
    return report


# Save resource use, partial evidence and errors for each attempt, including failures.
def main():
    args = options()
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or HERE / "runs" / (args.dataset + "-" + now)
    out.mkdir(parents=True, exist_ok=False)
    print(out / "checks.json", flush=True)
    source = REPO / (args.dataset.upper() + "_dataloader_pipeline")
    record = plan(args, out, source)
    save(out / "plan.json", record)
    start = time.monotonic()
    report = {"kind": args.dataset + "-audit-v1", "subject": SUBJECT[args.dataset],
              "session": 1, "counts": {}, "checks": {}, "notes": {}, "errors": {}}
    try:
        with (out / "commands.log").open("w") as log, tempfile.TemporaryDirectory(dir=out) as folder:
            report = collect(args, Path(folder), source, log)
            report["temporary_bytes"] = sum(p.stat().st_size for p in Path(folder).rglob("*")
                                            if not p.is_symlink() and p.is_file())
    except Exception as exc:
        report["errors"]["run"] = str(exc) + " · See commands.log"
        print(report["errors"]["run"], file=sys.stderr)
    finally:
        report.update(id=record["id"], date=record["date"], revision=record["revision"],
                      feature_source="cache" if args.cache_root else ("files" if args.features else None),
                      elapsed_s=round(time.monotonic() - start, 3),
                      child_peak_rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      rss_unit="bytes" if sys.platform == "darwin" else "KiB",
                      limitation="Session 01 only. No raw image encoding or model evaluation.")
        required = {"order", "train", "test", "betas", "photos", "captions", "z", "c", "pairing"}
        if args.dataset == "laion":
            required.add("ood")
        checks = report["checks"]
        failed = (report["errors"] or report["counts"].get("overlap", 0) or
                  any(v["matched"] != v["total"] for v in checks.values()))
        report["outcome"] = "failed" if failed else ("partial" if required - checks.keys() else "matched")
        report["next"] = {"failed": "Inspect errors and commands.log.", "partial": "Supply missing inputs.",
                          "matched": "Check raw stimuli and repeat on more sessions."}[report["outcome"]]
        save(out / "checks.json", report)
        print(report["outcome"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

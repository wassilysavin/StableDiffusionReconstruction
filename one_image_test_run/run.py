# Decoding follows Takagi & Nishimoto, CVPR 2023, §3.3 and Fig. 2 (Decoding Analysis).
# Reconstruct the first held-out image from one NSD session.
import argparse
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import resource
import shlex
import subprocess
import sys
import tempfile
import time

import numpy as np

import dataset
from pipeline import check_images, REPO, SHAPES, checked, fit, prepare, read_predictions, sha256


SCRIPT_DIR = Path(__file__).resolve().parent
SPLIT_RULE = "Train on non-shared trials. Test on sharedix, averaged in first-seen order."


# Resolve paths to NSD files, cached features or saved predictions.
def arguments():
    parser = argparse.ArgumentParser(description=f"One reconstruction from {dataset.NAME}, session 01")
    dataset.configure(parser, REPO)
    parser.add_argument("--check", action="store_true", help="Validate inputs without fitting or sampling")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--out", type=Path, help="New run directory")
    parser.add_argument("--replay", type=Path, help="Reuse predictions from inputs.npz for 73KID 46003")
    args = parser.parse_args()
    if args.replay:
        args.replay = args.replay.expanduser().resolve()
    if args.cache_root:
        if args.data != REPO / dataset.DEFAULT_DATA or args.sd_dir:
            parser.error("--cache-root supplies its own data and cached features")
        args.cache_root = args.cache_root.expanduser().resolve()
        args.data = args.cache_root / "data/nsd"
        args.checkpoint = args.checkpoint or args.cache_root / "data/downloads/sd-v1-4.ckpt"
    if not args.checkpoint or not (args.replay or args.cache_root or args.sd_dir):
        parser.error("Provide --cache-root or a --checkpoint with --sd-dir or --replay")
    args.data = args.data.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if args.sd_dir:
        args.sd_dir = args.sd_dir.expanduser().resolve()
    return args


# Verify the SD 1.4 file hash and input paths to catch missing or mismatched weights.
def validate(args):
    if sha256(args.checkpoint) != dataset.CHECKPOINT_SHA256:
        raise ValueError("Expected the original sd-v1-4.ckpt")
    if args.replay:
        return
    dataset.check_mri(args.data)
    if args.sd_dir:
        for name in ("vae/config.json", "text_encoder/config.json", "tokenizer/vocab.json", "tokenizer/merges.txt"):
            (args.sd_dir / name).resolve(strict=True)
        for part in ("vae", "text_encoder"):
            if not any(p.suffix in (".safetensors", ".bin") for p in (args.sd_dir / part).iterdir()):
                raise FileNotFoundError(f"Missing weights for {part} in {args.sd_dir}")


# Inspect saved predictions or verify the session split and feature inputs without fitting.
def check(args):
    if args.replay:
        values = read_predictions(args.replay)
        return {"73KID": 46003, "sha256": sha256(args.replay), "shapes": {k: v.shape for k, v in values.items()}}
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        _, loader, _, _, _, rows = prepare(Path(folder), args, report)
        unique = rows[1]
        if args.cache_root:
            checked(dataset.empty_prompt(args.cache_root), SHAPES["unconditional"], "unconditional")
            (args.cache_root / "runs/cvpr2023/subj01_ses01_streams.npz").resolve(strict=True)
            images = dataset.from_cache(args.cache_root, unique)
        else:
            images = dataset.stimuli(loader, unique)
        report["checked_images"] = check_images(images, unique)
    return report


# Save the run plan or measurements as JSON so the inputs and outcome can be audited.
def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


# Record the commit, file hashes, package versions and arguments so the run can be repeated.
def plan(args, out, now):
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if args.replay:
        goal = "Regenerate 73KID 46003 from saved predictions."
        hypothesis = "Saved predictions are valid inputs for SD 1.4."
        control = "Check 73KID, shape and finiteness."
        metrics = ["valid PNG count"]
    else:
        goal = "Reconstruct one held-out image from session 01 using the original RidgeCV."
        hypothesis = "The loader preserves the pairing of beta rows and stimulus features."
        control = "Check row order and test separation. Compare features with the original make_subjstim."
        metrics = ["ID overlap", "finite predictions per target", "row Pearson r", "valid PNG count"]
    sources = [*sorted(SCRIPT_DIR.glob("*.py")), *sorted((REPO / dataset.LOADER).glob("*.py")),
               REPO / "codes/utils/ridge.py"]
    return dict(
        id=out.name, date=now.isoformat(), kind="exploratory integration test",
        goal=goal,
        hypothesis=hypothesis,
        rationale="A single session limits cost. Select the first test row before viewing outputs.",
        control=control,
        dataset=dataset.NAME, subject=dataset.SUBJECT, session=1, rois=dataset.ROIS,
        split="Saved row, no fitting" if args.replay else SPLIT_RULE,
        metrics=metrics,
        success="One nonconstant 512x512 RGB image after all input checks.",
        stop="First failed check or after one image.",
        files_sha256={str(path.relative_to(REPO)): sha256(path) for path in sources},
        commit=sha, model="CompVis SD 1.4", expected_sha256=dataset.CHECKPOINT_SHA256,
        seed=42, steps=50, strength=0.8, guidance=5.0, eta=0.0, c_block=4096,
        platform=platform.platform(), python=sys.version, cwd=str(Path.cwd()),
        packages={d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]},
        command=shlex.join([sys.executable, *sys.argv]), options=vars(args),
        measurements="measurements.json", subprocess_log="commands.log",
    )


# Render one PNG from predicted z and c and log resource use even on failure.
def execute(args):
    now = datetime.now(timezone.utc)
    out = args.out or SCRIPT_DIR / "runs" / now.strftime("%Y%m%dT%H%M%S.%fZ")
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    write_json(out / "plan.json", plan(args, out, now))
    start = time.monotonic()
    report = dict(commands=[], valid_images=0, expected_images=1,
                  limitation="One session and one image cannot establish F1.",
                  next_step="Verify row alignment and replication over further sessions.")
    try:
        import model

        validate(args)
        device = model.select_device(args.device)
        report["device"] = str(device)
        if args.replay:
            # Reuse z and c from inputs.npz to skip fitting the decoders.
            inputs = args.replay
            values = read_predictions(inputs)
            report["selected"] = {"73KID": 46003}
        else:
            with tempfile.TemporaryDirectory(dir=out) as folder:
                values = fit(Path(folder), args, device, out, report)
            inputs = out / "inputs.npz"
            np.savez(inputs, **values, test_id=report["selected"]["73KID"])
        report["inputs_sha256"] = sha256(inputs)
        # Seed and DDIM settings follow codes/diffusion_sd1/diffusion_decoding.py:65–68,122–127.
        # The authors generate five samples per image. This test generates one.
        image = model.generate(REPO, args.checkpoint, device, values, seed=42, steps=50, strength=0.8)
        if image.mode != "RGB" or image.size != (512, 512) or all(a == b for a, b in image.getextrema()):
            raise ValueError("Invalid generated image")
        path = out / "reconstruction.png"
        image.save(path)
        report.update(valid_images=1, png_sha256=sha256(path), conclusion="One-image path completed.")
    except BaseException as exc:
        report.update(error=repr(exc), conclusion="Incomplete run.", next_step="Inspect error and retry in a new directory.")
        raise
    finally:
        report["artifacts"] = sorted(p.name for p in out.iterdir() if p.is_file())
        report["seconds"] = round(time.monotonic() - start, 3)
        for key, who in (("process", resource.RUSAGE_SELF), ("children", resource.RUSAGE_CHILDREN)):
            usage = resource.getrusage(who)
            report[key] = dict(cpu_seconds=usage.ru_utime + usage.ru_stime, maxrss=usage.ru_maxrss,
                               rss_unit="bytes" if sys.platform == "darwin" else "KiB")
        write_json(out / "measurements.json", report)


# Read --check from the command line to choose validation or reconstruction.
def main():
    args = arguments()
    if args.check:
        validate(args)
        print(json.dumps(check(args), indent=2))
    else:
        execute(args)


if __name__ == "__main__":
    main()

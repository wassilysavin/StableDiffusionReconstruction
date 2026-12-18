"""Read-only checks on the two loaders' single-session NumPy outputs."""

import numpy as np


# Rebuild the four make_subjmri.py splits from independently ordered ROI rows.
def audit_betas(report, mri, subject, controls, ids, unique, test, heldout, approximate=False):
    results = {"train": [], "test": [], "betas": []}
    missing = []
    regions = controls.items() if isinstance(controls, dict) else controls
    for roi, x in regions:
        if x.ndim != 2 or x.shape[0] != len(ids) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError(f"{roi} · invalid reference β matrix {x.shape}")
        means = np.stack([x[ids == stim].mean(axis=0) for stim in unique])
        # ridge.py:65–73 consumes individual training trials and averaged test images.
        for suffix, expected, stage in (("tr", x[~test], "train"), ("te", x[test], None),
                                        ("ave_tr", means[~heldout], None),
                                        ("ave_te", means[heldout], "test")):
            path = mri / f"{subject}_{roi}_betas_{suffix}.npy"
            if not path.is_file():
                missing.append(path.name)
                continue
            actual = np.load(path, mmap_mode="r")
            ok = actual.shape == expected.shape and actual.dtype.kind in "iuf" and np.isfinite(actual).all()
            if ok:
                # LAION uses float32 reductions, which can differ slightly from mean().
                ok = (np.allclose(actual, expected, rtol=1e-5, atol=1e-6) if approximate
                      else np.array_equal(actual, expected))
            results["betas"].append(bool(ok))
            if stage:
                results[stage].append(bool(ok))
            if not ok:
                diff = "β values differ" if actual.shape == expected.shape else f"{actual.shape} instead of {expected.shape}"
                detail = f"{path.name} · {diff}"
                report["errors"].setdefault("betas", detail)
                if stage:
                    report["errors"].setdefault(stage, detail)
    for name, matches in results.items():
        total = 8 if name == "betas" else 2
        if len(matches) == total:
            report["checks"][name] = {"matched": sum(matches), "total": total}
        else:
            report["notes"][name] = f"Available matrices · {len(matches)}/{total}"
    if missing:
        report["notes"]["betas"] += f" · missing {missing[0]}"


# Compare the two feature matrices consumed by ridge.py with their source image files.
def audit_features(report, features, subject, ids, unique, test, heldout):
    if features is None or not features.is_dir():
        report["notes"]["pairing"] = "The init_latent, c and subjfeat folders are required."
        return
    matched = total = 0
    for key, target, width in (("z", "init_latent", 6400), ("c", "c", 59136)):
        folder = features / target
        if not folder.is_dir():
            report["notes"][key] = f"Missing folder · {target}"
            continue
        rows = {}
        for mode, part, indices in (("each", "tr", ids[~test]), ("ave", "te", unique[heldout])):
            path = features / "subjfeat" / f"{subject}_{mode}_{target}_{part}.npy"
            if not path.is_file():
                report["notes"].setdefault("pairing", f"Missing file · {path.name}")
                continue
            matrix = np.load(path, mmap_mode="r")
            total += len(indices)
            if matrix.shape != (len(indices), width):
                report["errors"]["pairing"] = f"{path.name} · unexpected shape {matrix.shape}"
                continue
            for index, stim in enumerate(indices):
                rows.setdefault(stim, []).append(matrix[index])
        passed = 0
        for stim in unique:
            path = folder / f"{stim:06}.npy"
            if not path.is_file():
                report["errors"].setdefault(key, f"Missing file · {target}/{path.name}")
                continue
            vector = np.load(path)
            if vector.shape != (width,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
                report["errors"].setdefault(key, f"Check {target}/{path.name}")
                continue
            passed += 1
            for row in rows.get(stim, []):
                if np.array_equal(row, vector):
                    matched += 1
                else:
                    report["errors"].setdefault("pairing", f"{target} · mismatch for ID {stim}")
        report["checks"][key] = {"matched": passed, "total": len(unique)}
    expected = 2 * (int((~test).sum()) + int(heldout.sum()))
    if total == expected:
        report["checks"]["pairing"] = {"matched": matched, "total": total}
    else:
        report["notes"].setdefault("pairing", f"Available rows · {total}/{expected}")

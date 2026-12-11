"""Repo-root paths (same layout the original codes/utils scripts use via ../../)."""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NSD = f"{REPO}/nsd/"
MRIFEAT = f"{REPO}/mrifeat"
NSDFEAT = f"{REPO}/nsdfeat"
DECODED = f"{REPO}/decoded"
EXPDESIGN = f"{NSD}/nsddata/experiments/nsd/nsd_expdesign.mat"

sys.path.append(f"{REPO}/codes/utils")  # nsd_access

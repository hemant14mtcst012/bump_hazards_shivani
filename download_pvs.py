import argparse
import csv
import hashlib
import os
import shutil
import sys

import kagglehub

HANDLE = "jefmenegazzo/pvs-passive-vehicular-sensors-datasets"
RIDES = [1, 4, 7]
FILES = ["dataset_gps.csv", "dataset_labels.csv", "dataset_mpu_left.csv", "dataset_mpu_right.csv",
         "dataset_settings_left.csv", "dataset_settings_right.csv"]
HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def folder_name(n):
    for name in (f"PVS {n}", f"PVS_{n}", f"PVS{n}", f"pvs {n}", f"pvs_{n}", f"pvs{n}"):
        try:
            kagglehub.dataset_download(HANDLE, path=f"{name}/{FILES[0]}")
            return name
        except Exception:
            continue
    raise RuntimeError(f"folder of ride {n} not found in {HANDLE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "raw"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for n in RIDES:
        folder = folder_name(n)
        dest = os.path.join(a.out, f"PVS_{n}")
        os.makedirs(dest, exist_ok=True)
        for fname in FILES:
            src = kagglehub.dataset_download(HANDLE, path=f"{folder}/{fname}")
            shutil.copy2(src, os.path.join(dest, fname))
            print("downloaded", f"PVS_{n}/{fname}", flush=True)
    shutil.copy2(os.path.join(HERE, "MANIFEST.csv"), os.path.join(a.out, "MANIFEST.csv"))
    bad = 0
    with open(os.path.join(HERE, "MANIFEST.csv")) as f:
        for r in csv.DictReader(f):
            p = os.path.join(a.out, r["path"])
            ok = os.path.isfile(p) and os.path.getsize(p) == int(r["bytes"]) and sha256(p) == r["sha256"]
            print("OK    " if ok else "DIFFER", r["path"])
            bad += not ok
    if bad:
        sys.exit(1)
    print("all", len(RIDES) * len(FILES), "files match MANIFEST.csv")


if __name__ == "__main__":
    main()

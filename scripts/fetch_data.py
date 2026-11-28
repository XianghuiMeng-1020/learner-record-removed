#!/usr/bin/env python3
"""Download or verify the three public datasets.

OULAD is downloaded automatically. XuetangX (KDD Cup 2015) and HarvardX require a
login or a guestbook form, so those two files must be obtained manually; this script
then unpacks them into place and checks every file against recorded SHA-256 values.

    python scripts/fetch_data.py            # download OULAD, unpack, verify everything
    python scripts/fetch_data.py --check    # verify only
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from lrr.paths import DATA, RAW_HX, RAW_KDD, RAW_OULAD  # noqa: E402

OULAD_URL = "https://ndownloader.figshare.com/files/8606371"
OULAD_ZIP_SHA256 = "90dda45037939953f979072fa70a809ebe07e90ec783c408762af7698a3825ec"

EXPECTED = {
    RAW_OULAD: {
        "assessments.csv": "8cc738fb88ad760571d6f2a23059bfee0ffcae3bcd830514c9cbd5c6d5a046f1",
        "courses.csv": "4f16eee7454b15e109b0a21a0e43be820e6846ed6f9301bb7feb5ab5ad737a75",
        "studentAssessment.csv": "fd5320786328d05af841ee7dd4b5871b9dada3b9fe9d6a3642b2f42635510a6e",
        "studentInfo.csv": "7e6f3e474a5eee00639d2a414a6c7e928745823c2d2c2563ca1780145f99b0d6",
        "studentRegistration.csv": "0d32676285372aaf2e7a80304e5b274b4fba24313e2ca4c04317225e1ec90170",
        "studentVle.csv": "52668253d876c5becbcb72185977152700cecab2942aca807fecc3dd54b937f0",
        "vle.csv": "d1b28303dea802ad87b4484e1196e878e06824850b9a4fe8aa34693439fe87e9",
    },
    RAW_KDD: {
        "date.csv": "1d9805e0ac7cbfa444fcf5970257108b68c0e54940793d84f92574414ac4f332",
        "enrollment_train.csv": "333ad96b2dfa0aa3662e99e37f8ea90d38bed32cb41174438076166cb3b2fd9f",
        "truth_train.csv": "9a048bdbcb02827bf28dc621577c2c8d9df400d5ddfc7e5de3796e03f39ff0d6",
        "train.zip": "1f35ed670ec401c96b8cf12239fee7822f6d6d503d548b15dba3d81197c987be",
    },
    RAW_HX: {
        "HXPC13_DI_v3_11-13-2019.tab": "1641ccfdb45a3227f27b079861267ece48e57de6d40e7f97e2efa9b7fbcf70e5",
    },
}
KDD_BUNDLE = "kddcup15.zip"
KDD_BUNDLE_SHA256 = "5e267fdc45fe90aefd1d20e04796e11279322629c157e20012af312746ca0d55"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_oulad() -> None:
    if all((RAW_OULAD / name).exists() for name in EXPECTED[RAW_OULAD]):
        return
    RAW_OULAD.mkdir(parents=True, exist_ok=True)
    archive = DATA / "anonymisedData.zip"
    print(f"downloading OULAD from {OULAD_URL}")
    urllib.request.urlretrieve(OULAD_URL, archive)
    if sha256(archive) != OULAD_ZIP_SHA256:
        raise SystemExit("OULAD archive checksum mismatch")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(RAW_OULAD)
    archive.unlink()


def unpack_kdd() -> None:
    if all((RAW_KDD / name).exists() for name in EXPECTED[RAW_KDD]):
        return
    bundle = DATA / KDD_BUNDLE
    if not bundle.exists():
        return
    if sha256(bundle) != KDD_BUNDLE_SHA256:
        raise SystemExit(f"{KDD_BUNDLE} checksum mismatch")
    RAW_KDD.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as outer:
        for name in ("date.csv", "train.zip"):
            with outer.open(f"kddcup15/{name}") as src, (RAW_KDD / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(RAW_KDD / "train.zip") as inner:
        for name in ("enrollment_train.csv", "truth_train.csv"):
            with inner.open(f"train/{name}") as src, (RAW_KDD / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def verify() -> bool:
    ok = True
    for folder, files in EXPECTED.items():
        for name, digest in files.items():
            path = folder / name
            if not path.exists():
                print(f"MISSING   {path.relative_to(DATA)}")
                ok = False
            elif sha256(path) != digest:
                print(f"MISMATCH  {path.relative_to(DATA)}")
                ok = False
            else:
                print(f"ok        {path.relative_to(DATA)}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify files only")
    args = parser.parse_args()
    if not args.check:
        fetch_oulad()
        unpack_kdd()
    if not verify():
        print(
            "\nSome files are missing or differ. XuetangX and HarvardX cannot be fetched automatically:\n"
            f"  * XuetangX: place {KDD_BUNDLE} (sha256 {KDD_BUNDLE_SHA256}) in {DATA} and rerun.\n"
            "  * HarvardX: download HXPC13_DI_v3_11-13-2019.tab from https://doi.org/10.7910/DVN/26147\n"
            f"    (Harvard Dataverse, guestbook form) into {RAW_HX}."
        )
        raise SystemExit(1)
    print("\nall data files verified")


if __name__ == "__main__":
    main()

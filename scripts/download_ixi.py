"""Télécharge et extrait les volumes IXI T1 et T2.

IXI dataset — https://brain-development.org/ixi-dataset/ (CC BY-SA 3.0).
Usage :
    python scripts/download_ixi.py --out data/raw
    python scripts/download_ixi.py --out data/raw --modalities T1 T2 --no-extract
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

BASE_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI"
FILES = {
    "T1": "IXI-T1.tar",
    "T2": "IXI-T2.tar",
    "PD": "IXI-PD.tar",
    "demographics": "IXI.xls",
}


def download(url: str, dest: Path) -> None:
    """Téléchargement avec reprise (HTTP Range) si le fichier est partiel."""
    existing = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={existing}-"} if existing else {})
    try:
        resp = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # déjà complet
            print(f"  déjà téléchargé : {dest.name}")
            return
        raise
    mode = "ab" if existing and resp.status == 206 else "wb"
    total = int(resp.headers.get("Content-Length", 0)) + (existing if mode == "ab" else 0)
    done = existing if mode == "ab" else 0
    with open(dest, mode) as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e9:.2f} / {total / 1e9:.2f} Go", end="", flush=True)
    print()


def extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".nii.gz")]
        for m in members:
            m.name = Path(m.name).name  # aplatit les chemins, évite toute traversée
        tar.extractall(out_dir, members=members, filter="data")
    print(f"  {len(members)} volumes extraits dans {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--modalities", nargs="+", default=["T1", "T2", "demographics"], choices=list(FILES))
    p.add_argument("--no-extract", action="store_true")
    args = p.parse_args()

    archives = args.out / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    for mod in args.modalities:
        fname = FILES[mod]
        dest = archives / fname
        print(f"[{mod}] {BASE_URL}/{fname}")
        download(f"{BASE_URL}/{fname}", dest)
        if not args.no_extract and fname.endswith(".tar"):
            extract(dest, args.out / mod)


if __name__ == "__main__":
    main()

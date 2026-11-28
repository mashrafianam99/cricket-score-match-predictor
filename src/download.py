"""Download the Cricsheet JSON zips listed in config and unzip them into data/raw/<competition>/."""
import sys
import zipfile

import requests

from config import CRICSHEET_BASE_URL, CRICSHEET_ZIPS, RAW_DIR


def download(competition: str, file_name: str) -> None:
    zip_path = RAW_DIR / file_name
    if not zip_path.exists():
        url = CRICSHEET_BASE_URL + file_name
        print(f"Downloading {url}")
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
    out_dir = RAW_DIR / competition
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    n_json = len(list(out_dir.glob("*.json")))
    print(f"{competition}: {n_json} match files in {out_dir}")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for competition, file_name in CRICSHEET_ZIPS.items():
        try:
            download(competition, file_name)
        except (requests.RequestException, zipfile.BadZipFile) as exc:
            print(f"FAILED {competition}: {exc}. Download {CRICSHEET_BASE_URL}{file_name} "
                  f"manually into {RAW_DIR}.")
            failed.append(competition)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

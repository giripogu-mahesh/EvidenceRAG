"""Fetch the two public evaluation papers, without replacing any existing PDFs."""
from hashlib import sha256
from time import sleep

import httpx

from src.config import Settings

PAPERS = {
    "1706.03762": "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697",
    "2106.09685": "e9a0d3128767db616085dc0f4e6e455e672e89af823e8ed1282793682787395a",
}


def main():
    folder = Settings().pdf_dir
    folder.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for i, (paper, digest) in enumerate(PAPERS.items()):
            path = folder / f"{paper}.pdf"
            if path.exists():
                print("Keeping", path)
                continue
            if i:
                sleep(3)
            url = f"https://arxiv.org/pdf/{paper}"
            response = client.get(url)
            response.raise_for_status()
            if sha256(response.content).hexdigest() != digest:
                raise SystemExit(f"Different PDF at {url}. Review this version manually before ingestion.")
            with path.open("xb") as target:
                target.write(response.content)
            print("Saved", path)


if __name__ == "__main__":
    main()

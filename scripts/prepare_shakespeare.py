"""Download TinyShakespeare (~1 MB, all of Shakespeare's plays concatenated).

Run:  uv run scripts/prepare_shakespeare.py
"""

import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path(__file__).resolve().parent.parent / "data" / "shakespeare" / "input.txt"


def main() -> None:
    if OUT.exists():
        print(f"Already downloaded: {OUT}")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, OUT)

    text = OUT.read_text(encoding="utf-8")
    print(f"{len(text):,} characters, {len(set(text))} unique")
    print("--- first 300 characters ---")
    print(text[:300])


if __name__ == "__main__":
    main()

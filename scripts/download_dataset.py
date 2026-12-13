"""Retrieve the pinned upstream CSV without distributing it through Git."""

import hashlib
import shutil
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/acid-design-lab/DESignSolvents/"
    "0fe2e1161d7aef5e2b4a1718be004c61a0843549/DENSITY/density_df_ML.csv"
)
MD5 = "0a0c0f057138c682448455595052d7aa"
RAW = Path("data/raw/density.csv")


def verify(path: Path) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "md5").hexdigest()
    if actual != MD5:
        raise ValueError(
            f"CSV checksum mismatch. Expected {MD5}, received {actual}. "
            "Check the source or move the invalid file aside."
        )


def download(target: Path = RAW) -> None:
    if target.exists():
        verify(target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp) / "download.part"
            with urlopen(URL, timeout=60) as response, part.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            verify(part)
            part.replace(target)
    print(f"Verified {target} MD5 {MD5}")


if __name__ == "__main__":
    try:
        download()
    except (OSError, ValueError, HTTPException) as exc:
        raise SystemExit(f"Dataset retrieval failed: {exc}") from exc

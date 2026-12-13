"""Exercise recovery safeguards without network access or real training."""

import hashlib
import importlib
import io
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def recovery(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("download_dataset")


def test_download_and_reuse(recovery, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = b"sample"
    target = tmp_path / "raw" / "data.csv"
    monkeypatch.setattr(recovery, "MD5", hashlib.md5(data).hexdigest())
    monkeypatch.setattr(recovery, "urlopen", lambda *a, **kw: io.BytesIO(data))
    recovery.download(target)
    monkeypatch.setattr(
        recovery, "urlopen", lambda *a, **kw: pytest.fail("unexpected network")
    )
    recovery.download(target)
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        recovery.download(target)
    assert target.read_bytes() == b"corrupt"


def test_partial_download(recovery, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(recovery, "urlopen", lambda *a, **kw: io.BytesIO(b"partial"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        recovery.download(tmp_path / "data.csv")
    assert not list(tmp_path.iterdir())


def test_wrong_checkpoint(recovery, tmp_path: Path):
    champion = importlib.import_module("prepare_champion")
    path = tmp_path / "candidate.pt"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Different checkpoint"):
        champion.validate(path, False)

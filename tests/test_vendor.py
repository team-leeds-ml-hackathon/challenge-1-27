"""The vendored scoring client must stay an exact copy of the organisers' file."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_vendored_scoring_client_is_identical_to_supplied_copy():
    supplied = REPO_ROOT / "supplied_materials" / "scoring_client.py"
    vendored = REPO_ROOT / "src" / "trustfill" / "_vendor" / "scoring_client.py"
    # Ignore line endings: Git on Windows may check files out with CRLF.
    def content(path):
        return path.read_bytes().replace(b"\r\n", b"\n")

    assert content(vendored) == content(supplied)

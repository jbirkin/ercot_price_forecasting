"""Download the live-data branch from GitHub, for hosts with no local checkout of it."""

from __future__ import annotations

import io
import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path

BRANCH = "live-data"


def build_request(repo: str, token: str | None) -> urllib.request.Request:
    """The request for the branch archive, authenticated if a token is given."""
    if token:
        url = f"https://api.github.com/repos/{repo}/tarball/{BRANCH}"
        return urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{BRANCH}"
    return urllib.request.Request(url)


def download(request: urllib.request.Request, timeout: int = 30) -> bytes:
    """Fetch the archive and return its raw bytes."""
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def unpack(archive: bytes, dest: Path) -> Path:
    """Unpack the archive's files into 'dset', dropping Github's top-level folder."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            _, _, inner = member.name.partition("/")
            if member.isfile() and inner:
                member.name = inner
                tar.extract(member, dest, filter="data")
    return dest


def fetch_live_data() -> Path | None:
    """Download and unpack the live-data branch if LIVE_DATA_REPO is set.

    Returns the folder holding the files. Returns None when the variable is not set,
    which is the normal case on a laptop with a local live_data/ checkout, or when the
    download fails. A failure must not stop the dashboard from starting: the Backtest
    tab does not need this data.
    """
    repo = os.environ.get("LIVE_DATA_REPO")
    if not repo:
        return None
    try:
        archive = download(build_request(repo, os.environ.get("GITHUB_TOKEN")))
        return unpack(archive, Path(tempfile.mkdtemp(prefix="live-data-")))
    except Exception as exc:
        print(f"live data download failed: {type(exc).__name__}: {exc}")

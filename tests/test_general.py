# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.general import url2file


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://url.com/file.txt?auth", "file.txt"),
        ("https://url.com/dir/yolov5s.pt", "yolov5s.pt"),
        ("https://url.com/file.txt?token=a/b/c", "file.txt"),
        ("https://url.com/file%2Fname.pt?x=1", "name.pt"),
    ],
)
def test_url2file(url, expected):
    """Url2file must return the path's filename, ignoring any '/' inside the query string."""
    assert url2file(url) == expected


@pytest.mark.skipif(sys.platform == "win32", reason="Path() converts URL slashes to backslashes on Windows")
def test_attempt_download_signed_url_name(tmp_path, monkeypatch):
    """attempt_download must save signed URLs under url2file(url), passing the full URL to safe_download."""
    from utils import downloads

    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(downloads, "safe_download", lambda file, url, **kwargs: calls.append((file, url)))
    url = "https://url.com/yolov5s.pt?token=a/b/c"
    assert downloads.attempt_download(url) == "yolov5s.pt"
    assert calls == [("yolov5s.pt", url)]

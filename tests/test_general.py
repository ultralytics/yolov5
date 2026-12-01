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

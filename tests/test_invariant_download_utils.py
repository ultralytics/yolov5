# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "yolov5_downloads", Path(__file__).resolve().parents[1] / "utils" / "downloads.py"
)
downloads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloads)


@pytest.mark.parametrize(
    "value",
    [
        "http://[::1",
        "https://[2001:db8::1",
        "http://[::1]x",
    ],
)
def test_is_url_rejects_malformed_ipv6_without_raising(value):
    assert downloads.is_url(value, check=False) is False

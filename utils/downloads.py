# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Download utils."""

import logging
import subprocess
import urllib
from http.client import HTTPException
from pathlib import Path

import requests
import torch


def is_url(url, check=True):
    """Returns whether a string is a URL, optionally checking it exists online; urlparse ValueErrors propagate."""
    try:
        url = str(url)
        result = urllib.parse.urlparse(url)
        assert all([result.scheme, result.netloc])  # check if is url
        return (urllib.request.urlopen(url).getcode() == 200) if check else True  # check if exists online
    except (AssertionError, urllib.error.URLError):  # URLError covers HTTPError and offline/DNS failures
        return False


def gsutil_getsize(url=""):
    """Returns the size in bytes of a file at a Google Cloud Storage URL using `gsutil du`.

    Returns 0 if the command fails or output is empty.
    """
    output = subprocess.check_output(["gsutil", "du", url], encoding="utf-8")
    return int(output.split()[0]) if output else 0


def curl_download(url, filename, *, silent: bool = False) -> bool:
    """Download a file from a url to a filename using curl."""
    silent_option = "sS" if silent else ""  # silent
    proc = subprocess.run(
        [
            "curl",
            "-#",
            f"-{silent_option}fL",  # -f fails on HTTP errors instead of saving the error page as the file
            url,
            "--output",
            filename,
            "--retry",
            "9",
            "-C",
            "-",
        ],
        check=False,
    )
    return proc.returncode == 0


def safe_download(file, url, url2=None, min_bytes=1e0, error_msg=""):
    """Downloads a file from a URL (or alternate URL) to a specified path if file is at least the minimum size.

    Removes incomplete downloads.
    """
    from utils.general import LOGGER

    file = Path(file)
    size_error = f"Downloaded file '{file}' does not exist or size is < min_bytes={min_bytes}"
    try:  # url1
        LOGGER.info(f"Downloading {url} to {file}...")
        torch.hub.download_url_to_file(url, str(file), progress=LOGGER.level <= logging.INFO)
        if file.stat().st_size < min_bytes:
            raise OSError(size_error)
    except (OSError, HTTPException, ValueError, RuntimeError) as e:  # url2
        file.unlink(missing_ok=True)  # remove partial downloads
        LOGGER.warning(f"{e}\nRe-attempting {url2 or url} to {file}...")
        # curl download, retry and resume on fail
        curl_download(url2 or url, file)
    finally:
        if not file.exists() or file.stat().st_size < min_bytes:  # check
            file.unlink(missing_ok=True)  # remove partial downloads
            LOGGER.error(f"{size_error}\n{error_msg}")
        LOGGER.info("")


def attempt_download(file, repo="ultralytics/yolov5", release="v7.0"):
    """Download a file from GitHub release assets or via direct URL if not found locally."""
    from utils.general import LOGGER, url2file

    file = Path(str(file).strip().replace("'", ""))
    if not file.exists():
        # URL specified
        name = Path(urllib.parse.unquote(str(file))).name  # decode '%2F' to '/' etc.
        if str(file).startswith(("http:/", "https:/")):  # download
            url = str(file).replace(":/", "://")  # Pathlib turns :// -> :/
            file = url2file(url)  # parse authentication https://url.com/file.txt?auth...
            if Path(file).is_file():
                LOGGER.info(f"Found {url} locally at {file}")  # file already exists
            else:
                safe_download(file=file, url=url, min_bytes=1e5)
            return file

        # GitHub assets
        assets = [f"yolov5{size}{suffix}.pt" for size in "nsmlx" for suffix in ("", "6", "-cls", "-seg")]  # default
        versions = ("latest",) if release == "latest" else (f"tags/{release}", "latest")
        for version in versions:
            try:
                response = requests.get(f"https://api.github.com/repos/{repo}/releases/{version}", timeout=10).json()
                tag, assets = response["tag_name"], [x["name"] for x in response["assets"]]
                break
            except (requests.RequestException, ValueError, KeyError, TypeError) as e:
                LOGGER.debug(f"Could not read {repo} release {version}: {e}")
        else:
            try:
                tags = subprocess.check_output(["git", "tag"], stderr=subprocess.DEVNULL, encoding="utf-8").split()
                tag = tags[-1] if tags else release
            except (OSError, subprocess.CalledProcessError, UnicodeError):
                tag = release

        if name in assets:
            file.parent.mkdir(parents=True, exist_ok=True)  # make parent dir (if required)
            safe_download(
                file,
                url=f"https://github.com/{repo}/releases/download/{tag}/{name}",
                min_bytes=1e5,
                error_msg=f"{file} missing, try downloading from https://github.com/{repo}/releases/{tag}",
            )

    return str(file)

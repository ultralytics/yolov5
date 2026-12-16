# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize(
    "malicious_path",
    [
        "/tmp/model; touch /tmp/pwned",
        "/tmp/model$(touch /tmp/pwned)",
        "/tmp/model`touch /tmp/pwned`",
        "valid_model.pt",
    ],
)
def test_shell_injection_via_model_path(malicious_path):
    """Invariant: Shell metacharacters in model paths must never execute arbitrary commands."""
    pwned_marker = "/tmp/pwned"
    if os.path.exists(pwned_marker):
        os.remove(pwned_marker)

    subprocess.run(
        [sys.executable, "export.py", "--weights", malicious_path, "--include", "onnx"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert not os.path.exists(pwned_marker), (
        f"Shell injection succeeded with payload: {malicious_path!r}. Arbitrary command execution detected!"
    )


@pytest.mark.parametrize("compiler_present", [True, False])
def test_export_edgetpu_no_shell_true(compiler_present):
    """Check that the compiler and optional installer run without a shell."""
    import export

    with patch.object(export.platform, "system", return_value="Linux"), patch.object(export.subprocess, "run") as run:
        run.return_value.returncode = 0 if compiler_present else 1
        run.return_value.stdout = b"2.1.0"
        output, _ = export.export_edgetpu(Path("model.pt"))

    assert output == "model-int8_edgetpu.tflite"
    command = run.call_args.args[0]
    assert command[0] == "edgetpu_compiler" and command[-1] == "model-int8.tflite"
    assert any("apt-get" in call.args[0] for call in run.call_args_list) == (not compiler_present)
    assert all(not call.kwargs.get("shell") for call in run.call_args_list)

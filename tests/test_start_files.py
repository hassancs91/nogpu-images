"""The two start files: they work from any window, PowerShell 7 included."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(os.name != "nt", reason="the start files are for Windows")
@pytest.mark.parametrize("name", ["setup-and-run.cmd", "benchmark.cmd"])
def test_settings_of_another_window_do_not_reach_the_setup(name, tmp_path):
    # PowerShell 7 leaves its module path to the programs it starts. With that path the
    # PowerShell of Windows does not find Get-FileHash, and the setup stopped there.
    lines = (ROOT / name).read_text(encoding="ascii").splitlines()
    setup = next(i for i, line in enumerate(lines) if line.startswith("powershell "))
    names = ["PSModulePath", "PYTHONPATH", "PYTHONHOME"]
    probe = tmp_path / "probe.cmd"
    show = [f"if defined {one} echo LEFT {one}" for one in names]
    probe.write_text("\r\n".join([*lines[:setup], *show, "echo END"]), encoding="ascii")

    env = {**os.environ, **{one: r"C:\another\window" for one in names}}
    done = subprocess.run(
        ["cmd", "/d", "/c", str(probe)], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.stdout.split() == ["END"]
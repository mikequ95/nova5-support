# SPDX-License-Identifier: MulanPSL-2.0
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from zipfile import ZipFile

import pytest
import uv_build

import handeye


@pytest.mark.parametrize("command,option", [
    ("nova5-calibrate", "tcp-target"),
    ("nova5-checkerboard", "--square-mm"),
])
def test_installed_command_help(tmp_path, command, option):
    executable = Path(sysconfig.get_path("scripts")) / command
    result = subprocess.run([executable, "--help"], cwd=tmp_path, capture_output=True,
                            text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert option in result.stdout


@pytest.mark.parametrize("command,module,extra", [
    ("nova5-calibrate", "cli", "calibration"),
    ("nova5-checkerboard", "board", "report"),
])
@pytest.mark.parametrize("entry", ["script", "module"])
def test_cli_without_optional_dependencies(tmp_path, command, module, extra, entry):
    # Expose only the package under test, even when pytest has all extras.
    (tmp_path / "handeye").symlink_to(Path(handeye.__file__).parent, target_is_directory=True)
    cmd = [sys.executable, "-ESB"]
    if entry == "script":
        cmd.append(shutil.copy2(Path(sysconfig.get_path("scripts")) / command, tmp_path))
    else:
        cmd.extend(["-m", f"handeye.{module}"])
    help_text = subprocess.run(cmd + ["--help"], cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert help_text.returncode == 0, help_text.stderr
    assert "usage:" in help_text.stdout
    args = ["doctor"] if module == "cli" else []
    error = subprocess.run(cmd + args, cwd=tmp_path, capture_output=True, text=True, timeout=15)
    assert error.returncode == 2
    assert f"nova5-support[{extra}]" in error.stderr
    assert "Traceback" not in error.stderr
    assert not (tmp_path / "boards").exists()


def test_distributions_exclude_stale_build_and_private_files(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name in ("pyproject.toml", "README.md", "LICENSE", "config.example.json"):
        shutil.copy2(root / name, tmp_path / name)
    for package in ("handeye", "pgi_hand"):
        shutil.copytree(root / "src" / package, tmp_path / "src" / package)
    tests = list((root / "tests").glob("test_*.py"))
    (tmp_path / "tests").mkdir()
    for test in tests:
        shutil.copy2(test, tmp_path / "tests")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", sysconfig.get_path("scripts"), prepend=os.pathsep)
    for name in ("build/lib/handeye/obsolete.py", "config.json", "src/handeye/calibrations/private.json"):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    dist = tmp_path / "dist"
    dist.mkdir()
    with ZipFile(dist / uv_build.build_wheel(str(dist))) as wheel:
        modules = {str(file.relative_to("src")) for file in Path("src").glob("*/*.py")}
        files = {entry.filename for entry in wheel.infolist() if not entry.is_dir()}
        assert {file for file in files if ".dist-info/" not in file} == modules
        for file in modules:
            assert wheel.read(file) == (Path("src") / file).read_bytes()
        license_file, = [file for file in wheel.namelist() if file.endswith("/licenses/LICENSE")]
        assert wheel.read(license_file) == Path("LICENSE").read_bytes()
    with tarfile.open(dist / uv_build.build_sdist(str(dist))) as source:
        files = {file.name.partition("/")[2]: file for file in source if file.isfile()}
        for test in tests:
            path = f"tests/{test.name}"
            assert path in files
            assert source.extractfile(files[path]).read() == test.read_bytes()
        names = {Path(path).name for path in files}
        assert {"LICENSE", "config.example.json", "pyproject.toml"} <= names
        assert not {"obsolete.py", "config.json", "private.json"} & names

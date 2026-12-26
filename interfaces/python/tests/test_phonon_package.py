"""Regression tests for release contents, import isolation and build inputs."""
import ast
import importlib.util
import json
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.tags import Tag

import pysuperlinear
from pysuperlinear import phonons

SUPPORT = Path(__file__).resolve().parents[1] / "build_support"
SPEC = importlib.util.spec_from_file_location("_stage_private_engines", SUPPORT / "prepare.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def test_dist_and_licensed_inputs():
    package = metadata.distribution("pysuperlinear")
    assert package.version == pysuperlinear.__version__
    engines = phonons.backend_versions()
    assert set(engines) == {"phonopy", "phono3py", "spglib", "symfc"}
    assert not set(engines).intersection(Requirement(req).name.lower() for req in package.requires)
    root = Path(pysuperlinear.__file__).parent / "_phonon_vendor"
    inputs = json.loads((root / "BUILD.json").read_text())["archive_inputs"]
    assert engines == prepare.VERSIONS
    for name, version in engines.items():
        info = inputs[name]
        assert info["version"] == version
        assert info["sha256"] == prepare.LOCK[name]["artifacts"][info["filename"]][1]
        assert any(f.stat().st_size for f in (root / "LICENSES" / name).iterdir())


def test_bundler_rewrites_imports_only():
    code = b"""# phonopy is a release string
import spglib
import phonopy._phonopy as native
from phono3py.other.isotope import (
    get_mass_variances,
)
from .phonopy import local
name = 'phonopy/phonopy.yaml'
"""
    updated = prepare.rewrite(code, "example.py")
    assert b"from pysuperlinear._phonon_vendor import spglib" in updated
    assert b"import pysuperlinear._phonon_vendor.phonopy._phonopy as native" in updated
    assert b"from pysuperlinear._phonon_vendor.phono3py.other.isotope import (" in updated
    assert b"from .phonopy import local" in updated
    assert b"# phonopy is a release string" in updated
    assert ast.parse(updated).body[-1].value.value == "phonopy/phonopy.yaml"
    assert prepare.rewrite(updated, "example.py") == updated
    with pytest.raises(ValueError, match="mixed import"):
        prepare.rewrite(b"import spglib, os", "unsupported.py")


def test_unavailable_wheels_select_sources():
    tags = {Tag("cp313", "cp313", "manylinux_2_17_x86_64")}
    for name in ("phonopy", "phono3py"):
        assert prepare.select(name, tags, False).endswith(".whl")
        assert prepare.select(name, tags, True).endswith(".tar.gz")
        assert prepare.select(name, set(), False).endswith(".tar.gz")


def test_offline_missing_or_wrong_file_is_rejected(tmp_path):
    name = "spglib"
    archive = prepare.select(name, set(), True)
    with pytest.raises(FileNotFoundError, match="pinned input"):
        prepare.read_archive(tmp_path, name, archive, True)
    (tmp_path / archive).write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.read_archive(tmp_path, name, archive, True)
    with pytest.raises(ValueError, match="archive path"):
        prepare.safe_path(tmp_path, "../bad.py")
    with pytest.raises(ValueError, match="archive path"):
        prepare.safe_path(tmp_path, "/absolute")

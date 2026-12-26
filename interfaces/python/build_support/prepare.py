"""Stage pinned, private phonon engines for a wheel without importing the engines.

The build reads a local archive directory when one is supplied. Otherwise it
fetches only the artifacts selected in phonons.lock.json into the build tree.
No runtime downloads, import hooks, upstream CLI entry points, or pip installs.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "phonons.lock.json").read_text(encoding="utf-8"))
VERSIONS = {name: spec["version"] for name, spec in LOCK.items()}
PRIVATE = "pysuperlinear._phonon_vendor"
SPGLIB_COMMIT = "12355c77fb7c505a55f52cae36341d73b781a065"


def select(name, tags, from_source):
    artifacts = LOCK[name]["artifacts"]
    for filename in artifacts:
        if filename.endswith(".whl") and (not from_source or name == "symfc"):
            if tags.intersection(parse_wheel_filename(filename)[-1]):
                return filename
    return next(f for f in artifacts if f.endswith(".tar.gz"))


def read_archive(folder, name, filename, offline):
    url, expected = LOCK[name]["artifacts"][filename]
    path = folder / filename
    if path.is_file():
        data = path.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(f"Missing pinned input {path}. See the offline build instructions.")
        if not url.startswith("https://files.pythonhosted.org/") or not url.endswith("/" + filename):
            raise ValueError(f"Unexpected archive URL for {filename}")
        print(f"Downloading pinned input {filename}", flush=True)
        with urlopen(url, timeout=90) as stream:
            data = stream.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Remove the bad input before rebuilding.")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    return data


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def safe_path(root, member):
    rel = PurePosixPath(member)
    if (not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in member
            or ":" in member or not (root / rel).resolve().is_relative_to(root.resolve())):
        raise ValueError(f"Invalid archive path {member!r}")
    return root / rel


def rewrite(data, filename):
    """Only change the import statements, leaving e.g. YAML keys and files untouched."""
    lines = data.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node in ast.walk(ast.parse(data, filename)):
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in VERSIONS:
                continue
            start = offsets[node.lineno - 1] + node.col_offset
            match = re.match(rb"from\s+", data[start:])
            if match is None:
                raise ValueError(f"unexpected import: {filename}:{node.lineno}")
            pos = start + match.end()
            edits.append((pos, pos, (PRIVATE + ".").encode()))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in VERSIONS:
                    continue
                if len(node.names) != 1:
                    raise ValueError(f"mixed import: {filename}:{node.lineno}")
                start = offsets[node.lineno - 1] + node.col_offset
                end = offsets[node.end_lineno - 1] + node.end_col_offset
                if alias.asname:
                    new = f"import {PRIVATE}.{alias.name} as {alias.asname}"
                elif "." not in alias.name:
                    new = f"from {PRIVATE} import {alias.name}"
                else:
                    raise ValueError(f"unsupported import: {filename}:{node.lineno}")
                edits.append((start, end, new.encode()))
    for a, b, new in sorted(edits, reverse=True):
        data = data[:a] + new + data[b:]
    tree = ast.parse(data, filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level:
            if (node.module or "").split(".")[0] in VERSIONS:
                raise ValueError(f"unresolved absolute import in {filename}")
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in VERSIONS for a in node.names):
            raise ValueError(f"unresolved absolute import in {filename}")
    compile(tree, filename, "exec")
    return data


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected source {old!r}")
    return text.replace(old, new)


def install_file(dest, key, data):
    path = safe_path(dest, key)
    if path.suffix in (".py", ".pyi"):
        data = rewrite(data, key)
    write(path, data)


def unpack_wheel(dest, name, data):
    """Preserve the .libs directory relative to the extension's $ORIGIN."""
    with ZipFile(BytesIO(data)) as wheel:
        for member in wheel.infolist():
            f = member.filename
            if member.is_dir():
                continue
            if f.startswith((name + "/", name + ".libs/")):
                install_file(dest, f, wheel.read(member))
            elif ".dist-info/licenses/" in f:
                license_path = f.split(".dist-info/licenses/", 1)[1]
                write(safe_path(dest / "LICENSES" / name, license_path), wheel.read(member))
            elif ".dist-info/" not in f:
                raise ValueError(f"Unexpected wheel entry {f!r}")


def patch_spglib(key, data):
    # The pristine sdist contains an unexpanded Git template. Do not let it
    # detect the containing superlinear checkout as the version of spglib.
    if key == "CMakeLists.txt":
        original = data.decode()
        start = original.index("include(cmake/DynamicVersion.cmake)")
        end = original.index("list(APPEND CMAKE_MESSAGE_CONTEXT Spglib)", start)
        version = VERSIONS["spglib"]
        return (original[:start] + f'set(PROJECT_VERSION "{version}")\n'
                f'set(PROJECT_VERSION_FULL "{version}")\n'
                f'set(GIT_COMMIT "{SPGLIB_COMMIT}")\n' + original[end:]).encode()
    if key == "src/CMakeLists.txt":
        # The pinned commit above replaces the upstream Git watcher.
        src = data.decode()
        return (src[:src.index("set_property(DIRECTORY APPEND")] +
                src[src.index("target_compile_definitions(Spglib_symspg PRIVATE SPG_BUILD)"):]).encode()
    if key == "python/_spglib.cpp":
        src = once(data.decode(), 'import("spglib.error")', f'import("{PRIVATE}.spglib.error")')
        return once(src, "py::register_exception<SpglibError>",
                    "py::register_local_exception<SpglibError>").encode()
    return data


def unpack_source(dest, src, name, data):
    prefix = name + "-" + VERSIONS[name] + "/"
    python = "python/spglib/" if name == "spglib" else name + "/"
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            if not member.name.startswith(prefix):
                raise ValueError(f"Unexpected source entry {member.name!r}")
            key = member.name[len(prefix):]
            if key in ("LICENSE", "COPYING"):
                write(dest / "LICENSES" / name / key, archive.extractfile(member).read())
            elif key.startswith(python):
                path = name + "/" + key[len(python):]
                install_file(dest, path, archive.extractfile(member).read())
            elif key.startswith(("c/", "cmake/", "include/", "src/")) or key in (
                "CMakeLists.txt", "python/_spglib.cpp", "python/py_bindings.cpp", "python/py_bindings.h"
            ):
                blob = archive.extractfile(member).read()
                if name == "spglib":
                    blob = patch_spglib(key, blob)
                write(safe_path(src / name, key), blob)


def prepare(build, archives, from_source):
    if build.name != "phonon-stage":
        raise ValueError("Use a separate phonon-stage build subdirectory.")
    tags = set(sys_tags())
    offline = archives is not None or os.getenv("PIP_NO_INDEX", "").lower() in {"true", "yes", "1", "on"}
    inputs = archives or build / "downloads"
    dest = build / "vendor"
    src = build / "sources"
    # These two paths hold only generated content. Reject an unrelated tree.
    marker = build / ".pysuperlinear-build"
    if (dest.exists() or src.exists()) and not marker.is_file():
        raise FileExistsError(f"Refusing to overwrite an unmanaged directory: {build}")
    write(marker, b"private phonon staging directory\n")
    for folder in (dest, src):
        if folder.exists():
            shutil.rmtree(folder)
    manifest = {}
    for name in LOCK:
        filename = select(name, tags, from_source)
        data = read_archive(inputs, name, filename, offline)
        url, digest = LOCK[name]["artifacts"][filename]
        manifest[name] = dict(filename=filename, sha256=digest, version=VERSIONS[name], source=url)
        if filename.endswith(".whl"):
            unpack_wheel(dest, name, data)
        else:
            unpack_source(dest, src, name, data)
        if not (dest / name / "__init__.py").is_file() or not (dest / "LICENSES" / name).is_dir():
            raise ValueError(f"Incomplete upstream package: {name}")
    write(dest / "LICENSES/pybind11.txt", (HERE / "licenses/pybind11.txt").read_bytes())
    if any(dest.glob("*.libs/libgomp*")):
        for f in ("COPYING3", "COPYING.RUNTIME"):
            write(dest / "LICENSES/libgomp" / f, (HERE / "licenses" / f).read_bytes())
    if (src / "phonopy").is_dir() or (src / "phono3py").is_dir():
        from importlib.metadata import distribution
        dist = distribution("nanobind")
        license_file = next(f for f in dist.files if ".dist-info/" in str(f) and f.name.startswith("LICENSE"))
        write(dest / "LICENSES/nanobind.txt", dist.locate_file(license_file).read_bytes())
    write(dest / "__init__.py", ('"""Private engine versions. No import-time native loading."""\n'
                                  f"VERSIONS = {VERSIONS!r}\n").encode())
    info = dict(archive_inputs=manifest, changes=[
        "Internal Python imports are scoped to pysuperlinear._phonon_vendor.",
        "spglib uses private C++ types, local exceptions and a statically linked symmetry library.",
        "No upstream CLI entry points or top-level aliases are installed.",
    ])
    write(dest / "BUILD.json", (json.dumps(info, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--from-source", action="store_true")
    args = parser.parse_args()
    prepare(args.build.resolve(), args.archives, args.from_source)

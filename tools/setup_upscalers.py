#!/usr/bin/env python3
"""Terms-gated, SHA-256-pinned upscaler setup for rexglue-sdk.

This tool installs the optional FSR 4, DLSS and XeSS providers into the user's
data directory.  It never bundles or redistributes vendor binaries: every
upstream file is pinned by URL, byte size and SHA-256.  A network install is
license-first: the pinned vendor license is shown and must be accepted before
any binary is fetched.  Users who prefer to obtain the files themselves can
download them directly from the vendor URLs and pass ``--archive <path>`` to
install with zero network access.

Vendor license posture:

* SGSR 2: built-in BSD-3-Clause shaders; no setup or external download needed.
* AMD FidelityFX SDK 2.4.0 (``fsr4``): SDK sources are MIT.  The signed Windows
  DLL is covered by AMD's binary permission notice in ``docs/license.md``, and
  the Linux ``fsr4-vk`` provider is GPL-3.0-only, built locally by the user.
* Intel XeSS 3.0.2 (``xess``): Intel Simplified Software License (October
  2022) from Intel's public GitHub release (github.com/intel/xess), permitting
  unmodified binary use and redistribution with notice.
* NVIDIA DLSS 310.9.16 (``dlss``): NVIDIA RTX SDKs License (v. March 14, 2024)
  from github.com/NVIDIA/DLSS.  rexglue-sdk does not redistribute DLSS
  binaries: users fetch directly from NVIDIA's public repository after
  accepting NVIDIA's terms (age-of-majority / non-standalone clauses) or pass
  ``--archive <path>`` to import a file they obtained directly.

Usage::

    python3 tools/setup_upscalers.py list
    python3 tools/setup_upscalers.py show-license dlss
    python3 tools/setup_upscalers.py install xess --accept-license
    python3 tools/setup_upscalers.py install fsr4 --accept-license \
        --archive FidelityFX-SDK-2.4.0.tar.gz
    python3 tools/setup_upscalers.py verify

The Linux FSR 4 provider is a GPL-3.0-only local build.  It is produced from
the pinned fsr4-vk checkout and the user's verified FidelityFX SDK archive;
the signed AMD DLL is only used to validate the archive and, on Windows, is
installed as-is.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

CHUNK = 1 << 20
MIN_FREE_BYTES = 4 << 30

FSR4_VK_URL = "https://github.com/Astyyyyy/fsr4-vk"
FSR4_VK_COMMIT = "b0125ea9798633750f83ebabbc00279bcb49d8dd"

FSR4_ARCHIVE = {
    "name": "FidelityFX-SDK-v2.4.0.tar.gz",
    "url": "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/archive/refs/tags/v2.4.0.tar.gz",
    "size": 253_592_010,
    "sha256": "111f9b19c0c9b8a1f24d2a5104095b8e626f12deb4eca53cd0c29921aa1fd43a",
}

FSR4_DLL = {
    "name": "amd_fidelityfx_upscaler_vk.dll",
    "relative": "Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_vk.dll",
    "url": "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_vk.dll",
    "size": 36_135_696,
    "sha256": "4a7e895af6e0b615d40a84d59eb8c2b1054ad91cdd0c739567940270d51bdab7",
}

FSR4_LICENSE = {
    "name": "LICENSE-AMD-FidelityFX-SDK.md",
    "url": "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/docs/license.md",
    "size": 65_681,
    "sha256": "410f9c138e766e846acf2dc93db768198def0293a017d7e3296815b451688dbe",
}

FSR4_LINUX_PROVIDER = "libamd_fidelityfx_upscaler_vk.so"
FSR4_ASSETS = "fsr4-assets"

DLSS_LINUX = {
    "name": "libnvidia-ngx-dlss.so.310.9.16",
    "url": "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16",
    "size": 59_481_944,
    "sha256": "30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6",
}

DLSS_WINDOWS = {
    "name": "nvngx_dlss.dll",
    "url": "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll",
    "size": 58_956_912,
    "sha256": "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
}

DLSS_LICENSE = {
    "name": "LICENSE.txt",
    "url": "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/LICENSE.txt",
    "size": 26_620,
    "sha256": "d4216e39ebef5f9b50a6712ebb37beeb5379862a67733a9999c651f21592aaf0",
}

XESS_ARCHIVE = {
    "name": "XeSS_SDK_3.0.2.zip",
    "url": "https://github.com/intel/xess/releases/download/v3.0.2/XeSS_SDK_3.0.2.zip",
    "size": 76_839_749,
    "sha256": "88b8a373f30e33f3558a77a93e634f11b8132fc3047ea1a8edeead32b8471990",
}

XESS_DLL = {
    "name": "libxess.dll",
    "relative": "bin/libxess.dll",
    "size": 77_795_704,
    "sha256": "251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7",
}

XESS_LICENSE = {
    "name": "LICENSE.txt",
    "url": "https://raw.githubusercontent.com/intel/xess/v3.0.2/LICENSE.txt",
    "size": 4_194,
    "sha256": "784be42c39a4a4d03cf85d88e15e59d75828fca773ce45b8dbfffbd7eaf208df",
}

BUILTIN_PROVIDERS = {
    "sgsr2": (
        "SGSR 2 - built-in BSD-3-Clause shaders; no setup or external download required."
    ),
}

PROVIDERS = {
    "fsr4": {
        "title": "AMD FidelityFX FSR 4.1.2 (SDK 2.4.0)",
        "license": {
            "name": "AMD FidelityFX SDK 2.4.0 MIT + GNU GPL-3.0-only",
            "summary": (
                "AMD FidelityFX SDK 2.4.0 sources are MIT-licensed. The signed Windows "
                "DLL is covered by AMD's binary permission notice in docs/license.md. "
                "The native Linux FSR 4.1.2 provider is the GPL-3.0-only fsr4-vk port, "
                "built locally by the user from the verified SDK and fsr4-vk sources. "
                "AMD's signed Windows DLL is installed as-is and is not redistributed "
                "by rexglue-sdk."
            ),
        },
        "notices": ["LICENSE-GPL-3.0.txt", "LICENSE-AMD-FidelityFX-SDK.md", "SOURCE-OFFER.md"],
        "archive": FSR4_ARCHIVE,
        "dll": FSR4_DLL,
        "license_file": FSR4_LICENSE,
    },
    "dlss": {
        "title": "NVIDIA DLSS 310.9.16 Super Resolution / DLAA",
        "license": {
            "name": "NVIDIA RTX SDKs License (v. March 14, 2024)",
            "summary": (
                "NVIDIA RTX SDKs License (v. March 14, 2024), from github.com/NVIDIA/DLSS. "
                "rexglue-sdk does not redistribute DLSS binaries: users fetch directly "
                "from NVIDIA's public repository after accepting NVIDIA's terms "
                "(age-of-majority / non-standalone clauses) or pass --archive <path> to "
                "import a file they obtained directly. Distribution is allowed only as "
                "part of an application that adds material functionality, never as a "
                "stand-alone product; reverse engineering is prohibited."
            ),
        },
        "notices": ["LICENSE.txt"],
        "linux": DLSS_LINUX,
        "windows": DLSS_WINDOWS,
        "license_file": DLSS_LICENSE,
    },
    "xess": {
        "title": "Intel XeSS 3.0.2 Super Resolution",
        "license": {
            "name": "Intel Simplified Software License (October 2022)",
            "summary": (
                "Intel Simplified Software License (October 2022), from Intel's public "
                "GitHub release (github.com/intel/xess). Unmodified binary use and "
                "redistribution are allowed with the notice; reverse engineering, "
                "decompilation and disassembly are prohibited."
            ),
        },
        "notices": ["LICENSE.txt"],
        "archive": XESS_ARCHIVE,
        "dll": XESS_DLL,
        "license_file": XESS_LICENSE,
    },
}


class SetupError(Exception):
    """A user-facing setup failure."""


class LicenseNotAccepted(SetupError):
    """The provider licence was not accepted."""


def is_windows() -> bool:
    return os.name == "nt"


def default_install_root() -> Path:
    if is_windows():
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "rexglue" / "upscalers"
    base = os.environ.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / "rexglue" / "upscalers"


def default_target(provider: str) -> Path:
    return default_install_root() / provider


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pinned(
    path: Path, expected_size: int, expected_sha256: str, label: str, quiet: bool = False
) -> str:
    """Fail closed on a size or hash mismatch, printing expected and actual."""
    path = Path(path)
    if not path.is_file():
        raise SetupError(f"{label} not found: {path}")
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise SetupError(
            f"{label} size mismatch: expected {expected_size}, got {actual_size} ({path})"
        )
    actual_sha256 = sha256_of(path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise SetupError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256} ({path})"
        )
    if not quiet:
        print(f"{label} ok: {actual_size} bytes sha256={actual_sha256}")
    return actual_sha256


def _check_https(url: str) -> None:
    if urllib.parse.urlparse(url).scheme != "https":
        raise SetupError(f"refusing non-HTTPS URL: {url}")


def download(url: str, destination: Path, expected_size: int, expected_sha256: str, label: str) -> Path:
    """Download to a sibling ``.part`` file, verify, then publish atomically."""
    _check_https(url)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as out:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
        verify_pinned(part, expected_size, expected_sha256, label)
        os.replace(part, destination)
    except SetupError:
        part.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise SetupError(f"download failed for {url}: {exc}") from exc
    return destination


def _safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute():
        raise SetupError(f"unsafe archive member: {name}")
    parts = [part for part in path.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise SetupError(f"unsafe archive member: {name}")
    if ":" in parts[0]:
        raise SetupError(f"unsafe archive member: {name}")
    return PurePosixPath(*parts)


def _find_tar_member(archive: Path, predicate):
    with tarfile.open(archive, "r:*") as handle:
        for member in handle.getmembers():
            if member.isfile() and predicate(_safe_member(member.name)):
                return member, _safe_member(member.name)
    return None, None


def _extract_tar_member(archive: Path, member: tarfile.TarInfo, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as handle:
        source = handle.extractfile(member)
        if source is None:
            raise SetupError(f"cannot read archive member: {member.name}")
        with source, destination.open("wb") as out:
            shutil.copyfileobj(source, out)


def _extract_tar_all(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as handle:
        for member in handle.getmembers():
            path = _safe_member(member.name)
            target = destination.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = handle.extractfile(member)
                if source is None:
                    raise SetupError(f"cannot read archive member: {member.name}")
                with source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)


def _find_zip_member(archive: Path, predicate):
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            if not info.is_dir() and predicate(_safe_member(info.filename)):
                return info, _safe_member(info.filename)
    return None, None


def _extract_zip_member(archive: Path, info: zipfile.ZipInfo, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle, handle.open(info) as source, destination.open("wb") as out:
        shutil.copyfileobj(source, out)


def _read_tar_member(archive: Path, member: tarfile.TarInfo) -> bytes:
    with tarfile.open(archive, "r:*") as handle:
        source = handle.extractfile(member)
        if source is None:
            raise SetupError(f"cannot read archive member: {member.name}")
        with source:
            return source.read()


def _read_zip_member(archive: Path, info: zipfile.ZipInfo) -> bytes:
    with zipfile.ZipFile(archive) as handle, handle.open(info) as source:
        return source.read()


def _license_bytes_from_archive(provider: str, archive: Path) -> bytes | None:
    """Return the provider license bytes embedded in, or beside, an archive."""
    if provider == "fsr4":
        if not tarfile.is_tarfile(archive):
            return None
        predicates = [
            lambda p: p.name.lower() == "license.md" and "docs" in p.parts,
            lambda p: p.name.lower() == "license.txt" and len(p.parts) == 1,
            lambda p: p.name.lower() in ("license.md", "license.txt"),
        ]
        for predicate in predicates:
            member, _ = _find_tar_member(archive, predicate)
            if member is not None:
                return _read_tar_member(archive, member)
        return None

    if provider == "dlss":
        if zipfile.is_zipfile(archive):
            info, _ = _find_zip_member(archive, lambda p: p.name.lower() == "license.txt")
            if info is not None:
                return _read_zip_member(archive, info)
        if tarfile.is_tarfile(archive):
            member, _ = _find_tar_member(archive, lambda p: p.name.lower() == "license.txt")
            if member is not None:
                return _read_tar_member(archive, member)
        sibling = archive.parent / DLSS_LICENSE["name"]
        if sibling.is_file():
            return sibling.read_bytes()
        return None

    if provider == "xess":
        if not zipfile.is_zipfile(archive):
            return None
        info, _ = _find_zip_member(archive, lambda p: p.name.lower() == "license.txt")
        if info is None:
            return None
        return _read_zip_member(archive, info)

    return None


def make_staging(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f".{target.name}.staging-{os.getpid()}-{secrets.token_hex(4)}"
    if stage.exists() or stage.is_symlink():
        raise SetupError(f"staging path already exists: {stage}")
    stage.mkdir()
    return stage


def commit_staging(stage: Path, target: Path) -> None:
    if target.is_symlink():
        raise SetupError(f"refusing to replace a symlink: {target}")
    backup = None
    if target.exists():
        backup = target.parent / f".{target.name}.backup-{os.getpid()}-{secrets.token_hex(4)}"
        os.replace(target, backup)
    try:
        os.replace(stage, target)
    except OSError:
        if backup is not None and backup.exists():
            os.replace(backup, target)
        raise
    if backup is not None:
        if backup.is_dir() and not backup.is_symlink():
            shutil.rmtree(backup)
        else:
            backup.unlink(missing_ok=True)


def _cleanup(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink(missing_ok=True)


def _run(cmd, cwd: Path | None = None, env: dict | None = None, check: bool = True):
    printable = " ".join(str(part) for part in cmd)
    print("+", printable)
    try:
        proc = subprocess.run([str(part) for part in cmd], cwd=cwd, env=env)
    except OSError as exc:
        raise SetupError(f"cannot run {cmd[0]}: {exc}") from exc
    if check and proc.returncode != 0:
        raise SetupError(f"command failed with exit code {proc.returncode}: {printable}")
    return proc.returncode


def _find_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    for path in sorted(root.rglob(name)):
        if path.is_file():
            return path
    return None


def _find_dir(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_dir():
        return direct
    for path in sorted(root.rglob(name)):
        if path.is_dir():
            return path
    return None


def _find_sdk_root(root: Path) -> Path | None:
    for candidate in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        if (candidate / "Kits" / "FidelityFX" / "api" / "include" / "ffx_api.h").is_file():
            return candidate
    return None


def _extract_amd_license(archive: Path, destination: Path, no_download: bool = False) -> None:
    """Use the SDK's own AMD licence notice; fall back to the pinned copy."""
    predicates = [
        lambda p: p.name.lower() == "license.md" and "docs" in p.parts,
        lambda p: p.name.lower() == "license.txt" and len(p.parts) == 1,
        lambda p: p.name.lower() in ("license.md", "license.txt"),
    ]
    for predicate in predicates:
        member, _ = _find_tar_member(archive, predicate)
        if member is not None:
            _extract_tar_member(archive, member, destination)
            print(f"installed AMD licence: {destination.name}")
            return
    if no_download:
        raise SetupError(
            f"--no-download: the archive contains no AMD licence and {FSR4_LICENSE['name']} is pinned upstream"
        )
    info = FSR4_LICENSE
    download(info["url"], destination, info["size"], info["sha256"], "AMD licence")


def _write_gpl_notice(destination: Path, source: Path | None) -> None:
    if source is not None:
        for name in ("LICENSE-GPL-3.0.txt", "LICENSE", "COPYING"):
            candidate = source / name
            if candidate.is_file():
                shutil.copy2(candidate, destination)
                print(f"installed GPL licence: {destination.name}")
                return
    destination.write_text(
        "GNU GENERAL PUBLIC LICENSE\n"
        "Version 3, 29 June 2007\n\n"
        "The native FSR 4 provider is distributed under the GNU General Public\n"
        "License, version 3 only. The full licence text is available at\n"
        "https://www.gnu.org/licenses/gpl-3.0.txt and in the fsr4-vk source tree\n"
        "used to build this provider.\n",
        encoding="utf-8",
    )
    print(f"installed GPL licence notice: {destination.name}")


def _write_source_offer(destination: Path, provider_name: str) -> None:
    destination.write_text(
        "# FSR 4.1.2 native provider - source offer\n\n"
        f"- Installed provider: `{provider_name}` (FSR 4.1.2).\n"
        "- Licence: GNU General Public License version 3 only; see\n"
        "  `LICENSE-GPL-3.0.txt`.\n"
        f"- Corresponding source: fsr4-vk commit `{FSR4_VK_COMMIT}` from\n"
        f"  {FSR4_VK_URL}, plus the small local build wrapper used by this tool.\n"
        "- Build inputs: the user's own pinned FidelityFX SDK 2.4.0 archive,\n"
        f"  {FSR4_ARCHIVE['size']} bytes, SHA-256 `{FSR4_ARCHIVE['sha256']}`.\n"
        f"- Signed AMD DLL used for validation: {FSR4_DLL['name']},\n"
        f"  {FSR4_DLL['size']} bytes, SHA-256 `{FSR4_DLL['sha256']}`.\n\n"
        "The extracted SPIR-V modules and model banks are generated locally from\n"
        "the user's own signed DLL. They are not committed or redistributed by\n"
        "rexglue-sdk.\n",
        encoding="utf-8",
    )
    print(f"installed source offer: {destination.name}")


def _clone_fsr4_vk(work: Path) -> Path:
    destination = work / "fsr4-vk"
    _run(["git", "clone", FSR4_VK_URL, destination])
    _run(["git", "-C", destination, "checkout", FSR4_VK_COMMIT])
    actual = subprocess.run(
        ["git", "-C", str(destination), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if actual != FSR4_VK_COMMIT:
        raise SetupError(
            f"fsr4-vk checkout is at {actual or '<unknown>'}, expected {FSR4_VK_COMMIT}"
        )
    return destination


def _build_fsr4_vk(source: Path, work: Path, archive: Path) -> tuple[Path, Path]:
    sdk = _find_sdk_root(source)
    sdk_root = None
    if sdk is None:
        sdk_extract = work / "sdk"
        _extract_tar_all(archive, sdk_extract)
        sdk_root = _find_sdk_root(sdk_extract)
        if sdk_root is None:
            raise SetupError("the FidelityFX SDK archive has no Kits/FidelityFX tree")
    else:
        sdk_root = sdk

    build_dir = work / "fsr4-build"
    env = os.environ.copy()
    env["FSR4_SDK_ROOT"] = str(sdk_root)
    _run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            build_dir,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DFSRSDK_ROOT={sdk_root}",
        ],
        env=env,
    )
    jobs = max(1, (os.cpu_count() or 2) - 1)
    code = _run(
        ["cmake", "--build", build_dir, "--target", "amd_fidelityfx_upscaler_vk", "-j", jobs],
        env=env,
        check=False,
    )
    if code != 0:
        _run(["cmake", "--build", build_dir, "-j", jobs], env=env)

    library = _find_file(build_dir, FSR4_LINUX_PROVIDER) or _find_file(source, FSR4_LINUX_PROVIDER)
    if library is None:
        raise SetupError("the fsr4-vk build produced no libamd_fidelityfx_upscaler_vk.so")
    assets = _find_dir(build_dir, FSR4_ASSETS) or _find_dir(source, FSR4_ASSETS)
    if assets is None:
        raise SetupError("the fsr4-vk build produced no fsr4-assets directory")
    return library, assets


def _obtain_fsr4_linux(source: Path | None, work: Path, archive: Path) -> tuple[Path, Path, Path | None]:
    if source is None:
        source = _clone_fsr4_vk(work)
    if not source.is_dir():
        raise SetupError(f"--fsr4-vk-src is not a directory: {source}")
    library = _find_file(source, FSR4_LINUX_PROVIDER)
    assets = _find_dir(source, FSR4_ASSETS)
    if library is None or assets is None:
        library, assets = _build_fsr4_vk(source, work, archive)
    return library, assets, source


def _verify_archive(archive: Path, spec: dict, label: str) -> None:
    verify_pinned(archive, spec["size"], spec["sha256"], label)


def _resolve_archive(provider: str, args, work: Path, spec: dict) -> Path:
    if args.archive is not None:
        archive = Path(args.archive)
        if not archive.is_file():
            raise SetupError(f"archive not found: {archive}")
        _verify_archive(archive, spec, f"{provider} archive")
        return archive
    if getattr(args, "no_download", False):
        raise SetupError(f"--no-download: {provider} needs --archive <path> and none was given")
    destination = work / spec["name"]
    download(spec["url"], destination, spec["size"], spec["sha256"], f"{provider} archive")
    return destination


def _extract_fsr4_windows(archive: Path, stage: Path, no_download: bool = False) -> None:
    member, _ = _find_tar_member(
        archive,
        lambda p: p.as_posix().endswith(FSR4_DLL["relative"]),
    )
    if member is None:
        member, _ = _find_tar_member(archive, lambda p: p.name == FSR4_DLL["name"])
    if member is None:
        raise SetupError(f"{FSR4_DLL['name']} is missing from the SDK archive")
    destination = stage / FSR4_DLL["name"]
    _extract_tar_member(archive, member, destination)
    verify_pinned(destination, FSR4_DLL["size"], FSR4_DLL["sha256"], "AMD signed upscaler DLL")
    _extract_amd_license(archive, stage / FSR4_LICENSE["name"], no_download=no_download)


def _install_fsr4(args, target: Path, stage: Path, work: Path) -> None:
    archive = _resolve_archive("fsr4", args, work, FSR4_ARCHIVE)
    no_download = getattr(args, "no_download", False)
    if is_windows():
        _extract_fsr4_windows(archive, stage, no_download=no_download)
        return

    # Verify the signed DLL even on Linux: it is the build-time input.
    member, _ = _find_tar_member(archive, lambda p: p.name == FSR4_DLL["name"])
    if member is None:
        raise SetupError(f"{FSR4_DLL['name']} is missing from the SDK archive")
    dll_check = work / FSR4_DLL["name"]
    _extract_tar_member(archive, member, dll_check)
    verify_pinned(dll_check, FSR4_DLL["size"], FSR4_DLL["sha256"], "AMD signed upscaler DLL")

    source = Path(args.fsr4_vk_src) if args.fsr4_vk_src else None
    library, assets, source = _obtain_fsr4_linux(source, work, archive)
    shutil.copy2(library, stage / FSR4_LINUX_PROVIDER)
    shutil.copytree(assets, stage / FSR4_ASSETS)
    _write_gpl_notice(stage / "LICENSE-GPL-3.0.txt", source)
    _extract_amd_license(archive, stage / FSR4_LICENSE["name"], no_download=no_download)
    _write_source_offer(stage / "SOURCE-OFFER.md", FSR4_LINUX_PROVIDER)


def _install_dlss(args, target: Path, stage: Path) -> None:
    artifact = DLSS_WINDOWS if is_windows() else DLSS_LINUX
    license_file = stage / DLSS_LICENSE["name"]
    no_download = getattr(args, "no_download", False)
    if args.archive is not None:
        archive = Path(args.archive)
        if not archive.is_file():
            raise SetupError(f"archive not found: {archive}")
        if zipfile.is_zipfile(archive):
            info, _ = _find_zip_member(archive, lambda p: p.name == artifact["name"])
            if info is None:
                raise SetupError(f"{artifact['name']} is missing from the archive")
            destination = stage / artifact["name"]
            _extract_zip_member(archive, info, destination)
            lic_info, _ = _find_zip_member(archive, lambda p: p.name.lower() == "license.txt")
            if lic_info is not None:
                _extract_zip_member(archive, lic_info, license_file)
        elif tarfile.is_tarfile(archive):
            member, _ = _find_tar_member(archive, lambda p: p.name == artifact["name"])
            if member is None:
                raise SetupError(f"{artifact['name']} is missing from the archive")
            destination = stage / artifact["name"]
            _extract_tar_member(archive, member, destination)
            lic_member, _ = _find_tar_member(archive, lambda p: p.name.lower() == "license.txt")
            if lic_member is not None:
                _extract_tar_member(archive, lic_member, license_file)
        else:
            destination = stage / artifact["name"]
            shutil.copy2(archive, destination)
            sibling = archive.parent / DLSS_LICENSE["name"]
            if sibling.is_file():
                shutil.copy2(sibling, license_file)
        verify_pinned(destination, artifact["size"], artifact["sha256"], f"DLSS {artifact['name']}")
        if not license_file.is_file():
            if no_download:
                raise SetupError(
                    "--no-download: the archive has no sibling or embedded "
                    f"{DLSS_LICENSE['name']}; obtain it from {DLSS_LICENSE['url']}"
                )
            download(
                DLSS_LICENSE["url"],
                license_file,
                DLSS_LICENSE["size"],
                DLSS_LICENSE["sha256"],
                "NVIDIA DLSS licence",
            )
        elif license_file.stat().st_size != DLSS_LICENSE["size"]:
            # A local copy may be any official LICENSE.txt; keep it, but only
            # the pinned file is hash-checked.
            print(f"keeping local DLSS licence: {license_file}")
        return

    if no_download:
        raise SetupError("--no-download: dlss needs --archive <path> and none was given")
    # License first: fetch and verify NVIDIA's terms before the binary.
    download(
        DLSS_LICENSE["url"],
        license_file,
        DLSS_LICENSE["size"],
        DLSS_LICENSE["sha256"],
        "NVIDIA DLSS licence",
    )
    destination = stage / artifact["name"]
    download(artifact["url"], destination, artifact["size"], artifact["sha256"], f"DLSS {artifact['name']}")


def _install_xess(args, target: Path, stage: Path, work: Path) -> None:
    archive = _resolve_archive("xess", args, work, XESS_ARCHIVE)
    if not zipfile.is_zipfile(archive):
        raise SetupError(f"the XeSS archive must be a ZIP file: {archive}")
    info, _ = _find_zip_member(archive, lambda p: p.name == XESS_DLL["name"])
    if info is None:
        raise SetupError(f"{XESS_DLL['relative']} is missing from the XeSS archive")
    destination = stage / XESS_DLL["name"]
    _extract_zip_member(archive, info, destination)
    verify_pinned(destination, XESS_DLL["size"], XESS_DLL["sha256"], "Intel XeSS DLL")

    license_info, _ = _find_zip_member(archive, lambda p: p.name.lower() == "license.txt")
    if license_info is not None:
        _extract_zip_member(archive, license_info, stage / XESS_LICENSE["name"])
    elif getattr(args, "no_download", False):
        raise SetupError(
            f"--no-download: the archive has no {XESS_LICENSE['name']}; obtain it from {XESS_LICENSE['url']}"
        )
    else:
        download(
            XESS_LICENSE["url"],
            stage / XESS_LICENSE["name"],
            XESS_LICENSE["size"],
            XESS_LICENSE["sha256"],
            "Intel XeSS licence",
        )

    if not is_windows():
        print("XeSS is a Windows DLL. Linux users need a compatible shim/wrapper;")
        print("install it with --build-linux-shim (tools/xess-linux/build.sh) or")
        print("point the runtime at the DLL through the project's XeSS loader.")


def _install_linux_shim(args) -> None:
    script = Path(__file__).resolve().parents[1] / "tools" / "xess-linux" / "build.sh"
    if not script.is_file():
        raise SetupError(f"Linux XeSS shim build script not found: {script}")
    _run(["bash", script])


def _provider_downloads(provider: str, spec: dict) -> list[tuple[str, dict, bool]]:
    """Return ``(label, pin, required)`` network fetches for a normal install."""
    if provider == "dlss":
        artifact = DLSS_WINDOWS if is_windows() else DLSS_LINUX
        return [
            ("license", DLSS_LICENSE, True),
            ("artifact", artifact, True),
        ]
    if provider == "fsr4":
        return [
            ("archive", FSR4_ARCHIVE, True),
            ("license (fallback)", FSR4_LICENSE, False),
        ]
    return [
        ("archive", XESS_ARCHIVE, True),
        ("license (fallback)", XESS_LICENSE, False),
    ]


def print_license(provider: str, spec: dict, archive: Path | None = None) -> None:
    license_file = spec["license_file"]
    print(f"Provider: {provider} ({spec['title']})")
    print(f"License: {spec['license']['name']}")
    print(f"License URL: {license_file['url']}")
    print(f"License size: {license_file['size']} bytes")
    print(f"License SHA-256: {license_file['sha256']}")
    print("Download plan:")
    for label, info, required in _provider_downloads(provider, spec):
        if archive is not None:
            state = "skipped (--archive supplies the files locally)"
        elif required:
            state = "will be fetched"
        else:
            state = "fetched only if the archive has no license"
        print(f"  {label}: {info['name']}")
        print(f"    url: {info['url']}")
        print(f"    size: {info['size']} bytes")
        print(f"    sha256: {info['sha256']}")
        print(f"    status: {state}")
    print(spec["license"]["summary"])
    print(
        "License note: rexglue-sdk does NOT redistribute vendor binaries. "
        "You may download them yourself from the vendor URLs above and pass "
        "--archive <path> to install with zero network access."
    )
    print("Required notices: " + ", ".join(spec["notices"]))


def _stdin_is_interactive() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, ValueError):
        return False


def require_license(
    provider: str, spec: dict, accepted: bool, archive: Path | None = None
) -> None:
    license_file = spec["license_file"]
    if accepted:
        print(f"License accepted: {spec['license']['name']} ({license_file['url']})")
        return
    print_license(provider, spec, archive)
    print(
        "Inspect the full verbatim license with: "
        f"python3 tools/setup_upscalers.py show-license {provider}"
    )
    if _stdin_is_interactive():
        answer = input('Type "I ACCEPT" to accept these terms and continue: ')
        if answer == "I ACCEPT":
            print(f"License accepted: {spec['license']['name']} ({license_file['url']})")
            return
        raise LicenseNotAccepted("license not accepted; expected exactly: I ACCEPT")
    raise LicenseNotAccepted(
        "refusing to download or extract without --accept-license; "
        "re-run with --accept-license after reading the license "
        "(show-license <provider>) or run interactively and type I ACCEPT"
    )


def cmd_show_license(args) -> int:
    provider = args.provider
    spec = PROVIDERS[provider]
    license_file = spec["license_file"]
    print(f"Provider: {provider} ({spec['title']})")
    print(f"License: {spec['license']['name']}")
    print(f"License URL: {license_file['url']}")
    print(f"License size: {license_file['size']} bytes")
    print(f"License SHA-256: {license_file['sha256']}")
    print()

    if args.archive is not None:
        archive = Path(args.archive)
        if not archive.is_file():
            raise SetupError(f"archive not found: {archive}")
        data = _license_bytes_from_archive(provider, archive)
        if data is None:
            raise SetupError(f"no {license_file['name']} found in or beside {archive}")
        print(f"Source: {archive} (extracted, no network access)")
    else:
        with tempfile.TemporaryDirectory(prefix="setup-upscalers-license-") as tmp:
            destination = Path(tmp) / license_file["name"]
            download(
                license_file["url"],
                destination,
                license_file["size"],
                license_file["sha256"],
                f"{provider} license",
            )
            data = destination.read_bytes()
        print(f"Source: {license_file['url']} (downloaded and hash-verified)")

    print(f"Bytes: {len(data)}")
    print("--- BEGIN LICENSE ---")
    sys.stdout.write(data.decode("utf-8", errors="replace"))
    if not data.endswith(b"\n"):
        sys.stdout.write("\n")
    print("--- END LICENSE ---")
    return 0


def _dry_run(provider: str, spec: dict, args, target: Path) -> None:
    print(f"dry run: would install {provider} into {target}")
    if provider == "dlss":
        artifact = DLSS_WINDOWS if is_windows() else DLSS_LINUX
        print(f"  artifact: {artifact['name']}")
        print(f"  url: {artifact['url']}")
        print(f"  size: {artifact['size']}")
        print(f"  sha256: {artifact['sha256']}")
        print(f"  licence: {DLSS_LICENSE['name']} {DLSS_LICENSE['url']}")
    else:
        archive = spec["archive"]
        print(f"  archive: {archive['name']}")
        print(f"  url: {archive['url']}")
        print(f"  size: {archive['size']}")
        print(f"  sha256: {archive['sha256']}")
        if provider == "fsr4":
            print(f"  dll: {FSR4_DLL['name']} {FSR4_DLL['size']} {FSR4_DLL['sha256']}")
            print(f"  linux build: fsr4-vk {FSR4_VK_COMMIT}")
        else:
            print(f"  dll: {XESS_DLL['name']} {XESS_DLL['size']} {XESS_DLL['sha256']}")
    if args.archive is not None:
        archive = Path(args.archive)
        if not archive.is_file():
            raise SetupError(f"archive not found: {archive}")
        if provider == "fsr4":
            _verify_archive(archive, FSR4_ARCHIVE, "fsr4 archive")
        elif provider == "xess":
            _verify_archive(archive, XESS_ARCHIVE, "xess archive")
    print("dry run: no files were written")


def install_provider(provider: str, args) -> int:
    spec = PROVIDERS[provider]
    require_license(provider, spec, args.accept_license, args.archive)
    target = Path(args.install_dir) if args.install_dir else default_target(provider)
    if args.dry_run:
        _dry_run(provider, spec, args, target)
        return 0

    stage = make_staging(target)
    work = target.parent / f".{provider}-work-{os.getpid()}-{secrets.token_hex(4)}"
    work.mkdir()
    try:
        if provider == "fsr4":
            _install_fsr4(args, target, stage, work)
        elif provider == "dlss":
            _install_dlss(args, target, stage)
        elif provider == "xess":
            _install_xess(args, target, stage, work)
            if args.build_linux_shim and not is_windows():
                _install_linux_shim(args)
        else:
            raise SetupError(f"unknown provider: {provider}")
        commit_staging(stage, target)
    except Exception:
        _cleanup(stage)
        _cleanup(work)
        raise
    else:
        _cleanup(work)
    print(f"installed {provider}: {target}")
    return 0


def _pe_ok(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            if handle.read(2) != b"MZ":
                return False
            handle.seek(0x3C)
            offset = int.from_bytes(handle.read(4), "little")
            if offset < 0x40:
                return False
            handle.seek(offset)
            return handle.read(4) == b"PE\0\0"
    except OSError:
        return False


def _elf64_ok(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            ident = handle.read(5)
        return ident[:4] == b"\x7fELF" and len(ident) == 5 and ident[4] == 2
    except OSError:
        return False


def _license_ok(directory: Path, name: str) -> bool:
    path = directory / name
    return path.is_file() and path.stat().st_size > 0


def _verify_fsr4(directory: Path) -> tuple[bool, list[str]]:
    details = []
    ok = True
    if is_windows():
        dll = directory / FSR4_DLL["name"]
        if not dll.is_file():
            details.append(f"missing {FSR4_DLL['name']}")
            ok = False
        else:
            try:
                verify_pinned(dll, FSR4_DLL["size"], FSR4_DLL["sha256"], "AMD signed upscaler DLL", quiet=True)
                if not _pe_ok(dll):
                    details.append("AMD DLL has no PE magic")
                    ok = False
            except SetupError as exc:
                details.append(str(exc))
                ok = False
        if not _license_ok(directory, FSR4_LICENSE["name"]):
            details.append(f"missing {FSR4_LICENSE['name']}")
            ok = False
    else:
        library = directory / FSR4_LINUX_PROVIDER
        if not library.is_file():
            details.append(f"missing {FSR4_LINUX_PROVIDER}")
            ok = False
        elif not _elf64_ok(library):
            details.append(f"{FSR4_LINUX_PROVIDER} is not ELF64")
            ok = False
        if not (directory / FSR4_ASSETS).is_dir():
            details.append(f"missing {FSR4_ASSETS}/")
            ok = False
        for name in ("LICENSE-GPL-3.0.txt", FSR4_LICENSE["name"], "SOURCE-OFFER.md"):
            if not _license_ok(directory, name):
                details.append(f"missing {name}")
                ok = False
    return ok, details


def _verify_dlss(directory: Path) -> tuple[bool, list[str]]:
    artifact = DLSS_WINDOWS if is_windows() else DLSS_LINUX
    details = []
    ok = True
    binary = directory / artifact["name"]
    if not binary.is_file():
        details.append(f"missing {artifact['name']}")
        ok = False
    else:
        try:
            verify_pinned(binary, artifact["size"], artifact["sha256"], f"DLSS {artifact['name']}", quiet=True)
            magic_ok = _pe_ok(binary) if is_windows() else _elf64_ok(binary)
            if not magic_ok:
                details.append(f"{artifact['name']} has the wrong binary magic")
                ok = False
        except SetupError as exc:
            details.append(str(exc))
            ok = False
    if not _license_ok(directory, DLSS_LICENSE["name"]):
        details.append(f"missing {DLSS_LICENSE['name']}")
        ok = False
    return ok, details


def _verify_xess(directory: Path) -> tuple[bool, list[str]]:
    details = []
    ok = True
    binary = directory / XESS_DLL["name"]
    if not binary.is_file():
        details.append(f"missing {XESS_DLL['name']}")
        ok = False
    else:
        try:
            verify_pinned(binary, XESS_DLL["size"], XESS_DLL["sha256"], "Intel XeSS DLL", quiet=True)
            if not _pe_ok(binary):
                details.append(f"{XESS_DLL['name']} has no PE magic")
                ok = False
        except SetupError as exc:
            details.append(str(exc))
            ok = False
    if not _license_ok(directory, XESS_LICENSE["name"]):
        details.append(f"missing {XESS_LICENSE['name']}")
        ok = False
    return ok, details


VERIFIERS = {"fsr4": _verify_fsr4, "dlss": _verify_dlss, "xess": _verify_xess}


def _detect_provider(directory: Path) -> str | None:
    if (directory / XESS_DLL["name"]).is_file():
        return "xess"
    if (directory / FSR4_LINUX_PROVIDER).is_file() or (directory / FSR4_DLL["name"]).is_file():
        return "fsr4"
    if (directory / DLSS_LINUX["name"]).is_file() or (directory / DLSS_WINDOWS["name"]).is_file():
        return "dlss"
    return None


def verify_target(provider: str, directory: Path) -> tuple[bool, list[str]]:
    if not directory.is_dir():
        return False, [f"not installed: {directory}"]
    return VERIFIERS[provider](directory)


def cmd_verify(args) -> int:
    if args.install_dir is not None:
        base = Path(args.install_dir)
        if args.provider:
            targets = [(args.provider, base)]
        else:
            detected = _detect_provider(base)
            if detected is not None:
                targets = [(detected, base)]
            else:
                targets = [(provider, base / provider) for provider in PROVIDERS]
    elif args.provider:
        targets = [(args.provider, default_target(args.provider))]
    else:
        targets = [(provider, default_target(provider)) for provider in PROVIDERS]

    print(f"{'provider':<10} {'status':<8} detail")
    all_ok = True
    for provider, directory in targets:
        ok, details = verify_target(provider, directory)
        all_ok = all_ok and ok
        status = "ok" if ok else "FAILED"
        detail = str(directory) if not details else "; ".join(details)
        print(f"{provider:<10} {status:<8} {detail}")
    return 0 if all_ok else 1


def cmd_list(args) -> int:
    print("Supported upscalers:")
    print("  Note: rexglue-sdk does not redistribute vendor binaries. Use")
    print("  --archive <path> with files you downloaded directly for a zero-network install.")
    for name, description in BUILTIN_PROVIDERS.items():
        print(f"  {name}: {description}")
    for provider, spec in PROVIDERS.items():
        target = Path(args.install_dir) if args.install_dir else default_target(provider)
        print(f"  {provider}: {spec['title']}")
        print(f"    target: {target}")
        if provider == "dlss":
            for label, artifact in (("linux", DLSS_LINUX), ("windows", DLSS_WINDOWS)):
                print(f"    {label} artifact: {artifact['name']}")
                print(f"      url: {artifact['url']}")
                print(f"      size: {artifact['size']}")
                print(f"      sha256: {artifact['sha256']}")
            license_file = DLSS_LICENSE
        else:
            archive = spec["archive"]
            print(f"    archive: {archive['name']}")
            print(f"      url: {archive['url']}")
            print(f"      size: {archive['size']}")
            print(f"      sha256: {archive['sha256']}")
            dll = spec["dll"]
            print(f"    artifact: {dll['name']}")
            if dll.get("url"):
                print(f"      url: {dll['url']}")
            print(f"      size: {dll['size']}")
            print(f"      sha256: {dll['sha256']}")
            if provider == "fsr4":
                print(f"      linux build: fsr4-vk {FSR4_VK_COMMIT} ({FSR4_VK_URL})")
            license_file = spec["license_file"]
        print(f"    license: {spec['license']['name']}")
        print(f"      notice: {license_file['name']} {license_file['url']}")
        print(f"      size: {license_file['size']} sha256: {license_file['sha256']}")
        print(f"    license posture: {spec['license']['summary']}")
        print(f"    required notices: {', '.join(spec['notices'])}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="show providers, pins and install directories")
    list_parser.add_argument("--install-dir", type=Path, help="override the target install directory")

    show_parser = sub.add_parser("show-license", help="print the full verbatim provider license")
    show_parser.add_argument("provider", choices=sorted(PROVIDERS))
    show_parser.add_argument(
        "--archive",
        type=Path,
        help="extract the license from a local archive instead of downloading it",
    )

    install_parser = sub.add_parser("install", help="download and install one provider")
    install_parser.add_argument("provider", choices=sorted(PROVIDERS))
    install_parser.add_argument(
        "--accept-license",
        action="store_true",
        help="accept the provider licence; required before any download or extraction",
    )
    install_parser.add_argument("--archive", type=Path, help="use a local pinned archive or binary")
    install_parser.add_argument(
        "--no-download",
        action="store_true",
        help="refuse any network download; use --archive for every required file",
    )
    install_parser.add_argument("--install-dir", type=Path, help="override the target install directory")
    install_parser.add_argument("--dry-run", action="store_true", help="show the plan without writing")
    install_parser.add_argument(
        "--fsr4-vk-src",
        type=Path,
        help="local fsr4-vk checkout for the Linux FSR 4 build",
    )
    install_parser.add_argument(
        "--build-linux-shim",
        action="store_true",
        help="run tools/xess-linux/build.sh after installing XeSS",
    )

    verify_parser = sub.add_parser("verify", help="verify installed providers")
    verify_parser.add_argument("provider", nargs="?", choices=sorted(PROVIDERS))
    verify_parser.add_argument("--install-dir", type=Path, help="override the target install directory")

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return cmd_list(args)
        if args.command == "show-license":
            return cmd_show_license(args)
        if args.command == "install":
            return install_provider(args.provider, args)
        if args.command == "verify":
            return cmd_verify(args)
    except LicenseNotAccepted as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())

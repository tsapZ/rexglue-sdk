"""Offline tests for tools/setup_upscalers.py.

The suite never touches the network.  Synthetic archives and a fake fsr4-vk
checkout exercise the same extraction, pin verification, staging and verify
paths as a real install.
"""

import hashlib
import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "setup_upscalers.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("setup_upscalers", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup = _load_tool()


def _pe_bytes() -> bytes:
    data = bytearray(0x80)
    data[0:2] = b"MZ"
    data[0x3C:0x40] = (0x40).to_bytes(4, "little")
    data[0x40:0x44] = b"PE\0\0"
    return bytes(data)


def _elf64_bytes() -> bytes:
    return b"\x7fELF\x02" + b"\0" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_xess_zip(path: Path, dll: bytes, license_text: bytes) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bin/libxess.dll", dll)
        archive.writestr("LICENSE.txt", license_text)


def _write_sdk_tar(path: Path, dll: bytes, license_text: bytes) -> None:
    members = {
        "FidelityFX-SDK-2.4.0/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_vk.dll": dll,
        "FidelityFX-SDK-2.4.0/LICENSE.txt": license_text,
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _write_dlss_zip(path: Path, binary: bytes, license_text: bytes) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(setup.DLSS_LINUX["name"], binary)
        archive.writestr("LICENSE.txt", license_text)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _patch_dlss_pins(monkeypatch, binary: bytes, license_text: bytes) -> None:
    monkeypatch.setitem(setup.DLSS_LINUX, "size", len(binary))
    monkeypatch.setitem(setup.DLSS_LINUX, "sha256", _sha(binary))
    monkeypatch.setitem(setup.DLSS_LICENSE, "size", len(license_text))
    monkeypatch.setitem(setup.DLSS_LICENSE, "sha256", _sha(license_text))


def _patch_xess_pins(monkeypatch, archive: Path, dll: bytes) -> None:
    data = archive.read_bytes()
    monkeypatch.setitem(setup.XESS_ARCHIVE, "size", len(data))
    monkeypatch.setitem(setup.XESS_ARCHIVE, "sha256", _sha(data))
    monkeypatch.setitem(setup.XESS_DLL, "size", len(dll))
    monkeypatch.setitem(setup.XESS_DLL, "sha256", _sha(dll))


def _patch_fsr4_pins(monkeypatch, archive: Path, dll: bytes) -> None:
    data = archive.read_bytes()
    monkeypatch.setitem(setup.FSR4_ARCHIVE, "size", len(data))
    monkeypatch.setitem(setup.FSR4_ARCHIVE, "sha256", _sha(data))
    monkeypatch.setitem(setup.FSR4_DLL, "size", len(dll))
    monkeypatch.setitem(setup.FSR4_DLL, "sha256", _sha(dll))


def _staging_leftovers(parent: Path) -> list[Path]:
    if not parent.is_dir():
        return []
    return [
        path
        for path in parent.iterdir()
        if path.name.startswith(".") and (".staging-" in path.name or "-work-" in path.name)
    ]


def test_list_shows_providers_targets_pins_and_notices(capsys):
    assert setup.main(["list"]) == 0
    output = capsys.readouterr().out

    for provider in ("fsr4", "dlss", "xess"):
        assert provider in output
    assert "rexglue/upscalers" in output
    assert setup.FSR4_ARCHIVE["sha256"] in output
    assert setup.DLSS_LINUX["sha256"] in output
    assert setup.DLSS_WINDOWS["sha256"] in output
    assert setup.XESS_ARCHIVE["sha256"] in output
    assert "LICENSE-GPL-3.0.txt" in output
    assert "LICENSE.txt" in output
    assert "SOURCE-OFFER.md" in output


def test_install_without_accept_license_refuses_before_writing(tmp_path, capsys):
    target = tmp_path / "xess"
    assert setup.main(["install", "xess", "--install-dir", str(target)]) != 0

    captured = capsys.readouterr()
    assert "Intel Simplified Software License" in captured.out
    assert "--accept-license" in captured.err
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_size_mismatch_is_rejected_before_extraction(tmp_path, monkeypatch, capsys):
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, _pe_bytes(), b"license")
    monkeypatch.setitem(setup.XESS_ARCHIVE, "size", archive.stat().st_size + 1)
    monkeypatch.setitem(setup.XESS_ARCHIVE, "sha256", _sha(archive.read_bytes()))
    target = tmp_path / "install" / "xess"

    code = setup.main(
        [
            "install",
            "xess",
            "--accept-license",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
        ]
    )

    assert code != 0
    assert "size mismatch" in capsys.readouterr().err
    assert not target.exists()
    assert not _staging_leftovers(target.parent)


def test_sha256_mismatch_is_rejected_before_extraction(tmp_path, monkeypatch, capsys):
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, _pe_bytes(), b"license")
    monkeypatch.setitem(setup.XESS_ARCHIVE, "size", archive.stat().st_size)
    monkeypatch.setitem(setup.XESS_ARCHIVE, "sha256", "0" * 64)
    target = tmp_path / "install" / "xess"

    code = setup.main(
        [
            "install",
            "xess",
            "--accept-license",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
        ]
    )

    assert code != 0
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not target.exists()


def test_synthetic_zip_installs_atomically_and_verifies(tmp_path, monkeypatch, capsys):
    dll = _pe_bytes()
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, dll, b"synthetic Intel licence\n")
    _patch_xess_pins(monkeypatch, archive, dll)
    target = tmp_path / "install" / "xess"

    code = setup.main(
        [
            "install",
            "xess",
            "--accept-license",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert (target / "libxess.dll").read_bytes() == dll
    assert (target / "LICENSE.txt").is_file()
    assert not _staging_leftovers(target.parent)

    assert setup.main(["verify", "xess", "--install-dir", str(target)]) == 0
    table = capsys.readouterr().out
    assert "xess" in table
    assert "ok" in table


def test_dry_run_does_not_write(tmp_path, monkeypatch, capsys):
    dll = _pe_bytes()
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, dll, b"synthetic Intel licence\n")
    _patch_xess_pins(monkeypatch, archive, dll)
    target = tmp_path / "install" / "xess"

    code = setup.main(
        [
            "install",
            "xess",
            "--accept-license",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
            "--dry-run",
        ]
    )

    assert code == 0
    output = capsys.readouterr().out
    assert "dry run" in output
    assert "no files were written" in output
    assert not target.exists()
    assert not (tmp_path / "install").exists()


def test_failed_install_leaves_an_existing_install_untouched(tmp_path, monkeypatch, capsys):
    target = tmp_path / "install" / "xess"
    target.mkdir(parents=True)
    (target / "sentinel").write_text("keep me", encoding="utf-8")
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, _pe_bytes(), b"license")
    monkeypatch.setitem(setup.XESS_ARCHIVE, "size", archive.stat().st_size)
    monkeypatch.setitem(setup.XESS_ARCHIVE, "sha256", "0" * 64)

    code = setup.main(
        [
            "install",
            "xess",
            "--accept-license",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
        ]
    )

    assert code != 0
    assert (target / "sentinel").read_text(encoding="utf-8") == "keep me"
    assert not _staging_leftovers(target.parent)


def test_verify_rejects_a_corrupt_binary(tmp_path, monkeypatch, capsys):
    dll = _pe_bytes()
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, dll, b"license")
    _patch_xess_pins(monkeypatch, archive, dll)
    target = tmp_path / "install" / "xess"
    assert (
        setup.main(
            [
                "install",
                "xess",
                "--accept-license",
                "--archive",
                str(archive),
                "--install-dir",
                str(target),
            ]
        )
        == 0
    )

    (target / "libxess.dll").write_bytes(b"MZ")

    assert setup.main(["verify", "xess", "--install-dir", str(target)]) != 0
    table = capsys.readouterr().out
    assert "FAILED" in table
    assert "size mismatch" in table


def test_synthetic_fsr4_tar_installs_with_prebuilt_source(tmp_path, monkeypatch, capsys):
    dll = b"synthetic signed AMD DLL"
    archive = tmp_path / "FidelityFX-SDK-v2.4.0.tar.gz"
    _write_sdk_tar(archive, dll, b"synthetic AMD licence\n")
    _patch_fsr4_pins(monkeypatch, archive, dll)

    source = tmp_path / "fsr4-vk"
    assets = source / "fsr4-assets"
    assets.mkdir(parents=True)
    (assets / "dummy.bin").write_bytes(b"asset")
    (source / "libamd_fidelityfx_upscaler_vk.so").write_bytes(_elf64_bytes())
    (source / "LICENSE").write_text("GPL-3.0 synthetic\n", encoding="utf-8")
    target = tmp_path / "install" / "fsr4"

    code = setup.main(
        [
            "install",
            "fsr4",
            "--accept-license",
            "--archive",
            str(archive),
            "--fsr4-vk-src",
            str(source),
            "--install-dir",
            str(target),
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert (target / "libamd_fidelityfx_upscaler_vk.so").read_bytes() == _elf64_bytes()
    assert (target / "fsr4-assets" / "dummy.bin").is_file()
    assert (target / "LICENSE-GPL-3.0.txt").read_text(encoding="utf-8") == "GPL-3.0 synthetic\n"
    assert (target / "LICENSE-AMD-FidelityFX-SDK.md").is_file()
    assert (target / "SOURCE-OFFER.md").is_file()
    assert not _staging_leftovers(target.parent)

    assert setup.main(["verify", "fsr4", "--install-dir", str(target)]) == 0
    assert "fsr4" in capsys.readouterr().out


def test_list_includes_exact_urls_hashes_and_builtin_sgsr2(capsys):
    assert setup.main(["list"]) == 0
    output = capsys.readouterr().out

    assert "SGSR 2" in output
    assert "built-in BSD-3-Clause shaders" in output
    assert "no setup or external download required" in output
    for info in (
        setup.FSR4_ARCHIVE,
        setup.FSR4_LICENSE,
        setup.DLSS_LINUX,
        setup.DLSS_WINDOWS,
        setup.DLSS_LICENSE,
        setup.XESS_ARCHIVE,
        setup.XESS_LICENSE,
    ):
        assert info["url"] in output
        assert info["sha256"] in output


def test_show_license_from_archive_prints_verbatim_text(tmp_path, capsys):
    license_text = b"synthetic Intel licence\nsecond line without a trailing newline"
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, _pe_bytes(), license_text)

    assert setup.main(["show-license", "xess", "--archive", str(archive)]) == 0
    output = capsys.readouterr().out

    assert setup.XESS_LICENSE["url"] in output
    assert setup.XESS_LICENSE["sha256"] in output
    assert str(setup.XESS_LICENSE["size"]) in output
    assert "--- BEGIN LICENSE ---" in output
    assert license_text.decode("utf-8") in output


def test_show_license_dlss_reads_a_sibling_license(tmp_path, capsys):
    binary = tmp_path / setup.DLSS_LINUX["name"]
    binary.write_bytes(_elf64_bytes())
    license_text = b"synthetic NVIDIA sibling licence\n"
    (tmp_path / "LICENSE.txt").write_bytes(license_text)

    assert setup.main(["show-license", "dlss", "--archive", str(binary)]) == 0
    output = capsys.readouterr().out

    assert license_text.decode("utf-8") in output
    assert "no network access" in output


def test_show_license_downloads_and_hash_verifies(monkeypatch, capsys):
    license_text = b"synthetic XeSS licence fetched over the network\n"
    monkeypatch.setitem(setup.XESS_LICENSE, "size", len(license_text))
    monkeypatch.setitem(setup.XESS_LICENSE, "sha256", _sha(license_text))
    monkeypatch.setattr(
        setup.urllib.request,
        "urlopen",
        lambda url, timeout=120: _FakeResponse(license_text),
    )

    assert setup.main(["show-license", "xess"]) == 0
    output = capsys.readouterr().out

    assert license_text.decode("utf-8") in output
    assert "downloaded and hash-verified" in output


def test_show_license_rejects_a_hash_mismatch(monkeypatch, capsys):
    license_text = b"synthetic XeSS licence fetched over the network\n"
    monkeypatch.setitem(setup.XESS_LICENSE, "size", len(license_text))
    monkeypatch.setitem(setup.XESS_LICENSE, "sha256", "0" * 64)
    monkeypatch.setattr(
        setup.urllib.request,
        "urlopen",
        lambda url, timeout=120: _FakeResponse(license_text),
    )

    assert setup.main(["show-license", "xess"]) != 0
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_interactive_i_accept_installs(tmp_path, monkeypatch, capsys):
    dll = _pe_bytes()
    archive = tmp_path / "XeSS_SDK_3.0.2.zip"
    _write_xess_zip(archive, dll, b"license\n")
    _patch_xess_pins(monkeypatch, archive, dll)
    target = tmp_path / "install" / "xess"
    prompts = []

    monkeypatch.setattr(setup, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": prompts.append(prompt) or "I ACCEPT"
    )

    code = setup.main(
        [
            "install",
            "xess",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert prompts == ['Type "I ACCEPT" to accept these terms and continue: ']
    assert (target / "libxess.dll").is_file()


@pytest.mark.parametrize("answer", ["yes", ""])
def test_interactive_wrong_answer_is_rejected(tmp_path, monkeypatch, answer):
    target = tmp_path / "install" / "xess"
    monkeypatch.setattr(setup, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)

    code = setup.main(["install", "xess", "--install-dir", str(target)])

    assert code == 2
    assert not target.exists()


def test_non_tty_fails_closed_without_prompting(tmp_path, monkeypatch, capsys):
    target = tmp_path / "install" / "xess"
    monkeypatch.setattr(setup, "_stdin_is_interactive", lambda: False)

    def must_not_prompt(prompt=""):
        raise AssertionError("non-TTY installs must not prompt")

    monkeypatch.setattr("builtins.input", must_not_prompt)

    assert setup.main(["install", "xess", "--install-dir", str(target)]) == 2
    captured = capsys.readouterr()
    assert "--accept-license" in captured.err
    assert "show-license" in captured.out
    assert not target.exists()


def test_dlss_downloads_the_license_before_the_binary(tmp_path, monkeypatch, capsys):
    binary = _elf64_bytes() * 2
    license_text = b"synthetic NVIDIA licence\n"
    _patch_dlss_pins(monkeypatch, binary, license_text)
    calls = []

    def fake_download(url, destination, expected_size, expected_sha256, label):
        calls.append((url, Path(destination).name))
        data = license_text if url == setup.DLSS_LICENSE["url"] else binary
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        setup.verify_pinned(destination, expected_size, expected_sha256, label)
        return destination

    monkeypatch.setattr(setup, "download", fake_download)
    target = tmp_path / "install" / "dlss"

    code = setup.main(
        ["install", "dlss", "--accept-license", "--install-dir", str(target)]
    )

    assert code == 0, capsys.readouterr().err
    assert [url for url, _ in calls] == [
        setup.DLSS_LICENSE["url"],
        setup.DLSS_LINUX["url"],
    ]
    assert [name for _, name in calls] == [
        setup.DLSS_LICENSE["name"],
        setup.DLSS_LINUX["name"],
    ]


def test_dlss_archive_with_both_files_makes_zero_network_calls(
    tmp_path, monkeypatch, capsys
):
    binary = _elf64_bytes()
    license_text = b"synthetic NVIDIA licence\n"
    archive = tmp_path / "dlss.zip"
    _write_dlss_zip(archive, binary, license_text)
    _patch_dlss_pins(monkeypatch, binary, license_text)

    def no_network(*args, **kwargs):
        raise AssertionError("network access is not allowed")

    monkeypatch.setattr(setup.urllib.request, "urlopen", no_network)
    monkeypatch.setattr(setup, "download", no_network)
    target = tmp_path / "install" / "dlss"

    code = setup.main(
        [
            "install",
            "dlss",
            "--accept-license",
            "--archive",
            str(archive),
            "--install-dir",
            str(target),
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert (target / setup.DLSS_LINUX["name"]).read_bytes() == binary
    assert (target / "LICENSE.txt").read_bytes() == license_text


def test_no_download_without_an_archive_fails_before_any_download(
    tmp_path, monkeypatch, capsys
):
    def no_network(*args, **kwargs):
        raise AssertionError("network access is not allowed")

    monkeypatch.setattr(setup, "download", no_network)
    monkeypatch.setattr(setup.urllib.request, "urlopen", no_network)

    code = setup.main(
        [
            "install",
            "xess",
            "--accept-license",
            "--no-download",
            "--install-dir",
            str(tmp_path / "install" / "xess"),
        ]
    )

    assert code == 1
    assert "--no-download" in capsys.readouterr().err

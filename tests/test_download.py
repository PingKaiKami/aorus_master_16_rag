"""下載腳本的解壓縮：重跑不覆蓋完整檔案、修復損壞檔案、中斷時不留下半個檔案。"""

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "download", Path(__file__).parents[1] / "scripts" / "download.py"
)
download = importlib.util.module_from_spec(_spec)
sys.modules["download"] = download  # dataclass 需要從 sys.modules 找到模組
_spec.loader.exec_module(download)

FILES = {"small.dll": b"abc" * 10, "big.dll": bytes(range(256)) * 5000}


@pytest.fixture()
def archive(tmp_path):
    path = tmp_path / "engine.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in FILES.items():
            z.writestr(name, data)
    return path


def test_extracts_every_file(archive, tmp_path):
    out = tmp_path / "bin"
    download.extract(archive, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == FILES


def test_rerun_keeps_complete_files(archive, tmp_path, capsys):
    out = tmp_path / "bin"
    download.extract(archive, out)
    mtime = (out / "big.dll").stat().st_mtime_ns
    download.extract(archive, out)
    assert (out / "big.dll").stat().st_mtime_ns == mtime
    assert "寫入 0 個，2 個已完整" in capsys.readouterr().out


def test_truncated_file_is_repaired(archive, tmp_path):
    out = tmp_path / "bin"
    download.extract(archive, out)
    (out / "big.dll").write_bytes(FILES["big.dll"][:1000])
    download.extract(archive, out)
    assert (out / "big.dll").read_bytes() == FILES["big.dll"]


def test_interrupt_leaves_existing_file_and_no_partial(archive, tmp_path, monkeypatch):
    out = tmp_path / "bin"
    download.extract(archive, out)
    (out / "big.dll").write_bytes(b"old")  # 需要重寫的檔案

    def interrupted(*_):
        raise KeyboardInterrupt

    # 檢查既有檔案照常進行；只在寫入新檔途中模擬 Ctrl+C
    real = download.zlib.crc32
    monkeypatch.setattr(download, "crc32_of", lambda p: real(p.read_bytes()))
    monkeypatch.setattr(download.zlib, "crc32", interrupted)
    with pytest.raises(KeyboardInterrupt):
        download.extract(archive, out)
    assert (out / "big.dll").read_bytes() == b"old"
    assert not list(out.glob("*.part"))


def test_rejects_paths_outside_the_folder(tmp_path):
    path = tmp_path / "evil.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("../outside.dll", b"x")
    with pytest.raises(SystemExit):
        download.extract(path, tmp_path / "bin")
    assert not (tmp_path / "outside.dll").exists()


# --- Linux 版 .tar.gz --------------------------------------------------------


def _tar(path, members):
    """members：(名稱, 內容) 或 (名稱, None, 連結目標)。"""
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as t:
        for name, data, *link in members:
            info = tarfile.TarInfo(name)
            info.mtime = 1_700_000_000
            if link:
                info.type, info.linkname = tarfile.SYMTYPE, link[0]
                t.addfile(info)
            else:
                info.size, info.mode = len(data), 0o755
                t.addfile(info, io.BytesIO(data))
    return path


def test_tar_strips_top_folder_and_reruns_without_rewriting(tmp_path, capsys):
    archive = _tar(tmp_path / "engine.tar.gz", [(f"llama-b1/{n}", d) for n, d in FILES.items()])
    out = tmp_path / "bin"
    download.extract_tar(archive, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == FILES
    mtime = (out / "big.dll").stat().st_mtime_ns
    download.extract_tar(archive, out)
    assert (out / "big.dll").stat().st_mtime_ns == mtime
    assert "寫入 0 個，2 個已完整" in capsys.readouterr().out


def test_tar_repairs_truncated_file(tmp_path):
    archive = _tar(tmp_path / "engine.tar.gz", [(f"top/{n}", d) for n, d in FILES.items()])
    out = tmp_path / "bin"
    download.extract_tar(archive, out)
    (out / "big.dll").write_bytes(FILES["big.dll"][:1000])
    download.extract_tar(archive, out)
    assert (out / "big.dll").read_bytes() == FILES["big.dll"]


def test_tar_rejects_paths_outside_the_folder(tmp_path):
    archive = _tar(tmp_path / "evil.tar.gz", [("top/../../outside.so", b"x")])
    with pytest.raises(Exception):
        download.extract_tar(archive, tmp_path / "bin")
    assert not (tmp_path / "outside.so").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows 建立符號連結需要額外權限")
def test_tar_keeps_library_symlinks_inside_the_folder(tmp_path):
    archive = _tar(
        tmp_path / "engine.tar.gz",
        [("top/libggml.so.1.2.0", b"lib"), ("top/libggml.so.1", None, "libggml.so.1.2.0")],
    )
    out = tmp_path / "bin"
    download.extract_tar(archive, out)
    assert (out / "libggml.so.1").read_bytes() == b"lib"
    evil = _tar(tmp_path / "evil.tar.gz", [("top/escape", None, "../../etc/passwd")])
    with pytest.raises(Exception):
        download.extract_tar(evil, tmp_path / "bin2")


def test_platform_picks_an_engine_for_windows_and_linux():
    assert {"windows-x86_64", "linux-x86_64"} <= download.ENGINES.keys()
    for assets in download.ENGINES.values():
        assert any(a.path.name.startswith("cudart") for a in assets)

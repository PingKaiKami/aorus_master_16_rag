"""下載固定版本的推論引擎與模型，並核對 SHA-256。已存在且正確的檔案會略過。

用法：uv run python scripts/download.py            # 全部
      uv run python scripts/download.py qwen3.5-4b  # 只下載名稱符合的項目
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_TAG = "b13146"
ENGINE_DIR = ROOT / "bin" / f"llama-{LLAMA_TAG}"
MODEL_DIR = ROOT / "models"
CHUNK = 1 << 20


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str
    size: int
    folder: Path

    @property
    def path(self) -> Path:
        return self.folder / self.url.rsplit("/", 1)[1]


def _engine(name: str, sha256: str, size: int) -> Asset:
    base = "https://github.com/ggml-org/llama.cpp/releases/download"
    return Asset(f"{base}/{LLAMA_TAG}/{name}", sha256, size, ENGINE_DIR)


def _model(repo: str, revision: str, name: str, sha256: str, size: int) -> Asset:
    return Asset(
        f"https://huggingface.co/{repo}/resolve/{revision}/{name}", sha256, size, MODEL_DIR
    )


ASSETS = [
    # CUDA 12.4 版：CUDA 13 不支援 Pascal（GTX 10 系列）
    _engine(
        f"llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
        "e37933603b409a1e0d92e13ae335a8e06986300c72e930d7571174141dff4ca0",
        377601578,
    ),
    _engine(
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        391443627,
    ),
    _model(
        "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "370f27d7550e0def9b39c1f16d3fbaa13aa67728",
        "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        639150592,
    ),
    _model(
        "unsloth/Qwen3.5-2B-GGUF",
        "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        "Qwen3.5-2B-Q4_K_M.gguf",
        "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
        1280835840,
    ),
    _model(
        "unsloth/gemma-4-E2B-it-qat-GGUF",
        "66a399f68ddd113b06dff02fca9523e55465d11d",
        "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
        "e531007218dfab990486a5de7676a6932d6ea8dea233d1f698d7c21cf8a16889",
        2620370976,
    ),
    _model(
        "unsloth/Qwen3.5-4B-GGUF",
        "e87f176479d0855a907a41277aca2f8ee7a09523",
        "Qwen3.5-4B-Q4_K_M.gguf",
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        2740937888,
    ),
]


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(asset: Asset) -> None:
    path = asset.path
    if path.exists() and path.stat().st_size == asset.size and sha256_of(path) == asset.sha256:
        print(f"已存在  {path.name}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    print(f"下載中  {path.name}（{asset.size / 1e6:.0f} MB）", flush=True)
    request = urllib.request.Request(asset.url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        while block := response.read(CHUNK):
            out.write(block)
            digest.update(block)
    if digest.hexdigest() != asset.sha256:
        part.unlink()
        raise SystemExit(f"雜湊值不符，已刪除：{path.name}")
    part.replace(path)
    print(f"已核對  {path.name}", flush=True)


def crc32_of(path: Path) -> int:
    crc = 0
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            crc = zlib.crc32(block, crc)
    return crc


def extract(archive_path: Path, folder: Path) -> None:
    """解壓縮，但不覆蓋已完整的檔案，並先寫到暫存檔再換名。

    直接用 extractall 會每次重寫全部檔案；中途中斷時，正在寫的檔案只剩一部分。
    例如 ggml-cuda.dll 被截斷時，llama.cpp 不會報錯，而是默默改用 CPU。
    """
    root = folder.resolve()
    written = kept = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            target = (folder / info.filename).resolve()
            if not target.is_relative_to(root):
                raise SystemExit(f"壓縮檔內含不安全的路徑：{info.filename}")
            if target.exists() and target.stat().st_size == info.file_size and crc32_of(target) == info.CRC:
                kept += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            try:
                crc = 0
                with archive.open(info) as source, part.open("wb") as out:
                    while block := source.read(CHUNK):
                        out.write(block)
                        crc = zlib.crc32(block, crc)
                if crc != info.CRC:
                    raise SystemExit(f"解壓縮內容不符：{info.filename}")
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)
            written += 1
    print(f"已解壓  {archive_path.name}（寫入 {written} 個，{kept} 個已完整而略過）", flush=True)


def main() -> None:
    wanted = [a.lower() for a in sys.argv[1:]]
    for asset in ASSETS:
        if wanted and not any(w in asset.path.name.lower() for w in wanted):
            continue
        fetch(asset)
        if asset.path.suffix == ".zip":
            extract(asset.path, asset.folder)


if __name__ == "__main__":
    main()

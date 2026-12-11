"""下載固定版本的推論引擎與模型，並核對 SHA-256。已存在且正確的檔案會略過。

用法：uv run python scripts/download.py            # 全部
      uv run python scripts/download.py qwen3.5-4b  # 只下載名稱符合的項目
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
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


def main() -> None:
    wanted = [a.lower() for a in sys.argv[1:]]
    for asset in ASSETS:
        if wanted and not any(w in asset.path.name.lower() for w in wanted):
            continue
        fetch(asset)
        if asset.path.suffix == ".zip":
            with zipfile.ZipFile(asset.path) as archive:
                archive.extractall(asset.folder)


if __name__ == "__main__":
    main()

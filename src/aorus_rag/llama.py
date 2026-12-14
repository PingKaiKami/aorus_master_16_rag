"""啟動 llama.cpp server 並以標準函式庫呼叫，不依賴任何 RAG 或 LLM 框架。"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_EXE = "llama-server.exe" if sys.platform == "win32" else "llama-server"
SERVER = Path(os.environ.get("LLAMA_SERVER", ROOT / "bin" / "llama-b13146" / _EXE))
MODEL_DIR = ROOT / "models"


@functools.cache
def gpu_devices(server: Path = SERVER) -> list[str]:
    """llama-server 能使用的 GPU。

    CUDA 函式庫缺少或版本不符時，llama.cpp 不會報錯，而是默默改用 CPU，
    速度與顯示記憶體的量測就全部失準，因此啟動前先確認。
    """
    result = subprocess.run(
        [str(server), "--list-devices"], capture_output=True, text=True, timeout=120, errors="replace"
    )
    lines = (result.stdout + result.stderr).splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("Available devices")), len(lines))
    return [line.strip() for line in lines[start + 1 :] if ":" in line]


class LlamaServer:
    """以 context manager 管理 server 生命週期，確保結束時釋放 VRAM。"""

    def __init__(self, model: str, port: int, args: list[str], name: str) -> None:
        self.model, self.port, self.args, self.name = model, port, args, name
        self.url = f"http://127.0.0.1:{port}"
        self.log = ROOT / "logs" / f"{name}.log"
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> LlamaServer:
        model_path = MODEL_DIR / self.model
        for path in (SERVER, model_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} 不存在，請先執行 scripts/download.py")
        if self._healthy():
            raise RuntimeError(f"連接埠 {self.port} 已有 server 在執行")
        if "-ngl" in self.args and not gpu_devices(SERVER):
            raise RuntimeError(
                f"{SERVER.name} 找不到可用的 GPU，會改用 CPU 執行。請確認已安裝 NVIDIA 驅動程式"
                "（Colab 請選擇 GPU 執行階段），並以 scripts/download.py 下載完整的推論引擎與 CUDA 函式庫。"
            )
        self.log.parent.mkdir(exist_ok=True)
        with self.log.open("wb") as out:
            self.process = subprocess.Popen(
                [str(SERVER), "-m", str(model_path), "--host", "127.0.0.1",
                 "--port", str(self.port), "--offline", "--no-webui", *self.args],
                stdout=out, stderr=subprocess.STDOUT,
            )  # fmt: skip
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.name} 啟動失敗，見 {self.log}")
            if self._healthy():
                return self
            time.sleep(0.1)
        self.__exit__()
        raise TimeoutError(f"{self.name} 未在時限內就緒，見 {self.log}")

    def __exit__(self, *_) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(15)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=1) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def post(self, path: str, body: dict, timeout: float = 120):
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(request, timeout=timeout)

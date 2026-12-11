"""占住 GPU 的 VRAM，讓剩餘可用空間接近 4GB，用來在大顯存機器上模擬 4GB 環境。

用法：uv run python scripts/vram_ballast.py --leave 4096   （按 Ctrl+C 釋放）
注意：Windows 的 WDDM 在 VRAM 不足時可能改用系統記憶體而不報錯，因此「沒有當掉」
不代表符合限制，必須同時看 bench_models.py 量到的實際占用與速度是否下降。
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time

MIB = 1 << 20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leave", type=int, default=4096, help="保留多少 MiB 可用")
    args = ap.parse_args()

    cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")

    def call(name: str, *a) -> None:
        if code := getattr(cuda, name)(*a):
            raise SystemExit(f"{name} 失敗，CUDA 錯誤碼 {code}")

    device, context = ctypes.c_int(), ctypes.c_void_p()
    call("cuInit", 0)
    call("cuDeviceGet", ctypes.byref(device), 0)
    call("cuCtxCreate_v2", ctypes.byref(context), 0, device)

    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
    need = free.value - args.leave * MIB
    if need <= 0:
        raise SystemExit(f"目前只剩 {free.value // MIB} MiB，不需要占用")

    while need > 0:
        size = min(need, 256 * MIB)
        pointer = ctypes.c_uint64()
        call("cuMemAlloc_v2", ctypes.byref(pointer), ctypes.c_size_t(size))
        call("cuMemsetD8_v2", pointer, ctypes.c_ubyte(0), ctypes.c_size_t(size))
        need -= size
    call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
    print(f"ready 剩餘 {free.value // MIB} / {total.value // MIB} MiB", flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

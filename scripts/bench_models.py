"""比較候選生成模型：VRAM、RAM、TTFT、TPS，以及規格題答對率與簡體字混入。

檢索尚未實作，因此每題直接給「正確欄位＋3 個干擾欄位」，只評估模型本身。
用法：uv run python scripts/bench_models.py [--only qwen3.5-4b] [--ctx 4096] [--out 檔名.json]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "bin" / "llama-b13146" / "llama-server.exe"
MODELS = ["Qwen3.5-4B-Q4_K_M", "gemma-4-E2B-it-qat-UD-Q4_K_XL", "Qwen3.5-2B-Q4_K_M"]
PORT = 18080
URL = f"http://127.0.0.1:{PORT}"

SYSTEM = (
    "你是 GIGABYTE AORUS MASTER 16 AM6H 筆電的硬體助手。只能根據「產品資料」回答，"
    "資料沒有的內容要直接說資料中沒有提供，不可推測。"
    "使用者用中文或中英混合提問時，以臺灣繁體中文回答；用英文提問時，以英文回答。"
    "回答要簡短，並保留規格的原始數值與單位。"
)

# (問題, 正確欄位, 答案須符合的所有正規表示式)
NO_DATA = r"沒有(提供|提及|相關|說明|列出|記載|標示|資訊)|未(提供|提及|列出|說明|記載|標示)|無(相關|提供)|無法(確認|得知|提供)|not (provide|specif|mention|includ|list|state|available)|n't (provide|specif|mention|includ|list|state)|no information"
QUESTIONS = [
    ("這台筆電的電池容量是多少？", "battery", [r"99\s*Wh"]),
    ("BYH 搭載哪一款顯示卡？顯示記憶體多大？", "gpu", [r"5080", r"16\s*GB"]),
    ("BXH 的 GPU 最大功耗是多少瓦？", "gpu", [r"140\s*W"]),
    ("三個型號的顯示卡分別是什麼？", "gpu", [r"5090", r"5080", r"5070\s*Ti"]),
    ("Thunderbolt 5 在機身哪一側？", "ports", [r"左|left"]),
    ("螢幕 refresh rate 多少？是不是 OLED panel？", "display", [r"240\s*Hz", r"OLED"]),
    ("How many M.2 slots does it have, and which PCIe generations?", "storage", [r"Gen\s*5", r"Gen\s*4"]),
    ("What is the maximum supported RAM?", "memory", [r"64\s*GB"]),
    ("這台支援 WiFi 7 嗎？藍牙版本是多少？", "communications", [r"5\.4", r"支援|是的|Wi-?Fi\s*7"]),
    ("變壓器幾瓦？", "adapter", [r"330\s*W"]),
    ("這台筆電賣多少錢？", "weight", [NO_DATA]),
    ("How many hours does the battery last?", "battery", [NO_DATA]),
    # 較難：計算、比較、錯誤前提、容易過度推論、資料未提供的功能
    ("BZH 的顯示記憶體比 BYH 多多少？", "gpu", [r"(?<!\d)8\s*GB"]),
    ("BYH 跟 BZH 的最大功耗一樣嗎？", "gpu", [r"175\s*W", r"一樣|相同|皆|都[是為]|同為"]),
    ("Which model has the lowest maximum graphics power?", "gpu", [r"BXH", r"140\s*W"]),
    ("BXH 搭載的 RTX 5090 最大功耗是多少？", "gpu", [r"5070\s*Ti"]),
    ("右側的 Type-C 是 Thunderbolt 5 嗎？", "ports", [r"(Thunderbolt™?|TB)\s*4"]),
    ("總共有幾個 USB Type-A？", "ports", [r"2|兩|二"]),
    ("Does it have an SD card slot?", "ports", [r"Micro\s*SD"]),
    ("這台出廠就內建 64GB 記憶體嗎？", "memory", [r"最高|最大|上限|up to|沒有(提供|說明)|未(提供|說明)"]),
    ("Can the RAM be upgraded? How many slots are there?", "memory", [r"\b2x?\b|two"]),
    ("螢幕是觸控螢幕嗎？", "display", [NO_DATA]),
    ("這台的 GPU 支援 DLSS 4 嗎？", "gpu", [NO_DATA]),
    ("Is the keyboard mechanical?", "keyboard", [NO_DATA]),
]
DISTRACTORS = ["cpu", "webcam", "audio", "keyboard", "dimensions", "os"]

# 常見且在繁體文中不會出現的簡體字
SIMPLIFIED = set("这显储为个处频电带书听说读写图号线时间问应该过还进发现规产网络机两侧宽声压适记忆览统与无从种类约")


def wrong_language(question: str, answer: str) -> bool:
    """英文問題應以英文回答；中文或混合問題的回答若有完整句子，應含中文。"""
    if re.search(r"[\u4e00-\u9fff]", question):
        return not re.search(r"[\u4e00-\u9fff]", answer) and len(answer.split()) > 6
    return bool(re.search(r"[\u4e00-\u9fff]", answer))


def build_context(spec: dict, key: str, index: int) -> str:
    others = [d for d in DISTRACTORS if d != key]
    keys = [others[(index + i) % len(others)] for i in range(3)]
    keys.insert(index % 4, key)
    fields = {f["key"]: f for f in spec["fields"]}
    blocks = []
    for k in keys:
        f = fields[k]
        groups: dict[str, list[str]] = {}
        for model, value in f["values"].items():
            lines = [(f"[{i['section']}] " if "section" in i else "") + i["text"] for i in value["items"]]
            body = "\n".join(lines + [f"註：{n}" for n in value["notes"]])
            groups.setdefault(body, []).append(model.rsplit(" ", 1)[1])
        for body, models in groups.items():
            blocks.append(f"【{f['label_zh']} {f['label_en']}｜適用型號：{'、'.join(models)}】\n{body}")
    return "\n\n".join(blocks)


def gpu_used() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return int(out.split()[0])


class Sampler(threading.Thread):
    """持續取樣整張卡的 VRAM 用量，記錄峰值。"""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak, self.running = 0, True

    def run(self) -> None:
        while self.running:
            self.peak = max(self.peak, gpu_used())
            time.sleep(0.1)


def wait_ready(process: subprocess.Popen, log: Path, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server 啟動失敗，見 {log}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise TimeoutError("llama-server 未就緒")


def ask(context: str, question: str) -> dict:
    # 只靠系統提示時，小模型看到中文資料會用中文回答英文問題，因此由程式判斷後明確指定
    if not re.search(r"[\u4e00-\u9fff]", question):
        question += "\n(Answer in English.)"
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"產品資料：\n{context}\n\n問題：{question}"},
        ],
        "stream": True,
        "temperature": 0,
        "max_tokens": 256,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{URL}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start, first, text, timings = time.perf_counter(), None, "", {}
    with urllib.request.urlopen(request, timeout=180) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                if piece := choice["delta"].get("content"):
                    first = first or time.perf_counter()
                    text += piece
    if first is None:
        raise RuntimeError(f"模型沒有輸出內容：{question}")
    return {
        "answer": text.strip(),
        "ttft_ms": (first - start) * 1000,
        "total_ms": (time.perf_counter() - start) * 1000,
        "prompt_tokens": timings.get("prompt_n"),
        "output_tokens": timings.get("predicted_n"),
        "tps": timings.get("predicted_per_second"),
    }


def bench(model: str, spec: dict, ctx: int, extra: list[str]) -> dict:
    log = ROOT / "logs" / f"server-{model}.log"
    log.parent.mkdir(exist_ok=True)
    baseline = gpu_used()
    command = [
        str(SERVER), "-m", str(ROOT / "models" / f"{model}.gguf"),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "99", "-c", str(ctx), "-np", "1", "-fit", "off", "-cram", "0",
        "--offline", "--no-webui", "-lv", "4", *extra,
    ]  # fmt: skip
    sampler = Sampler()
    with log.open("wb") as out:
        started = time.perf_counter()
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        try:
            sampler.start()
            wait_ready(process, log)
            load_s = time.perf_counter() - started
            ask("暖機", "請回答：好")
            rows = []
            for i, (question, key, patterns) in enumerate(QUESTIONS):
                row = ask(build_context(spec, key, i), question)
                row["question"] = question
                row["correct"] = all(re.search(p, row["answer"], re.I) for p in patterns)
                row["wrong_language"] = wrong_language(question, row["answer"])
                row["simplified"] = sorted(set(row["answer"]) & SIMPLIFIED)
                rows.append(row)
            memory = psutil.Process(process.pid).memory_info()
        finally:
            sampler.running = False
            process.terminate()
            process.wait(20)
    buffers = re.findall(
        r"(\S+)\s+(model|KV|RS|compute|output)\s+buffer size\s*=\s*([\d.]+) MiB",
        log.read_text("utf-8", "replace"),
    )
    ttft = sorted(r["ttft_ms"] for r in rows)
    return {
        "model": model,
        "ctx": ctx,
        "extra_args": extra,
        "baseline_mib": baseline,
        "vram_peak_mib": sampler.peak - baseline,
        "buffers_mib": [f"{d} {kind} {size}" for d, kind, size in buffers],
        "ram_mib": memory.rss // (1 << 20),
        "load_s": round(load_s, 1),
        "ttft_p50_ms": round(statistics.median(ttft)),
        "ttft_max_ms": round(ttft[-1]),
        "tps_p50": round(statistics.median(r["tps"] for r in rows), 1),
        "prompt_tokens_p50": statistics.median(r["prompt_tokens"] for r in rows),
        "correct": sum(r["correct"] for r in rows),
        "total": len(rows),
        "wrong_language": sum(r["wrong_language"] for r in rows),
        "simplified_answers": sum(bool(r["simplified"]) for r in rows),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--out", default="models.json")
    ap.add_argument("extra", nargs="*", help="-- 之後的參數會直接傳給 llama-server")
    args = ap.parse_args()
    spec = json.loads((ROOT / "data/processed/spec.json").read_text("utf-8"))
    results = []
    for model in MODELS:
        if args.only.lower() not in model.lower():
            continue
        result = bench(model, spec, args.ctx, args.extra)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False), flush=True)
        for r in result["rows"]:
            mark = "O" if r["correct"] else "X"
            flag = f" 簡體{r['simplified']}" if r["simplified"] else ""
            flag += " 語言不符" if r["wrong_language"] else ""
            print(f"  {mark} {r['question']} → {r['answer']!r}{flag}", flush=True)
        time.sleep(3)
    out = ROOT / "benchmarks" / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()

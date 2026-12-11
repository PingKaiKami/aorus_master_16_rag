"""比較 BM25、向量與混合檢索，以及兩個 embedding 模型。

題庫分成 dev（可用來調整）與 test（只看結果，不據此調整）。
Hit@k：前 k 筆包含完整答案所需的所有 chunk 才算命中。
embedding 分別放在 CPU 與 GPU 測量，比較延遲與 VRAM。
用法：uv run python scripts/eval_retrieval.py [--show dev|test]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import psutil

from aorus_rag.chunking import load_chunks
from aorus_rag.embedding import Embedder
from aorus_rag.retrieval import Retriever

QUESTIONS = Path("tests/data/retrieval.jsonl")
OUTPUT = Path("benchmarks/retrieval.json")


def completion_rank(ids: list[str], gold: list[list[str]]) -> int | None:
    """答案所需 chunk 全部出現時的名次；多組答案取最前面的。"""
    ranks = [max(ids.index(g) for g in group) + 1 for group in gold if set(group) <= set(ids)]
    return min(ranks, default=None)


def evaluate(retriever: Retriever, questions: list[dict]) -> dict:
    rows, latency = [], []
    for q in questions:
        start = time.perf_counter()
        hits = retriever.search(q["question"], top_k=len(retriever.chunks))
        latency.append((time.perf_counter() - start) * 1000)
        ids = [h.chunk.id for h in hits]
        rows.append({**q, "rank": completion_rank(ids, q["gold"]), "top4": ids[:4]})
    summary = {"latency_p50_ms": round(statistics.median(latency), 1)}
    for split in ("dev", "test"):
        ranks = [r["rank"] for r in rows if r["split"] == split]
        n = len(ranks)
        summary[split] = {
            "n": n,
            **{f"hit@{k}": round(sum(r is not None and r <= k for r in ranks) / n, 3) for k in (1, 3, 4)},
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        }
    return {"summary": summary, "rows": rows}


def gpu_used() -> int:
    return int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).split()[0])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", choices=["dev", "test"], help="列出該題組前 4 名未命中的題目")
    args = ap.parse_args()
    questions = [json.loads(line) for line in QUESTIONS.read_text("utf-8").splitlines()]
    chunks = load_chunks()
    results = {"bm25": evaluate(Retriever(chunks), questions)}
    for device in ("cpu", "gpu"):
        name, baseline = f"qwen3-0.6b@{device}", gpu_used()
        with Embedder(gpu=device == "gpu") as embedder:
            start = time.perf_counter()
            vectors = embedder.embed_passages([c.search_text for c in chunks])
            index_s = time.perf_counter() - start
            for mode, use_bm25 in (("vector", False), ("hybrid", True)):
                result = evaluate(Retriever(chunks, embedder.embed_query, vectors, use_bm25), questions)
                result["summary"]["index_s"] = round(index_s, 2)
                result["summary"]["vram_mib"] = gpu_used() - baseline
                result["summary"]["ram_mib"] = (
                    psutil.Process(embedder.process.pid).memory_info().rss >> 20
                )
                results[f"{name}/{mode}"] = result
    for name, result in results.items():
        print(name, json.dumps(result["summary"], ensure_ascii=False))
        if args.show:
            for r in result["rows"]:
                if r["split"] == args.show and (r["rank"] is None or r["rank"] > 4):
                    print(f"   X {r['question']} 正解 {r['gold']} 名次 {r['rank']} → {r['top4']}")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()

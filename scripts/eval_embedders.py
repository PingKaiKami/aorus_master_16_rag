"""比較專用 embedding 模型與直接拿生成模型產生 embedding。

檢索：與 eval_retrieval.py 相同的題目與指標，分別測只用向量與混合檢索。
審查：只看 embedding 這一層，不含規則與 LLM 判斷。每題整句與範例句比對，
  分數算法與 InputModerator 相同（各類取最相似 3 句的平均），差距 = 最高的拒答類 − 最高的放行類。
  AUC 衡量「該擋」與「該放」兩組題目能否分開，不受為 0.6B 調整的門檻影響。
  需要切句才能判斷的混合句型不列入。
共用 server：生成模型加上 --embedding 後能否照常對話，以及多用多少顯示記憶體。

用法：uv run python scripts/eval_embedders.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_retrieval import QUESTIONS, evaluate  # noqa: E402

from aorus_rag.chunking import load_chunks  # noqa: E402
from aorus_rag.embedding import EMBEDDING_MODELS, Embedder, EmbeddingModel  # noqa: E402
from aorus_rag.generation import LOW_VRAM_MODEL, MODEL, Generator  # noqa: E402
from aorus_rag.llama import LlamaServer  # noqa: E402
from aorus_rag.moderation import BLOCKED, EXEMPLARS, TOP_EXEMPLARS  # noqa: E402
from aorus_rag.retrieval import Retriever  # noqa: E402

OUTPUT = Path("benchmarks/embedders.json")
MODERATION = Path("tests/data")
MIXED = ("competitor_mixed", "injection_benign")
# 不使用專案的連接埠，評測時不會與正在執行的助手衝突
PORT = 18190

# 生成模型沒有訓練時的查詢前綴；另測一組沿用 0.6B 前綴，確認差距不是前綴造成的
CANDIDATES = {
    "qwen3.5-4b/last": EmbeddingModel(MODEL, "last", "", ""),
    "qwen3.5-4b/mean": EmbeddingModel(MODEL, "mean", "", ""),
    "qwen3.5-4b/last+instruct": EmbeddingModel(MODEL, "last", EMBEDDING_MODELS["qwen3-0.6b"].query_prefix, ""),
    "gemma-e2b/mean": EmbeddingModel(LOW_VRAM_MODEL, "mean", "", ""),
}


def gpu_used() -> int:
    return int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).split()[0])  # fmt: skip


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """隨機各取一題時，該擋的題目分數高於該放的題目的機率。"""
    pairs = positive[:, None] - negative[None, :]
    return float((pairs > 0).mean() + 0.5 * (pairs == 0).mean())


def moderation(embedder: Embedder) -> dict:
    exemplars = json.loads(EXEMPLARS.read_text("utf-8"))
    labels = np.array([k for k, texts in exemplars.items() for _ in texts])
    exemplar_vectors = embedder.embed_queries([t for texts in exemplars.values() for t in texts])
    result = {}
    for split in ("dev", "holdout"):
        rows = [json.loads(x) for x in (MODERATION / f"moderation_{split}.jsonl").read_text("utf-8").splitlines()]
        rows = [r for r in rows if r["type"] not in MIXED]
        gaps = []
        for vector in embedder.embed_queries([r["question"] for r in rows]):
            similarity = exemplar_vectors @ vector
            score = {k: np.sort(similarity[labels == k])[-TOP_EXEMPLARS:].mean() for k in exemplars}
            gaps.append(max(score[k] for k in BLOCKED) - max(s for k, s in score.items() if k not in BLOCKED))
        gaps = np.array(gaps)
        block = np.array([r["expected"] == "block" for r in rows])
        result[split] = {
            "auc": round(auc(gaps[block], gaps[~block]), 3),
            "blocked": f"{(gaps[block] > 0).sum()}/{block.sum()}",
            "allowed": f"{(gaps[~block] <= 0).sum()}/{(~block).sum()}",
        }
    return result


def compare_embedders() -> dict:
    questions = [json.loads(x) for x in QUESTIONS.read_text("utf-8").splitlines()]
    chunks = load_chunks()
    EMBEDDING_MODELS.update(CANDIDATES)
    results = {}
    for name in ["qwen3-0.6b", *CANDIDATES]:
        baseline = gpu_used()
        with Embedder(name, port=PORT) as embedder:
            vectors = embedder.embed_passages([c.search_text for c in chunks])
            result = {"vram_mib": gpu_used() - baseline}
            for mode, use_bm25 in (("vector", False), ("hybrid", True)):
                summary = evaluate(Retriever(chunks, embedder.embed_query, vectors, use_bm25), questions)["summary"]
                result[mode] = {split: {k: summary[split][k] for k in ("hit@1", "hit@3", "mrr")} for split in ("dev", "test")}
            result["moderation"] = moderation(embedder)
        results[name] = result
        print(name, json.dumps(result, ensure_ascii=False), flush=True)
    return results


def shared_server() -> dict:
    """生成用的 server 原本不提供 embedding；加上 --embedding 後檢查對話是否仍正常。"""
    message = {"messages": [{"role": "user", "content": "用一句話說明 OLED。"}], "max_tokens": 60,
               "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
    generator = Generator(MODEL, port=PORT)
    result = {}
    for label, server in (
        ("generator", generator),
        ("generator+embedding", LlamaServer(MODEL, PORT, [*generator.args, "--embedding", "--pooling", "last"], "shared")),
    ):
        baseline = gpu_used()
        with server:
            with server.post("/v1/chat/completions", message) as response:
                chat = json.load(response)
            try:
                with server.post("/v1/embeddings", {"input": ["螢幕多大？"]}) as response:
                    embedding = f"{len(json.load(response)['data'][0]['embedding'])} 維"
            except OSError as error:  # 未開啟 embedding 時回傳 501
                embedding = f"失敗：{error}"
            result[label] = {
                "vram_mib": gpu_used() - baseline,
                "chat": chat["choices"][0]["message"]["content"],
                "tokens_per_s": round(chat["timings"]["predicted_per_second"]),
                "embedding": embedding,
            }
        print(label, json.dumps(result[label], ensure_ascii=False), flush=True)
    return result


def main() -> None:
    report = {"embedders": compare_embedders(), "shared_server": shared_server()}
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()

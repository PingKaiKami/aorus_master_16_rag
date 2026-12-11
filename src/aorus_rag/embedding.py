"""以 llama.cpp 計算 embedding，並快取文件向量。

曾評估 multilingual-e5-small，但取得的 GGUF 轉檔分詞器損壞（常見英文詞變成未知詞），
檢索結果無效，因此不列入。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from aorus_rag.llama import ROOT, LlamaServer

INDEX_DIR = ROOT / "data" / "index"


@dataclass(frozen=True)
class EmbeddingModel:
    file: str
    pooling: str
    query_prefix: str  # 模型訓練時使用的前綴，省略會降低檢索品質
    passage_prefix: str
    suffix: str = ""


EMBEDDING_MODELS = {
    "qwen3-0.6b": EmbeddingModel(
        "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "last",
        "Instruct: Given a question about a laptop, retrieve the specification "
        "or term explanation that answers it\nQuery:",
        "",
    ),
}


class Embedder(LlamaServer):
    def __init__(
        self, name: str = "qwen3-0.6b", gpu: bool = True, port: int = 18091, threads: int = 4
    ) -> None:
        device = ["-ngl", "99", "-fit", "off"] if gpu else ["--device", "none"]
        self.config = EMBEDDING_MODELS[name]
        self._recent: dict[str, np.ndarray] = {}
        super().__init__(
            self.config.file,
            port,
            ["--embedding", "--pooling", self.config.pooling, *device,
             "-c", "1024", "-b", "1024", "-ub", "1024", "-np", "1", "-t", str(threads)],
            f"embedding-{name}",
        )  # fmt: skip

    def _embed(self, texts: list[str]) -> np.ndarray:
        with self.post("/v1/embeddings", {"input": texts}) as response:
            data = json.load(response)["data"]
        vectors = np.array(
            [d["embedding"] for d in sorted(data, key=lambda d: d["index"])], dtype=np.float32
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        vectors = self._embed([self.config.query_prefix + t for t in texts])
        self._recent = dict(zip(texts, vectors))
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        """審查與檢索共用同一個向量，通過審查的問題不必重算。"""
        if (cached := self._recent.get(text)) is not None:
            return cached
        return self.embed_queries([text])[0]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.config.passage_prefix + t for t in texts])

    def index_passages(self, texts: list[str]) -> np.ndarray:
        """向量以「模型設定＋全部文字」的雜湊值命名，任何一項改變都會重新計算。"""
        key = hashlib.sha256(repr((self.config, texts)).encode()).hexdigest()[:16]
        path = INDEX_DIR / f"{key}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        vectors = self.embed_passages(texts)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

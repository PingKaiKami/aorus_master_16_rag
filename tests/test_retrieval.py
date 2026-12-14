"""切塊與檢索邏輯測試。不需要模型：向量以固定值代替。"""

import json
from pathlib import Path

import numpy as np
import pytest

from aorus_rag.chunking import GLOSSARY, SPEC, load_chunks
from aorus_rag.retrieval import BM25, Retriever, normalize, rrf, tokenize


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


def ids(hits):
    return [h.chunk.id for h in hits]


def test_identical_specs_are_merged_and_gpu_is_split(chunks):
    spec = {c.id: c for c in chunks if c.source == "spec"}
    assert spec["spec:battery"].models == ("BZH", "BYH", "BXH")
    assert spec["spec:gpu-bxh"].models == ("BXH",)
    assert len(spec) == 25  # 16 個共用欄位 + 3 個顯示晶片 + 型號比較 + 未提供項目 + 連接與擴充 + 3 個型號總覽


def test_notes_and_port_sides_survive_chunking(chunks):
    text = {c.id: c.text for c in chunks}
    assert "2x SO-DIMM sockets" in text["spec:memory"]
    left, right = text["spec:ports"].split("右側 Right Side：")
    assert "Thunderbolt™5" in left and "Thunderbolt™4" in right


def test_connectivity_summary_matches_the_spec(chunks):
    """摘要是人工整理的，所以逐項確認規格頁真的有寫。"""
    text = {c.id: c.text for c in chunks}
    left, right = text["spec:ports"].split("右側 Right Side：")
    for fact in ("HDMI 2.1", "Thunderbolt™5", "DisplayPort™ 2.1", "Type-A support USB3.2 Gen2"):
        assert fact in left
    for fact in ("Thunderbolt™4", "DisplayPort™ 1.4", "Type-A support USB3.2 Gen2", "Audio Jack"):
        assert fact in right
    assert "Bluetooth v5.4" in text["spec:communications"]
    assert "2x SO-DIMM" in text["spec:memory"] and "DDR5" in text["spec:memory"]
    assert "1x PCIe Gen5" in text["spec:storage"] and "1x PCIe Gen4x4" in text["spec:storage"]


def test_each_model_has_an_overview_with_every_field(chunks):
    spec = json.loads(SPEC.read_text("utf-8"))
    overviews = {c.models: c for c in chunks if c.id.startswith("spec:overview-")}
    assert set(overviews) == {("BZH",), ("BYH",), ("BXH",)}
    for overview in overviews.values():
        assert [line.split("：")[0] for line in overview.text.splitlines()] == [
            f["label_zh"] for f in spec["fields"]
        ]
    assert "RTX™ 5080" in overviews[("BYH",)].text and "5090" not in overviews[("BYH",)].text
    assert "左側 1 x DC in" in overviews[("BYH",)].text and "右側 1 x Type-A" in overviews[("BYH",)].text


def test_overview_is_found_by_purpose_not_by_content(chunks):
    """總覽塊的內容含所有欄位的字詞；若也拿來比對，單一欄位問題的名額會被它搶走。"""
    overview = next(c for c in chunks if c.id == "spec:overview-byh")
    assert "275HX" not in overview.search_text and "介紹" in overview.search_text
    retriever = Retriever(chunks)
    assert ids(retriever.search("電池容量是多少？"))[0] == "spec:battery"
    assert "spec:overview-byh" in ids(retriever.search("介紹BYH"))


def test_aliases_never_reach_the_prompt(chunks):
    battery = next(c for c in chunks if c.id == "spec:battery")
    assert "瓦時" in battery.search_text and "瓦時" not in battery.context


def test_glossary_is_labelled_as_not_product_spec(chunks):
    assert all("非產品規格" in c.context for c in chunks if c.source == "glossary")


def test_every_glossary_term_cites_a_source():
    """名詞說明不是官方資料，每一條都要能追到出處。"""
    terms = json.loads(GLOSSARY.read_text("utf-8"))
    for term in terms:
        assert term["sources"], term["id"]
        assert all(s["name"] and s["url"].startswith("https://") for s in term["sources"]), term["id"]


@pytest.mark.parametrize(
    ("a", "b"),
    [("Wi-Fi 7", "WIFI 7"), ("TB5", "Thunderbolt™5"), ("DCIP-3", "DCI-P3"), ("Type-C", "type c"),
     ("ＲＴＸ５０９０", "rtx 5090")],
)  # fmt: skip
def test_spelling_variants_share_tokens(a, b):
    assert tokenize(a) == tokenize(b)


def test_trademark_sign_is_not_turned_into_letters():
    assert "tm" not in normalize("RTX™ 5090")


def test_mixed_language_tokens():
    assert tokenize("電池容量 99Wh") == ["電池", "池容", "容量", "99", "wh"]


def test_bm25_ranks_matching_document_first():
    scores = BM25(["battery 99Wh", "keyboard RGB", "battery life note extra words"]).scores("99Wh battery")
    assert scores.argmax() == 0 and scores[1] == 0


def test_rrf_rewards_agreement():
    fused = rrf([np.array([0, 1, 2]), np.array([1, 2, 0])], 3)
    assert fused.argmax() == 1


def test_mentioned_model_excludes_other_models(chunks):
    hits = Retriever(chunks).search("BYH 的顯示卡 GPU VRAM", top_k=50)
    assert "spec:gpu-byh" in ids(hits)
    assert not {"spec:gpu-bzh", "spec:gpu-bxh"} & set(ids(hits))


def test_disallowed_chunks_are_removed_before_ranking(chunks):
    """被排除的資料不會占用名額：排除第一名之後，後面的名次會遞補。"""
    retriever = Retriever(chunks)
    best, second = ids(retriever.search("battery capacity 電池容量 變壓器", top_k=2))
    hits = retriever.search(
        "battery capacity 電池容量 變壓器", top_k=1, allowed=lambda c: c.id != best
    )
    assert ids(hits) == [second]
    assert retriever.search("battery", allowed=lambda _: False) == []


def test_vector_search_uses_cosine_order(chunks):
    vectors = np.eye(len(chunks), dtype=np.float32)
    retriever = Retriever(chunks, lambda _: vectors[5], vectors, use_bm25=False)
    top = retriever.search("任意問題", top_k=1)[0]
    assert top.chunk is chunks[5] and top.similarity == 1


def test_labelled_questions_are_valid(chunks):
    known = {c.id for c in chunks}
    rows = [json.loads(x) for x in Path("tests/data/retrieval.jsonl").read_text("utf-8").splitlines()]
    assert len({r["question"] for r in rows}) == len(rows) == 80
    assert all(g in known for r in rows for group in r["gold"] for g in group)

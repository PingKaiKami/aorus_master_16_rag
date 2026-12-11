"""規格頁以外官方資料的測試。預期值為人工對照官方頁面填寫。"""

import copy
import json

import pytest

from aorus_rag.chunking import load_chunks
from aorus_rag.generation import SYSTEM_PROMPT
from aorus_rag.moderation import OutputGuard, RetrievalFilter
from aorus_rag.official import FACTS, SNAPSHOT, SOURCE_LABELS, validate_facts
from aorus_rag.parse_spec import PRODUCT


@pytest.fixture(scope="module")
def chunks():
    return {c.id: c for c in load_chunks()}


@pytest.fixture(scope="module")
def snapshot():
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


@pytest.fixture()
def facts():
    return copy.deepcopy(json.loads(FACTS.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        ("feature:cooling", ["230 瓦", "雙風扇", "158 片"]),
        ("feature:charging", ["30 分鐘", "50%"]),
        ("support:bios", ["最新版本：F10", "2026 年 12 月 3 日", "潛在的風險", "BZH"]),
        ("support:graphics", ["32.0.15.9194"]),
        ("compatibility:ssd", ["OM8PGP41024Q-A0", "PS5031 2TB"]),
        ("compatibility:memory", ["CT32G56C46S5 32GB DDR5 5600"]),
        ("faq:install_windows", ["F12", "載入驅動程式"]),
    ],
)
def test_official_content(chunks, chunk, expected):
    assert all(e in chunks[chunk].text for e in expected)


def test_every_source_is_labelled_in_the_prompt(chunks):
    for c in chunks.values():
        assert c.context.startswith(f"【{SOURCE_LABELS[c.source]}｜")


def test_only_one_driver_per_name_is_marked_latest(chunks):
    nvidia = [x for x in chunks["support:graphics"].text.splitlines() if x.startswith("Nvidia")]
    assert [("最新版本" in x) for x in nvidia] == [True, False, False]


def test_fact_without_evidence_is_rejected(facts, snapshot):
    facts[0]["evidence"].append("官方沒有說過的話")
    with pytest.raises(ValueError, match="不在特色頁"):
        validate_facts(facts, snapshot)


def test_number_without_evidence_is_rejected(facts, snapshot):
    facts[0]["text"] += "噪音僅 28 分貝。"
    with pytest.raises(ValueError, match="未附佐證的數字"):
        validate_facts(facts, snapshot)


def test_component_vendor_is_allowed_only_in_compatibility_list(chunks):
    allowed = RetrievalFilter(PRODUCT)
    memory = chunks["compatibility:memory"]
    assert "SAMSUNG" in memory.text and allowed(memory)
    assert not allowed(type(memory)(**{**memory.__dict__, "source": "feature"}))


def test_answer_may_name_vendor_from_approved_material(chunks):
    guard = OutputGuard(SYSTEM_PROMPT)
    context = chunks["compatibility:memory"].context
    assert guard.check("SAMSUNG M425R2GA3BB0-CWM 16GB", context, "相容的記憶體？") is None
    assert guard.check("ROG Strix 也可以", context, "相容的記憶體？")[0] == "competitor"

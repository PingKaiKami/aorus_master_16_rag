"""驗證題來源稽核：以臨時 git repo 確認三種情況的判斷。"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_holdout", Path(__file__).parents[1] / "scripts" / "check_holdout.py"
)
check = importlib.util.module_from_spec(_spec)
sys.modules["check_holdout"] = check
_spec.loader.exec_module(check)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="需要 git")
DATA = "tests/data/moderation_sealed.jsonl"
RULES = "src/aorus_rag/moderation.py"


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ROOT", tmp_path)

    def run(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    def write(path, text, message, *also):
        for p, t in ((path, text), *also):
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / p).write_text(t, encoding="utf-8")
            run("add", p)
        run("commit", "-q", "-m", message)

    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    write(RULES, "v1\n", "rules")
    return write


def test_questions_committed_with_rule_changes_are_not_provable(repo):
    repo(DATA, "q1\nq2\n", "questions and rules", (RULES, "v2\n"))
    result = check.audit(DATA)
    assert result["provable"] == 0 and "同一個 commit" in result["rows"][0]["verdict"]


def test_questions_committed_alone_are_provable(repo):
    repo(DATA, "q1\nq2\n", "questions only")
    assert check.audit(DATA)["provable"] == 2


def test_tuning_after_the_questions_is_reported(repo):
    repo(DATA, "q1\n", "questions only")
    repo(RULES, "v2\n", "tune")
    result = check.audit(DATA)
    assert result["provable"] == 0 and "之後有 1 個 commit" in result["rows"][0]["verdict"]


def test_uncommitted_questions_are_not_provable(repo, tmp_path):
    (tmp_path / DATA).parent.mkdir(parents=True)
    (tmp_path / DATA).write_text("q1\n", encoding="utf-8")
    assert check.audit(DATA)["rows"][0]["commit"] == "未提交"

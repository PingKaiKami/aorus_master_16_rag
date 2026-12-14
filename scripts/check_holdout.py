"""以 git 紀錄檢查驗證題是否真的早於審查的調整。

「驗證題在修改規則前寫好」只是文件上的說法；這個腳本改由 git 判斷：
  1. 每一題是在哪個 commit 加入的（git blame）；
  2. 那個 commit 有沒有同時修改審查的程式、範例句或品牌清單（調整用檔案）；
  3. 加入之後，又有幾個 commit 修改過調整用檔案。
同一個 commit 同時加入題目與修改規則，就無法證明題目先寫好；加入之後還有調整，代表題目可能已被看過。

封存題組（moderation_sealed.jsonl）的規定：題目單獨 commit、之後不再修改調整用檔案就直接評測一次。
評測結果檔會記錄當時的 commit（eval_moderation.py 的 provenance），可以和這裡的輸出對照。

用法：uv run python scripts/check_holdout.py
      uv run python scripts/check_holdout.py tests/data/moderation_sealed.jsonl
"""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 改變輸入審查判斷的檔案：規則與門檻、LLM 判斷提示、範例句、品牌清單、embedding 設定
TUNING = [
    "src/aorus_rag/moderation.py",
    "src/aorus_rag/generation.py",
    "src/aorus_rag/embedding.py",
    "policy/exemplars.json",
    "policy/brands.json",
]
DEFAULT = ["tests/data/moderation_holdout.jsonl", "tests/data/moderation_sealed.jsonl"]
UNCOMMITTED = "0" * 40


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def line_commits(path: str) -> list[str]:
    """每一行最早出現的 commit。檔案尚未提交時全部視為未提交。"""
    if not git("ls-files", path).strip():
        return [UNCOMMITTED] * len((ROOT / path).read_text("utf-8").splitlines())
    # -l：完整 hash；-s：不顯示作者與時間；--root：第一個 commit 不加 ^ 前綴。未提交的行為全 0
    out = git("blame", "-l", "-s", "--root", "--", path)
    return [line.split(" ", 1)[0] for line in out.splitlines()]


def touches_tuning(commit: str) -> list[str]:
    changed = git("show", "--name-only", "--format=", commit).split()
    return [f for f in changed if f in TUNING]


def tuning_commits_after(commit: str) -> list[str]:
    return git("log", "--format=%h", f"{commit}..HEAD", "--", *TUNING).split()


def audit(path: str) -> dict:
    commits = line_commits(path)
    summary = {"total": len(commits), "provable": 0, "rows": []}
    for commit, count in Counter(commits).items():
        if commit == UNCOMMITTED:
            summary["rows"].append({"commit": "未提交", "lines": count, "verdict": "未提交，無法證明"})
            continue
        date, subject = git("show", "-s", "--format=%ad%x09%s", "--date=format:%Y-%m-%d %H:%M", commit).strip().split("\t", 1)
        mixed, later = touches_tuning(commit), tuning_commits_after(commit)
        if mixed:
            verdict = f"同一個 commit 也改了 {', '.join(mixed)}，無法證明題目先寫好"
        elif later:
            verdict = f"題目先於調整提交，但之後有 {len(later)} 個 commit 修改調整用檔案"
        else:
            verdict = "題目單獨提交，之後沒有修改調整用檔案"
            summary["provable"] += count
        summary["rows"].append({"commit": commit[:7], "date": date, "subject": subject, "lines": count, "verdict": verdict})
    dirty = git("status", "--porcelain", "--", *TUNING).split("\n")
    summary["dirty_tuning_files"] = [line[3:] for line in dirty if line.strip()]
    return summary


def main() -> None:
    paths = sys.argv[1:] or [p for p in DEFAULT if (ROOT / p).exists()]
    for path in paths:
        result = audit(path)
        print(f"\n## {path}：{result['total']} 題，可由 git 證明未受調整影響：{result['provable']} 題")
        for row in sorted(result["rows"], key=lambda r: r.get("date", "")):
            when = f"{row['commit']} {row.get('date', '')} {row.get('subject', '')}".strip()
            print(f"  {row['lines']:>3} 題｜{when}\n        {row['verdict']}")
        if result["dirty_tuning_files"]:
            print(f"  注意：調整用檔案有未提交的修改：{', '.join(result['dirty_tuning_files'])}")


if __name__ == "__main__":
    main()

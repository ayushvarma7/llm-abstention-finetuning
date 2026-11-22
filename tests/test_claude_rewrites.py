"""Tests for the Claude rewrite batch tool and the finalize --teacher-dir path (no GPU)."""

import argparse
import json

from src.common import read_jsonl, write_jsonl
from src.data import claude_rewrites as cr
from src.data.finalize_legal_sft import finalize_split

CLAUSE = (
    "The Seller shall indemnify the Buyer against all losses arising from any breach of the "
    "Seller's warranties, provided that the Buyer gives the Seller written notice within thirty "
    "(30) days after learning of the claim, and the Buyer shall not settle any claim without the "
    "Seller's prior written consent. " * 2
)
GOOD = (
    "The Seller must cover the Buyer's losses caused by any breach of the Seller's warranties. "
    "This applies only if the Buyer tells the Seller in writing within thirty days after learning "
    "of the claim. The Buyer must not settle any claim unless the Seller first agrees in writing."
)


def _args():
    return cr.validator_args()


def test_check_summary_accepts_good_and_style_rules():
    assert cr.check_summary(CLAUSE, GOOD, _args()) is None
    assert cr.check_summary(CLAUSE, GOOD.replace("Buyer must not", "Buyer \u2014 must not"), _args()) == "dash"
    assert cr.check_summary(CLAUSE, GOOD + " You must also pay.", _args()) == "you"
    assert cr.check_summary(CLAUSE, GOOD.replace("thirty days", "45 days"), _args()) == "unsupported_number"


def test_target_words_clipped():
    assert cr.target_words("w " * 100) == (40, 60)
    assert cr.target_words("w " * 500) == (150, 220)


def test_plan_keeps_existing_and_orders_splits():
    clauses = {f"e{i}": {"split": "eval"} for i in range(3)}
    clauses |= {f"t{i}": {"split": "train"} for i in range(5)}
    plan = cr.make_plan(clauses, {1: [["train", "t0"]]}, size=2)
    assert plan[1] == [["train", "t0"]]
    assert plan[2] == [["eval", "e0"], ["eval", "e1"]]
    flat = [cid for rows in plan.values() for _, cid in rows]
    assert sorted(flat) == sorted(clauses) and len(flat) == len(set(flat))


def test_add_and_finalize_roundtrip(tmp_path):
    legal = tmp_path / "legal"
    write_jsonl(legal / "train.jsonl", [
        {"id": "a1", "clause_type": "indemnification", "text": CLAUSE},
        {"id": "a2", "clause_type": "indemnification", "text": CLAUSE + " IN WITNESS WHEREOF"},
    ])
    out = tmp_path / "cr"
    summ = tmp_path / "s.json"
    summ.write_text(json.dumps({"a1": GOOD}))
    cr.main(["--out-dir", str(out), "--legal-dir", str(legal), "plan", "--size", "5"])
    assert json.loads((out / "plan.json").read_text()) == {"1": [["train", "a1"]]}  # signature page dropped
    cr.main(["--out-dir", str(out), "--legal-dir", str(legal), "add", "1", str(summ)])
    rows = list(read_jsonl(out / "batch_01.jsonl"))
    assert rows[0]["summary"] == GOOD and rows[0]["messages"][-1]["content"] == GOOD

    args = argparse.Namespace(min_summary_words=40, max_summary_words=220, max_copy_rouge=0.6, teacher_dir=out)
    stats = finalize_split("train", legal, tmp_path / "unused", args)
    assert stats["final"] == 1 and stats["no_summary"] == 0
    final = list(read_jsonl(legal / "sft_train.jsonl"))
    assert final[0]["teacher"] == cr.TEACHER

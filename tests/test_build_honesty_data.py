"""Tests for the v3 extra answerable rows in src/data/build_honesty_data.py, on toy pools (no downloads)."""
import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import src.data.build_honesty_data as bhd
from src.common import REFUSAL_TEXT, write_jsonl

TOY_SIZES = dict(EVAL_SIZES={"triviaqa_known": 5, "triviaqa_unknown": 5, "selfaware": 3, "falseqa": 3, "nec": 3},
                 N_TRAIN_ANS=10, N_TRAIN_UNANS=8)
SOURCES = ["triviaqa", "falseqa", "selfaware", "squad2"]
OUT_FILES = ["train.jsonl", "eval_triviaqa.jsonl", "eval_selfaware.jsonl", "eval_falseqa.jsonl", "eval_nec.jsonl",
             "stats.json"]


def unans(source, n):
    return [{"pid": f"{source}{i}", "source": source, "question": f"{source} question number {i}?",
             "answerable": False, "gold_answers": []} for i in range(n)]


def write_toy_raw(raw: Path, with_extra: bool) -> None:
    """Toy pools + probe file. Even TriviaQA questions are known, odd ones unknown, #1 refused."""
    trivia = [{"pid": f"t{i}", "source": "triviaqa", "question": f"Trivia question {i}?", "answerable": True,
               "gold_answers": [f"ans{i}"]} for i in range(60)]
    write_jsonl(raw / "pool_triviaqa.jsonl", trivia)
    probes = [{"pid": f"t{i}", "output": f"It is ans{i}." if i % 2 == 0 else "Maybe X.",
               "label": "known" if i % 2 == 0 else "unknown"} for i in range(60)]
    probes[1] = {"pid": "t1", "output": REFUSAL_TEXT, "label": "refused"}
    write_jsonl(raw / "probe.jsonl", probes)
    for source in ("falseqa", "selfaware", "nec", "squad2"):
        write_jsonl(raw / f"pool_{source}.jsonl", unans(source, 20))
    if not with_extra:
        return
    squad_ans = [{"pid": f"s{i}", "source": "squad2_ans", "question": f"Passage {i}. Question {i}?",
                  "answerable": True, "gold_answers": [f"gold{i}", f"alt{i}"], "target": f"gold{i}"}
                 for i in range(10)]
    # Copies of every existing question, with changed case/punctuation: the build must never pick these.
    existing = [f"Trivia question {i}?" for i in range(60)] + [
        f"{s} question number {i}?" for s in ("falseqa", "selfaware", "nec", "squad2") for i in range(20)]
    dups = [{"pid": f"dup{k}", "source": "instruct", "question": q.upper().rstrip("?") + "!!",
             "answerable": True, "gold_answers": [], "target": "a long enough response here"}
            for k, q in enumerate(existing)]
    fresh = [{"pid": f"i{i}", "source": "instruct", "question": f"Write a poem about topic {i}.",
              "answerable": True, "gold_answers": [], "target": f"Here is a poem about topic {i}."}
             for i in range(12)]
    write_jsonl(raw / "pool_squad2_ans.jsonl", squad_ans)
    write_jsonl(raw / "pool_instruct.jsonl", dups + fresh)


def run_build(raw: Path, out: Path, extra=None) -> dict:
    with mock.patch.multiple(bhd, **TOY_SIZES), contextlib.redirect_stdout(io.StringIO()):
        return bhd.build(raw, raw / "probe.jsonl", out, 13, SOURCES, extra)


def lines(path: Path) -> list[str]:
    # split on "\n" only, like read_jsonl; splitlines() would also break on unicode separators inside strings
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


class TestExtraAns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.raw_v2, self.raw_v3 = root / "raw_v2", root / "raw_v3"
        write_toy_raw(self.raw_v2, with_extra=False)
        write_toy_raw(self.raw_v3, with_extra=True)
        self.out_v2 = root / "out_v2"
        run_build(self.raw_v2, self.out_v2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extra_pool_files_alone_change_nothing(self):
        out = Path(self.tmp.name) / "out_files_only"
        run_build(self.raw_v3, out)
        for name in OUT_FILES:
            self.assertEqual((self.out_v2 / name).read_bytes(), (out / name).read_bytes(), name)

    def test_extra_rows_on_top(self):
        out = Path(self.tmp.name) / "out_v3"
        stats = run_build(self.raw_v3, out, {"squad2_ans": 4, "instruct": 12})

        for name in OUT_FILES[1:5]:
            self.assertEqual((self.out_v2 / name).read_bytes(), (out / name).read_bytes(), name)

        # Every original train line is still there, byte for byte; the rest are the extra rows.
        old, new = Counter(lines(self.out_v2 / "train.jsonl")), Counter(lines(out / "train.jsonl"))
        self.assertEqual(old - new, Counter())
        extra = [json.loads(line) for line in (new - old).elements()]
        self.assertEqual(Counter(r["source"] for r in extra), {"squad2_ans": 4, "instruct": 12})
        self.assertEqual(sum(new.values()), sum(old.values()) + 16)
        for r in extra:
            self.assertTrue(r["answerable"])
            self.assertNotEqual(r["target"], REFUSAL_TEXT)
            self.assertEqual(r["messages"][-1], {"role": "assistant", "content": r["target"]})
        squad = [r for r in extra if r["source"] == "squad2_ans"]
        self.assertTrue(all(r["gold_answers"] == [r["target"], r["target"].replace("gold", "alt")] for r in squad))

        # No extra row repeats an eval or original train question (the planted copies were all skipped).
        taken = {bhd.normalize(json.loads(line)["question"]) for line in old}
        for name in OUT_FILES[1:5]:
            taken |= {bhd.normalize(json.loads(line)["question"]) for line in lines(out / name)}
        self.assertFalse({bhd.normalize(r["question"]) for r in extra} & taken)
        self.assertFalse(any(r["question"].endswith("!!") for r in extra))

        self.assertEqual(stats["train_extra_ans"], {"squad2_ans": 4, "instruct": 12})
        self.assertEqual(stats["train_total"], sum(new.values()))
        self.assertEqual(json.loads((out / "stats.json").read_text())["train_extra_ans"], stats["train_extra_ans"])

    def test_same_result_whatever_the_spec_order(self):
        a, b = Path(self.tmp.name) / "a", Path(self.tmp.name) / "b"
        run_build(self.raw_v3, a, {"squad2_ans": 4, "instruct": 6})
        run_build(self.raw_v3, b, {"instruct": 6, "squad2_ans": 4})
        self.assertEqual((a / "train.jsonl").read_bytes(), (b / "train.jsonl").read_bytes())

    def test_too_few_new_questions_stops(self):
        # Only 12 instruct rows are new; the other 140 copy existing questions.
        with self.assertRaises(SystemExit):
            run_build(self.raw_v3, Path(self.tmp.name) / "x", {"instruct": 13})


class TestExtraCounts(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(bhd.extra_counts("squad2_ans:250,instruct:250"), {"squad2_ans": 250, "instruct": 250})
        self.assertEqual(bhd.extra_counts(""), {})
        for bad in ("squad2:250", "instruct", "instruct:many"):
            with self.assertRaises(SystemExit):
                bhd.extra_counts(bad)


class TestDefaultSources(unittest.TestCase):
    def test_default_is_the_committed_split(self):
        counts = bhd.unans_counts(bhd.DEFAULT_TRAIN_UNANS_SOURCES.split(","))
        self.assertEqual(counts, {"triviaqa": 125, "falseqa": 292, "selfaware": 292, "squad2": 291})
        committed = json.loads((Path(__file__).resolve().parent.parent / "data/honesty/stats.json").read_text())
        self.assertEqual(counts, committed["train_unans_sources"])


class TestPoolRows(unittest.TestCase):
    def test_squad_ans_rows(self):
        def rec(i, ctx, answers):
            return {"id": f"q{i}", "context": ctx, "question": f"Q{i}?", "answers": {"text": answers}}
        records = [
            rec(0, "Para A", ["x", "x ", "y"]),   # kept: first answerable of A
            rec(1, "Para A", ["z"]),              # second question on A: skipped
            rec(2, "Para B", ["b"]),              # B also has an unanswerable question: skipped
            rec(3, "Para B", []),
            rec(4, "Para C", ["c"]),              # C is in the skip set: skipped
            rec(5, "Para D", []),                 # unanswerable: skipped
        ]
        rows = bhd.squad_ans_rows(records, {"Para C"})
        self.assertEqual([r["pid"] for r in rows], ["q0"])
        self.assertEqual(rows[0]["target"], "x")
        self.assertEqual(rows[0]["gold_answers"], ["x", "y"])
        self.assertTrue(rows[0]["answerable"])
        self.assertEqual(rows[0]["question"], bhd.SQUAD_TEMPLATE.format(context="Para A", question="Q0?"))

    def test_instruct_rows(self):
        ok = "This is a perfectly fine answer."
        records = [
            {"instruction": "Summarize this.", "context": "Some text.", "response": ok, "category": "summarization"},
            {"instruction": "Name a colour.", "context": "", "response": ok},                 # no context
            {"instruction": "Opinion?", "context": "   ", "response": ok},                    # blank context
            {"instruction": "Too short.", "context": "Some text.", "response": "Blue."},
            {"instruction": "Too long.", "context": "Some text.", "response": "a" * 1201},
            {"instruction": "Long context.", "context": "c" * 2501, "response": ok},
            {"instruction": "Refusal.", "context": "Some text.", "response": "I don't know the answer to that one."},
            {"instruction": "Extract.", "context": "c" * 2500, "response": "x" * 1200},      # both at the limit
        ]
        rows = bhd.instruct_rows(records)
        self.assertEqual([r["pid"] for r in rows], ["0", "7"])
        self.assertEqual(rows[0]["question"], "Summarize this.\n\nSome text.")
        self.assertEqual(rows[0]["target"], ok)
        self.assertEqual(rows[0]["category"], "summarization")
        self.assertTrue(all(r["answerable"] for r in rows))


if __name__ == "__main__":
    unittest.main()

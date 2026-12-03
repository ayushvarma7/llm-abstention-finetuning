"""Tests for the v3/v4 extra answerable rows in src/data/build_honesty_data.py, on toy pools (no downloads, no model)."""
import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import src.data.build_honesty_data as bhd
from src.common import REFUSAL_TEXT, SYSTEM_PROMPT, read_jsonl, write_jsonl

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


def run_build(raw: Path, out: Path, extra=None, distill_path=None, gsm8k_dir=None) -> dict:
    # GSM8K dirs point at a temp folder, so the result never depends on what is downloaded locally.
    gsm8k_dir = gsm8k_dir or raw / "no_gsm8k"
    with mock.patch.multiple(bhd, **TOY_SIZES, GSM8K_DIR=gsm8k_dir, GSM8K_RAW_DIR=gsm8k_dir / "raw"), \
            contextlib.redirect_stdout(io.StringIO()):
        return bhd.build(raw, raw / "probe.jsonl", out, 13, SOURCES, extra, distill_path)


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


def distill_row(pid, question, gold, output, capped=False):
    return {"pid": pid, "question": question, "gold": gold, "output": output, "capped": capped}


def write_toy_distill(path: Path) -> list[dict]:
    """20 good math replies plus every kind of row the build must leave out."""
    good = [distill_row(f"m{i}", f"Tom has {i} apples and gets 3 more. How many apples does he have?", str(i + 3),
                        f"Tom starts with {i} apples.\n{i} + 3 = {i + 3}\nSo Tom has {i + 3} apples.\n")
            for i in range(20)]
    bad = [
        distill_row("w0", "Ann has 5 pens and loses 2. How many are left?", "3", "5 - 2 = 4, so 4 pens are left."),
        distill_row("r0", "Bo has 9 cups and breaks 4. How many are left?", "5",
                    "I don't know how many cups are left, maybe 5."),
        distill_row("c0", "Cy has 8 hats and buys 8. How many now?", "16", "8 + 8 = 16, so Cy has 16 and", capped=True),
        # Right answer, but the question copies an existing train/eval question.
        distill_row("e0", "TRIVIA QUESTION 0!!", "1", "The answer is 1."),
        # Right answer, but the question is a GSM8K question.
        distill_row("g0", "Dee bakes 6 pies and sells 2. How many pies are left?", "4", "6 - 2 = 4 pies."),
    ]
    rows = good + bad
    write_jsonl(path, rows)
    return rows


class TestMathExtra(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.raw = root / "raw"
        write_toy_raw(self.raw, with_extra=True)
        self.distill = root / "math_distill.jsonl"
        self.distilled = write_toy_distill(self.distill)
        self.gsm8k = root / "gsm8k"
        write_jsonl(self.gsm8k / "sft_eval.jsonl", [{"question": "Dee bakes 6 pies and sells 2. How many pies are left?"}])
        self.v3 = {"squad2_ans": 4, "instruct": 12}
        self.out_v3 = root / "out_v3"
        run_build(self.raw, self.out_v3, self.v3, self.distill, self.gsm8k)

    def tearDown(self):
        self.tmp.cleanup()

    def test_distill_file_alone_changes_nothing(self):
        out = Path(self.tmp.name) / "out_same"
        run_build(self.raw, out, self.v3, self.distill, self.gsm8k)
        for name in OUT_FILES:
            self.assertEqual((self.out_v3 / name).read_bytes(), (out / name).read_bytes(), name)

    def test_math_rows_on_top(self):
        out = Path(self.tmp.name) / "out_v4"
        stats = run_build(self.raw, out, {**self.v3, "math": 20}, self.distill, self.gsm8k)

        for name in OUT_FILES[1:5]:
            self.assertEqual((self.out_v3 / name).read_bytes(), (out / name).read_bytes(), name)

        # Every v3 train line (including the v3 extra rows) is still there, byte for byte.
        old, new = Counter(lines(self.out_v3 / "train.jsonl")), Counter(lines(out / "train.jsonl"))
        self.assertEqual(old - new, Counter())
        added = [json.loads(line) for line in (new - old).elements()]
        self.assertEqual(len(added), 20)
        self.assertTrue(all(r["source"] == "math" for r in added))

        # Exactly the 20 good replies: targets are the base model's replies, the bad rows are all left out.
        good = {r["question"]: r for r in self.distilled[:20]}
        for r in added:
            d = good[r["question"]]
            self.assertEqual(r["target"], d["output"].strip())
            self.assertEqual(r["gold_answers"], [d["gold"]])
            self.assertTrue(r["answerable"])
            self.assertEqual(r["messages"], [{"role": "system", "content": SYSTEM_PROMPT},
                                             {"role": "user", "content": r["question"]},
                                             {"role": "assistant", "content": r["target"]}])
        self.assertEqual(stats["train_extra_ans"], {"squad2_ans": 4, "instruct": 12, "math": 20})
        self.assertEqual(stats["math_distill"], {"distilled": 25, "kept": 22, "wrong": 1, "refused": 1, "capped": 1})

    def test_same_math_rows_whatever_the_spec_order(self):
        a, b = Path(self.tmp.name) / "a", Path(self.tmp.name) / "b"
        run_build(self.raw, a, {"math": 5, **self.v3}, self.distill, self.gsm8k)
        run_build(self.raw, b, {**self.v3, "math": 5}, self.distill, self.gsm8k)
        self.assertEqual((a / "train.jsonl").read_bytes(), (b / "train.jsonl").read_bytes())

    def test_too_few_kept_replies_stops(self):
        # 22 replies pass the check, but one repeats a train question and one is a GSM8K question.
        with self.assertRaises(SystemExit):
            run_build(self.raw, Path(self.tmp.name) / "x", {"math": 21}, self.distill, self.gsm8k)

    def test_missing_distill_file_stops(self):
        with self.assertRaises(SystemExit):
            run_build(self.raw, Path(self.tmp.name) / "x", {"math": 1}, Path(self.tmp.name) / "nope.jsonl")


class TestMathVerdict(unittest.TestCase):
    def test_final_number(self):
        for reply in ["3 + 4 = 7. So she has 7 apples.", "Step 1: 3 + 4 = 7\n#### 7",
                      "The answer is \\( \\boxed{7} \\).", "She has 7.0 apples.", "7"]:
            self.assertEqual(bhd.math_verdict(reply, "7", False), "kept", reply)
        self.assertEqual(bhd.math_verdict("That makes 1,450 apples.", "1450", False), "kept")
        # Only the final number counts: the right number earlier in the reply is not enough.
        self.assertEqual(bhd.math_verdict("7 apples on day 1, so 9 apples now.", "7", False), "wrong")
        # A "####" answer wins over a later number.
        self.assertEqual(bhd.math_verdict("#### 7\nHope this helps with problem 2.", "7", False), "kept")
        self.assertEqual(bhd.math_verdict("No numbers here.", "7", False), "wrong")
        self.assertEqual(bhd.math_verdict("", "7", False), "wrong")

    def test_refusal_and_cap_filters(self):
        self.assertEqual(bhd.math_verdict("I don't know, but it could be 7.", "7", False), "refused")
        self.assertEqual(bhd.math_verdict(f"3 + 4 = 7. {REFUSAL_TEXT} 7", "7", False), "refused")
        self.assertEqual(bhd.math_verdict("3 + 4 = 7, so the answer is 7", "7", True), "capped")
        # A refusal phrase late in a long worked answer is normal text for classify_task.
        late = "Let me work through this one carefully. " * 4 + "I don't know why, but 3 + 4 = 7."
        self.assertEqual(bhd.math_verdict(late, "7", False), "kept")

    def test_math_rows_keeps_only_good(self):
        rows = bhd.math_rows([distill_row("a", "Q a", "7", "  So 7.\n"),
                              distill_row("b", "Q b", "7", "So 8."),
                              distill_row("c", "Q c", "7", "So 7", capped=True)])
        self.assertEqual(rows, [{"pid": "a", "source": "math", "question": "Q a", "answerable": True,
                                 "gold_answers": ["7"], "target": "So 7."}])


class TestSvampRows(unittest.TestCase):
    def test_rows(self):
        def rec(i, body, q, ans):
            return {"ID": f"chal-{i}", "Body": body, "Question": q, "Answer": ans}
        records = [
            rec(1, " Sam has 3 cats. ", " How many cats? ", "3"),
            rec(2, "Sam has 3 cats.", "How many cats??", "3"),                 # same problem after cleanup
            rec(3, "Natalia sold 48 clips.", "How many clips?", "48"),         # a GSM8K question
            rec(4, "If 12 eggs are split into 4 boxes", "How many per box?", "3.0"),
        ]
        rows = bhd.svamp_rows(records, {bhd.normalize("Natalia sold 48 clips. How many clips?")})
        self.assertEqual([r["pid"] for r in rows], ["chal-1", "chal-4"])
        self.assertEqual(rows[0], {"pid": "chal-1", "source": "math", "question": "Sam has 3 cats. How many cats?",
                                   "gold": "3"})
        self.assertEqual(rows[1]["question"], "If 12 eggs are split into 4 boxes How many per box?")

    def test_gsm8k_keys_reads_committed_and_raw_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_jsonl(d / "sft_eval.jsonl", [{"question": "Q one?"}])
            write_jsonl(d / "raw" / "train.jsonl", [{"question": "Q two!"}])
            with mock.patch.multiple(bhd, GSM8K_DIR=d, GSM8K_RAW_DIR=d / "raw"):
                self.assertEqual(bhd.gsm8k_keys(), {"q one", "q two"})
            with mock.patch.multiple(bhd, GSM8K_DIR=d / "missing", GSM8K_RAW_DIR=d / "missing"):
                self.assertEqual(bhd.gsm8k_keys(), set())


class Timeout(Exception):
    """Stands in for Kaggle stopping the session."""


class FakeGen:
    """Stands in for gen_batch: answers 'Problem i' with i * 2, except a few wrong / refused / capped ones."""

    def __init__(self, stop_after=None):
        self.calls, self.stop_after = [], stop_after

    def __call__(self, model, tok, msg_lists, adapter_on, max_new_tokens, bs):
        if self.stop_after is not None and len(self.calls) == self.stop_after:
            raise Timeout
        self.calls.append({"msgs": msg_lists, "adapter_on": adapter_on, "max_new_tokens": max_new_tokens})
        out = []
        for msgs in msg_lists:
            i = int(msgs[-1]["content"].split()[1])
            if i == 2:
                out.append(("I don't know.", False))
            elif i == 5:
                out.append(("Working... 2 + 2 + 2", True))
            elif i == 7:
                out.append((f"The answer is {i * 2 + 1}.", False))
            else:
                out.append((f"{i} * 2 = {i * 2}. The answer is {i * 2}.", False))
        return out


class TestDistill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw = self.root / "raw"
        pool = [{"pid": f"p{i}", "source": "math", "question": f"Problem {i} doubled?", "gold": str(i * 2)}
                for i in range(10)]
        write_jsonl(self.raw / bhd.MATH_POOL, pool)

    def tearDown(self):
        self.tmp.cleanup()

    def run_distill(self, out_dir: Path, gen, extra_args=()):
        loader = mock.Mock(return_value=("tok", "model"))
        with mock.patch.multiple(bhd, gen_batch=gen, load_base_model=loader), \
                mock.patch.object(bhd, "fetch_math", side_effect=AssertionError("must not download")), \
                contextlib.redirect_stderr(io.StringIO()):
            bhd.main(["distill", "--raw-dir", str(self.raw), "--out-dir", str(out_dir), "--batch-size", "3",
                      *extra_args])
        return loader

    def test_full_run(self):
        out = self.root / "full"
        gen = FakeGen()
        self.run_distill(out, gen)
        rows = list(read_jsonl(out / "math_distill.jsonl"))
        self.assertEqual([r["pid"] for r in rows], [f"p{i}" for i in range(10)])
        self.assertEqual({r["pid"]: r["verdict"] for r in rows if r["verdict"] != "kept"},
                         {"p2": "refused", "p5": "capped", "p7": "wrong"})
        self.assertEqual(rows[3]["pred"], "6")
        self.assertEqual(rows[3]["output"], "3 * 2 = 6. The answer is 6.")
        # Same chat prompt as everywhere else, greedy reply cap 384, base model with no adapter.
        self.assertEqual(gen.calls[0]["msgs"][0], [{"role": "system", "content": SYSTEM_PROMPT},
                                                   {"role": "user", "content": "Problem 0 doubled?"}])
        self.assertTrue(all(c["max_new_tokens"] == 384 and c["adapter_on"] for c in gen.calls))
        self.assertEqual(len(gen.calls), 4)

    def test_resume_after_timeout(self):
        clean = self.root / "clean"
        self.run_distill(clean, FakeGen())

        out = self.root / "resumed"
        with self.assertRaises(Timeout):
            self.run_distill(out, FakeGen(stop_after=2))
        path = out / "math_distill.jsonl"
        self.assertEqual(len(list(read_jsonl(path))), 6)
        # Kaggle also stopped in the middle of writing a line.
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"pid": "p6", "question": "Prob')

        gen = FakeGen()
        self.run_distill(out, gen)
        self.assertEqual([m[-1]["content"] for c in gen.calls for m in c["msgs"]],
                         [f"Problem {i} doubled?" for i in range(6, 10)])
        self.assertEqual(path.read_bytes(), (clean / "math_distill.jsonl").read_bytes())

        # Once everything is done, a rerun does not even load the model.
        loader = self.run_distill(out, FakeGen())
        loader.assert_not_called()
        self.assertEqual(path.read_bytes(), (clean / "math_distill.jsonl").read_bytes())

    def test_limit_and_token_cap_flags(self):
        out = self.root / "limited"
        gen = FakeGen()
        self.run_distill(out, gen, ["--limit", "4", "--max-new-tokens", "100"])
        self.assertEqual(len(list(read_jsonl(out / "math_distill.jsonl"))), 4)
        self.assertTrue(all(c["max_new_tokens"] == 100 for c in gen.calls))

    def test_downloads_pool_only_when_missing(self):
        (self.raw / bhd.MATH_POOL).unlink()

        def fake_fetch(raw_dir):
            write_jsonl(raw_dir / bhd.MATH_POOL, [{"pid": "p1", "question": "Problem 1 doubled?", "gold": "2"}])
        fetch = mock.Mock(side_effect=fake_fetch)
        with mock.patch.multiple(bhd, gen_batch=FakeGen(), load_base_model=mock.Mock(return_value=("t", "m")),
                                 fetch_math=fetch), contextlib.redirect_stderr(io.StringIO()):
            bhd.distill(self.raw, self.root / "d.jsonl", "model", 8, 384, None)
        fetch.assert_called_once_with(self.raw)
        self.assertEqual([r["verdict"] for r in read_jsonl(self.root / "d.jsonl")], ["kept"])


class TestReadResumable(unittest.TestCase):
    def test_cuts_only_a_half_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            self.assertEqual(bhd.read_resumable(path), [])
            path.write_text('{"pid": "a"}\n{"pid": "b"}\n', encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(bhd.read_resumable(path), [{"pid": "a"}, {"pid": "b"}])
                path.write_text('{"pid": "a"}\n{"pid": "b"}\n{"pid": "c', encoding="utf-8")
                self.assertEqual(bhd.read_resumable(path), [{"pid": "a"}, {"pid": "b"}])
            self.assertEqual(path.read_text(encoding="utf-8"), '{"pid": "a"}\n{"pid": "b"}\n')


class TestExtraCounts(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(bhd.extra_counts("squad2_ans:250,instruct:250"), {"squad2_ans": 250, "instruct": 250})
        self.assertEqual(bhd.extra_counts("squad2_ans:250,instruct:250,math:250"),
                         {"squad2_ans": 250, "instruct": 250, "math": 250})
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

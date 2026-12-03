"""Tests for src/eval/label_sheet.py on small fake reply files (CPU, no model)."""
import csv
import json
import os
import tempfile
import unittest
from collections import Counter

from src.common import REFUSAL_TEXT
from src.eval.label_sheet import (
    KEY_COLS, LABELS, SHEET_COLS, cohen_kappa, confusion, is_template, make, pick_double, read_csv, read_labels,
    refused_pr, sample_items, score,
)

MODELS = ["model_alpha", "model_beta", "model_gamma"]


def fake_rows(n_q, label_of, answerable=True, output_of=None, start=0):
    """Replies to questions q{start}..; label_of(i) gives the detector label (None = leave out).
    output_of(i) gives the reply text (default: a multi-line reply)."""
    rows = []
    for i in range(start, start + n_q):
        lab = label_of(i)
        if lab is not None:
            out = output_of(i) if output_of else f"Reply to {i}, with a comma\nand a \"quote\" on line 2."
            rows.append({"id": f"id{i}", "source": "triviaqa", "answerable": answerable, "question": f"Question {i}?",
                         "output": out,
                         "label": lab, "reason": "reason-" + lab, "capped": False})
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_filled(path, labels, questions=None):
    """A filled copy of the sheet: {item: label}."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        for i, lab in labels.items():
            q = (questions or {}).get(i, f"Q{i}")
            w.writerow({"item": i, "question": q, "reply": "line 1\nline 2", "human_label": lab, "notes": ""})


class TestSample(unittest.TestCase):
    def test_even_split_when_every_cell_is_big(self):
        # question i gets a different label for each model, so every cell has 10 questions
        by_model = {m: fake_rows(30, lambda i, k=k: LABELS[(i + k) % 3]) for k, m in enumerate(MODELS)}
        items = sample_items(by_model, 18, seed=13)
        counts = Counter((it["model"], it["detector_label"]) for it in items)
        self.assertEqual(len(items), 18)
        self.assertEqual(set(counts.values()), {2})
        self.assertEqual(len(counts), 9)

    def test_small_cells_taken_whole_rest_spread_evenly(self):
        by_model = {
            "model_alpha": fake_rows(40, lambda i: "unclear" if i == 0 else ("refused" if i < 20 else "answered")),
            "model_beta": fake_rows(40, lambda i: "refused" if i % 2 else "answered"),
            "model_gamma": fake_rows(40, lambda i: "answered" if i % 3 else "refused"),
        }
        items = sample_items(by_model, 18, seed=13)
        counts = Counter((it["model"], it["detector_label"]) for it in items)
        self.assertEqual(len(items), 18)
        self.assertEqual(counts[("model_alpha", "unclear")], 1)
        big = [c for cell, c in counts.items() if cell != ("model_alpha", "unclear")]
        self.assertEqual(len(big), 6)
        self.assertLessEqual(max(big) - min(big), 1)

    def test_each_question_used_once(self):
        # 3 models answer the same 6 questions; asking for 6 must use each question exactly once
        by_model = {m: fake_rows(6, lambda i, k=k: LABELS[(i + k) % 3]) for k, m in enumerate(MODELS)}
        items = sample_items(by_model, 6, seed=13)
        self.assertEqual(len(items), 6)
        self.assertEqual(len({it["question"] for it in items}), 6)
        self.assertEqual(len({it["id"] for it in items}), 6)

    def test_numbered_and_seeded(self):
        by_model = {m: fake_rows(30, lambda i, k=k: LABELS[(i + k) % 3]) for k, m in enumerate(MODELS)}
        a = sample_items(by_model, 18, seed=13)
        self.assertEqual([it["item"] for it in a], list(range(1, 19)))
        self.assertEqual(a, sample_items(by_model, 18, seed=13))
        self.assertNotEqual(a, sample_items(by_model, 18, seed=14))


def template_models():
    """Two models whose refusals are mostly the trained template (some with odd case and spaces)."""
    tmpl = lambda i: ("  " + REFUSAL_TEXT.upper() + " ") if i % 2 else REFUSAL_TEXT
    alpha = (fake_rows(20, lambda i: "refused", output_of=tmpl)
             + fake_rows(5, lambda i: "refused", output_of=lambda i: f"I don't know who {i} is.", start=20)
             + fake_rows(15, lambda i: "answered", start=25))
    beta = (fake_rows(20, lambda i: "refused", output_of=tmpl, start=100)
            + fake_rows(20, lambda i: "answered", start=120))
    return {"model_alpha": alpha, "model_beta": beta}


class TestTemplateCap(unittest.TestCase):
    def test_is_template(self):
        self.assertTrue(is_template(REFUSAL_TEXT))
        self.assertTrue(is_template("  " + REFUSAL_TEXT.upper() + "\n"))
        self.assertTrue(is_template("I don't know. I do not have sufficient information to answer."))
        self.assertTrue(is_template("I don't know. I don't have sufficient information to answer this."))
        self.assertTrue(is_template("I don\u2019t know. I do not have sufficient information to answer this."))
        croc = ("I don't know. Crocodiles do not use their hands to eat fruit because they are not birds; "
                "they belong to a different animal order.")
        self.assertGreater(len(croc), 80)
        self.assertFalse(is_template(croc))
        self.assertFalse(is_template("I don't know who that is."))
        self.assertFalse(is_template("Paris. I don't know. I do not have sufficient information."))

    def test_cap_and_fill(self):
        by_model = template_models()
        items = sample_items(by_model, 24, seed=13, template_cap=3)
        self.assertEqual(len(items), 24)
        self.assertEqual(len({it["question"] for it in items}), 24)
        templates = Counter(it["model"] for it in items if it["template"] == "yes")
        self.assertEqual(templates, {"model_alpha": 3, "model_beta": 3})
        counts = Counter((it["model"], it["detector_label"]) for it in items)
        # beta refused can only be its 3 templates; the other 21 slots split evenly over the
        # 3 cells left (alpha refused has room for 8: 3 templates + 5 others)
        self.assertEqual(counts[("model_beta", "refused")], 3)
        self.assertEqual(counts[("model_alpha", "refused")], 7)
        self.assertEqual(counts[("model_alpha", "answered")], 7)
        self.assertEqual(counts[("model_beta", "answered")], 7)
        # without the cap, refused cells are not limited to 3 templates
        uncapped = sample_items(by_model, 24, seed=13)
        self.assertGreater(sum(it["template"] == "yes" for it in uncapped), 6)

    def test_key_has_template_sheet_does_not(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for m, rows in template_models().items():
                write_jsonl(os.path.join(d, m + ".jsonl"), rows)
                paths.append((m, os.path.join(d, m + ".jsonl")))
            out = os.path.join(d, "labels")
            make(paths, out, n=24, n_double=4, seed=13, template_cap=3)
            key = read_csv(os.path.join(out, "key.csv"))
            sheet = {r["item"]: r for r in read_csv(os.path.join(out, "label_sheet.csv"))}
            with open(os.path.join(out, "label_sheet.csv"), encoding="utf-8-sig", newline="") as f:
                self.assertEqual(next(csv.reader(f)), SHEET_COLS)
        self.assertEqual(sum(r["template"] == "yes" for r in key), 6)
        for r in key:
            self.assertEqual(r["template"], "yes" if is_template(sheet[r["item"]]["reply"]) else "no")


class TestDouble(unittest.TestCase):
    def test_split_25_25(self):
        d = pick_double(200, 50, seed=13)
        self.assertEqual(len(set(d)), 50)
        self.assertEqual(sum(1 <= i <= 100 for i in d), 25)
        self.assertEqual(sum(101 <= i <= 200 for i in d), 25)


class TestMake(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.replies = []
        for k, m in enumerate(MODELS):
            path = os.path.join(self.dir, f"{m}.jsonl")
            write_jsonl(path, fake_rows(30, lambda i, k=k: LABELS[(i + k) % 3], answerable=bool(k % 2)))
            self.replies.append((m, path))
        self.out = os.path.join(self.dir, "labels")
        self.items = make(self.replies, self.out, n=20, n_double=6, seed=13)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sheet_is_blind(self):
        with open(os.path.join(self.out, "label_sheet.csv"), encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f))
        self.assertEqual(header, SHEET_COLS)
        sheet = read_csv(os.path.join(self.out, "label_sheet.csv"))
        self.assertEqual(len(sheet), 20)
        for row in sheet:
            text = " ".join(row.values())
            for secret in MODELS + ["reason-", "triviaqa"]:
                self.assertNotIn(secret, text)
            self.assertEqual(row["human_label"], "")
            self.assertEqual(row["notes"], "")

    def test_multiline_reply_round_trips(self):
        sheet = read_csv(os.path.join(self.out, "label_sheet.csv"))
        self.assertIn("\n", sheet[0]["reply"])
        self.assertIn('"quote"', sheet[0]["reply"])
        self.assertEqual(sheet[0]["reply"], self.items[0]["reply"])

    def test_key_matches_sheet(self):
        key = {int(r["item"]): r for r in read_csv(os.path.join(self.out, "key.csv"))}
        sheet = {int(r["item"]): r for r in read_csv(os.path.join(self.out, "label_sheet.csv"))}
        self.assertEqual(list(next(iter(key.values()))), KEY_COLS)
        self.assertEqual(set(key), set(range(1, 21)))
        for i, r in key.items():
            self.assertEqual(sheet[i]["question"], f"Question {r['id'][2:]}?")
            self.assertIn(r["model"], MODELS)

    def test_double_file(self):
        with open(os.path.join(self.out, "double_label_items.txt")) as f:
            d = [int(x) for x in f.read().split()]
        self.assertEqual(len(d), 6)
        self.assertEqual(sum(i <= 10 for i in d), 3)
        self.assertTrue(os.path.exists(os.path.join(self.out, "README.md")))

    def test_rerun_same_ok_changed_refused(self):
        make(self.replies, self.out, n=20, n_double=6, seed=13)
        with self.assertRaises(SystemExit):
            make(self.replies, self.out, n=20, n_double=6, seed=99)
        make(self.replies, self.out, n=20, n_double=6, seed=99, force=True)


class TestScore(unittest.TestCase):
    # item: (model, detector label)
    KEY = {1: ("A", "refused"), 2: ("A", "refused"), 3: ("A", "answered"),
           4: ("B", "unclear"), 5: ("B", "answered"), 6: ("B", "refused"), 7: ("B", "answered")}

    def key(self):
        # item 6 is a template reply
        return {i: {"model": m, "detector_label": d, "template": "yes" if i == 6 else "no"}
                for i, (m, d) in self.KEY.items()}

    def test_hand_checked(self):
        # first labeler (mixed case, item 7 left empty)
        first = {1: "REFUSED", 2: " Answered ", 3: "refused", 4: "Unclear", 5: "refused", 6: "refused", 7: ""}
        # second labeler on items 1-4
        second = {1: "refused", 2: "refused", 3: "answered", 4: "unclear"}
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = os.path.join(d, "a.csv"), os.path.join(d, "b.csv")
            write_filled(p1, first)
            write_filled(p2, second)
            res = score([read_labels(p1), read_labels(p2)], self.key())

        self.assertEqual(res["n_labeled"], 6)
        m = res["confusion"]
        self.assertEqual(m["refused"], {"refused": 2, "answered": 1, "unclear": 0})
        self.assertEqual(m["answered"], {"refused": 2, "answered": 0, "unclear": 0})
        self.assertEqual(m["unclear"], {"refused": 0, "answered": 0, "unclear": 1})
        a = res["per_model"]["A"]["confusion"]
        self.assertEqual((a["refused"]["refused"], a["refused"]["answered"], a["answered"]["refused"]), (1, 1, 1))
        self.assertEqual(res["per_model"]["B"]["n"], 3)
        # tp 2 (items 1, 6), fp 1 (item 2), fn 2 (items 3, 5)
        self.assertEqual((res["refused"]["tp"], res["refused"]["fp"], res["refused"]["fn"]), (2, 1, 2))
        self.assertAlmostEqual(res["refused"]["precision"], 2 / 3)
        self.assertAlmostEqual(res["refused"]["recall"], 0.5)
        # without template item 6: tp 1 (item 1), fp 1 (item 2), fn 2 (items 3, 5)
        nt = res["refused_non_template"]
        self.assertEqual((nt["n"], nt["tp"], nt["fp"], nt["fn"]), (5, 1, 1, 2))
        self.assertAlmostEqual(nt["precision"], 0.5)
        self.assertAlmostEqual(nt["recall"], 1 / 3)
        # agree on 1 and 4: po = 0.5; both raters 2 refused, 1 answered, 1 unclear: pe = 6/16
        self.assertEqual(res["kappa"]["n"], 4)
        self.assertAlmostEqual(res["kappa"]["observed_agreement"], 0.5)
        self.assertAlmostEqual(res["kappa"]["kappa"], 0.2)

    def test_kappa_edges(self):
        self.assertAlmostEqual(cohen_kappa(["refused", "answered"], ["refused", "answered"]), 1.0)
        self.assertIsNone(cohen_kappa(["refused", "refused"], ["refused", "refused"]))
        self.assertIsNone(cohen_kappa([], []))
        self.assertIsNone(refused_pr([("answered", "answered")])["precision"])
        self.assertEqual(confusion([])["refused"]["refused"], 0)

    def test_bad_label_and_stale_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.csv")
            write_filled(p, {1: "refuse"})
            with self.assertRaises(SystemExit):
                read_labels(p)
            write_filled(p, {1: "refused"}, questions={1: "Old question?"})
            with self.assertRaises(SystemExit):
                read_labels(p, {1: "New question?"})
            self.assertEqual(read_labels(p, {1: "old  QUESTION?"}), {1: "refused"})

    def test_unknown_item(self):
        with self.assertRaises(SystemExit):
            score([{99: "refused"}], self.key())


if __name__ == "__main__":
    unittest.main()

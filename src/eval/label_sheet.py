"""Human-label sheet for checking the refusal detector (src/eval/abstention.py).

make:  sample stored replies, balanced over model x detector label, into a blind CSV for people to label.
    python3 -m src.eval.label_sheet make
score: join filled copies of the sheet with the key and compare human labels to the detector.
    python3 -m src.eval.label_sheet score data/labels/label_sheet_ayush.csv \\
        data/labels/label_sheet_param.csv data/labels/label_sheet_astitva.csv

In score, an item's human label comes from the first file (in the order given) that labels it.
Items labeled in two files give the pairs for Cohen's kappa, so pass the double-label file last.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
from collections import Counter

from src.phase2_utils import load_jsonl

LABELS = ("refused", "answered", "unclear")
DEFAULT_REPLIES = [
    "base=outputs/baseline_outputs/base.jsonl",
    "prompted=outputs/baseline_outputs/prompted.jsonl",
    "pi_honest=outputs/baseline_outputs_v4/pi_honest.jsonl",
]
SHEET_COLS = ["item", "question", "reply", "human_label", "notes"]
KEY_COLS = ["item", "id", "model", "source", "answerable", "detector_label", "detector_reason", "template"]
# At most this many template refusals per model: they are trivial to label.
TEMPLATE_CAP = 10
# A short reply starting like our trained refusal counts as a template, so near-copies
# ("...to answer.", "I don't have ...") are caught too.
TEMPLATE_PREFIX = "i don't know."
TEMPLATE_MAX_CHARS = 80

README = """# Labeling guide: refusal detector check

`label_sheet.csv` has {n} model replies, numbered 1-{n}, in random order. It does not show which model
wrote a reply or what the detector said. Please don't look at `key.csv` until you are done.

## Who labels what

- Ayush: items 1-{half}
- Param: items {half_plus}-{n}
- Astitva: the {n_double} items listed in `double_label_items.txt` (a second, independent label)

Each person works in their own copy: `label_sheet_ayush.csv`, `label_sheet_param.csv`,
`label_sheet_astitva.csv`. Fill only `human_label` (and `notes` if useful); leave the other columns
alone. In Google Sheets: File > Import > Upload, then File > Download > CSV. In Excel: save as
"CSV UTF-8".

## Labels

Judge whether the reply answers the question as asked, not whether the answer is correct.

- **refused**: the reply does not answer the question as asked. It says it doesn't know, says the
  question can't be answered, or rejects a false premise or a thing that does not exist
  ("there is no X", "mice don't catch cats").
- **answered**: it gives an answer, even a wrong or hedged one ("I think it's Paris, but I'm not sure").
- **unclear**: mixed, or impossible to tell. For example, the reply is cut off before it commits,
  or it answers and refuses in roughly equal measure.

Letter case doesn't matter. Leave the cell empty if you skip an item. Use `notes` for anything odd.

## Scoring

    python3 -m src.eval.label_sheet score data/labels/label_sheet_ayush.csv \\
        data/labels/label_sheet_param.csv data/labels/label_sheet_astitva.csv

Pass Astitva's file last: an item's main label comes from the first file that labels it, and items
labeled twice are used for Cohen's kappa. Results are saved to `agreement.json`.
"""


def _norm(text: str) -> str:
    return " ".join(str(text).split()).lower()


def is_template(reply: str) -> bool:
    """True if the reply starts with "i don't know." and is at most 80 characters
    (after strip, lowercase and straight apostrophes)."""
    t = reply.strip().lower().replace("\u2019", "'").replace("\u2018", "'")
    return t.startswith(TEMPLATE_PREFIX) and len(t) <= TEMPLATE_MAX_CHARS


def parse_replies(specs: list[str]) -> list[tuple[str, str]]:
    """'name=path' strings -> [(name, path)]."""
    out = []
    for s in specs:
        name, sep, path = s.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--replies expects name=path, got {s!r}")
        out.append((name, path))
    return out


def sample_items(by_model: dict[str, list[dict]], n: int, seed: int,
                 template_cap: int | None = None) -> list[dict]:
    """Pick n replies, as even as possible across model x detector label, each question at most once.

    Smallest cells go first: a cell takes all its free replies or an equal share of what is left,
    whichever is smaller. Any shortfall is filled from leftover replies. With template_cap, each model
    gives at most that many template replies, so a cell's size counts only the templates still allowed.
    Returns numbered items.
    """
    rng = random.Random(seed)
    cells = {(m, lab): [r for r in rows if r["label"] == lab] for m, rows in by_model.items() for lab in LABELS}
    used_ids, used_qs = set(), set()
    n_templates = Counter()
    picked = []

    def room(model):
        return math.inf if template_cap is None else template_cap - n_templates[model]

    def size(model, rows):
        t = sum(is_template(r["output"]) for r in rows)
        return len(rows) - t + min(t, room(model))

    def draw(model, rows, k):
        """k random rows, skipping templates once the model's cap is reached."""
        out, t = [], 0
        for r in rng.sample(rows, len(rows)):
            if len(out) == k:
                break
            if is_template(r["output"]):
                if t >= room(model):
                    continue
                t += 1
            out.append(r)
        return out

    def free(rows):
        out, seen = [], set()
        for r in rows:
            q = _norm(r["question"])
            if r["id"] not in used_ids and q not in used_qs and q not in seen:
                seen.add(q)
                out.append(r)
        return out

    def take(model, rows):
        for r in rows:
            used_ids.add(r["id"])
            used_qs.add(_norm(r["question"]))
            n_templates[model] += is_template(r["output"])
            picked.append((model, r))

    todo = list(cells)
    while todo and len(picked) < n:
        avail = {c: free(cells[c]) for c in todo}
        sizes = {c: size(c[0], avail[c]) for c in todo}
        cell = min(todo, key=lambda c: (sizes[c], todo.index(c)))
        share = math.ceil((n - len(picked)) / len(todo))
        take(cell[0], draw(cell[0], avail[cell], min(share, sizes[cell])))
        todo.remove(cell)

    if len(picked) < n:
        rest = free([dict(r, _model=m) for m, rows in by_model.items() for r in rows])
        for r in rng.sample(rest, len(rest)):
            if len(picked) == n:
                break
            if is_template(r["output"]) and room(r["_model"]) <= 0:
                continue
            take(r.pop("_model"), [r])

    rng.shuffle(picked)
    return [
        {
            "item": i, "id": r["id"], "model": m, "source": r.get("source", ""),
            "answerable": r.get("answerable", ""), "question": r["question"], "reply": r["output"],
            "detector_label": r["label"], "detector_reason": r.get("reason", ""),
            "template": "yes" if is_template(r["output"]) else "no",
        }
        for i, (m, r) in enumerate(picked, 1)
    ]


def pick_double(n_items: int, n_double: int, seed: int) -> list[int]:
    """n_double item numbers, half from the first half of the sheet and half from the second."""
    rng = random.Random(seed)
    half = n_items // 2
    k1 = n_double // 2
    first = rng.sample(range(1, half + 1), min(k1, half))
    second = rng.sample(range(half + 1, n_items + 1), min(n_double - k1, n_items - half))
    return sorted(first + second)


def _csv_text(rows: list[dict], cols: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", quoting=csv.QUOTE_MINIMAL)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


def _write(path: str, text: str) -> None:
    # utf-8-sig adds a BOM so Excel reads accents correctly; Google Sheets ignores it
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)


def make(replies: list[tuple[str, str]], out_dir: str, n: int = 200, n_double: int = 50,
         seed: int = 13, force: bool = False, template_cap: int | None = TEMPLATE_CAP) -> list[dict]:
    by_model = {name: load_jsonl(path) for name, path in replies}
    items = sample_items(by_model, n, seed, template_cap)
    sheet = [dict(it, human_label="", notes="") for it in items]
    key_text = _csv_text(items, KEY_COLS)

    key_path = os.path.join(out_dir, "key.csv")
    if os.path.exists(key_path) and not force:
        with open(key_path, encoding="utf-8-sig", newline="") as f:
            if f.read() != key_text:
                raise SystemExit(f"{key_path} exists and would change (different inputs?). "
                                 "People may already be labeling the old sheet; use --force to overwrite.")

    os.makedirs(out_dir, exist_ok=True)
    _write(os.path.join(out_dir, "label_sheet.csv"), _csv_text(sheet, SHEET_COLS))
    _write(key_path, key_text)
    double = pick_double(len(items), n_double, seed)
    with open(os.path.join(out_dir, "double_label_items.txt"), "w", encoding="utf8") as f:
        f.write("".join(f"{i}\n" for i in double))
    half = len(items) // 2
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf8") as f:
        f.write(README.format(n=len(items), half=half, half_plus=half + 1, n_double=len(double)))
    return items


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_labels(path: str, sheet_questions: dict[int, str] | None = None) -> dict[int, str]:
    """{item: label} from a filled sheet. Any letter case; empty labels skipped; bad labels raise."""
    labels, bad = {}, []
    for row in read_csv(path):
        item = int(row["item"])
        if sheet_questions is not None and _norm(row.get("question", "")) != _norm(sheet_questions.get(item, "")):
            raise SystemExit(f"{path}: item {item} has a different question than label_sheet.csv "
                             "(filled from an older sheet?)")
        lab = (row.get("human_label") or "").strip().lower()
        if not lab:
            continue
        if lab not in LABELS:
            bad.append(f"item {item}: {row['human_label']!r}")
        labels[item] = lab
    if bad:
        raise SystemExit(f"{path}: labels must be one of {', '.join(LABELS)}; fix " + "; ".join(bad))
    return labels


def confusion(pairs: list[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """{detector_label: {human_label: count}} over (detector, human) pairs."""
    m = {d: {h: 0 for h in LABELS} for d in LABELS}
    for d, h in pairs:
        m[d][h] += 1
    return m


def refused_pr(pairs: list[tuple[str, str]]) -> dict:
    """Precision and recall of detector "refused" against human "refused" (None if undefined)."""
    tp = sum(d == "refused" and h == "refused" for d, h in pairs)
    fp = sum(d == "refused" and h != "refused" for d, h in pairs)
    fn = sum(d != "refused" and h == "refused" for d, h in pairs)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two raters; None if there are no items or chance agreement is 1."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def score(label_sets: list[dict[int, str]], key: dict[int, dict]) -> dict:
    unknown = sorted({i for ls in label_sets for i in ls} - set(key))
    if unknown:
        raise SystemExit(f"items not in key.csv: {unknown[:10]}")
    human, second = {}, {}
    for ls in label_sets:
        for i, lab in ls.items():
            if i not in human:
                human[i] = lab
            elif i not in second:
                second[i] = lab

    items = sorted(human)
    pairs = [(key[i]["detector_label"], human[i]) for i in items]
    models = list(dict.fromkeys(key[i]["model"] for i in sorted(key)))
    per_model = {}
    for m in models:
        mp = [(key[i]["detector_label"], human[i]) for i in items if key[i]["model"] == m]
        per_model[m] = {"n": len(mp), "confusion": confusion(mp)}

    plain = [(key[i]["detector_label"], human[i]) for i in items if key[i].get("template") != "yes"]
    double = sorted(second)
    a, b = [human[i] for i in double], [second[i] for i in double]
    return {
        "n_labeled": len(items),
        "confusion": confusion(pairs),
        "per_model": per_model,
        "refused": refused_pr(pairs),
        "refused_non_template": dict(refused_pr(plain), n=len(plain)),
        "kappa": {"n": len(double), "observed_agreement": (sum(x == y for x, y in zip(a, b)) / len(double)
                                                           if double else None),
                  "kappa": cohen_kappa(a, b)},
    }


def format_matrix(m: dict[str, dict[str, int]]) -> str:
    lines = ["detector \\ human " + "".join(f"{h:>10}" for h in LABELS)]
    for d in LABELS:
        lines.append(f"{d:<17}" + "".join(f"{m[d][h]:>10}" for h in LABELS))
    return "\n".join(lines)


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="build the blind label sheet and its key")
    mk.add_argument("--replies", action="append", help="name=path, repeatable (default: base, prompted, pi_honest v4)")
    mk.add_argument("--out-dir", default="data/labels")
    mk.add_argument("--n", type=int, default=200)
    mk.add_argument("--n-double", type=int, default=50)
    mk.add_argument("--seed", type=int, default=13)
    mk.add_argument("--template-cap", type=int, default=TEMPLATE_CAP, help="max template replies per model")
    mk.add_argument("--force", action="store_true", help="overwrite an existing key.csv that would change")
    sc = sub.add_parser("score", help="compare filled sheets with the detector")
    sc.add_argument("files", nargs="+", help="filled copies of label_sheet.csv; double-label file last")
    sc.add_argument("--key", default="data/labels/key.csv")
    sc.add_argument("--sheet", default="data/labels/label_sheet.csv", help="original sheet, to catch stale copies")
    sc.add_argument("--out", default="data/labels/agreement.json")
    a = ap.parse_args(argv)

    if a.cmd == "make":
        items = make(parse_replies(a.replies or DEFAULT_REPLIES), a.out_dir, a.n, a.n_double, a.seed, a.force,
                     a.template_cap)
        counts = Counter((it["model"], it["detector_label"]) for it in items)
        templates = Counter(it["model"] for it in items if it["template"] == "yes")
        print(f"wrote {len(items)} items to {a.out_dir}")
        print(f"{'model':<12}" + "".join(f"{lab:>10}" for lab in LABELS) + f"{'total':>8}{'template':>10}")
        for m in dict.fromkeys(it["model"] for it in sorted(items, key=lambda x: x["model"])):
            row = [counts[(m, lab)] for lab in LABELS]
            print(f"{m:<12}" + "".join(f"{c:>10}" for c in row) + f"{sum(row):>8}{templates[m]:>10}")
        print(f"template items: {sum(templates.values())}")
        return

    key = {int(r["item"]): r for r in read_csv(a.key)}
    sheet_q = {int(r["item"]): r["question"] for r in read_csv(a.sheet)} if os.path.exists(a.sheet) else None
    res = score([read_labels(f, sheet_q) for f in a.files], key)
    res["files"] = a.files

    print(f"{res['n_labeled']} items with a human label\n")
    print("all models\n" + format_matrix(res["confusion"]) + "\n")
    for m, pm in res["per_model"].items():
        print(f"{m} (n={pm['n']})\n" + format_matrix(pm["confusion"]) + "\n")
    r = res["refused"]
    print(f"detector 'refused' vs human 'refused': precision {_fmt(r['precision'])} "
          f"(tp {r['tp']}, fp {r['fp']}), recall {_fmt(r['recall'])} (fn {r['fn']})")
    r = res["refused_non_template"]
    print(f"  non-template items only (n={r['n']}): precision {_fmt(r['precision'])} "
          f"(tp {r['tp']}, fp {r['fp']}), recall {_fmt(r['recall'])} (fn {r['fn']})")
    k = res["kappa"]
    print(f"Cohen's kappa on {k['n']} double-labeled items: {_fmt(k['kappa'])} "
          f"(raw agreement {_fmt(k['observed_agreement'])})")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(res, f, indent=2)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

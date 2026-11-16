"""Stage 1 of the legal task corpus: extract self-contained contract clauses.

Reads Pile of Law contract shards (raw full-text contracts from SEC filings),
splits each contract at its section headings, keeps whole sections whose
length is in range, labels four clause types from the section title, filters
noise, removes duplicates, and writes document-disjoint train / eval / KL splits.

Stage 2 (src/data/generate_clause_summaries.py) adds plain-English targets.

Stdlib only, so it runs on a laptop. Example:

    python -m src.data.build_legal_corpus                      # proposal defaults
    python -m src.data.build_legal_corpus --max-docs 500       # quick smoke test
    python -m src.data.build_legal_corpus --train-per-type 5000 --min-words 80 --max-words 280

Outputs (data/legal/):
    pool.jsonl         every clause that passed the filters (typed and "other")
    train.jsonl        balanced train clauses
    eval.jsonl         held-out task eval clauses (documents disjoint from train)
    kl_prompts.jsonl   fixed KL-drift prompts (documents disjoint from train and eval)
    stats.json         counts, filter rejections, settings
"""

from __future__ import annotations

import argparse
import collections
import json
import lzma
import random
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from src.common import CLAUSE_TYPES, DATA_DIR, stable_id, write_jsonl

HF_BASE = "https://huggingface.co/datasets/pile-of-law/pile-of-law/resolve/main/data/"
DEFAULT_SHARDS = ["train.atticus_contracts.4.jsonl.xz"]

# --------------------------------------------------------------------------
# Download / read
# --------------------------------------------------------------------------


def ensure_shard(name: str, raw_dir: Path) -> Path:
    """Download a shard once into raw_dir; resume-safe via a .part file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / name
    if dest.exists():
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    url = HF_BASE + name
    print(f"[download] {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "cs6180-corpus-builder"})
    with urllib.request.urlopen(req) as resp, open(part, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    part.rename(dest)
    return dest


def iter_docs(path: Path, max_docs: int | None) -> Iterator[dict]:
    with lzma.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs is not None and i >= max_docs:
                return
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# --------------------------------------------------------------------------
# Section segmentation
# --------------------------------------------------------------------------

# "ARTICLE V", "Article 7.", "ARTICLE IX - TERM"
ARTICLE_RE = re.compile(r"^(?:ARTICLE|Article)\s+([IVXLC]+|\d+)\b\.?\s*(.*)$")
# "Section 4.02 Title." / "SECTION 7. Title" / "Sec. 3"
SECTION_RE = re.compile(r"^(?:SECTION|Section|Sec\.)\s+(\d+(?:\.\d+)*)\.?\s*(.*)$")
# "3. Agreement to Indemnify." / "4.1 Election to Defer" / "6.4. Privileges"
NUMBERED_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z“\"].*)$")

TITLE_END_RE = re.compile(r"^(.{3,90}?)(?:\.\s|\.$|:\s|:$|\s[-\u2013\u2014]\s)")


@dataclass
class Heading:
    line: int
    level: int
    number: str
    title: str


@dataclass
class Node:
    heading: Heading
    end: int  # exclusive line index
    children: list["Node"] = field(default_factory=list)


def extract_title(rest: str) -> str:
    """Pull a short heading title ("Indemnification") off the start of a line."""
    rest = rest.strip().strip("“”\"")
    if not rest:
        return ""
    m = TITLE_END_RE.match(rest)
    cand = m.group(1) if m else (rest if len(rest.split()) <= 8 else "")
    cand = cand.strip()
    words = cand.split()
    if not words or len(words) > 10:
        return ""
    # Titles are Title Case or ALL CAPS; a sentence fragment usually is not.
    caps = sum(1 for w in words if w[:1].isupper() or not w[:1].isalpha())
    return cand if caps / len(words) >= 0.6 else ""


def parse_heading(line: str, idx: int) -> Heading | None:
    s = line.strip()
    if not s or len(s) > 400:
        return None
    if m := ARTICLE_RE.match(s):
        return Heading(idx, 0, m.group(1), extract_title(m.group(2)) or m.group(2).strip()[:80])
    if m := SECTION_RE.match(s):
        num = m.group(1)
        return Heading(idx, num.count(".") + 1, num, extract_title(m.group(2)))
    if m := NUMBERED_RE.match(s):
        num = m.group(1)
        title = extract_title(m.group(2))
        # A bare number + sentence is often a wrapped line ("10 days after...").
        # Require a title for numbered headings to cut false positives.
        if not title:
            return None
        return Heading(idx, num.count(".") + 1, num, title)
    return None


CONTINUES_RE = re.compile(r"[A-Za-z0-9,\u2019\-]$")


def starts_new_block(lines: list[str], i: int) -> bool:
    """True unless line i continues a sentence from the line above.

    Contracts are hard-wrapped, so a cross-reference like "...as defined in /
    Section 3(a) below." can start a line. If the previous non-empty line ends
    mid-sentence (a letter, digit, comma), line i cannot be a heading.
    """
    for j in range(i - 1, max(i - 4, -1), -1):
        prev = lines[j].replace("\u00a0", " ").strip()
        if prev:
            return not CONTINUES_RE.search(prev) or prev.isupper()
    return True


def build_tree(headings: list[Heading], n_lines: int) -> list[Node]:
    """Turn a flat heading list into a tree: a node spans until the next heading at <= its level."""
    nodes: list[Node] = []
    for i, h in enumerate(headings):
        end = n_lines
        for h2 in headings[i + 1 :]:
            if h2.level <= h.level:
                end = h2.line
                break
        nodes.append(Node(h, end))
    roots: list[Node] = []
    stack: list[Node] = []
    for nd in nodes:
        while stack and not (stack[-1].heading.level < nd.heading.level and nd.heading.line < stack[-1].end):
            stack.pop()
        (stack[-1].children if stack else roots).append(nd)
        stack.append(nd)
    return roots


# --------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------

JUNK_LINE_RE = re.compile(
    r"^\s*(?:-{5,}|_{5,}|={5,}|\*{3,}|\d{1,3}|-\s*\d{1,3}\s*-|Page\s+\d+(?:\s+of\s+\d+)?|"
    r"\[?Signature [Pp]age.*|Exhibit\s+[\w.\-]+)\s*$"
)
SUBCLAUSE_RE = re.compile(r"^\(([a-z]{1,4}|[ivxl]{1,5}|\d{1,2}|[A-Z])\)\s")


def clean_block(lines: list[str]) -> str:
    """Unwrap hard-wrapped lines into paragraphs; keep (a)/(i) sub-clauses on their own lines."""
    paras: list[list[str]] = []
    cur: list[str] = []
    for raw in lines:
        s = raw.replace(" ", " ").replace("\t", " ").strip()
        s = re.sub(r" {2,}", " ", s)
        if not s or JUNK_LINE_RE.match(s):
            if cur:
                paras.append(cur)
                cur = []
            continue
        if cur and SUBCLAUSE_RE.match(s):
            paras.append(cur)
            cur = []
        cur.append(s)
    if cur:
        paras.append(cur)
    text = "\n".join(" ".join(p) for p in paras)
    # Re-join paragraphs that a page break split mid-sentence.
    text = re.sub(r"(?<=[a-z,;])\n(?=[a-z])", " ", text)
    return text.strip()


# --------------------------------------------------------------------------
# Clause typing and filters
# --------------------------------------------------------------------------

# Order matters: first match wins. The project uses CLAUSE_TYPES (src/common.py);
# the extra types are labelled too so stats.json shows what else is available.
TITLE_TYPE_RULES: list[tuple[str, re.Pattern]] = [
    ("limitation_of_liability", re.compile(r"limitation[s]? (?:of|on) (?:liabilit|damage)|exclusion of (?:damages|liabilit)|consequential damages|liability cap", re.I)),
    ("indemnification", re.compile(r"indemnif|hold harmless", re.I)),
    ("confidentiality", re.compile(r"confidential|non-?disclosure|proprietary information", re.I)),
    ("non_compete", re.compile(r"non-?compet|non-?solicit|restrictive covenant", re.I)),
    ("termination", re.compile(r"\bterminat", re.I)),
    ("governing_law_disputes", re.compile(r"governing law|arbitration|dispute|jurisdiction|venue", re.I)),
    ("assignment", re.compile(r"^assignment|successors and assigns", re.I)),
    ("representations_warranties", re.compile(r"representations? and warrant", re.I)),
    ("intellectual_property", re.compile(r"intellectual property|\bpatent|\blicen[cs]e grant", re.I)),
    ("insurance", re.compile(r"^insurance", re.I)),
    ("force_majeure", re.compile(r"force majeure", re.I)),
]

# Body evidence required in addition to the title, so a "Termination" heading
# over a one-line cross-reference does not count.
BODY_EVIDENCE: dict[str, re.Pattern] = collections.defaultdict(lambda: re.compile(r"."), {
    "limitation_of_liability": re.compile(r"liab|damages", re.I),
    "indemnification": re.compile(r"indemnif", re.I),
    "confidentiality": re.compile(r"confidential", re.I),
    "termination": re.compile(r"terminat", re.I),
    "non_compete": re.compile(r"compet|solicit", re.I),
})

CROSS_REF_RE = re.compile(r"\b(?:Section|Article|Exhibit|Schedule|Annex|Appendix|paragraph)\s+[\dIVXA-Z]", re.I)
PLACEHOLDER_RE = re.compile(r"_{3,}|\[\s*\]|\[[●•·]\]|\[\*+\]|\*\*\*")


def classify(title: str, parent_title: str, text: str) -> str:
    for ctype, pat in TITLE_TYPE_RULES:
        if pat.search(title) or (not title and pat.search(parent_title)):
            if BODY_EVIDENCE[ctype].search(text):
                return ctype
    return "other"


def reject_reason(text: str, args: argparse.Namespace) -> str | None:
    words = text.split()
    n = len(words)
    if n < args.min_words:
        return "too_short"
    if n > args.max_words:
        return "too_long"
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.70:
        return "low_alpha"
    digits = sum(c.isdigit() for c in text)
    if digits / max(len(text), 1) > 0.06:
        return "numeric_table"
    upper = sum(c.isupper() for c in text)
    if upper / max(letters, 1) > 0.65:
        return "all_caps"
    if len(PLACEHOLDER_RE.findall(text)) > args.max_placeholders:
        return "placeholders"
    if len(CROSS_REF_RE.findall(text)) > args.max_cross_refs:
        return "not_self_contained"
    if text.rstrip()[-1:] not in ".;:)”\"":
        return "truncated"
    return None


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# --------------------------------------------------------------------------
# Main extraction
# --------------------------------------------------------------------------


def clauses_from_doc(doc: dict, args: argparse.Namespace, rejects: collections.Counter) -> Iterator[dict]:
    text = doc.get("text") or ""
    lines = text.split("\n")
    headings = [
        h for i, ln in enumerate(lines)
        if starts_new_block(lines, i) and (h := parse_heading(ln, i))
    ]
    if len(headings) < 3:  # letters / short agreements without structure
        rejects["doc_no_structure"] += 1
        return
    url = doc.get("url", "")
    # Every Atticus record has the same url (the CUAD repo), so identify a document
    # by its text. Re-filed copies of one contract then share an id, which keeps
    # them on the same side of the train/held-out split.
    doc_id = stable_id(re.sub(r"\s+", " ", text[:3000]))

    def visit(node: Node, parent_title: str) -> Iterator[dict]:
        body = clean_block(lines[node.heading.line : node.end])
        n = len(body.split())
        if n > args.max_words and node.children:
            for ch in node.children:
                yield from visit(ch, node.heading.title or parent_title)
            return
        reason = reject_reason(body, args)
        if reason:
            rejects[reason] += 1
            return
        ctype = classify(node.heading.title, parent_title, body)
        yield {
            "id": stable_id(doc_id, node.heading.number, body[:200]),
            "doc_id": doc_id,
            "url": url,
            "section": node.heading.number,
            "title": node.heading.title,
            "parent_title": parent_title,
            "clause_type": ctype,
            "n_words": n,
            "text": body,
        }

    for root in build_tree(headings, len(lines)):
        yield from visit(root, "")


def split_and_sample(pool: list[dict], args: argparse.Namespace) -> dict[str, list[dict]]:
    """Document-disjoint splits: held-out docs feed eval + KL; the rest feed train."""
    rng = random.Random(args.seed)
    typed = [c for c in pool if c["clause_type"] in args.types]
    docs = sorted({c["doc_id"] for c in typed})
    rng.shuffle(docs)
    n_hold = max(1, int(len(docs) * args.heldout_doc_frac))
    hold_docs = set(docs[:n_hold])

    out: dict[str, list[dict]] = {"train": [], "eval": [], "kl": []}
    for ctype in args.types:
        tr = [c for c in typed if c["clause_type"] == ctype and c["doc_id"] not in hold_docs]
        ho = [c for c in typed if c["clause_type"] == ctype and c["doc_id"] in hold_docs]
        rng.shuffle(tr)
        rng.shuffle(ho)
        # Cap clauses per document so one long template does not dominate.
        tr = cap_per_doc(tr, args.max_per_doc)
        ho = cap_per_doc(ho, args.max_per_doc)
        out["train"] += tr[: args.train_per_type]
        out["eval"] += ho[: args.eval_per_type]
        out["kl"] += ho[args.eval_per_type : args.eval_per_type + args.kl_per_type]
        for split, want, have in (
            ("train", args.train_per_type, len(tr)),
            ("eval", args.eval_per_type, len(ho)),
            ("kl", args.kl_per_type, max(0, len(ho) - args.eval_per_type)),
        ):
            if have < want:
                print(f"[warn] {split}/{ctype}: wanted {want}, only {have} available", file=sys.stderr)
    for v in out.values():
        rng.shuffle(v)
    return out


def cap_per_doc(rows: list[dict], k: int) -> list[dict]:
    seen: collections.Counter = collections.Counter()
    kept = []
    for r in rows:
        if seen[r["doc_id"]] < k:
            kept.append(r)
            seen[r["doc_id"]] += 1
    return kept


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", nargs="+", default=DEFAULT_SHARDS, help="Pile of Law shard filenames under data/")
    p.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw")
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "legal")
    p.add_argument("--max-docs", type=int, default=None, help="per shard; for smoke tests")
    p.add_argument("--min-words", type=int, default=200)
    p.add_argument("--max-words", type=int, default=500)
    p.add_argument("--max-cross-refs", type=int, default=3)
    p.add_argument("--max-placeholders", type=int, default=2)
    p.add_argument("--train-per-type", type=int, default=500)
    p.add_argument("--eval-per-type", type=int, default=50)
    p.add_argument("--kl-per-type", type=int, default=25)
    p.add_argument("--max-per-doc", type=int, default=2)
    p.add_argument("--heldout-doc-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--types", nargs="+", default=list(CLAUSE_TYPES), help="clause types to sample into splits")
    args = p.parse_args(argv)

    rejects: collections.Counter = collections.Counter()
    seen_keys: set[str] = set()
    pool: list[dict] = []
    n_docs = 0
    for shard in args.shards:
        path = ensure_shard(shard, args.raw_dir)
        for doc in iter_docs(path, args.max_docs):
            n_docs += 1
            for c in clauses_from_doc(doc, args, rejects):
                key = norm_key(c["text"])
                # Exact dup, or same opening 60 words (boilerplate templates reused across filings).
                k2 = " ".join(key.split()[:60])
                if key in seen_keys or k2 in seen_keys:
                    rejects["duplicate"] += 1
                    continue
                seen_keys.update((key, k2))
                c["source_shard"] = shard
                pool.append(c)
            if n_docs % 1000 == 0:
                print(f"[progress] docs={n_docs} pool={len(pool)}", file=sys.stderr)

    splits = split_and_sample(pool, args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "pool.jsonl", pool)
    write_jsonl(args.out_dir / "train.jsonl", splits["train"])
    write_jsonl(args.out_dir / "eval.jsonl", splits["eval"])
    write_jsonl(args.out_dir / "kl_prompts.jsonl", splits["kl"])

    def type_counts(rows):
        return dict(collections.Counter(r["clause_type"] for r in rows))

    stats = {
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "docs_read": n_docs,
        "pool_size": len(pool),
        "pool_by_type": type_counts(pool),
        "rejections": dict(rejects.most_common()),
        "splits": {k: {"n": len(v), "by_type": type_counts(v)} for k, v in splits.items()},
        "doc_overlap_train_eval": len({r["doc_id"] for r in splits["train"]} & {r["doc_id"] for r in splits["eval"] + splits["kl"]}),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("docs_read", "pool_size", "pool_by_type", "splits", "doc_overlap_train_eval")}, indent=2))


if __name__ == "__main__":
    main()

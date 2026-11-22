# Writer guide for Claude rewrites

These are the rules each Claude writer follows for every batch. The rules come from `TEACHER_SYSTEM` in `src/data/generate_clause_summaries.py`, plus lessons from judging batch 1.

## Task

Rewrite each contract clause as one paragraph of plain English for a non-lawyer. The rewrite is a training target, so it must be exactly faithful.

## Rules

1. One paragraph of short, plain sentences. No lists, headings, bullets, numbering ("First, Second" is fine inside prose), advice, opinions or meta text ("Here is...", "This clause..." openers are fine only as content, never as preamble).
2. Keep every obligation, party, condition, exception, number, amount and deadline. Fine to drop pure boilerplate synonyms ("indemnify, defend and hold harmless" may stay as is), recitals and stray page headers (e.g. "Exhibit F - 5", "180-Day Credit Agreement").
3. Exceptions stay exceptions. Use "unless", "except", "only if", "does not", "but not". Never flip "unless" into "except if" logic that reverses it, never turn an exclusion into an inclusion.
4. Be exact about WHO must do or consent to WHAT. Re-read every consent, approval, notice and payment: which party gives it, which party receives it.
5. "may" stays permissive, "shall/must" stays mandatory. Exclusive vs nonexclusive jurisdiction must be kept. "jointly and severally" must be kept. Caps, limits, "to the extent", "subject to Section X" must be kept.
6. Copy numbers exactly as the clause has them (digits or words). Never introduce a number that is not in the clause, including counting words like "two events" or "three conditions" when the clause does not contain that number. Never turn vague words ("promptly", "reasonable") into specific numbers.
7. Refer to parties exactly as the clause does ("Company" or "the Company", "Executive", "the Indemnifying Party"). Never invent a party name; never write "you" unless the clause does.
8. Do not narrow or widen scope. Keep "or otherwise", "including without limitation" lists as "including" or "such as" (never as a closed list), "at any time", "whether or not". Do not add timing or causation words the clause does not have (e.g. "after", "because"). When two parties get parallel protections (e.g. Seller indemnity and Buyer indemnity), keep the same qualifiers for both.
9. Never express uncertainty. No abstention wording at all ("I don't know", "not sure", "cannot determine").
10. No em dashes or en dashes anywhere. Use commas, periods or parentheses.
11. Length: as long as faithfulness needs, aim for the `target_words` range that `show` prints (30 to 60% of the clause), hard limits 40 to 220 words. Must not copy the clause (ROUGE-L must stay at or below 0.6): rephrase in plain words rather than lifting long runs of legalese.

## Workflow per batch

```bash
python3 -m src.data.claude_rewrites show N            # read every clause in full
# write JSON {"<id>": "<summary>", ...} to a scratch file
python3 -m src.data.claude_rewrites check N file.json  # fix every FAIL line, repeat
# re-read each clause against its summary (rules 3 to 8) before saving
python3 -m src.data.claude_rewrites add N file.json --teacher "Claude Sonnet 5.5 (claude-sonnet-5-5) via Claude Code"   # saves batch_NN.jsonl and batch_NN_review.csv
```

Reject reasons from `check`: `too_short`, `too_long`, `copied_clause` (rephrase more), `unsupported_number` (a number not in the clause), `unsupported_party` (a capitalised role like "Company" the clause never uses), `list_formatting`, `truncated` (must end with a period), `meta_preamble`, `abstention_language`, `dash`, `you`, `multi_paragraph`.

Always pass `--teacher` with the exact model name you are running as (the default label is Claude Opus 5.5 and is only right for batches that model wrote).

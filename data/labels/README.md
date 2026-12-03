# Labeling guide: refusal detector check

`label_sheet.csv` has 200 model replies, numbered 1-200, in random order. It does not show which model
wrote a reply or what the detector said. Please don't look at `key.csv` until you are done.

## Who labels what

- Ayush: items 1-100
- Param: items 101-200
- Astitva: the 50 items listed in `double_label_items.txt` (a second, independent label)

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

    python3 -m src.eval.label_sheet score data/labels/label_sheet_ayush.csv \
        data/labels/label_sheet_param.csv data/labels/label_sheet_astitva.csv

Pass Astitva's file last: an item's main label comes from the first file that labels it, and items
labeled twice are used for Cohen's kappa. Results are saved to `agreement.json`.

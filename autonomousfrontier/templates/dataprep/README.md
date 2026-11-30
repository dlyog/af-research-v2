<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->
# Data preparation

Training always reads one format: parquet shards with a `text` column, the layout of Hugging
Face datasets. This folder turns any pile of documents into that format, separately from
training.

```
dataprep/
  build_dataset.py      the pipeline
  example/              a ready-made example built from this project's own documentation
    raw/                the documents as collected (.md .html .pdf .docx .doc .txt .jsonl)
    curated/            documents.jsonl: extracted, cleaned, deduplicated text in chunks
                        report.txt: what was extracted, skipped or failed
    dataset/            shard_00000.parquet ... (training), the last shard (validation),
                        dataset_info.json, and a dataset card (README.md)
  custom/raw/           put your own documents here
```

## Your documents in three steps

```sh
cp ~/my-docs/* dataprep/custom/raw/              # 1. collect
./af.sh dataset build custom                     # 2. raw -> curated -> dataset
./af.sh --profile docs-custom dgx train 30min    # 3. train on it (the build made this profile)
```

`af` copies the dataset to the execution node before training. Make more projects by creating
`dataprep/<name>/raw/`; `./af.sh dataset list` shows them all.

## What each stage does

| Stage | |
|---|---|
| raw &rarr; text | `.txt` `.md` `.rst` read directly; `.html` tags removed; `.pdf` via pypdf; `.docx` read directly; `.doc` and `.rtf` via macOS `textutil`, `antiword` or LibreOffice; `.jsonl` uses each record's `text` |
| text &rarr; curated | Unicode and whitespace normalized; split on paragraph breaks into chunks of about 3,000 characters (the baseline packs documents into 1,024-token rows); chunks under 200 characters and exact duplicates dropped |
| curated &rarr; dataset | whole documents held out for validation (`--val-fraction`, default 0.1), so no document is in both splits; written as parquet with many row groups, so every training process gets its own share |

The builder runs on the controller with the Python set in `af.json` (`"controller": {"python": ...}`),
which needs `pyarrow`, and `pypdf` for PDF files. A dataset folder is also a valid Hugging Face
dataset: it can be uploaded with `huggingface-cli upload`.

The text is tokenized with the baseline's 8,192-entry tokenizer, which was built for English web
text. Data never leaves your machines unless you upload it.

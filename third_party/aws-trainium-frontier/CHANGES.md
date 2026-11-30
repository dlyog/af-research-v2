<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->
# Changes to the AWS Neuron trainium-frontier starter kit

`train.py`, `prepare.py` and `tokenizers/tokenizer_8192.zip` in this repository come from the
AWS Neuron trainium-frontier starter kit, Copyright Amazon.com, Inc. or its affiliates,
licensed under the Apache License 2.0 (`LICENSE` and `NOTICE` in this folder).

DLYog Lab Research Services LLC modified the two Python files as listed below. Each change
is marked with a `DLYog:` comment in the code. The tokenizer file is unchanged
(SHA-256 `12fa2c4a56d9f26d46e8ea0a57f69d78145930eecb0a765c9bfc085176af8a54`).

## prepare.py

- Added the Amazon copyright header and replaced the module description.
- Reads `task.json` next to the file. The data repository, file pattern, text column,
  training and validation shards, cache folder, tokenizer file, vocabulary size, checksums
  and evaluation size come from it. The defaults are the starter kit's original values,
  except the cache folder (`~/.cache/autonomous-frontier/climbmix`).
- The tokenizer is looked up in `tokenizers/` instead of `artifacts/`.
- Supports `"source": "local"` in `task.json`: shards are read from a dataset folder built by
  `dataprep/build_dataset.py` (copied to the node by `af`) instead of being downloaded; the
  shard layout comes from that folder's `dataset_info.json`.
- Environment variables renamed from the `NEURON_COMPETITION_R1_` prefix to `AF_`; two
  internal names renamed (`af_bpe`, `af_train_for_eval`).
- `python prepare.py` with no command runs `setup`; added a `status` command that prints
  whether the data and tokenizer are ready.

## train.py

- Added the Amazon copyright header and replaced the module description.
- `MAX_TRAIN_SECONDS` now comes from a plain `TIME_BUDGET` setting (default 1800 seconds,
  as before), and a `SKIP_COMPILE_TIME` setting (default `True`, the original behaviour)
  decides whether the clock restarts after the first five optimizer steps.
- The checkpoint folder defaults to `AF_RUN_DIR`, the run folder set by `af`.
- The evaluation size defaults to `EVAL_TOKENS` from `prepare.py`.
- Prints `compile_seconds` (the measured startup and compilation time).
- Detects and supports Apple silicon (`mps`) in device selection, setup and synchronization;
  it computes in float32 there, the script's existing default for other devices.
- Environment variables renamed from the `NEURON_COMPETITION_R1_` prefix to `AF_`.

The model, optimizer, data loading, evaluation and metric are otherwise unchanged.

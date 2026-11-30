---
configs:
- config_name: default
  data_files:
  - split: train
    path:
    - shard_00000.parquet
  - split: validation
    path: shard_00001.parquet
---

# example

Built by AutonomousFrontier dataprep from 10 documents (95,904 characters). One `text` column; whole documents are held out for validation.

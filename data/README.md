# data/

Two kinds of files live here: the two experiment samples, which are committed, and the raw
datasets, which are downloaded and ignored by git.

## Committed: the experiment samples

| File | Contents |
|---|---|
| `bird_sample_150.json` | 150 BIRD Mini-Dev SQLite questions: 44 simple, 75 moderate, 31 challenging, across all 11 databases |
| `hotpot_sample_150.json` | 150 HotpotQA distractor dev questions: 120 bridge, 30 comparison |

Every result in `experiments/` was produced from these two files, so treat them as frozen.
`harness/test_data_samples.py` checks their counts, IDs and SHA-256 hashes in CI.

How they were made (both steps are deterministic and reproduce the committed files byte for
byte from the raw data):

```bash
python pipelines/sample_tasks.py           # stratified sample, seed 42 (overwrites both files)
python pipelines/replace_bad_questions.py  # swaps BIRD 1526 for 281, same difficulty
```

Run them together or not at all: `sample_tasks.py` on its own brings back question 1526, whose
gold SQL returns NULL (the question says 634.8, the gold query filters on 1513.12).

## Downloaded: the raw datasets (ignored by git)

```bash
python -m pipelines.download_data
```

| Path | Size | Used for |
|---|---|---|
| `bird/minidev/MINIDEV/mini_dev_sqlite.json` | 0.3 MB | the 500 Mini-Dev questions (sampling, data summary) |
| `bird/minidev/MINIDEV/dev_databases/<db_id>/<db_id>.sqlite` | 1.4 GB | executing and scoring SQL (refiner, `verify_sql`) |
| `hotpot/hotpot_dev_distractor_v1.json` | 45 MB | the 7,405 HotpotQA dev questions (sampling only) |

The BIRD zip also contains MySQL and PostgreSQL dumps (`MINIDEV_mysql/`, `MINIDEV_postgresql/`,
about 1.9 GB together). The project only uses SQLite, so the download script deletes them after
unzipping. For a download made before that change:

```bash
python -m pipelines.download_data --prune
```

Pass `--keep-all` to keep the other dialects.

Without the BIRD databases the pipelines still run, but SQL answers are not executed or scored
(`is_correct` is left blank). The QA pipeline only needs `hotpot_sample_150.json`.

## Checks that use this folder

```bash
python -m pipelines.test_verifiers           # gold vs gold on all 150 + 150 samples (needs the databases)
python -m pipelines.test_verifiers_negative  # 16 wrong answers that must fail (no downloads needed)
```

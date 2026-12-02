# pmoa-tts-reconstruction

Rebuilds the readable [PMOA-TTS](https://huggingface.co/datasets/snoroozi/pmoa-tts) dataset from its hash-indexed
Hugging Face release.

In that release, each row derived from an article distributed under a CC BY-NC-ND license carries, for each event, an
opaque identifier `"h:<32 hex>"` with `time = null`, and identifiers in place of its demographics and diagnoses. This
package downloads the cited PMC articles, rebuilds their exact source texts, resolves every identifier with the two
dictionaries it ships, and returns an ordinary Hugging Face `DatasetDict` with the original five columns
(`pmc_id`, `case_report_id`, `textual_timeseries`, `demographics`, `diagnoses`), each event's readable text and its
original integer timestamp. All other rows are already readable and are returned unchanged.

## Install

The two dictionaries in `pmoa_tts_reconstruction/data/` (181 MB) are stored with Git LFS: clone this repository with
Git LFS installed (or run `git lfs pull` in an existing clone), then install the package from the repository root:

```bash
pip install ./pmoa-tts-reconstruction
```

Alternatively, run `pip install .` from inside `pmoa-tts-reconstruction/`.

Python >= 3.9 (tested with Python 3.15). The dependencies (`datasets`, `huggingface_hub`, `pyarrow`, `lxml`, `requests`)
are installed by pip.

## Use

```python
from pmoa_tts_reconstruction import load_pmoa_tts

dataset = load_pmoa_tts()                 # snoroozi/pmoa-tts, revision main

train_l33 = dataset["train_L33"]
train_dsr1 = dataset["train_DSR1"]
case_study = dataset["case_study_100"]
print(train_l33[0])
```

An exact dataset revision, or only some splits (only their data files are downloaded):

```python
dataset = load_pmoa_tts(revision="<commit hash>")
dataset = load_pmoa_tts(splits=["case_study_100"])
```

An already loaded `DatasetDict`, one split, or a subset of a split:

```python
from datasets import load_dataset
from pmoa_tts_reconstruction import reconstruct

raw = load_dataset("snoroozi/pmoa-tts")   # if you pass revision=..., pass the same revision= to reconstruct
dataset = reconstruct(raw)
sample = reconstruct(raw["train_DSR1"].select(range(1000)))
```

A local copy of the dataset repository (`README.md`, `data/`, `reconstruction/`):
`load_pmoa_tts(local_path="path/to/pmoa-tts")`.

Other arguments: `cache_dir` (source-text cache, default `~/.cache/pmoa_tts` or `$PMOA_TTS_CACHE`), `workers`
(parallel downloads, default 16) and `verbose=False` (no progress messages). To rebuild once and reuse the result,
save it with `dataset.save_to_disk(...)` and reload it with `datasets.load_from_disk(...)`.

## How it works

1. Reads `reconstruction/nd_article_sources.parquet` from the same dataset revision. For each CC BY-NC-ND article,
   it lists the PMC article version and the SHA-256 checksums of the two source texts that the identifiers refer to.
2. Downloads those article versions from the PMC Article Datasets on AWS (`s3://pmc-oa-opendata`; PMC's OAI-PMH
   service for the few articles absent there). It renders `body.txt` and `aux.txt` with the normalization that the
   annotations' offsets refer to, and keeps a text only if its checksum matches. Verified texts are cached, so a
   second run downloads nothing.
3. Loads the dictionary of each split's model (`llama33.pkl.gz` for `train_L33` and `case_study_100`,
   `deepseekr1.pkl.gz` for `train_DSR1`) one at a time, with an unpickler that refuses any code reference. Each
   identifier is resolved as one of four kinds: (E)xact span of a source text, (L)ocal reconstruction by a short
   program over a passage, (D)ictionary string, or (F)ield value for demographics and diagnoses. Every event gets
   back its original timestamp, in the original order, with repeated events included.
4. Returns a `datasets.DatasetDict` (or `Dataset`) with the original features.

Instead of returning guessed or partially rebuilt rows, the package raises `ReconstructionError` in any of these
cases:

- a dictionary does not have its expected SHA-256 (for example, it is a Git LFS pointer file) or belongs to another
  release;
- the source table is missing, or belongs to another release (for example, an older, readable revision of the
  dataset);
- an article's source text cannot be rebuilt with its expected checksum and length;
- an identifier is unknown or used in the wrong place, or its instruction does not fit the source text;
- a row of a CC BY-NC-ND article is not in hash-indexed form, or another row contains identifiers;
- the splits or columns are not those of PMOA-TTS.

Rebuilding all three splits for the first time downloads about 52,000 articles (0.8 GB of cached text) and takes
about 5 minutes with 16 download processes. With a warm cache, it takes under 2 minutes. Peak memory is about 2.5 GB
for all three splits, and less for a single split. The downloads run in worker processes, so in a Python script call
`load_pmoa_tts()` under `if __name__ == "__main__":`. Only public data is requested.

## Layout

| file | content |
| --- | --- |
| `pmoa_tts_reconstruction/dataset.py` | `load_pmoa_tts`, `reconstruct`: Hugging Face loading, split handling |
| `pmoa_tts_reconstruction/decoder.py` | dictionaries, identifier kinds E/L/D/F, timestamps |
| `pmoa_tts_reconstruction/sources.py` | PMC retrieval, `body.txt` / `aux.txt`, checksums, cache |
| `pmoa_tts_reconstruction/data/` | `llama33.pkl.gz`, `deepseekr1.pkl.gz` (Git LFS) |

## License

The reconstruction software in this folder, including the two dictionaries in `pmoa_tts_reconstruction/data/` (which
hold PMOA-TTS annotation data), is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International License (CC BY-NC-SA 4.0), the same license as the PMOA-TTS annotations and metadata; see
[LICENSE](LICENSE). This license does not apply to the PMC source articles that the package downloads.

The rebuilt annotations are derived from PMC articles that remain under their own licenses; see the dataset card.

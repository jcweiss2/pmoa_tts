"""Hugging Face loading and reconstruction of the readable PMOA-TTS DatasetDict.

In the hash-indexed release, each row derived from an article under a CC BY-NC-ND license carries, for each event, an
opaque identifier "h:<32 hex>" with time = null, and identifiers in place of its demographics and diagnoses. The other
rows are readable and are returned unchanged. ``load_pmoa_tts`` and ``reconstruct``

  1. read the source table (reconstruction/nd_article_sources.parquet) of the same dataset revision and check that it
     belongs to the release of the dictionaries;
  2. rebuild the PMC source texts of the articles in the given rows and verify each against its SHA-256 (sources.py);
  3. resolve every identifier with the dictionary of its split's model, one dictionary at a time, and restore each
     event's original timestamp, in the original order (decoder.py);
  4. return a datasets.DatasetDict (or Dataset) with the five original columns and features.
"""
from __future__ import annotations

import os
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .decoder import ID_RE, Dictionary, ReconstructionError, decode_row
from .sources import _log, _pins, _read_sources, _source_text, prepare_sources

# The release this package rebuilds. RELEASE_ID is recorded in the header of both dictionaries and in the metadata of
# the source table, so a source table or dictionary of another release is refused.
REPO_ID = "snoroozi/pmoa-tts"
SOURCES_FILE = "reconstruction/nd_article_sources.parquet"
RELEASE_ID = "hr2-2a937f1b-encode-04dc4b61"
SPLIT_DICTIONARY = {"train_L33": "llama33", "train_DSR1": "deepseekr1", "case_study_100": "llama33"}
DICTIONARY_SHA256 = {                    # data/<name>.pkl.gz, checked before the file is unpickled
    "llama33": "06c367afe1262db05210579c2d9b6c347f3a1e1235cc77719a5b6b8a66345821",
    "deepseekr1": "1131b06a06a313fe6feb6151fd83620be7977cca1fbe4d0d9c92f73a7503db81",
}
COLUMNS = ("pmc_id", "case_report_id", "textual_timeseries", "demographics", "diagnoses")


def _default_cache() -> Path:
    if os.environ.get("PMOA_TTS_CACHE"):
        return Path(os.environ["PMOA_TTS_CACHE"])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pmoa_tts"


def _source_table(local_path=None, repo_id: Optional[str] = None,
                  revision: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Source pins by PMCID, from a local copy of the dataset repository or from the Hugging Face Hub."""
    if local_path is not None:
        path = Path(local_path) / SOURCES_FILE
        if not path.is_file():
            raise ReconstructionError(f"{path} not found: is {local_path} a copy of the hash-indexed PMOA-TTS release?")
    else:
        from huggingface_hub import hf_hub_download
        try:
            from huggingface_hub.errors import EntryNotFoundError
        except ImportError:                                  # huggingface_hub < 0.23
            from huggingface_hub.utils import EntryNotFoundError
        repo_id = repo_id or REPO_ID
        try:
            path = Path(hf_hub_download(repo_id, SOURCES_FILE, repo_type="dataset", revision=revision))
        except EntryNotFoundError as exc:
            raise ReconstructionError(f"{repo_id}@{revision or 'main'} has no {SOURCES_FILE}: is this revision the "
                                      "hash-indexed PMOA-TTS release?") from exc
    return _read_sources(path, RELEASE_ID)


def _split_parts(dataset, split: Optional[str]) -> Dict[str, Any]:
    """{split name: Dataset} of a DatasetDict or of one Dataset, after checking split names and columns."""
    import datasets
    if isinstance(dataset, datasets.Dataset):
        name = split or (str(dataset.split) if dataset.split is not None else None)
        if name not in SPLIT_DICTIONARY:
            raise ReconstructionError(f"cannot tell which split this Dataset is ({name!r}); pass split=...")
        parts = {name: dataset}
    elif isinstance(dataset, datasets.DatasetDict):
        unknown = [s for s in dataset if s not in SPLIT_DICTIONARY]
        if unknown:
            raise ReconstructionError(f"unknown split(s) {unknown}; this release has {sorted(SPLIT_DICTIONARY)}")
        parts = dict(dataset)
    else:
        raise ReconstructionError("reconstruct() takes a datasets.DatasetDict or datasets.Dataset (not streaming)")
    for name, ds in parts.items():
        if list(ds.column_names) != list(COLUMNS):
            raise ReconstructionError(f"{name}: columns {ds.column_names}, expected {list(COLUMNS)}")
    return parts


def _has_identifier(row: Dict[str, Any]) -> bool:
    """True if a row without source pins holds an identifier, which would otherwise be returned unreadable."""
    if any(isinstance(e, dict) and e.get("time") is None and isinstance(e.get("event"), str)
           and ID_RE.fullmatch(e["event"]) for e in row["textual_timeseries"] or ()):
        return True
    fields = list((row["demographics"] or {}).values()) + list(row["diagnoses"] or ())
    return any(isinstance(v, str) and ID_RE.fullmatch(v) for v in fields)


def _reconstruct_split(name: str, ds, d: Dictionary, pins: Dict[str, Dict[str, Any]], cache: Path, verbose: bool):
    """One split, or a subset of it: the rows of CC BY-NC-ND articles decoded, the other rows unchanged."""
    import datasets
    import pyarrow as pa
    t0 = time.time()
    schema = ds.features.arrow_schema
    read_text = partial(_source_text, cache)
    batches, buffer = [], []
    n_rows = n_events = 0
    for table in ds.with_format("arrow").iter(batch_size=1000):
        for row in table.to_pylist():
            src = pins.get(row["case_report_id"])
            if src is not None:
                row = decode_row(row, _pins(src), d, read_text)
                n_rows += 1
                n_events += len(row["textual_timeseries"])
            elif _has_identifier(row):
                raise ReconstructionError(f"{row['case_report_id']}: identifiers in a row that has no source pins")
            buffer.append(row)
        if len(buffer) >= 2000:
            batches.append(pa.RecordBatch.from_pylist(buffer, schema=schema))
            buffer = []
    if buffer:
        batches.append(pa.RecordBatch.from_pylist(buffer, schema=schema))
    # An explicit fingerprint: without one, datasets fingerprints an in-memory table by pickling it, a temporary copy
    # several times the size of the split.
    out = datasets.Dataset(pa.Table.from_batches(batches, schema=schema), info=ds.info.copy(), split=ds.split,
                           fingerprint=uuid.uuid4().hex)
    _log(verbose, f"{name}: {ds.num_rows} rows, {n_rows} rebuilt ({n_events} events) in {time.time() - t0:.1f} s")
    return out


def _rebuild(parts: Dict[str, Any], pins: Dict[str, Dict[str, Any]], cache_dir, workers: Optional[int],
             verbose: bool) -> Dict[str, Any]:
    cache = (Path(cache_dir) if cache_dir is not None else _default_cache()) / "sources"
    needed = set()
    for ds in parts.values():
        for table in ds.with_format("arrow", columns=["case_report_id"]).iter(batch_size=20000):
            needed.update(p for p in table.column(0).to_pylist() if p in pins)
    prepare_sources(pins, sorted(needed), cache, workers or min(16, 4 * (os.cpu_count() or 1)), verbose)
    out = {}
    for model in dict.fromkeys(SPLIT_DICTIONARY[name] for name in parts):     # one dictionary in memory at a time
        d = Dictionary(model, DICTIONARY_SHA256[model], RELEASE_ID)
        _log(verbose, f"dictionary {model}: {len(d.kind)} entries")
        for name, ds in parts.items():
            if SPLIT_DICTIONARY[name] == model:
                out[name] = _reconstruct_split(name, ds, d, pins, cache, verbose)
        del d
    return {name: out[name] for name in parts}


def reconstruct(dataset, *, revision: Optional[str] = None, repo_id: Optional[str] = None, local_path=None,
                split: Optional[str] = None, cache_dir=None, workers: Optional[int] = None, verbose: bool = True):
    """Rebuild a hash-indexed DatasetDict, or one split as a Dataset, into readable rows; returns the same type.

    The source table is read from the dataset's repository: ``repo_id`` (default snoroozi/pmoa-tts) at ``revision``
    (default main; pass the revision given to ``load_dataset``), or a local copy of the repository at ``local_path``.
    A Dataset needs its split name (``split``) unless ``dataset.split`` is train_L33, train_DSR1 or case_study_100.
    Subsets of a split, such as ``dataset.select(range(1000))``, are rebuilt as well. ``cache_dir`` and ``workers``
    as for ``load_pmoa_tts``."""
    import datasets
    parts = _split_parts(dataset, split)
    out = _rebuild(parts, _source_table(local_path, repo_id, revision), cache_dir, workers, verbose)
    if isinstance(dataset, datasets.Dataset):
        return next(iter(out.values()))
    return datasets.DatasetDict(out)


def _load_splits(path: str, revision: Optional[str], splits: Optional[Sequence[str]]):
    """The hash-indexed DatasetDict; with ``splits``, only the data files of those splits are downloaded."""
    import datasets
    if splits is None:
        return datasets.load_dataset(path, revision=revision)
    if not splits:
        raise ReconstructionError(f"splits={list(splits)} selects no split")
    files = datasets.load_dataset_builder(path, revision=revision).config.data_files    # split -> files, from the card
    unknown = [s for s in splits if s not in files]
    if unknown:
        raise ReconstructionError(f"unknown split(s) {unknown}; this release has {sorted(files)}")
    # The card lists the sizes of all splits, so the split check of datasets would fail for a subset of them.
    raw = datasets.load_dataset(path, revision=revision, data_files={s: files[s] for s in splits},
                                verification_mode="no_checks")
    return datasets.DatasetDict({s: raw[s] for s in splits})


def load_pmoa_tts(repo_id: Optional[str] = None, revision: Optional[str] = None, *, local_path=None,
                  splits: Optional[Sequence[str]] = None, cache_dir=None, workers: Optional[int] = None,
                  verbose: bool = True):
    """Load the hash-indexed PMOA-TTS release and return it rebuilt as a readable datasets.DatasetDict.

    Default: the ``main`` revision of snoroozi/pmoa-tts on the Hugging Face Hub. ``revision`` may be a branch, tag or
    commit hash; it is resolved to one commit, from which both the data and the source table are read.
    ``local_path``: a local copy of the dataset repository (README.md, data/, reconstruction/) instead of the Hub.
    ``splits``: a subset of train_L33, train_DSR1, case_study_100 (only their data files are downloaded).
    ``cache_dir``: source-text cache (default ~/.cache/pmoa_tts, or $PMOA_TTS_CACHE). ``workers``: download
    processes (default 16)."""
    import datasets
    if local_path is not None:
        path, commit = str(local_path), None
        pins = _source_table(local_path=local_path)
    else:
        from huggingface_hub import HfApi
        path = repo_id or REPO_ID
        commit = HfApi().dataset_info(path, revision=revision).sha
        _log(verbose, f"{path}@{revision or 'main'} = commit {commit}")
        pins = _source_table(repo_id=path, revision=commit)
    raw = _load_splits(path, commit, splits)
    return datasets.DatasetDict(_rebuild(_split_parts(raw, None), pins, cache_dir, workers, verbose))

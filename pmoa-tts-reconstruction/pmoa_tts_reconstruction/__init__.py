"""Rebuild the readable PMOA-TTS dataset from its hash-indexed Hugging Face release.

    from pmoa_tts_reconstruction import load_pmoa_tts

    dataset = load_pmoa_tts()          # datasets.DatasetDict: train_L33, train_DSR1, case_study_100
    print(dataset["train_L33"][0])

An already loaded DatasetDict, or one split of it, can be rebuilt as well:

    from datasets import load_dataset
    from pmoa_tts_reconstruction import reconstruct

    dataset = reconstruct(load_dataset("snoroozi/pmoa-tts"))

Modules: ``dataset`` (Hugging Face loading, split handling), ``decoder`` (dictionaries; tiers (E)xact reconstruction,
(L)ocal reconstruction and (D)ictionary lookup; timestamps, demographics and diagnoses), ``sources`` (PMC retrieval,
body.txt / aux.txt, checksums, cache).
"""
__version__ = "1.0.0"

from .dataset import load_pmoa_tts, reconstruct  # noqa: E402
from .decoder import ReconstructionError  # noqa: E402

__all__ = ["load_pmoa_tts", "reconstruct", "ReconstructionError", "__version__"]

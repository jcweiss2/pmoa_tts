# PMOA-TTS: PubMed Open Access Textual Time Series

📄 This repository accompanies the paper: [PMOA-TTS: Introducing the PubMed Open Access Textual Times Series Corpus](https://arxiv.org/abs/2505.20323).

## 📚 Overview

PMOA-TTS is the first large-scale, openly available dataset of 124,699 clinical case reports obtained from the non-commercial-use collection of the [PubMed Central (PMC) Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/), each converted into structured (event, time) timelines via a scalable LLM-based pipeline.

Our approach combines heuristic filtering with Llama 3.3 to identify single-patient case reports, followed by prompt-driven extraction using Llama 3.3 and DeepSeek R1, resulting in over 5.6 million timestamped clinical events.

This repository provides the codebase for timeline extraction, forecasting experiments, survival analysis, and evaluation.

## 📂 Repository Structure

- `make_tts/`: Scripts and notebooks for constructing the PMOA-TTS dataset from raw case reports.
- `forecasting_results/`: Code and results for forecasting experiments on the textual time series data.
- `survival_analyses/`: Tools and analyses for survival prediction tasks using the extracted timelines.
- `TTS_evaluation/`: Evaluation scripts assessing the quality of the extracted timelines.
- `pmoa-tts-reconstruction/`: Python package for reconstructing the readable annotations from the hash-indexed Hugging Face dataset.

Each subdirectory contains its own `README.md` with detailed instructions and information.

## 🛠️ Getting Started

**Step 1: Clone the repository**

```bash
git clone https://github.com/jcweiss2/pmoa_tts.git
cd pmoa_tts
git lfs pull
```

[Git LFS](https://git-lfs.com) is required to download the two reconstruction dictionaries (181 MB) in [`pmoa-tts-reconstruction/`](pmoa-tts-reconstruction/); `git lfs pull` fetches them if the clone did not.

**Step 2: Install the reconstruction package**

```bash
pip install ./pmoa-tts-reconstruction
```

The package supports Python 3.9 or newer, and pip installs its required dependencies. The research environment in Step 4 is not needed.

**Step 3: Access the PMOA-TTS dataset**

```python
from pmoa_tts_reconstruction import load_pmoa_tts

dataset = load_pmoa_tts()
```

**Note:** On macOS and Windows, when running this code from a Python script, place the `load_pmoa_tts()` call inside `if __name__ == "__main__":` because source downloads use multiprocessing. See the reconstruction package README for details.

`load_pmoa_tts()` downloads the dataset from [Hugging Face](https://huggingface.co/datasets/snoroozi/pmoa-tts), rebuilds its hash-indexed annotations from the cited PubMed Central articles, and returns the three splits (`train_L33`, `train_DSR1`, `case_study_100`) as a Hugging Face `DatasetDict` with readable annotations and timestamps.

Hugging Face's standard `load_dataset("snoroozi/pmoa-tts")` returns the raw hash-indexed release instead, in which annotations derived from case reports under a CC BY-NC-ND license are stored as opaque identifiers rather than readable text. See [`pmoa-tts-reconstruction/README.md`](pmoa-tts-reconstruction/README.md) for details and further options.

**Step 4: Environment setup for research experiments (optional)**

These steps set up an environment for the research code in this repository (see each subdirectory's `README.md`); they are not required for `load_pmoa_tts()`. Ensure you have Python 3.10 or higher installed. It's recommended to use a virtual environment.

```bash
conda create -n pmoa_tts python=3.10
conda activate pmoa_tts
conda install pandas scikit-learn numpy tensorboard -c conda-forge
conda install pytorch torchvision torchaudio -c pytorch
pip install transformers
conda install jupyter -c conda-forge
pip install sentencepiece
```

## 📄 Dataset Details

- **Number of Records:** in the current Hugging Face release, one per case report with a valid textual time series (the two training splits annotate the same case reports)  
  - `train_L33`: 124,348 records (Llama 3.3)  
  - `train_DSR1`: 124,348 records (DeepSeek R1)  
  - `case_study_100`: 88 records  
- **Data Format:** Parquet files, compatible with Hugging Face Datasets and pandas  
- **Languages:** English  
- **License:** CC BY-NC-SA 4.0 for the annotations and metadata (see License below)  
- **Tags:** clinical, time-series, biomedical, text  
- **Tasks Supported:** Text Classification, Time Series Forecasting  

Each data point includes:

- **Textual Time Series:** A sequence of timestamped clinical events  
- **Demographics:** Age, sex, and ethnicity (when available)  
- **Diagnoses:** Extracted diagnoses from the case report  

For more details, visit the [Hugging Face dataset page](https://huggingface.co/datasets/snoroozi/pmoa-tts).

## 📜 License

The dataset is derived from publicly available PubMed Open Access case reports.  
The released annotations and metadata are licensed under the **CC BY-NC-SA 4.0** license. Reuse conditions for the underlying PMC source articles vary by article and remain governed by each article's own license. Some source articles are distributed under CC BY-NC-ND licenses; the annotations derived from them are published on Hugging Face in hash-indexed form (see *Access the PMOA-TTS dataset* above).

The reconstruction software in [`pmoa-tts-reconstruction/`](pmoa-tts-reconstruction/), including its two dictionaries, is licensed under CC BY-NC-SA 4.0; see [`pmoa-tts-reconstruction/LICENSE`](pmoa-tts-reconstruction/LICENSE). That license applies only to the contents of that folder.

## 🙏 Acknowledgments

This dataset was generated as part of research at the **National Library of Medicine (NLM)** at the **National Institutes of Health (NIH)** and **Carnegie Mellon University (CMU)**.  
We thank the team responsible for maintaining the PubMed Central (PMC) Open Access Subset and the authors of the case reports that made this work possible.

## 📄 Citation

If you use PMOA-TTS in your research, please cite our papers:

```bibtex
@article{noroozizadeh2025pmoa,
  title={PMOA-TTS: Introducing the PubMed Open Access Textual Times Series Corpus},
  author={Noroozizadeh, Shahriar and Kumar, Sayantan and Chen, George H. and Weiss, Jeremy C.},
  journal={arXiv preprint arXiv:2505.20323},
  year={2025}}

@inproceedings{noroozizadeh2026forecasting,
  title={Forecasting clinical risk from textual time series: structuring narratives for temporal AI in healthcare},
  author={Noroozizadeh, Shahriar and Kumar, Sayantan and Weiss, Jeremy C},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={46},
  pages={39080--39088},
  year={2026}
}

@inproceedings{noroozizadeh26reconstructing,
  author    = {Noroozizadeh, Shahriar and Weiss, Jeremy},
  title     = {Reconstructing Sepsis Trajectories from Clinical Case Reports Using LLMs:
               The Textual Time Series Corpus for Sepsis},
  booktitle = {Proceedings of the 7th Conference on Health, Inference, and Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {333},
  pages     = {10--51},
  year      = {2026},
  publisher = {PMLR},
  address   = {Online},
  url       = {https://proceedings.mlr.press/v333/noroozizadeh26a.html}
}
   

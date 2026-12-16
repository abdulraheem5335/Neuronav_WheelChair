# From raw EEG to the six wheelchair models

This folder holds the work behind the models in `arm_models/`: loading the recordings, cleaning them,
training and testing. It was made for the robotic arm and copied here, so the MVP is complete by itself.

Data: BCI Competition IV 2a. 9 people, 2 days each, 22 EEG channels at 250 Hz, 288 trials per day,
4 imagined movements (left hand, right hand, feet, tongue). Day 1 is for training, day 2 only for testing.

## Two pipelines

We cleaned and trained in two ways. Only pipeline A (and a refitted CSP + LDA) drives the wheelchair.

| Step | A. Paper replication (used by the wheelchair) | B. Our own experiments |
|---|---|---|
| Where | `notebooks/05_paper_replication_kaggle.ipynb` | `arm_pipeline/` and notebooks 01 to 04 |
| Data files | `.mat` files, in `data/eeg/bnci2014_001/` | `.gdf` files, in `data/eeg/bci_competition_iv_2a/` |
| Cleaning | No filter, as in the papers. Each channel is scaled with the mean and spread of day 1 | Fill values replaced by the last good sample, 4 to 40 Hz band-pass, moving standardisation |
| Bad trials | Kept | Kept, and used to check the model's uncertainty |
| Window | 0.5 s before the cue to 4 s after it (TCFormer: cue to 4 s) | 2 s or 4 s, starting 0.5 s after the cue |
| Models | EEGNet, ShallowConvNet, EEG-TCNet, ATCNet, TCFormer | EEGNet, CSP + LDA |
| Training | 500 epochs, best validation epoch kept (TCFormer: 1000 epochs, last epoch kept) | EEGNet: 300 epochs for one person, 100 across people, last epoch kept |
| Extra | 5 seeds for TCFormer, 3 for ATCNet | Training on other people (with and without Euclidean alignment), calibration, uncertainty |

The sixth wheelchair model, CSP + LDA, needs no GPU. `arm_models/decoders.py` fits it on day 1 when it starts,
using an 8 to 30 Hz band-pass.

## Folders

| Path | What it is |
|---|---|
| `arm_pipeline/data/` | Reads the recordings and cuts them into trials |
| `arm_pipeline/preprocessing/` | Cleaning: fill values, band-pass, standardisation (`filters.py`), Euclidean alignment (`alignment.py`) |
| `arm_pipeline/models/` | EEGNet and CSP + LDA |
| `arm_pipeline/training/` | Training loop and the train/test splits |
| `arm_pipeline/uncertainty/` | Calibration, repeated predictions with dropout, confidence threshold |
| `notebooks/` | 01 data and cleaning, 02 one person, 03 across people, 04 uncertainty, 05 paper replication |
| `kaggle/` | Settings of the three Kaggle jobs |
| `scripts/` | Start Kaggle jobs, run notebooks, result table, copy weights to the wheelchair |
| `runs/` | One folder per finished run of pipeline B |
| `reports/` | Result tables and figures |
| `tests/` | Tests of loading, cleaning and training |

## Results

Pipeline A, trained on day 1 and tested on day 2, mean of 9 people:

| Model | Ours | Paper or official code | Seeds |
|---|---|---|---|
| EEGNet | 67.7 % | 68.7 % | 1 |
| ShallowConvNet | 65.0 % | 67.5 % | 1 |
| EEG-TCNet | 62.5 % | 65.4 % | 1 |
| ATCNet | 76.6 % | 81.1 % | 3 |
| TCFormer | 84.6 % | 84.8 % | 5 |

The wheelchair uses the first seed of each model. Pipeline B results are in `reports/leaderboard.csv`.

## Run it

From this folder, after `pip install -r requirements.txt`:

```bash
python -m pytest tests                     # about 20 seconds
scripts/run_notebooks.sh 01                # run a notebook again, saved in place
scripts/kaggle.sh push kaggle/paper_replication     # train pipeline A on a Kaggle GPU
scripts/kaggle.sh output kaggle/paper_replication   # download the result when the job has ended
python scripts/install_weights.py runs/kaggle/neuronav-paper-replication/neuronav_paper_results
```

The last command only compares the downloaded weights with those of the wheelchair. Add `--write` to replace them.

* Pushing a job replaces its last version on Kaggle, so download the old output first.
* Kaggle needs your own token in `~/.kaggle/`, and the account name in `kernel-metadata.json` must be yours.
  Never put a token in this folder.
* `kaggle/core_experiments` also needs its data uploaded once with `scripts/kaggle.sh data <account>`.
* `data/eeg/bci_competition_iv_2a` is a link to the arm project's data (1 GB). If you move the MVP to another
  computer, put the folder there, or set `NEURONAV_DATA` to its location.

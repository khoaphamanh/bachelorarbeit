# FEMTO Bearing – Remaining Useful Life Prediction

Code of the bachelor thesis on remaining useful life (RUL) prediction of the FEMTO (PRONOSTIA) bearings with time-series-to-image encodings and convolutional neural networks.

**Python 3.10** (the experiments were run with Python 3.10.10, PyTorch 2.0.1 and CUDA 11.8 on Linux).

## Installation

The experiments were run with Anaconda 23.1.0. `requirements.txt` is an explicit conda specification for linux-64:

```bash
conda create --name femto --file requirements.txt
conda activate femto
pip install torchlibrosa panel plotly
```

On other platforms create a Python 3.10 environment and install the packages manually: `pytorch`, `torchvision`, `librosa`, `pywavelets`, `pyts`, `optuna`, `scikit-learn`, `scipy`, `joblib`, `pandas`, `torchlibrosa` and, for the visualization, `panel` and `plotly`. Training needs a GPU; without one, PyTorch falls back to the CPU, which is much slower.

## Data

The data, the pretrained models and the predictions of every experiment (about 6 GB) are on Seafile: [download](https://seafile.cloud.uni-hannover.de/d/5672b39fe5764ebbb564/). Place the folders `data`, `pretrained_models` and `results` in the repository root, so that the paths match the table below (keep `results/best_results` of the repository).

| Folder | Content |
|:-------|:--------|
| `data/train` | Run-to-failure recordings of the training bearings (11, 12, 21, 22, 31, 32). |
| `data/full` | Run-to-failure recordings of the test bearings. |
| `data/data_2560` | Windows with *window_size* = 2560 and *hop_size* = 2560 (created, not downloaded). |
| `data/data_25600` | Windows with *window_size* = 25600 and *hop_size* = 2560, used by all approaches (created, not downloaded). |
| `pretrained_models` | Optuna study, scalers and models of every experiment (see [Outputs](#outputs)). |
| `results` | `predictions.csv` of every experiment, shown by the [visualization](#visualization) app. |

The `data/data_*` folders are created from `data/train` and `data/full` automatically when an experiment needs them, or all at once with `python main.py --data-only`.

## Project structure

```
main.py                 entry point for the whole process
femto_rul/
    config.py           bearing metadata, settings and hyperparameter search spaces
    data.py             windowing, dataset loading and scaling
    encoders.py         STFT, LMS, CWT, RP, GAF and MTF image encodings
    preprocessing.py    raw scaling -> image encoding -> pixel scaling
    models.py           EfficientNet-B0 based models (im_CNN, ts_im_CNN)
    pann_model.py       Wavegram-Logmel-CNN14 model (pann)
    regression.py       cross validation and final test
    study.py            Optuna study handling and checkpoint helpers
    metrics.py          PHM 2012 score and helpers
visualize/
    app.py              Panel app to inspect the data, the encodings and the results
    figures.py          Plotly figures of the app
    signals.py          data access and signal processing of the app
data/                   raw recordings and windowed datasets (see Data)
pretrained_models/      Optuna studies, scalers and models of every experiment (see Outputs)
results/                logs and predictions of every experiment (see Outputs)
    best_results/       figures of the best result of every approach
slides/                 slides of the Konzeptvortrag and the Abschlussvortrag
```

## Approaches

Three approaches are compared; the first two are combined with six time-series-to-image encodings: Short-time Fourier transform (`stft`), Log Mel spectrogram (`lms`), Continuous wavelet transform (`cwt`), Recurrence plot (`rp`), Gramian angular field (`gaf`) and Markov transition field (`mtf`).

- **im_CNN**: the encoded images of both acceleration channels are fed to an EfficientNet-B0 that regresses the scaled RUL.
- **ts_im_CNN**: a 1D CNN on the scaled time series and an EfficientNet-B0 on the images; their features are concatenated for the regression.
- **pann**: two Wavegram-Logmel-CNN14 networks (one per channel) regress the RUL from the raw time series.

For every experiment, Optuna searches the hyperparameters over 100 trials with 5-fold cross validation. The best configuration is then retrained on all training bearings and evaluated on the test bearings. The five fold models of the best trial are also evaluated as an ensemble.

## Usage

Run the whole process (all approaches and encodings):

```bash
python main.py
```

Run a single experiment, e.g. im_CNN with STFT, or the pann approach:

```bash
python main.py --approach im_CNN --method stft
python main.py --approach pann
```

| Argument | Description |
|:---------|:------------|
| `--approach` | `im_CNN`, `ts_im_CNN`, `pann` or `all` (default). |
| `--method` | `stft`, `lms`, `cwt`, `rp`, `gaf`, `mtf` or `all` (default); ignored for `pann`. |
| `-d`, `--dir-name` | Folder in the repository root for the study, scalers and models (default `pretrained_models`). |
| `-m`, `--run-mode` | `optimize` (default) runs the remaining trials and retrains the best model. `evaluate` tests the saved final model of the best trial instead of retraining it; if it does not exist, `optimize` is used. |
| `--n-trials` | Maximum number of trials per experiment in this call (default: all remaining). |
| `--n-jobs` | Parallel workers for preparing the cross-validation folds (default `-1`, all cores). |
| `--data-only` | Only create the windowed datasets. |

A study is resumed from its database, so an interrupted run continues where it stopped; an interrupted trial is repeated with the same hyperparameters. To evaluate the pretrained models of the thesis:

```bash
python main.py --approach im_CNN --method stft -m evaluate
```

### Outputs

Every experiment writes to `<dir-name>/<approach>/<method>/`, by default `pretrained_models/<approach>/<method>/` (`pretrained_models/pann/pann/` for pann):

- `METHOD.db`: Optuna study with all trials (e.g. `STFT.db`), including the validation loss of every epoch; exported to `trials_data.csv` after the final test.
- `scaler_raw_cv.pkl`: scalers of the time series of every fold.
- `scaler_pixel_cv.pkl`: scalers of the images of every fold and trial.
- `t_i_s_j.pth`: model of trial *i* and fold *j*. After the final test only the folds of the best trial are kept, renamed to `t_i_s_j_best.pth`.
- `t_i_final.pth`: model of the best trial *i*, retrained on all training bearings.

The log of every experiment is written to `results/<approach>/<method>/METHOD.log`. The final test also writes `results/<approach>/<method>/predictions.csv` with the predicted and true scaled RUL of every window (sets `train`, `test` and `ensemble`).

## Visualization

The Panel app shows the data, the encodings and the results with interactive Plotly figures:

```bash
panel serve visualize/app.py --show
```

It opens at http://localhost:5006/app and has six tabs. Hovering a line or an image shows its values with the names and units of the axes.

- **Signals**: raw, min-max scaled or standardised acceleration over the lifetime of a bearing; for test bearings the end of the truncated test recording is marked.
- **Spectrum**: Welch power spectral density and FFT amplitude of a bearing.
- **Encodings**: a window of a bearing encoded with STFT, LMS, CWT, RP, GAF or MTF; the parameter sliders cover the Optuna search spaces, and the peak frequency is shown for the spectral methods.
- **Wavelets**: the mother wavelets `cmor`, `morl`, `cgau`, `gaus` and `mexh`.
- **Comparison**: the score table of the [Conclusion](#conclusion), computed from the `predictions.csv` of every experiment, with the best score of every method highlighted. Click a score to open that experiment with its ensemble or final model in the Results tab.
- **Results**: the experiment chosen in the dropdown. With a `predictions.csv`: predicted against true RUL of every window of the test bearings (ensemble or final model; the diagonal is a perfect prediction) with the cut points marked, a table of the scores, and the predicted and true RUL over time of every test bearing and every train bearing. Experiments without a `predictions.csv` show the predicted against true RUL at the end of the test recordings from the log `results/<approach>/<method>/*final_result.txt` of the thesis run.

## Conclusion

Processing time of the time-series-to-image encodings and test scores of every experiment. The score is the PHM 2012 score over all windows of the test bearings (higher is better), for the **ensemble** of the five cross-validation models of the best trial and for the **final** model retrained on all training bearings. The best score of every method is in bold. STFT with im_CNN (ensemble, 0.37) gives the best score overall, so STFT is considered the method with the best performance.

| Method | Processing time | Total evaluation time | im_CNN ensemble | im_CNN final | ts_im_CNN ensemble | ts_im_CNN final |
|:------:|:---------------:|:---------------------:|:---------------:|:------------:|:------------------:|:---------------:|
|  STFT  |     1 h 15 m    |        5 h 39 m       |    **0.37**     |     0.31     |        0.31        |       0.31      |
|   LMS  |     1 h 41 m    |        7 h 33 m       |    **0.32**     |     0.21     |      **0.32**      |       0.26      |
|   CWT  |     7 h 25 m    |        35 h 5 m       |       0.31      |     0.25     |      **0.34**      |       0.29      |
|   RP   |       45 s      |          4 m          |       0.21      |     0.15     |      **0.34**      |       0.31      |
|   GAF  |       59 s      |          5 m          |       0.22      |     0.20     |      **0.29**      |       0.28      |
|   MTF  |       63 s      |          5 m          |       0.20      |     0.20     |      **0.34**      |       0.32      |

pann regresses the RUL from the raw time series, without an encoding:

| Approach | Input | Ensemble | Final |
|:--------:|:-----:|:--------:|:-----:|
| pann | raw time series (learned wavegram + LMS) | **0.35** | 0.32 |

The thesis log of pann reports 0.18 for its ensemble: the original script scaled the test windows twice for the ensemble. 0.35 is the score of the saved models evaluated with the current code; the final model is not affected.

The `results/best_results` folder contains figures of the best result of every approach.

## Slides

- [Konzeptvortrag](slides/konzeptvortrag.pdf) (concept talk, 23.05.2023)
- [Abschlussvortrag](slides/abschlussvortrag.pdf) (final talk, 13.11.2023)

Slides with click animations have one page per animation step.

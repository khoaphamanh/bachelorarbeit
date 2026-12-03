"""Cross validation and final test of the regression approaches im_CNN, ts_im_CNN and pann.

Each window is regressed to its scaled RUL (1 at the start of life, 0 at failure):

* im_CNN    : image encoding -> EfficientNet-B0.
* ts_im_CNN : scaled window + image encoding -> 1D CNN branch + EfficientNet-B0.
* pann      : scaled window -> one Wavegram-Logmel-CNN14 per channel.

The predictions of the final test are written to ``predictions.csv`` in the result folder;
``visualize/app.py`` plots them.
"""

import logging
from functools import cached_property
from timeit import default_timer

import numpy as np
import optuna
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import iter_windows, last_cycle_index, load_windows, n_windows, pixel_range, pixel_scaler
from .metrics import group_by_bearing, last_cycle_values, phm_score
from .models import TimeSeriesImageRegressor, image_regressor
from .pann_model import PannRegressor
from .preprocessing import Preprocessor
from .study import (fold_files, keep_only_trial, load_pickle, load_weights, mark_best_folds, sample_params,
                    save_scalers, to_device)

log = logging.getLogger(__name__)

EVAL_CHUNK = 512  # windows per chunk in run mode "evaluate"


class RegressionExperiment:
    """Hyperparameter search with K-fold cross validation and final test on the test bearings.

    Args:
        approach: "im_CNN", "ts_im_CNN" or "pann".
        method: Image encoding, or "pann".
        settings: Experiment settings.
        out_dir: Folder for scalers and model weights.
        result_dir: Folder for ``predictions.csv``.
        device: Torch device.
    """

    def __init__(self, approach, method, settings, out_dir, result_dir, device):
        self.approach = approach
        self.method = method
        self.settings = settings
        self.out_dir = out_dir
        self.result_dir = result_dir
        self.device = device
        self.space = settings.space(approach, method)
        self.pre = Preprocessor.for_experiment(approach, method, settings)
        self.loss_fn = nn.L1Loss()
        self.last_index = last_cycle_index(settings, settings.hop)
        # pann prepares the folds in the main process, as in the thesis
        self.n_jobs = 1 if approach == "pann" else settings.n_jobs

    @cached_property
    def train_windows(self):
        """Windowed train bearings ``(features, labels)``, loaded on first use (evaluate does not need them)."""
        return load_windows(self.settings.dataset_dir() / "train.pt")

    @property
    def train_x(self):
        return self.train_windows[0]

    @property
    def train_y(self):
        return self.train_windows[1]

    # ------------------------------------------------------------------ data and model
    def dataset(self, x, images, y):
        """Pack model inputs and labels of this approach, see ``make_dataset``."""
        return make_dataset(self.approach, x, images, y)

    def build_model(self, drop):
        """Create the untrained model of this approach on the target device."""
        if self.approach == "im_CNN":
            model = image_regressor(drop)
        elif self.approach == "ts_im_CNN":
            model = TimeSeriesImageRegressor(drop, self.settings.window_size)
        else:
            model = PannRegressor(drop, self.settings.sample_rate)
        return to_device(model, self.device)

    @staticmethod
    def loader(data, batch_size):
        """Shuffled data loader (also used for evaluation, predictions are re-sorted later)."""
        return DataLoader(data, batch_size=batch_size, shuffle=True)

    def run_epoch(self, model, loader, optimizer=None):
        """Run one pass over ``loader``; trains when an optimizer is given.

        Returns:
            Tuple ``(mean loss, mean score, pred, true, bearing)``; predictions are clipped
            to [0, 1] before scoring, the loss uses the raw outputs.
        """
        training = optimizer is not None
        model.train(training)
        loss_sum, score_sum = 0.0, 0.0
        preds, trues, bearings = [], [], []
        with torch.set_grad_enabled(training):
            for *inputs, y in loader:
                target = y[:, 0].to(self.device)
                pred = model(*(x.float().to(self.device) for x in inputs)).ravel()  # MPS has no float64
                loss = self.loss_fn(pred, target)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                pred = pred.detach().clamp(0, 1)
                loss_sum += loss.item()
                score_sum += phm_score(pred, target).item()
                preds.append(pred.cpu())
                trues.append(target.cpu())
                bearings.append(y[:, 1].int())
        n = len(loader)
        return loss_sum / n, score_sum / n, torch.cat(preds), torch.cat(trues), torch.cat(bearings)

    # ------------------------------------------------------------------ cross validation
    def objective(self, trial):
        """Optuna objective: mean validation loss over the K folds."""
        params = sample_params(trial, self.space)
        kfold = KFold(n_splits=self.settings.n_folds, shuffle=True, random_state=self.settings.seed)
        folds = Parallel(n_jobs=self.n_jobs)(
            delayed(_prepare_fold)(self.approach, self.pre, self.train_x[train_idx], self.train_y[train_idx],
                                   self.train_x[val_idx], self.train_y[val_idx], params)
            for train_idx, val_idx in kfold.split(self.train_x))
        save_scalers(self.out_dir, trial.number, {s: f[2] for s, f in enumerate(folds)},
                     {s: f[3] for s, f in enumerate(folds)} if self.pre.uses_images else None)

        results = np.array([self.train_fold(trial, split, params, train_data, val_data)
                            for split, (train_data, val_data, _, _) in enumerate(folds)])
        loss_train, score_train, loss_val, score_val = results.mean(axis=0)
        log.info("trial %d, loss train mean %.2f, score train mean %.2f, loss val mean %.2f, score val mean %.2f",
                 trial.number, loss_train, score_train, loss_val, score_val)
        return loss_val

    def train_fold(self, trial, split, params, train_data, val_data):
        """Train and validate one fold, report to the pruner and save the fold model.

        Returns:
            ``(loss train, score train, loss val, score val)`` of the last epoch.
        """
        epochs = params["epochs"]
        model = self.build_model(params["drop"])
        optimizer = getattr(torch.optim, params["optimizer"])(model.parameters(), lr=params["lr"],
                                                              weight_decay=params["weight_decay"])
        train_loader = self.loader(train_data, params["batch_size"])
        val_loader = self.loader(val_data, params["batch_size"])

        for epoch in range(epochs):
            loss_train, score_train, *_ = self.run_epoch(model, train_loader, optimizer)
            loss_val, score_val, *_ = self.run_epoch(model, val_loader)
            log.debug("trial %d, split %d, epoch %d, loss train %.3f, loss val %.3f",
                      trial.number, split, epoch, loss_train, loss_val)

            # the validation loss of every epoch is stored in the study as intermediate value
            trial.report(loss_val, epoch + split * epochs)
            if trial.should_prune():
                raise optuna.TrialPruned()

        torch.save(model.state_dict(), self.out_dir / f"t_{trial.number}_s_{split}.pth")
        log.info("split %d, loss train %.2f, score train %.2f, loss val %.2f, score val %.2f",
                 split, loss_train, score_train, loss_val, score_val)
        return loss_train, score_train, loss_val, score_val

    # ------------------------------------------------------------------ final test
    def final_test(self, best_trial, evaluate=False):
        """Retrain with the best parameters on all train bearings and test on the test bearings.

        Afterwards the K fold models of the best trial are evaluated as an ensemble. The
        predictions of the last epoch and of the ensemble are saved to ``predictions.csv``.

        Args:
            best_trial: Best Optuna trial.
            evaluate: Test the saved ``t_<best>_final.pth`` and fold models instead of training,
                see ``evaluate_saved``.
        """
        if evaluate:
            self.evaluate_saved(best_trial)
            return
        params, number = best_trial.params, best_trial.number
        log.info("Train model with the best hyperparameters on the test data")

        start = default_timer()
        full_x, full_y = load_windows(self.settings.dataset_dir() / "full.pt")
        train_x, train_img, test_x, test_img, _, _ = self.pre.prepare(self.train_x, full_x, params)
        log.info("data preprocessing takes %.0f seconds", default_timer() - start)

        model = self.build_model(params["drop"])
        # no weight decay in the final training, as in the thesis
        optimizer = getattr(torch.optim, params["optimizer"])(model.parameters(), lr=params["lr"])
        train_loader = self.loader(self.dataset(train_x, train_img, self.train_y), params["batch_size"])
        test_loader = self.loader(self.dataset(test_x, test_img, full_y), params["batch_size"])

        start = default_timer()
        for epoch in range(params["epochs"]):
            loss_train, score_train, *train_out = self.run_epoch(model, train_loader, optimizer)
            loss_test, score_test, *test_out = self.run_epoch(model, test_loader)
            train_grouped = group_by_bearing(*train_out, self.settings.train_bearings)
            test_grouped = group_by_bearing(*test_out, self.settings.test_bearings)
            score_final = phm_score(*map(torch.from_numpy, last_cycle_values(test_grouped, self.last_index))).item()
            log.info("epoch %d, loss train %.2f, loss test %.2f, score train %.2f, score test %.2f, score final %.2f",
                     epoch, loss_train, loss_test, score_train, score_test, score_final)
        log.info("training/testing takes %.0f seconds", default_timer() - start)

        keep_only_trial(self.out_dir, number)  # drop the models of the other trials
        torch.save(model.state_dict(), self.out_dir / f"t_{number}_final.pth")

        start = default_timer()
        ensemble_grouped, text = self.ensemble_test(model, number, params, full_x, full_y)
        log.info("%s", text)
        log.info("ensemble testing takes %.0f seconds", default_timer() - start)

        save_predictions(self.result_dir / "predictions.csv",
                         {"train": train_grouped, "test": test_grouped, "ensemble": ensemble_grouped})
        mark_best_folds(self.out_dir, number)

    def ensemble_test(self, model, number, params, full_x, full_y):
        """Average the predictions of the fold models of trial ``number`` on the test bearings.

        Every fold model gets the test data scaled with the scalers of its own fold.

        Returns:
            Tuple ``(grouped, text)``: averaged predictions ``{bearing: (pred, true)}`` and a
            text summary with the RUL at the cut point of every test bearing.
        """
        raw_scalers, pixel_scalers = self.fold_scalers(number)
        fold_preds = []
        for split, path in fold_files(self.out_dir, number).items():
            x, images = self.pre.transform(full_x, params, raw_scalers[split], pixel_scalers.get(split))
            load_weights(model, path, self.device)
            loader = self.loader(self.dataset(x, images, full_y), params["batch_size"])
            *_, pred, true, bearing = self.run_epoch(model, loader)
            fold_preds.append(group_by_bearing(pred, true, bearing, self.settings.test_bearings))
        return self.ensemble_summary(fold_preds)

    def fold_scalers(self, number):
        """Saved raw and pixel scalers ``{split: scaler}`` of the folds of trial ``number`` (no pixel scalers for pann)."""
        raw_scalers = load_pickle(self.out_dir / "scaler_raw_cv.pkl")
        pixel_scalers = load_pickle(self.out_dir / "scaler_pixel_cv.pkl")[number] if self.pre.uses_images else {}
        return raw_scalers, pixel_scalers

    def ensemble_summary(self, fold_preds):
        """Average the fold predictions ``[{bearing: (pred, true)}]`` on the test bearings.

        Returns:
            Tuple ``(grouped, text)``: averaged predictions ``{bearing: (pred, true)}`` and a
            text summary with the RUL at the cut point of every test bearing.
        """
        grouped = {b: (np.mean([fold[b][0] for fold in fold_preds], axis=0), fold_preds[0][b][1].astype(np.float64))
                   for b in self.settings.test_bearings}
        pred_all = torch.from_numpy(np.concatenate([p for p, _ in grouped.values()]))
        true_all = torch.from_numpy(np.concatenate([t for _, t in grouped.values()]))
        loss_test = self.loss_fn(pred_all, true_all).item()
        score_test = phm_score(pred_all, true_all).item()

        last_pred, last_true = last_cycle_values(grouped, self.last_index)
        eol = np.array([self.settings.eol[b] for b in grouped])
        pred_s, true_s = torch.from_numpy(last_pred * eol), torch.from_numpy(last_true * eol)
        lines = ["", "Ensemble of the cross-validation models of the best trial",
                 f"loss test {loss_test:.2f}, score test {score_test:.2f}"]
        lines += [f"Bearing {b}, RUL pred {round(p.item())}, RUL true {round(t.item())}"
                  for b, p, t in zip(grouped, pred_s, true_s)]
        lines += [f"score final {phm_score(pred_s, true_s).item():.2f}",
                  f"loss final {self.loss_fn(pred_s, true_s).item():.2f}"]
        return grouped, "\n".join(lines)

    # ------------------------------------------------------------------ evaluation of the saved models
    def evaluate_saved(self, best_trial):
        """Test the saved final model and fold models of the best trial chunk by chunk (run mode "evaluate").

        Gives the predictions of the final test without retraining and without holding the
        windowed datasets or their images in memory: the windows are cut from the raw recordings
        in chunks of ``EVAL_CHUNK`` and encoded in ``settings.n_jobs`` workers. The final model
        gets the raw and pixel scaler fitted on all train windows, as in its training; every fold
        model the saved scalers of its fold.
        """
        params, number = best_trial.params, best_trial.number
        log.info("Evaluate the saved models of trial %d chunk by chunk", number)

        start = default_timer()
        raw_scaler = self.pre.fit_raw_chunks(x for x, _ in iter_windows(self.settings, "train", EVAL_CHUNK))
        final_pixel_scaler = None
        if self.pre.uses_images:
            low = high = None
            for x, _ in iter_windows(self.settings, "train", EVAL_CHUNK):
                images = self.pre.encode(self.pre.scale(raw_scaler, x), params, self.settings.n_jobs)
                low, high = pixel_range(images, low, high)
            final_pixel_scaler = pixel_scaler(low, high)
        log.info("scalers of the final model take %.0f seconds", default_timer() - start)

        raw_scalers, pixel_scalers = self.fold_scalers(number)
        final = {"final": (self.out_dir / f"t_{number}_final.pth", raw_scaler, final_pixel_scaler)}
        folds = {split: (path, raw_scalers[split], pixel_scalers.get(split))
                 for split, path in fold_files(self.out_dir, number).items()}

        start = default_timer()
        train = self.predict_chunks("train", params, final)["final"]
        test = self.predict_chunks("full", params, {**final, **folds})
        log.info("testing takes %.0f seconds", default_timer() - start)

        final_test = test.pop("final")
        train_grouped = group_by_bearing(*train, self.settings.train_bearings)
        test_grouped = group_by_bearing(*final_test, self.settings.test_bearings)
        score_final = phm_score(*map(torch.from_numpy, last_cycle_values(test_grouped, self.last_index))).item()
        # over all windows with the clipped predictions (training logs average the batches instead)
        log.info("loss train %.2f, loss test %.2f, score train %.2f, score test %.2f, score final %.2f",
                 self.loss_fn(*train[:2]).item(), self.loss_fn(*final_test[:2]).item(),
                 phm_score(*train[:2]).item(), phm_score(*final_test[:2]).item(), score_final)

        ensemble_grouped, text = self.ensemble_summary(
            [group_by_bearing(*out, self.settings.test_bearings) for out in test.values()])
        log.info("%s", text)
        save_predictions(self.result_dir / "predictions.csv",
                         {"train": train_grouped, "test": test_grouped, "ensemble": ensemble_grouped})

    def predict_chunks(self, kind, params, models):
        """Predict every window of ``kind`` ("train" or "full") with saved models, chunk by chunk.

        Args:
            kind: Windows to predict, see ``iter_windows``.
            params: Trial parameters.
            models: ``{name: (weights path, raw scaler, pixel scaler)}``.

        Returns:
            ``{name: (pred, true, bearing)}``: tensors over all windows.
        """
        nets = {}
        for name, (path, *_) in models.items():
            nets[name] = self.build_model(params["drop"])
            load_weights(nets[name], path, self.device)
        outputs = {name: [] for name in models}
        total = sum(n_windows(self.settings, kind, self.settings.window_size, self.settings.hop).values())
        done, start = 0, default_timer()
        for features, labels in iter_windows(self.settings, kind, EVAL_CHUNK):
            for name, (_, raw_scaler, pixel) in models.items():
                x, images = self.pre.transform(features, params, raw_scaler, pixel, self.settings.n_jobs)
                loader = self.loader(self.dataset(x, images, labels), params["batch_size"])
                outputs[name].append(self.run_epoch(nets[name], loader)[2:])
            done += len(features)
            log.info("%s: %d of %d windows, %.0f seconds", kind, done, total, default_timer() - start)
        return {name: tuple(torch.cat(parts) for parts in zip(*out)) for name, out in outputs.items()}


def make_dataset(approach, x, images, y):
    """Pack model inputs and labels; the label tensor is always last.

    Args:
        approach: "im_CNN" (images), "ts_im_CNN" (window and images) or "pann" (both channels).
        x: Scaled windows ``(N, 2, window)``.
        images: Encoded images ``(N, 2, H, W)`` or None.
        y: Labels ``(N, 2)``.
    """
    if approach == "im_CNN":
        return TensorDataset(images, y)
    if approach == "ts_im_CNN":
        return TensorDataset(x, images, y)
    return TensorDataset(x[:, 0], x[:, 1], y)


def save_predictions(path, sets):
    """Write predictions in time order as CSV with the columns set, bearing, rul_true and rul_pred.

    Args:
        path: Target ``.csv`` file.
        sets: Dict ``{set name: {bearing: (pred, true)}}``, e.g. "train", "test" and "ensemble".
    """
    frames = [pd.DataFrame({"set": name, "bearing": bearing, "rul_true": true, "rul_pred": pred})
              for name, grouped in sets.items() for bearing, (pred, true) in grouped.items()]
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    log.info("saved predictions to %s", path)


def _prepare_fold(approach, pre, train_x, train_y, val_x, val_y, params):
    """Scale and encode one cross-validation fold (module level so joblib can pickle it).

    Returns:
        Tuple ``(train dataset, val dataset, raw scaler, pixel scaler)``.
    """
    tr_x, tr_img, va_x, va_img, raw_scaler, pixel_scaler = pre.prepare(train_x, val_x, params)
    return (make_dataset(approach, tr_x, tr_img, train_y), make_dataset(approach, va_x, va_img, val_y),
            raw_scaler, pixel_scaler)

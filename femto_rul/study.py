"""Optuna study handling and checkpoint helpers shared by all approaches."""

import logging
import pickle
import re

import optuna
import torch
from torch import nn

log = logging.getLogger(__name__)

FOLD_FILE = re.compile(r"t_(\d+)_s_(\d+)(_best)?\.pth$")


def sample_params(trial, space):
    """Suggest every parameter of a search space (see ``config.search_space`` for the specs)."""
    params = {}
    for name, (kind, *args) in space.items():
        if kind == "int":
            params[name] = trial.suggest_int(name, args[0], args[1], step=args[2])
        elif kind == "float":
            params[name] = trial.suggest_float(name, args[0], args[1], step=args[2])
        elif kind == "log":
            params[name] = trial.suggest_float(name, args[0], args[1], log=True)
        elif kind == "cat":
            params[name] = trial.suggest_categorical(name, args[0])
        elif kind == "log_if":
            ref, value, low, high = args
            if params[ref] == value:
                params[name] = trial.suggest_float(name, low, high, log=True)
        else:
            raise ValueError(f"unknown spec {kind!r} for {name}")
    return params


def n_finished(study):
    """Number of complete and pruned trials."""
    states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    return len(study.get_trials(deepcopy=False, states=states))


def run_study(experiment, study_name, out_dir, settings, run_mode="optimize", n_trials=None):
    """Run the hyperparameter search and, once all trials are done, the final test.

    The study is stored in ``<out_dir>/<study_name>.db`` and resumed if it exists. A trial
    that was interrupted (running or failed) is queued again with the same parameters.

    Args:
        experiment: Object with ``objective(trial)`` and ``final_test(best_trial, evaluate)``.
        study_name: Optuna study name, e.g. "STFT".
        out_dir: Folder of the database, scalers and models.
        settings: Experiment settings (seed and total number of trials).
        run_mode: "optimize" retrains the final model; "evaluate" reuses ``t_<best>_final.pth``
            if it exists.
        n_trials: Maximum number of trials in this call; None runs all remaining trials.
    """
    storage_path = out_dir / f"{study_name}.db"
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{storage_path}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=settings.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=5, interval_steps=1, n_min_trials=9),
        load_if_exists=True,
    )

    remaining = settings.total_trials - n_finished(study)
    if remaining > 0:
        last = study.trials[-1] if study.trials else None
        if last is not None and last.state in (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.FAIL):
            study.enqueue_trial(last.params)
        n_run = remaining if n_trials is None else min(remaining, n_trials)
        log.info('run mode "optimize": %d of %d remaining trials', n_run, remaining)
        study.optimize(experiment.objective, n_trials=n_run)
        if n_finished(study) < settings.total_trials:
            return

    best = study.best_trial
    evaluate = run_mode == "evaluate" and (out_dir / f"t_{best.number}_final.pth").is_file()
    log.info("run mode: %s", "evaluate" if evaluate else "optimize")
    log.info("study statistics: %d finished trials, %d pruned, %d complete", n_finished(study),
             len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))),
             len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))))
    log.info("best trial %d, value %s, params %s", best.number, best.value, best.params)

    experiment.final_test(best, evaluate)
    study.trials_dataframe().to_csv(out_dir / "trials_data.csv", index=False)


def save_scalers(out_dir, trial_number, raw_scalers, pixel_scalers=None):
    """Store the fold scalers of a trial.

    ``scaler_raw_cv.pkl`` holds ``{split: scaler}`` and is written once, because the folds
    are the same for every trial. ``scaler_pixel_cv.pkl`` holds ``{trial: {split: scaler}}``.
    """
    raw_path = out_dir / "scaler_raw_cv.pkl"
    if not raw_path.is_file():
        with open(raw_path, "wb") as file:
            pickle.dump(raw_scalers, file)

    if pixel_scalers is not None:
        pixel_path = out_dir / "scaler_pixel_cv.pkl"
        stored = load_pickle(pixel_path) if pixel_path.is_file() and pixel_path.stat().st_size > 0 else {}
        stored[trial_number] = pixel_scalers
        with open(pixel_path, "wb") as file:
            pickle.dump(stored, file)


def load_pickle(path):
    """Load a pickled object."""
    with open(path, "rb") as file:
        return pickle.load(file)


def fold_files(out_dir, trial_number):
    """Return ``{split: path}`` of the cross-validation models of a trial."""
    files = {}
    for path in out_dir.glob(f"t_{trial_number}_s_*.pth"):
        match = FOLD_FILE.match(path.name)
        if match:
            files[int(match.group(2))] = path
    return dict(sorted(files.items()))


def keep_only_trial(out_dir, trial_number):
    """Delete the models of all trials except the cross-validation models of ``trial_number``."""
    for path in out_dir.glob("t_*.pth"):
        if not path.name.startswith(f"t_{trial_number}_s_"):
            path.unlink()


def mark_best_folds(out_dir, trial_number):
    """Rename the fold models of the best trial from ``t_i_s_j.pth`` to ``t_i_s_j_best.pth``."""
    for path in fold_files(out_dir, trial_number).values():
        if not path.stem.endswith("_best"):
            path.rename(path.with_name(f"{path.stem}_best.pth"))


def load_weights(model, path, device):
    """Load a state dict into ``model``, adding or removing the ``module.`` prefix of DataParallel."""
    state = torch.load(path, map_location=device)
    parallel = isinstance(model, nn.DataParallel)
    fixed = {}
    for key, value in state.items():
        key = key[7:] if key.startswith("module.") else key
        fixed[f"module.{key}" if parallel else key] = value
    model.load_state_dict(fixed)


def to_device(model, device):
    """Wrap ``model`` in DataParallel when several GPUs exist and move it to ``device``."""
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    return model.to(device)

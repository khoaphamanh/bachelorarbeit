"""Interactive viewer for the FEMTO bearings, the time-series-to-image encodings and the results.

Run from the repository root:
    panel serve visualize/app.py --show
    python visualize/app.py
"""

import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import panel as pn  # noqa: E402
import param  # noqa: E402
from bokeh.models.widgets.tables import NumberFormatter  # noqa: E402

from femto_rul.config import APPROACHES, ENCODER_SPACES, METHODS  # noqa: E402
from visualize import figures, signals  # noqa: E402

pn.extension("plotly", "tabulator")

TITLE = "FEMTO bearing RUL"
# Start values of the encoder parameters; the slider ranges are the Optuna search spaces of the thesis.
DEFAULTS = {
    "stft": {"w_stft": 2560, "hop": 256},
    "lms": {"w_stft": 2560, "hop": 256, "n_mels": 128},
    "cwt": {"b": 1.5, "fc": 1.0, "scale_min": 2.0, "scale_max": 20, "n_scales": 150},
    "rp": {"threshold": "point", "threshold_float": 0.1, "percentage": 10},
    "gaf": {"method": "summation"},
    "mtf": {"n_bins": 10, "strategy": "quantile"},
}
SCORE_SETS = {"ensemble": "Ensemble", "test": "Final model"}  # set in predictions.csv: column title
BEST = "font-weight: 700; background-color: #dbe9fb"
# score cells are named "<approach>|<set>": show that they can be clicked; group titles centred over their columns
CLICKABLE = """
.tabulator-cell[tabulator-field*="|"] { cursor: pointer; }
.tabulator-cell[tabulator-field*="|"]:hover { text-decoration: underline; }
.tabulator-col-group > .tabulator-col-content .tabulator-col-title { text-align: center; }
"""
# every header and cell centred; headers of ungrouped columns on the line of the grouped ones
CENTERED = dict(header_align="center", text_align="center", configuration={"columnHeaderVertAlign": "bottom"})
# A widget without a visible label in a row of labelled widgets: on the line of their input boxes
IN_ROW = dict(align="end")
NO_DATA = pn.pane.Markdown(
    "The raw recordings are missing. Download `train/` and `full/` as described in the README and place them "
    "in `data/`.")


def plot(bound, height):
    """Plotly pane of a bound figure function that shows a spinner while it is recomputed."""
    return pn.panel(bound, loading_indicator=True, defer_load=True, height=height, sizing_mode="stretch_width")


def bearing_select(label="Bearing", value=13):
    return pn.widgets.Select(label=label, options=signals.bearing_options(), value=value, width=180)


def throttled(widget):
    """Use the value of a slider only when it is released."""
    return widget.param.value_throttled if hasattr(widget, "value_throttled") else widget


# ---------------------------------------------------------------------- tabs
def signals_tab():
    bearing = bearing_select()
    scaling = pn.widgets.RadioButtonGroup(label="Scaling", options=list(signals.SCALINGS), value="raw", **IN_ROW)
    info = pn.pane.Markdown(
        "Acceleration over the lifetime (min/max envelope). FEMTO records 0.1 s every 10 s; the scaling is fitted "
        "per bearing. For test bearings the shaded part is not in the truncated test recording.")
    return pn.Column(pn.Row(bearing, scaling), info, plot(pn.bind(figures.signals_figure, bearing, scaling), 650),
                     name="Signals", sizing_mode="stretch_width")


def spectrum_tab():
    bearing = bearing_select()
    nperseg = pn.widgets.IntSlider(label="Welch window [samples]", start=256, end=30000, step=256, value=25600)
    hop = pn.widgets.IntSlider(label="Welch hop [samples]", start=64, end=25600, step=64, value=12800)
    window_name = pn.widgets.Select(label="Window function", options=["hann", "boxcar", "triang"], value="hann",
                                    width=140)
    log_y = pn.widgets.Checkbox(label="log scale", value=True, align="end", margin=(5, 10, 12, 10))
    bound = pn.bind(figures.spectrum_figure, bearing, throttled(nperseg), throttled(hop), window_name, log_y)
    return pn.Column(pn.Row(bearing, window_name, nperseg, hop, log_y), plot(bound, 700), name="Spectrum",
                     sizing_mode="stretch_width")


def parameter_widgets(method):
    """Widgets of the encoder parameters of ``method`` built from its search space."""
    widgets = {}
    for name, (kind, *args) in ENCODER_SPACES[method].items():
        value = DEFAULTS[method].get(name)
        if kind == "int" and args[0] != args[1]:
            widgets[name] = pn.widgets.IntSlider(label=name, start=args[0], end=args[1], step=args[2], value=value)
        elif kind == "float":
            widgets[name] = pn.widgets.FloatSlider(label=name, start=args[0], end=args[1], step=args[2], value=value)
        elif kind == "log_if":
            widgets[name] = pn.widgets.FloatSlider(label=f"{name} (threshold = float)", start=args[2], end=args[3],
                                                   step=0.005, value=value)
        elif kind == "cat":
            options = {str(c): c for c in args[0]}
            widgets[name] = pn.widgets.Select(label=name, options=options, value=value)
    return widgets


def fixed_parameters(method):
    """Encoder parameters with a single value in the search space (e.g. RP dimension = 1)."""
    return {name: args[0] for name, (kind, *args) in ENCODER_SPACES[method].items()
            if kind == "int" and args[0] == args[1]}


def encodings_tab():
    method = pn.widgets.RadioButtonGroup(label="Method", options={m.upper(): m for m in METHODS}, value="stft",
                                          **IN_ROW)
    bearing = bearing_select()
    label = pn.widgets.IntSlider(label="RUL label of the window [s]", start=0, end=signals.max_label(13), step=10,
                                 value=signals.max_label(13) // 2, sizing_mode="stretch_width")

    def update_label_range(event):
        end = signals.max_label(event.new)
        with param.edit_constant(label):  # value_throttled does not follow programmatic changes
            label.param.update(end=end, value=min(label.value, end), value_throttled=min(label.value, end))

    bearing.param.watch(update_label_range, "value")

    widgets = {m: parameter_widgets(m) for m in METHODS}
    controls = {f"{m}__{n}": throttled(w) for m, ws in widgets.items() for n, w in ws.items()}

    def figure(method, bearing, label, **values):
        params = {n: values[f"{method}__{n}"] for n in widgets[method]}
        params.update(fixed_parameters(method))
        return figures.encoding_figure(bearing, method, min(label, signals.max_label(bearing)), params)

    bound = pn.bind(figure, method=method, bearing=bearing, label=throttled(label), **controls)
    params_box = pn.bind(lambda m: pn.FlexBox(*[pn.Column(w, width=260) for w in widgets[m].values()]), method)
    info = pn.pane.Markdown(
        "A window of 25600 samples (10 records) is scaled like in the thesis (min-max for RP, GAF and MTF, "
        "otherwise standardised) and encoded per channel. The slider ranges are the Optuna search spaces.")
    return pn.Column(pn.Row(method, bearing), label, params_box, info, plot(bound, 1100), name="Encodings",
                     sizing_mode="stretch_width")


def wavelets_tab():
    b = pn.widgets.FloatSlider(label="cmor bandwidth B", start=0.1, end=5, step=0.1, value=1.5)
    c = pn.widgets.FloatSlider(label="cmor center frequency C", start=0.1, end=5, step=0.1, value=1.0)
    p = pn.widgets.IntSlider(label="order P of cgau and gaus", start=1, end=8, value=8)
    bound = pn.bind(figures.wavelet_figure, throttled(b), throttled(c), throttled(p))
    return pn.Column(pn.Row(b, c, p), plot(bound, 850), name="Wavelets", sizing_mode="stretch_width")


def table(rows):
    """Read-only table of the bearings with a bold mean row at the bottom.

    Seconds without decimals, other floats (scores, MAE) with three.
    """
    frame = pd.DataFrame(rows)
    mean = frame.drop(columns="bearing").mean(numeric_only=True)
    frame = pd.concat([frame, pd.DataFrame([{"bearing": "mean", **mean}])], ignore_index=True)
    formatters = {c: NumberFormatter(format="0,0" if "[s]" in c else "0.000", text_align="center")
                  for c in frame.columns if "[s]" in c or pd.api.types.is_float_dtype(frame[c])}
    widget = pn.widgets.Tabulator(frame, show_index=False, disabled=True, layout="fit_data_table",
                                  formatters=formatters, **CENTERED)
    widget.style.apply(lambda row: ["font-weight: 600" if row["bearing"] == "mean" else ""] * len(row), axis=1)
    return widget


def figure_pane(fig, square=False):
    """Plotly pane at the height of the figure; square figures keep their width."""
    if square:
        return pn.pane.Plotly(fig, width=fig.layout.height, height=fig.layout.height)
    return pn.pane.Plotly(fig, height=fig.layout.height, sizing_mode="stretch_width")


def evaluate_command(approach, method):
    method_arg = "" if approach == "pann" else f" --method {method}"
    return f"`python main.py --approach {approach}{method_arg} -m evaluate`"


def results_tab():
    """Results tab and a function ``show(experiment, set_name)`` that selects an experiment and a test set in it."""
    experiments = signals.experiments()
    results = signals.find_results()
    digitized = {k: v for k, v in signals.find_digitized().items() if k not in results}
    experiment = pn.widgets.Select(label="Experiment", options=list(experiments),
                                   value=next(iter(results), "im_CNN / stft"), width=220)
    set_name = pn.widgets.RadioButtonGroup(label="Test bearings", value="ensemble", visible=experiment.value in results,
                                           options={"Ensemble": "ensemble", "Final model": "test"}, **IN_ROW)
    set_label = pn.pane.Markdown("Test bearings predicted by", visible=set_name.visible, align="end",
                                  margin=(0, 0, 3, 10))

    def show_set(event):
        set_name.visible = set_label.visible = event.new in results

    experiment.param.watch(show_set, "value")

    hint = ("One color per bearing. Hover a line to see the predicted and true RUL there. Click a legend entry to "
            "hide a bearing, double-click it to show only that bearing.")

    def table_view(df, set_name, printed=None):
        """Title, table and pooled values of the test bearings."""
        rows, summary = figures.results_table(df, set_name, printed)
        summary_text = pn.pane.Markdown("Pooled over all windows: " + ", ".join(
            f"**{k}** {v:.0f}" if "[s]" in k else f"**{k}** {v:.3f}" for k, v in summary.items()))
        return [pn.pane.Markdown(f"**{figures.SET_NAMES[set_name].capitalize()}**"), table(rows), summary_text]

    def predictions_view(experiment, set_name):
        df = signals.load_predictions(results[experiment])
        return pn.Column(pn.pane.Markdown(hint),
                         pn.Row(figure_pane(figures.lifetime_figure(df, "train", experiment)),
                                figure_pane(figures.lifetime_figure(df, set_name, experiment)),
                                sizing_mode="stretch_width"),
                         *table_view(df, set_name),
                         figure_pane(figures.results_figure(df, "train", experiment)),
                         figure_pane(figures.results_figure(df, set_name, experiment)), sizing_mode="stretch_width")

    def digitized_view(experiment):
        approach, method = experiments[experiment]
        df, printed = signals.load_digitized(digitized[experiment], approach, method)
        note = pn.pane.Markdown(
            f"There is no `predictions.csv` for **{experiment}**: its predicted RUL is read off the result figure of "
            f"the thesis (test bearings, ensemble), so there are no train bearings and no final model. The loss and "
            f"score per bearing are the values printed in that figure, the values at the end of the test recordings "
            f"come from the thesis log. {hint}")
        return pn.Column(note, figure_pane(figures.lifetime_figure(df, "ensemble", experiment)),
                         *table_view(df, "ensemble", printed),
                         figure_pane(figures.results_figure(df, "ensemble", experiment, printed)),
                         sizing_mode="stretch_width")

    def log_view(experiment):
        approach, method = experiments[experiment]
        log = signals.load_thesis_log(approach, method)
        command = evaluate_command(approach, method)
        if log is None:
            folder = signals.SETTINGS.result_dir(approach, method).relative_to(signals.ROOT)
            return pn.pane.Markdown(
                f"No results for **{experiment}**: neither `predictions.csv` nor the thesis log `*final_result.txt` "
                f"is in `{folder}/`. The final test writes `predictions.csv`: {command}.")
        note = pn.pane.Markdown(
            f"There is no `predictions.csv` for **{experiment}** yet, so this view is read from the thesis log "
            f"`{log['path'].relative_to(signals.ROOT)}`, which only has the RUL at the end of the test recordings "
            f"(one dot per bearing). The lines of the predicted RUL over the lifetime of every bearing need the "
            f"prediction of every window: run {command} and reload the page.")
        return pn.Column(note, pn.Row(figure_pane(figures.cut_point_figure(log, experiment), square=True),
                                      table(figures.thesis_table(log))), sizing_mode="stretch_width")

    def view(experiment, set_name):
        if experiment in results:
            return predictions_view(experiment, set_name)
        return digitized_view(experiment) if experiment in digitized else log_view(experiment)

    def show(name, test_set):
        experiment.value = name
        if name in results:  # experiments without predictions.csv have no final model to choose
            set_name.value = test_set

    tab = pn.Column(pn.Row(experiment, set_label, set_name),
                    pn.panel(pn.bind(view, experiment, set_name), loading_indicator=True, defer_load=True,
                             sizing_mode="stretch_width"),
                    name="Results", sizing_mode="stretch_width")
    return tab, show


def experiment_scores():
    """Score test of every experiment with a ``predictions.csv``: ``{(approach, method): {set name: score}}``."""
    found = tuple((name, str(path), path.stat().st_mtime) for name, path in signals.find_results().items())
    return _experiment_scores(found)


@lru_cache(maxsize=4)
def _experiment_scores(found):
    """Scores of the files ``found`` (name, path, mtime); a new or changed file gives a new key."""
    experiments = signals.experiments()
    return {experiments[name]: figures.set_scores(signals.load_predictions(Path(path))) for name, path, _ in found}


def score_table(frame, open_result):
    """Read-only table of scores, one column group per approach; the best score of every row is highlighted.

    Args:
        frame: Rows with a hidden "key" (method) column and score columns named "<approach>|<set>".
        open_result: Called with ``(experiment label, set name)`` when a score is clicked.
    """
    score_columns = [c for c in frame.columns if "|" in c]
    groups = {}
    for column in score_columns:
        groups.setdefault(column.split("|")[0], []).append(column)

    def highlight(row):
        best = row.round(2).max()
        return [BEST if pd.notna(v) and round(v, 2) == best else "" for v in row]

    widget = pn.widgets.Tabulator(
        frame, show_index=False, disabled=True, selectable=False, sortable=False, layout="fit_data_table",
        hidden_columns=["key"], groups=groups, titles={c: SCORE_SETS[c.split("|")[1]] for c in score_columns},
        formatters={c: NumberFormatter(format="0.00", text_align="center") for c in score_columns},
        stylesheets=[CLICKABLE], **CENTERED)
    widget.style.apply(highlight, axis=1, subset=score_columns)

    def on_click(event):
        if "|" in event.column:
            approach, set_name = event.column.split("|")
            open_result(signals.experiment_label(approach, frame["key"].iloc[event.row]), set_name)

    widget.on_click(on_click)
    return widget


def comparison_tab(open_result):
    """Scores of all experiments like the table in the README; a click on a score opens it in the Results tab."""
    scores = experiment_scores()

    def cells(approach, method):
        return {f"{approach}|{s}": scores.get((approach, method), {}).get(s, float("nan")) for s in SCORE_SETS}

    image_approaches = [a for a in APPROACHES if a != "pann"]
    methods = pd.DataFrame([
        {"key": m, "Method": m.upper(), "Processing time": signals.THESIS_TIMES[m][0],
         "Total evaluation time": signals.THESIS_TIMES[m][1], **{k: v for a in image_approaches
                                                                  for k, v in cells(a, m).items()}}
        for m in METHODS])
    pann = pd.DataFrame([{"key": "pann", "Approach": "pann", "Input": "raw time series (learned wavegram + LMS)",
                          **cells("pann", "pann")}])
    info = pn.pane.Markdown(
        "**Score test**: PHM 2012 score over all windows of the test bearings (higher is better) of the ensemble of "
        "the five cross-validation models of the best trial and of the final model retrained on all train bearings, "
        "computed from `predictions.csv`. The best score of every row is highlighted. Processing time (encoding of "
        "the windows) and total evaluation time were measured in the thesis runs. **Click a score** to open that "
        "experiment in the Results tab.")
    note = pn.pane.Markdown(
        "The thesis log of pann reports 0.18 for its ensemble: the original script scaled the test windows twice "
        "for the ensemble. The value here is from the saved models evaluated with the current code; the final model "
        "is not affected.")
    return pn.Column(info, pn.pane.Markdown("**Time-series-to-image encodings**"), score_table(methods, open_result),
                     pn.pane.Markdown("**pann**"), score_table(pann, open_result), note,
                     name="Comparison", sizing_mode="stretch_width")


def create_app():
    """Build the app with one tab per view."""
    data_tabs = [signals_tab(), spectrum_tab(), encodings_tab()] if signals.data_available() else [
        pn.Column(NO_DATA, name="Signals")]
    results, show_result = results_tab()
    tabs = pn.Tabs(dynamic=True, sizing_mode="stretch_width")

    def open_result(experiment, set_name):
        show_result(experiment, set_name)
        tabs.active = len(tabs) - 1  # Results is the last tab

    tabs.extend([*data_tabs, wavelets_tab(), comparison_tab(open_result), results])
    return pn.Column(pn.pane.Markdown(f"# {TITLE}"), tabs, sizing_mode="stretch_width")


if __name__ == "__main__":
    pn.serve(create_app, title=TITLE, show=True, port=5006)
elif __name__.startswith("bokeh"):
    create_app().servable(title=TITLE)

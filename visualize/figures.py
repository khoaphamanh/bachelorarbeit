"""Plotly figures of the visualization app."""

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from femto_rul.config import EOL, RUL, SAMPLE_RATE, TEST_BEARINGS, TRAIN_BEARINGS
from femto_rul.metrics import phm_score

from . import signals

# Colors: categorical slots in fixed order (1 and 2 for the two channels / the prediction), neutral inks for chrome.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE, ORANGE = SERIES[:2]
CHANNEL_COLORS = {"horizontal": BLUE, "vertical": ORANGE}
INK, INK_2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "rgba(102, 102, 102, 0.15)"
SEQUENTIAL = "Viridis"  # matplotlib default colormap
COLORBAR_TITLES = {"stft": "dB", "lms": "dB", "cwt": "|coef|", "rp": "", "gaf": "", "mtf": "prob."}
PIXEL_HOVER = {"stft": "Magnitude %{z:.1f} dB", "lms": "Mel power %{z:.1f} dB", "cwt": "|coef| %{z:.4g}",
               "rp": "Recurrence %{z:.4g}", "gaf": "GAF value %{z:.3f}", "mtf": "Transition probability %{z:.3f}"}

_AXIS = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="outside", tickcolor=AXIS,
             tickfont=dict(color=INK_2), title=dict(font=dict(color=INK_2)))
TEMPLATE = go.layout.Template(layout=dict(
    font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=12, color=INK),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=[BLUE, ORANGE],
    xaxis=_AXIS, yaxis=_AXIS, hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)),
    legend=dict(orientation="h", x=0, y=1.0, xanchor="left", yanchor="bottom", font=dict(color=INK_2)),
    margin=dict(l=70, r=30, t=90, b=50), title=dict(x=0, xanchor="left", font=dict(size=15)),
))


def _finish(fig, title, height):
    fig.update_layout(template=TEMPLATE, title=title, height=height)
    fig.update_annotations(font=dict(size=12, color=INK))  # subplot titles
    return fig


def _line(x, y, color, name, showlegend=False, width=1, **kwargs):
    return go.Scattergl(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=width),
                        showlegend=showlegend, **kwargs)


def _hover(title, *rows):
    """Hover template with a bold title and one named row per value, e.g. ``"Time %{x:,.1f} s"``."""
    return "<br>".join((f"<b>{title}</b>", *rows)) + "<extra></extra>"


def _db(values, power=True):
    """Values in decibels (10 log10 of a power, 20 log10 of an amplitude), for the hover."""
    return (10 if power else 20) * np.log10(np.maximum(np.abs(values), 1e-30))


def _mark_cut(fig, bearing, rows):
    """Shade the part of a test bearing that is not in its truncated test recording."""
    cut = signals.cut_time(bearing)
    if cut is None:
        return
    for row in rows:
        fig.add_vrect(x0=cut, x1=EOL[bearing] + 10, fillcolor=SHADE, line_width=0, row=row, col="all")
        fig.add_vline(x=cut, line=dict(color=INK_2, width=1, dash="dash"), row=row, col="all")
    fig.add_annotation(x=cut, y=1, xref="x", yref="y domain", text=f"end of test recording, RUL {RUL[bearing]} s",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=INK_2, size=11))


def bearing_style(bearing):
    """Fixed color, line dash and marker symbol of a bearing within its set (train or test).

    There are eight distinguishable hues; past them (test bearings 26, 27 and 33) a hue is reused
    with a dotted line and a diamond marker, so every bearing keeps its own style.
    """
    group = TRAIN_BEARINGS if bearing in TRAIN_BEARINGS else TEST_BEARINGS
    i = group.index(bearing)
    first = i < len(SERIES)
    return SERIES[i % len(SERIES)], "solid" if first else "dot", "circle" if first else "diamond"


def _bearing_title(bearing):
    text = f"Bearing {signals.bearing_label(bearing)}, EOL {EOL[bearing]} s"
    return text if bearing in TRAIN_BEARINGS else f"{text}, RUL at the end of the test recording {RUL[bearing]} s"


# ---------------------------------------------------------------------- signals
def signals_figure(bearing, scaling):
    """Horizontal and vertical acceleration over the lifetime of a bearing."""
    t, y = signals.scaled_envelope(bearing, scaling)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=[f"{c.capitalize()} acceleration" for c in signals.CHANNELS])
    value = "Acceleration %{y:.3f} g" if scaling == "raw" else f"Value ({scaling}) %{{y:.3f}}"
    for row, (channel, values) in enumerate(zip(signals.CHANNELS, y), start=1):
        hover = _hover(f"{channel.capitalize()} acceleration", "Time %{x:,.1f} s", value)
        fig.add_trace(_line(t, values, CHANNEL_COLORS[channel], channel, hovertemplate=hover), row=row, col=1)
        fig.update_yaxes(title_text="Acceleration [g]" if scaling == "raw" else f"Value ({scaling})", row=row, col=1)
    _mark_cut(fig, bearing, rows=(1, 2))
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    return _finish(fig, _bearing_title(bearing), 650)


def spectrum_figure(bearing, nperseg, hop, window_name, log_y=True):
    """Welch PSD and FFT amplitude of the standardised signal of a bearing."""
    x = signals.scale(bearing, signals.load_bearing(bearing), "standard")
    f_welch, psd = signals.welch(x, nperseg, hop, window_name)
    f_fft, amplitude = signals.fft_amplitude(bearing)

    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.1, horizontal_spacing=0.08,
                        subplot_titles=[f"{c.capitalize()}, {m}" for c in signals.CHANNELS
                                        for m in ("Welch PSD", "FFT amplitude")])
    for row, channel in enumerate(signals.CHANNELS, start=1):
        color, name = CHANNEL_COLORS[channel], channel.capitalize()
        frequency = "Frequency %{x:,.1f} Hz"
        fig.add_trace(_line(f_welch, psd[row - 1], color, channel, width=1.5, customdata=_db(psd[row - 1]),
                            hovertemplate=_hover(f"{name}, Welch PSD", frequency,
                                                 "PSD %{y:.3e} 1/Hz (%{customdata:.1f} dB)")), row=row, col=1)
        fig.add_trace(_line(f_fft, amplitude[row - 1], color, channel, customdata=_db(amplitude[row - 1], False),
                            hovertemplate=_hover(f"{name}, FFT amplitude", frequency,
                                                 "Amplitude %{y:.3e} (%{customdata:.1f} dB)")), row=row, col=2)
        fig.update_yaxes(title_text="PSD [1/Hz]", type="log" if log_y else "linear", row=row, col=1)
        fig.update_yaxes(title_text="Amplitude", type="log" if log_y else "linear", row=row, col=2)
    fig.update_xaxes(title_text="Frequency [Hz]", row=2)
    title = f"{_bearing_title(bearing)}<br><sup>standardised signal, Welch with {window_name} window of " \
            f"{nperseg} samples and hop {hop}</sup>"
    return _finish(fig, title, 700)


# ---------------------------------------------------------------------- encodings
def encoding_figure(bearing, method, label, params):
    """One window of a bearing, its position in the lifetime and its image encoding per channel.

    Columns are the two channels. Rows: lifetime with the window, scaled window, encoding and,
    for STFT, LMS and CWT, the peak frequency over time.
    """
    start, x, encodings = signals.encode_window(method, bearing, label, params)
    spectral = "peak" in encodings[0]
    scaling, clip = signals.method_scaling(method)
    n_rows = 4 if spectral else 3
    heights = [0.17, 0.17, 0.46, 0.2] if spectral else [0.2, 0.2, 0.6]
    fig = make_subplots(
        rows=n_rows, cols=2, row_heights=heights, vertical_spacing=0.09, horizontal_spacing=0.12,
        subplot_titles=[f"{c.capitalize()}, {title}" for title in
                        ("lifetime", "scaled window", method.upper(), "peak frequency")[:n_rows]
                        for c in signals.CHANNELS])

    t_life, y_life = signals.scaled_envelope(bearing, scaling, clip)
    t_window = np.arange(x.shape[1]) / SAMPLE_RATE
    t_win, y_win = signals.envelope(t_window, x, n_bins=3000)
    w0 = start / signals.SAMPLES_PER_SECOND
    w1 = w0 + x.shape[1] / signals.SAMPLES_PER_SECOND
    low, high = fig.layout.yaxis5.domain  # row of the images

    value = f"Value ({scaling}) %{{y:.3f}}"
    in_window = "Time in window %{x:.4f} s"
    for col, (channel, encoding) in enumerate(zip(signals.CHANNELS, encodings), start=1):
        line_color, name = CHANNEL_COLORS[channel], channel.capitalize()
        fig.add_trace(_line(t_life, y_life[col - 1], line_color, channel,
                            hovertemplate=_hover(f"{name}, lifetime", "Time %{x:,.1f} s", value)), row=1, col=col)
        fig.add_vrect(x0=w0, x1=w1, fillcolor=INK, opacity=0.25, line_width=0, row=1, col=col)
        fig.add_trace(_line(t_win, y_win[col - 1], line_color, channel,
                            hovertemplate=_hover(f"{name}, scaled window", in_window, value)), row=2, col=col)

        # Color range per channel, fitted to the values like the pixel scaler of the pipeline
        # (a GAF of a quiet window is close to -1 everywhere).
        z, xs, ys = signals.pool(encoding["z"], encoding["x"], encoding["y"])
        axis = "coloraxis" if col == 1 else "coloraxis2"
        x_end = fig.layout["xaxis" if col == 1 else "xaxis2"].domain[1]
        fig.update_layout({axis: dict(colorscale=SEQUENTIAL, cmin=float(encoding["z"].min()),
                                      cmax=float(encoding["z"].max()),
                                      colorbar=dict(title=COLORBAR_TITLES[method], x=x_end + 0.01, xanchor="left",
                                                    y=high, len=high - low, yanchor="top", thickness=12))})
        # square images compare two times of the window: one per axis
        x_row, y_row = (in_window, "Frequency %{y:,.1f} Hz") if spectral else (
            "Time in window (x) %{x:.4f} s", "Time in window (y) %{y:.4f} s")
        fig.add_trace(go.Heatmap(z=z, x=xs, y=ys, coloraxis=axis,
                                 hovertemplate=_hover(f"{name}, {method.upper()}", x_row, y_row,
                                                      PIXEL_HOVER[method])),
                      row=3, col=col)
        fig.update_yaxes(title_text=encoding["y_title"], row=3, col=col)
        if spectral:
            fig.add_trace(_line(encoding["x"], encoding["peak"], line_color, channel, width=1.5,
                                hovertemplate=_hover(f"{name}, peak frequency", in_window,
                                                     "Peak frequency %{y:,.1f} Hz")), row=4, col=col)
            fig.update_yaxes(title_text="Frequency [Hz]", row=4, col=col)

        fig.update_xaxes(title_text="Time [s]", row=1, col=col)
        fig.update_yaxes(title_text=scaling, row=1, col=col)
        fig.update_xaxes(title_text="Time in window [s]", row=n_rows, col=col)
        if spectral:  # the window, its spectrogram and the peaks share the time axis (axes x3/x4 of row 2)
            for row in range(3, n_rows + 1):
                fig.update_xaxes(matches=f"x{2 + col}", row=row, col=col)
        else:  # square images
            fig.update_yaxes(scaleanchor=f"x{4 + col}", scaleratio=1, row=3, col=col)
            fig.update_xaxes(constrain="domain", row=3, col=col)

    params_text = ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in params.items())
    title = (f"{method.upper()} of bearing {signals.bearing_label(bearing)}, window with RUL label {label} s "
             f"({w0:.0f}–{w1:.0f} s)<br><sup>{scaling} scaling{' and clipping' if clip else ''} per bearing; "
             f"{params_text}; the model input is this image resized to 224 x 224</sup>")
    return _finish(fig, title, 1100 if spectral else 1000)


def wavelet_figure(b, c, p):
    """Mother wavelets of PyWavelets: cmorB-C, morl, cgauP, gausP and mexh."""
    names = [f"cmor{b:g}-{c:g}", "morl", f"cgau{p}", f"gaus{p}", "mexh"]
    data = {name: signals.mother_wavelet(name) for name in names}
    fig = make_subplots(rows=3, cols=2, vertical_spacing=0.16,
                        subplot_titles=[f"{n}, central frequency {data[n][2]:.3g}" for n in names])
    for i, name in enumerate(names):
        t, psi, _ = data[name]
        row, col = i // 2 + 1, i % 2 + 1
        fig.add_trace(_line(t, np.real(psi), BLUE, "real", showlegend=i == 0, width=2, legendgroup="real",
                            hovertemplate=_hover(name, "Time %{x:.3f}", "Real part %{y:.4f}")), row=row, col=col)
        if np.iscomplexobj(psi):
            fig.add_trace(_line(t, np.imag(psi), ORANGE, "imaginary", showlegend=i == 0, width=2,
                                legendgroup="imag", hovertemplate=_hover(name, "Time %{x:.3f}",
                                                                         "Imaginary part %{y:.4f}")),
                          row=row, col=col)
    fig.update_xaxes(title_text="Time")
    return _finish(fig, "Mother wavelets", 850)


# ---------------------------------------------------------------------- results
SET_NAMES = {"train": "train bearings, final model", "test": "test bearings, final model",
             "ensemble": "test bearings, ensemble of the cross-validation models"}
RING = dict(color="#ffffff", width=2)  # surface ring around markers that may overlap
RUL_HOVER = ("RUL predict %{customdata[0]:.3f} (%{customdata[2]:,.0f} s)<br>"
             "RUL true %{customdata[1]:.3f} (%{customdata[3]:,.0f} s)")


def _rul_hover(bearing, pred, true, title=None):
    """Hover of the points of a bearing: its predicted and true RUL, scaled and in seconds.

    Returns:
        Keyword arguments ``customdata`` and ``hovertemplate`` of a trace.
    """
    pred, true = np.atleast_1d(pred), np.atleast_1d(true)
    eol = EOL[bearing]
    title = title or f"Bearing {bearing}"
    return dict(customdata=np.column_stack([pred, true, pred * eol, true * eol]),
                hovertemplate=f"<b>{title}</b><br>{RUL_HOVER}<extra></extra>")


def _score(pred, true):
    return phm_score(torch.tensor(np.asarray(pred, dtype=np.float64)),
                     torch.tensor(np.asarray(true, dtype=np.float64))).item()


def set_scores(df):
    """PHM score over all windows of every prediction set of ``df``: ``{set name: score}``."""
    return {name: _score(group["rul_pred"].to_numpy(), group["rul_true"].to_numpy())
            for name, group in df.groupby("set")}


def results_table(df, set_name, printed=None):
    """Per-bearing metrics of one prediction set (scaled RUL; cut point in seconds for test sets).

    Args:
        df: Predictions, see ``signals.load_predictions``.
        set_name: "train", "test" or "ensemble".
        printed: Loss (MAE) and score per bearing and over all windows that replace the computed
            ones, for predictions read off a thesis figure (see ``signals.load_digitized``).

    Returns:
        Tuple ``(table rows as list of dicts, summary dict)``.
    """
    part = df[df["set"] == set_name]
    cut = signals.cut_index() if set_name != "train" else None
    rows, pred_cut, true_cut = [], [], []
    for bearing, group in part.groupby("bearing", sort=False):
        pred, true = group["rul_pred"].to_numpy(), group["rul_true"].to_numpy()
        if printed is not None:
            mae, score = printed["bearings"][int(bearing)]
        else:
            mae, score = float(np.mean(np.abs(pred - true))), _score(pred, true)
        row = {"bearing": int(bearing), "MAE": mae, "score": score}
        if cut is not None:
            i = cut[bearing]
            p, t = pred[i] * EOL[bearing], true[i] * EOL[bearing]
            row.update({"RUL true [s]": round(t), "RUL pred [s]": round(p), "error [s]": round(abs(p - t)),
                        "score at cut": _score([p], [t])})
            pred_cut.append(p)
            true_cut.append(t)
        rows.append(row)
    if printed is not None:
        summary = {"MAE": printed["MAE"], "score": printed["score"]}
    else:
        summary = {"MAE": float(np.mean(np.abs(part["rul_pred"] - part["rul_true"]))),
                   "score": _score(part["rul_pred"].to_numpy(), part["rul_true"].to_numpy())}
    if pred_cut:
        summary["error at cut [s]"] = float(np.mean(np.abs(np.subtract(pred_cut, true_cut))))
        summary["score at cut"] = _score(pred_cut, true_cut)
    return rows, summary


def results_figure(df, set_name, experiment, printed=None):
    """Predicted and true scaled RUL of every bearing as small multiples, like the result figures of the thesis.

    Per bearing: loss (MAE) and score over all windows and, for the test bearings, the loss
    (|error| in seconds) and score at the cut point with the true and predicted RUL there. The
    first empty cell holds the totals. ``printed`` as in ``results_table``.
    """
    part = df[df["set"] == set_name]
    bearings = list(dict.fromkeys(part["bearing"]))
    rows_table, summary = results_table(df, set_name, printed)
    stats = {r["bearing"]: r for r in rows_table}
    n_cols = 4  # same subplot size for the train and the test bearings
    n_rows = -(-len(bearings) // n_cols)
    titles = []
    for b in bearings:
        s = stats[b]
        text = f"Bearing {b}, loss {s['MAE']:.2f}, score {s['score']:.2f}"
        if "RUL true [s]" in s:
            text += (f", loss final {s['error [s]']}<br>score final {s['score at cut']:.2f}, "
                     f"RUL true {s['RUL true [s]']}, RUL pred {s['RUL pred [s]']}")
        titles.append(text)
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=titles, vertical_spacing=0.12 if n_rows > 2 else 0.15,
                        horizontal_spacing=0.05)
    cut = signals.cut_index() if set_name != "train" else None
    for i, bearing in enumerate(bearings):
        group = part[part["bearing"] == bearing]
        true, pred = group["rul_true"].to_numpy(), group["rul_pred"].to_numpy()
        stamp = 1 - true  # elapsed share of the lifetime
        row, col = i // n_cols + 1, i % n_cols + 1
        first = i == 0
        hover = _rul_hover(bearing, pred, true)  # both lines show both values
        fig.add_trace(_line(stamp, pred, BLUE, "RUL predict", showlegend=first, width=1.5, legendgroup="pred",
                            **hover), row=row, col=col)
        fig.add_trace(_line(stamp, true, ORANGE, "RUL true", showlegend=first, width=1.5, legendgroup="true",
                            **hover), row=row, col=col)
        if cut is not None:
            j = cut[bearing]
            at_cut = _rul_hover(bearing, [pred[j]] * 2, [true[j]] * 2,
                                f"Bearing {bearing}, end of the test recording")
            fig.add_trace(go.Scattergl(x=[stamp[j], stamp[j]], y=[pred[j], true[j]], mode="markers",
                                       name="end of the test recording", legendgroup="cut", showlegend=first,
                                       marker=dict(size=9, color=[BLUE, ORANGE], line=RING), **at_cut),
                          row=row, col=col)
        fig.update_xaxes(range=[-0.02, 1.02], row=row, col=col)
        fig.update_yaxes(range=[-0.05, 1.1], row=row, col=col)
    fig.update_xaxes(title_text="time stamp (share of EOL)")
    fig.update_yaxes(title_text="RUL (scaled)", col=1)

    total = f"loss = {summary['MAE']:.2f}<br>score = {summary['score']:.2f}"
    if "score at cut" in summary:
        total = f"loss final = {summary['error at cut [s]']:.0f}<br>score final = {summary['score at cut']:.2f}"
    for i in range(len(bearings), n_rows * n_cols):  # empty cells of the last row
        fig.update_xaxes(visible=False, row=n_rows, col=i % n_cols + 1)
        fig.update_yaxes(visible=False, row=n_rows, col=i % n_cols + 1)
    if len(bearings) < n_rows * n_cols:
        k = len(bearings) + 1  # subplot number of the first empty cell (at least 2)
        fig.add_annotation(x=0.1, y=0.5, xref=f"x{k} domain", yref=f"y{k} domain", text=total, showarrow=False,
                           xanchor="left", align="left", font=dict(size=18, color=INK))

    text = f"loss (MAE) {summary['MAE']:.3f}, score {summary['score']:.3f} over all windows"
    height, margin_top, margin_bottom = 330 * n_rows + 160, 110, 110
    fig.update_layout(margin=dict(t=margin_top, b=margin_bottom),  # legend below the x-axis titles
                      legend=dict(x=0, xanchor="left", y=-60 / (height - margin_top - margin_bottom), yanchor="top"))
    return _finish(fig, f"{experiment}: RUL of the {SET_NAMES[set_name]}<br><sup>{text}</sup>", height)


def lifetime_figure(df, set_name, experiment):
    """Predicted scaled RUL of every bearing of a set from its first window to its EOL, one color per bearing.

    The x-axis is the elapsed share of the lifetime (1 - true scaled RUL), so every bearing spans
    the full width and the true RUL of all bearings is the same diagonal.
    """
    part = df[df["set"] == set_name]
    cut = signals.cut_index() if set_name != "train" else None
    share = np.linspace(0, 1, 101)
    fig = go.Figure(go.Scatter(x=share, y=1 - share, mode="lines", name="true RUL",
                               line=dict(color=INK_2, width=1.5, dash="dash"), hoverinfo="skip"))
    markers = []
    for bearing, group in part.groupby("bearing", sort=False):
        bearing = int(bearing)
        color, dash, symbol = bearing_style(bearing)
        true, pred = group["rul_true"].to_numpy(), group["rul_pred"].to_numpy()
        x = 1 - true
        name = f"Bearing {bearing}"
        fig.add_trace(go.Scattergl(x=x, y=pred, mode="lines", name=name, legendgroup=name,
                                   line=dict(color=color, width=1.5, dash=dash), **_rul_hover(bearing, pred, true)))
        if cut is not None:
            j = cut[bearing]
            markers.append(go.Scattergl(x=[x[j]], y=[pred[j]], mode="markers", name=name, legendgroup=name,
                                        showlegend=False, marker=dict(size=10, color=color, symbol=symbol, line=RING),
                                        **_rul_hover(bearing, pred[j], true[j], f"{name}, end of the test recording")))
    for marker in markers:  # above all lines
        fig.add_trace(marker)

    top = max(1.1, float(part["rul_pred"].max()) + 0.05) if len(part) else 1.1
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="Elapsed lifetime (share of EOL)")
    fig.update_yaxes(range=[-0.05, top], title_text="Scaled RUL")
    fig.update_layout(hovermode="closest",  # the hover of a line shows its bearing's predicted and true RUL
                      legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top"))
    dots = "; dots: end of the test recording" if cut is not None else ""
    title = f"{experiment}: {SET_NAMES[set_name]}<br><sup>predicted RUL from the first window to EOL{dots}</sup>"
    return _finish(fig, title, 500)


def _diagonal(fig, limit, unit=""):
    """Square true-against-predicted axes from 0 to ``limit`` with the line of perfect predictions.

    The true RUL decreases from left to right like the lifetime, so the diagonal runs from the top
    left to the bottom right. Above it the prediction is late (too large RUL), which the PHM score
    penalises harder.
    """
    # a shape above the traces: WebGL markers would otherwise hide a line trace
    line = dict(color=INK_2, width=1.5, dash="dash")
    fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit, layer="above", line=line)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="pred = true", line=line))  # legend entry
    # region labels next to the start of the diagonal (top left) and in the bottom left corner
    for y, anchor, text in ((0.97, "top", "late: predicted RUL too large (penalised harder)"),
                            (0.03, "bottom", "early: predicted RUL too small")):
        fig.add_annotation(x=0.07 if anchor == "top" else 0.03, y=y, xref="x domain", yref="y domain", text=text,
                           showarrow=False, xanchor="left", yanchor=anchor, bgcolor="rgba(255, 255, 255, 0.8)",
                           font=dict(color=INK_2, size=11))
    fig.update_xaxes(range=[limit, 0], title_text=f"True RUL{unit}", constrain="domain")
    fig.update_yaxes(range=[0, limit], title_text=f"Predicted RUL{unit}", scaleanchor="x", scaleratio=1,
                     constrain="domain")


# ---------------------------------------------------------------------- thesis logs
def thesis_table(log):
    """Ensemble RUL at the cut point of every test bearing, from the thesis log."""
    rows = []
    for b in log["bearings"].to_dict("records"):
        true, pred = b["RUL true [s]"], b["RUL pred [s]"]
        rows.append({**b, "pred - true [s]": pred - true, "score at cut": _score([pred], [true])})
    return rows


def cut_point_figure(log, experiment):
    """Predicted against true RUL in seconds at the end of every test recording (ensemble, thesis log)."""
    rows = thesis_table(log)
    true = [r["RUL true [s]"] for r in rows]
    pred = [r["RUL pred [s]"] for r in rows]
    fig = go.Figure()
    _diagonal(fig, 1.08 * max(true + pred), " [s]")
    styles = [bearing_style(r["bearing"]) for r in rows]
    fig.add_trace(go.Scatter(x=true, y=pred, mode="markers+text", name="test bearing", showlegend=False,
                             text=[str(r["bearing"]) for r in rows], textposition="top center",
                             textfont=dict(color=INK, size=11),
                             marker=dict(size=11, color=[s[0] for s in styles], symbol=[s[2] for s in styles],
                                         line=RING),
                             customdata=[[r["pred - true [s]"], r["score at cut"]] for r in rows],
                             hovertemplate="Bearing %{text}<br>RUL true %{x} s<br>RUL predicted %{y} s<br>"
                                           "pred - true %{customdata[0]:+d} s, score %{customdata[1]:.2f}"
                                           "<extra></extra>"))
    errors = np.abs(np.subtract(pred, true))
    text = (f"ensemble of the cross-validation models; score test {log.get('score test', float('nan')):.2f}, "
            f"score at cut {log.get('score at cut', float('nan')):.2f}, mean |error| at cut {errors.mean():.0f} s")
    return _finish(fig, f"{experiment}: RUL at the end of the test recordings<br><sup>{text}</sup>", 620)

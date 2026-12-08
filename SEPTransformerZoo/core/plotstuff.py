from ast import literal_eval
from pathlib import Path

import matplotlib
import matplotlib.axes
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

from lib.utils.events import read_event_timestamps


class PlotStuff:
    '''
    Every figure of the study. Takes an Analysis object and reads its settings (metrics, horizons, model names,
    results folder) from it; analysis=None is enough for the data overview plots, which only read data/.

    Paper figures follow the AGU graphic requirements: text about 8 pt at print size, Times New Roman, lines >= 0.5 pt,
    two-column width 170 mm, height <= 228 mm, saved as PNG, panels labelled (a), (b), ...
    They are drawn inside matplotlib.rc_context(AGU_RC) at their final size, so LaTeX includes them unscaled.

    pyplot is imported inside the functions that need it: models/baseline_model.py imports this module, and the
    Agg backend must be chosen (lib/torres/stats.py) before pyplot is first imported.
    '''

    MM = 1 / 25.4
    AGU_TWO_COL = 170 * MM
    AGU_MAX_H_MM = 228
    AGU_RC = {
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
        'mathtext.bf': 'Times New Roman:bold',
        'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'patch.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'grid.linewidth': 0.5,
        'legend.frameon': False,
        'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }
    PAPER_FIGS = Path(r'C:\Users\Lewis\Documents\SWLG-Paper\figs')

    PALETTE = ('#003a7d', '#008dff', '#ff73b6', '#c701ff', '#4ecb8d', '#ff9d3a', '#f9e858', '#d83034')
    MODEL_COLOURS = {'persistence': '#0b0b0b', 'posner': PALETTE[5], 'linearregression': PALETTE[0],
                     'nn': PALETTE[1], 'rnn': PALETTE[3], 'rope': PALETTE[7], 'sin': PALETTE[2], 'zero': PALETTE[4],
                     'nope': '#8c510a',
                     'tft': PALETTE[6], 'chronos2': '#777777'}
    EVENT_MARKERS = ('o', 's', '^', 'D', 'v')
    PHASE_FOLDERS = {'phases': 'phases', 'nophases': 'no_phases'}
    PHASE_TITLES = {'phases': 'Phases', 'nophases': 'No Phases'}
    LAG_DISQUALIFIED = frozenset({'posner'})
    LAG_NOTE = ('posner is disqualified from the lag "best" counts:\n'
                'it over-predicts in steps, so its lags are\nmostly exactly 0 without forecasting well')
    REJECT_C = '#0ca30c'
    KEEP_C = '#d03b3b'
    NA_C = '#e1e0d9'
    GRID_C = '#e1e0d9'

    FLUX_MIN_GAP = pd.Timedelta(days=7)
    FLUX_SHOWN_GAP = pd.Timedelta(days=2)
    FLUX_ELECTRON_ALPHA = 0.18
    TIMELINE_MARKERS = {'SC23Min': (pd.Timestamp('1996-08-01'), 'left', '#0b0b0b', 1.0, 1.0),
                        'EPHIN failure': (pd.Timestamp('1996-10-31'), 'right', '#d83034', 0.5, 0.8),
                        'SC23Max': (pd.Timestamp('2001-11-01'), 'left', '#0b0b0b', 1.0, 1.0)}

    SUMMARY_TOP_METRICS = (('MAE', 'MAE (ln flux)'), ('MSE', 'MSE (ln flux²)'), ('O2P lag', 'O2P lag (steps)'),
                           ('PE', 'PE'))
    SUMMARY_BOTTOM_METRICS = (('F1', 'F1'), ('HSS2', r'HSS$_2$'), ('TSS', 'TSS'))
    SUMMARY_PANEL_BG = '#f2f2f2'
    SUMMARY_SE_C = '#4a4a4a'

    RQ1_METRICS = ('MAE', 'PE', 'ln10 lag', 'F1', 'HSS2', 'TSS')
    RQ1_LABELS = {'persistence': 'Persistence', 'posner': 'Posner (2007)', 'linearregression': 'Linear regression',
                  'nn': 'NN', 'rnn': 'RNN', 'rope': 'RoPE Transformer', 'sin': 'Sin Transformer',
                  'zero': 'Zero Transformer', 'nope': 'NoPE Transformer', 'tft': 'TFT', 'chronos2': 'Chronos-2'}
    RQ1_METRIC_LABELS = {'MAE': 'MAE', 'PE': 'PE', 'ln10 lag': 'Lag', 'F1': 'F1', 'HSS2': r'HSS$_2$', 'TSS': 'TSS'}
    PERSISTENCE_LINE_C = ('#0b0b0b', '#8a8a8a')
    PERSISTENCE_LINE_LS = ('-', ':')
    HORIZON_MARKERS = ('o', 's', '^', 'D')

    def __init__(self, analysis=None, show: bool = False) -> None:
        '''
        arg1 analysis: Analysis object (None for the data overview plots)
        arg2 show: open the histogram booklet window (blocks until closed); PNGs are saved either way
        return: None
        source: none (utility); palette: "Bright" palette, simplifiedsciencepublishing.com
        '''
        self.analysis = analysis
        self.show = show
        self.palette = list(self.PALETTE)
        self.best_c = self.palette[4]
        self.sep_c = self.palette[5]
        self.baseline_c = self.palette[5]
        self.champion_c = self.palette[1]
        metric_info = analysis.metric_info if analysis is not None else {}
        self.metric_best = {m: info['best'] for m, info in metric_info.items()}
        self.metric_folders = {m: info['folder'] for m, info in metric_info.items()}

    # ---------- shared helpers ----------

    @staticmethod
    def agu_panel_label(ax: matplotlib.axes.Axes, letter: str, x: float = -0.02, y: float = 1.02) -> None:
        '''
        arg1 ax: axes
        arg2 letter: panel letter
        arg3 x: horizontal position in axes fraction
        arg4 y: vertical position in axes fraction
        return: None; bold "(a)"-style label at the top left of the axes (AGU multipart figures)
        source: none (utility)
        '''
        ax.text(x, y, f'({letter})', transform=ax.transAxes, ha='right', va='bottom', fontsize=8, weight='bold')

    @staticmethod
    def _save_paper_figure(fig: Figure, out_dir: str | Path, stem: str, png_dpi: int = 300) -> None:
        '''
        arg1 fig: figure to save and close
        arg2 out_dir: output folder, created if missing
        arg3 stem: file name without suffix
        arg4 png_dpi: resolution of the PNG
        return: None; writes <out_dir>/<stem>.png, then closes the figure
        source: none (utility)
        '''
        import matplotlib.pyplot as plt
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f'{stem}.png', dpi=png_dpi)
        plt.close(fig)

    @staticmethod
    def _first_legend_entries(axes: np.ndarray) -> tuple[list, list[str]]:
        '''
        arg1 axes: grid of axes
        return: (handles, labels) of the first axes that has any, else two empty lists
        source: none (utility)
        '''
        return next((ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]),
                    ([], []))

    @staticmethod
    def _hide_spines(ax: matplotlib.axes.Axes, sides: tuple[str, ...] = ('top', 'right')) -> None:
        '''
        arg1 ax: axes
        arg2 sides: spines to hide
        return: None
        source: none (utility)
        '''
        for side in sides:
            ax.spines[side].set_visible(False)

    @staticmethod
    def _standard_error_and_bias(v: np.ndarray) -> tuple[float, float]:
        '''
        arg1 v: one value per dataset
        return: (standard error with divisor B - 1, standard bias with divisor B), as Analysis computes them
        source: Devore (2012), p. 252 (bootstrap standard error, as cited in Analysis.get_bootstrap_standard_error)
        '''
        squares = ((v - v.mean()) ** 2).sum()
        return (np.sqrt(squares / (len(v) - 1)) if len(v) > 1 else np.nan), np.sqrt(squares / len(v))

    def _models_present(self, present: set) -> list[str]:
        '''
        arg1 present: model names that have data
        return: baselines first, then champions, in Analysis order, keeping only the present ones
        source: none (utility)
        '''
        a = self.analysis
        return [m for m in a.baseline_names + a.champion_names if m in present]

    def _model_groups(self, present: set) -> list[list[str]]:
        '''
        arg1 present: model names that have data
        return: the model groups below the persistence reference: empirical (posner), statistical
                (linear regression), machine learning (champions); empty groups dropped
        source: none (utility)
        '''
        groups = [[m] for m in ('posner', 'linearregression') if m in present]
        groups.append([m for m in self.analysis.champion_names if m in present])
        return [g for g in groups if g]

    def _load_summary(self, prefix: str, name: str) -> pd.DataFrame:
        '''
        arg1 prefix: 'baseline' or 'champion'
        arg2 name: summary CSV stem, e.g. 'mean_bootstrap_estimates'
        return: that CSV of the current bootstrap mode, indexed by the mode's bootstrap keys
        source: none (utility)
        '''
        return pd.read_csv(self.analysis.csv_path(prefix, name)).set_index(self.analysis.bootstrap_keys)

    def _load_summaries(self, name: str) -> pd.DataFrame:
        '''
        arg1 name: summary CSV stem
        return: baseline and champion versions of that CSV, concatenated
        source: none (utility)
        '''
        return pd.concat([self._load_summary(prefix, name) for prefix in ('baseline', 'champion')])

    def _info_box(self, best: bool) -> dict:
        '''
        arg1 best: True for the best model (thick green border)
        return: bbox style of the wheat info box; transparency on the face only, so the border stays solid
        source: none (utility)
        '''
        return dict(boxstyle='round', facecolor=to_rgba('wheat', 0.85), pad=0.5,
                    edgecolor=self.best_c if best else 'gray', linewidth=3 if best else 1)

    # ---------- Torres's per-run event plot ----------

    @staticmethod
    def plot_event_forecast(times_o2p: list, targets_o2p: dict, predictions_o2p: dict, electron_o2p: dict,
                            electron_high_o2p: dict, path: str | None, event_number: int,
                            display: bool = False) -> None:
        '''
        arg1 times_o2p: timestamps from 36 steps before onset to the peak
        arg2 targets_o2p: actual ln proton flux per timestamp
        arg3 predictions_o2p: predicted ln proton flux per timestamp
        arg4 electron_o2p: ln electron flux per timestamp
        arg5 electron_high_o2p: ln high-energy electron flux per timestamp
        arg6 path: run folder for event<N>.png, or None to not save
        arg7 event_number: event number in the file name
        arg8 display: show the figure
        return: None; actual vs predicted protons plus both electron channels and the ln(10) line
        source: none (utility); layout from Torres's original plot
        '''
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.set_ylabel('ln(Flux (/cc/s/sr))')
        ax.plot(list(targets_o2p.values()), '-b', label='Actual proton')
        ax.plot(list(predictions_o2p.values()), '-r', label='Predicted proton')
        ax.plot(list(electron_o2p.values()), '-m', label='Electron')
        ax.plot(list(electron_high_o2p.values()), '-y', label='High-energy electron')
        ax.plot([np.log(10)] * len(targets_o2p), '--k')
        diff = int(ax.get_xticks()[1] - ax.get_xticks()[0])
        time_labels = [time[time.index('T') + 1: time.index('.')] for time in times_o2p[::diff]]
        ax.set_xticks(ax.get_xticks()[1:-1] if len(time_labels) == len(ax.get_xticks()) - 2 else ax.get_xticks()[1:-2])
        ax.set_xticklabels(time_labels, rotation='vertical')
        date_start, date_end = (times_o2p[i][:times_o2p[i].index('T')] for i in (0, -1))
        ax.set_xlabel(f'Event from {date_start} to {date_end}' if date_start != date_end else f'Event on {date_start}')
        fig.legend(loc='upper left', fontsize='x-small', markerscale=0.5)
        fig.tight_layout()
        if path:
            fig.savefig(f'{path}/event{event_number}.png')
        if display:
            plt.show()
        plt.close(fig)

    # ---------- per-dataset metric histograms ('event_avg' bootstrap mode) ----------

    def _best_models(self, means: pd.DataFrame, metric: str) -> dict:
        '''
        arg1 means: bootstrap means indexed by (model_type, phases, t)
        arg2 metric: metric
        return: {(phases, t): best model_type}, comparing baselines and champions together
        source: none (utility)
        '''
        rule = self.metric_best.get(metric, 'max')
        col = means[metric].dropna()
        score = {'max': -col, 'min': col, 'zero': col.abs()}[rule]
        best = {}
        for (model_type, phases, t), value in score.items():
            if (phases, t) not in best or value < score[(best[(phases, t)], phases, t)]:
                best[(phases, t)] = model_type
        return best

    def _draw_constant_panel(self, ax: matplotlib.axes.Axes, text: str, best: bool, fontsize: float | None = None) -> None:
        '''
        arg1 ax: axes
        arg2 text: message shown instead of a histogram (no data, or every value identical)
        arg3 best: green border on the info box
        arg4 fontsize: text size, or None for the default
        return: None; centred info box, no ticks
        source: none (utility)
        '''
        ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, fontsize=fontsize,
                bbox=self._info_box(best))
        ax.set_xticks([])
        ax.set_yticks([])

    def _plot_metric_histograms(self, data: tuple[pd.DataFrame], booklet_title: str) -> None:
        '''
        arg1 data: (baseline, champion) per-dataset estimates
        arg2 booklet_title: title of the booklet window
        return: None; one PNG per (phases, metric), rows = models, columns = horizons, saved as
                metrics_analysis/hists/<phases>/<metric>/events_avg.png; each panel: histogram, mean, mean ± SE
                (shaded), mean + SB, 95 % percentile interval, info box (green = best model)
        source: Devore (2012), p. 252 (bootstrap standard error); percentile interval: UNVERIFIED —
                Efron & Tibshirani (1993), An Introduction to the Bootstrap
        '''
        a = self.analysis
        values = pd.concat(data, ignore_index=True)
        models = self._models_present(set(values['model_type']))
        means = self._load_summaries('mean_bootstrap_estimates')
        ses = self._load_summaries('bootstrap_standard_errors')
        sbs = self._load_summaries('bootstrap_standard_bias')
        best = {dm: self._best_models(means, dm) for dm in a.desired_results_metrics}
        groups = {k: g for k, g in values.groupby(['model_type', 'phases', 't'])}
        bar_c, mean_c, se_c, sb_c, ci_c = self.palette[:5]
        pages = []
        for phases in a.phases:
            for dm in a.desired_results_metrics:
                out_dir = (a.results_folder / a.hists_folder / self.PHASE_FOLDERS[phases]
                           / self.metric_folders.get(dm, dm.lower().replace(' ', '_')))
                out_dir.mkdir(parents=True, exist_ok=True)
                fig = Figure(figsize=(12, 3 * len(models)), dpi=100)
                axes = fig.subplots(len(models), len(a.times), squeeze=False)
                unit = ' (s)' if dm == 'Train Time' else ''
                fig.suptitle(f'{phases}: {dm}{unit}, one value per dataset (average over its events)')
                for row, model_type in enumerate(models):
                    for col, t in enumerate(a.times):
                        ax = axes[row, col]
                        key = (model_type, phases, t)
                        v = groups[key][dm].dropna() if key in groups else pd.Series(dtype=float)
                        ax.set_title(f'{model_type}, {t} (n={len(v)})', fontsize=10)
                        ax.set_ylabel('count')
                        is_best = best[dm].get((phases, t)) == model_type
                        if v.nunique() <= 1:
                            self._draw_constant_panel(ax, f'all values = {v.iloc[0]:.3f}' if len(v) else 'no data',
                                                      is_best and len(v) > 0)
                            continue
                        ax.hist(v, bins=max(4, len(np.histogram_bin_edges(v, bins='auto')) - 1), color=bar_c,
                                edgecolor='white')
                        mean, se, sb = means.loc[key, dm], ses.loc[key, dm], sbs.loc[key, dm]
                        ci_lo, ci_hi = np.percentile(v, [2.5, 97.5])
                        top = ax.get_ylim()[1]
                        ax.axvspan(mean - se, mean + se, color=se_c, alpha=0.15, zorder=0)
                        ax.vlines([mean - se, mean + se], 0, top, colors=se_c, linestyles='--', linewidth=2,
                                  label='mean ± SE')
                        ax.vlines(mean, 0, top, colors=mean_c, linestyles='--', linewidth=2, label='mean')
                        ax.vlines(mean + sb, 0, top, colors=sb_c, linewidth=2, label='mean + SB')
                        ax.vlines([ci_lo, ci_hi], 0, top, colors=ci_c, linestyles=':', linewidth=2.5,
                                  label='95% CI (percentile)')
                        ax.set_ylim(0, top)
                        ax.text(0.97, 0.95, f'mean = {mean:.3f}\nSE = {se:.3f}\nSB = {sb:.3f}\n'
                                f'95% CI: ({ci_lo:.3f}, {ci_hi:.3f})', fontsize=8, ha='right', va='top',
                                transform=ax.transAxes, bbox=self._info_box(is_best))
                fig.legend(*self._first_legend_entries(axes), loc='upper right', ncol=4)
                fig.tight_layout(rect=(0, 0, 1, 0.97))
                fig.savefig(out_dir / 'events_avg.png', dpi=120)
                pages.append((f'{phases}, {dm}', fig))
        if self.show:
            self._show_booklet(pages, booklet_title)

    def _show_booklet(self, pages: list[tuple[str, Figure]], booklet_title: str) -> None:
        '''
        arg1 pages: (title, figure) per page
        arg2 booklet_title: window title
        return: None; one scrollable window with Prev/Next buttons (or Left/Right keys); blocks until closed
        source: none (utility)
        '''
        root = tk.Tk()
        nav = tk.Frame(root)
        nav.pack(side='top', fill='x')
        prev_btn = tk.Button(nav, text='◀ Prev', width=10)
        next_btn = tk.Button(nav, text='Next ▶', width=10)
        page_label = tk.Label(nav, font=('Segoe UI', 11, 'bold'))
        prev_btn.pack(side='left', padx=5, pady=5)
        next_btn.pack(side='right', padx=5, pady=5)
        page_label.pack(side='top', pady=5)
        body = tk.Frame(root)
        body.pack(side='top', fill='both', expand=True)
        canvas = tk.Canvas(body)
        scrollbar = tk.Scrollbar(body, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        frame = tk.Frame(canvas)
        canvas.create_window((0, 0), window=frame, anchor='nw')
        state = {'i': 0}

        def show(i: int) -> None:
            '''
            arg1 i: page index (wraps around)
            return: None; draws that page into the window
            source: none (utility)
            '''
            state['i'] = i % len(pages)
            title, fig = pages[state['i']]
            for child in frame.winfo_children():
                child.destroy()
            fig_canvas = FigureCanvasTkAgg(fig, master=frame)
            fig_canvas.draw()
            NavigationToolbar2Tk(fig_canvas, frame).pack(side='top', fill='x')
            fig_canvas.get_tk_widget().pack()
            frame.update_idletasks()
            canvas.configure(scrollregion=canvas.bbox('all'))
            canvas.yview_moveto(0)
            page_label.config(text=f'{title}   ({state["i"] + 1} / {len(pages)})')
            root.title(f'{booklet_title} - {title}')

        prev_btn.config(command=lambda: show(state['i'] - 1))
        next_btn.config(command=lambda: show(state['i'] + 1))
        root.bind('<Left>', lambda e: show(state['i'] - 1))
        root.bind('<Right>', lambda e: show(state['i'] + 1))
        canvas.bind_all('<MouseWheel>', lambda e: canvas.yview_scroll(int(-e.delta / 120), 'units'))
        show(0)
        width = frame.winfo_reqwidth() + scrollbar.winfo_reqwidth()
        height = min(frame.winfo_reqheight() + nav.winfo_reqheight(), int(root.winfo_screenheight() * 0.9))
        root.geometry(f'{width}x{height}+0+0')
        root.protocol('WM_DELETE_WINDOW', lambda: (root.quit(), root.destroy()))
        root.mainloop()

    def plot_mean_estimates(self, mean_estimate_data: tuple[pd.DataFrame], estimator: str = 'mean') -> None:
        '''
        arg1 mean_estimate_data: (baseline, champion) per-dataset estimates
        arg2 estimator: statistic name for the booklet title, e.g. 'mean'
        return: None; see _plot_metric_histograms
        source: none (utility)
        '''
        self._plot_metric_histograms(mean_estimate_data, booklet_title=f'Bootstrap {estimator} estimates')

    # ---------- true vs predicted, one figure per event ----------

    def _true_vs_pred_models(self, pred_data: tuple[dict]) -> list[str]:
        '''
        arg1 pred_data: prediction database (baseline, champion)
        return: models with predictions, baselines first, in Analysis order
        source: none (utility)
        '''
        return self._models_present({mt for d in pred_data for mt in d['data']})

    @staticmethod
    def _pooled_mean(record: dict, name: str, key: tuple[str, str, str], datasets: list[str], event: str,
                     idx: int | None = None) -> float:
        '''
        arg1 record: prediction-database entry holding the model
        arg2 name: statistic stored in the record, e.g. 'b1'
        arg3 key: (model, horizon, phases)
        arg4 datasets: datasets the event appears in
        arg5 event: event id, e.g. 'e22'
        arg6 idx: element of a stored pair (0 lower, 1 upper), or None
        return: mean of that statistic over every dataset and run
        source: none (utility)
        '''
        mt, t, p = key
        vals = [record[name][mt][t][p][ds][event] for ds in datasets]
        vals = vals if idx is None else [v[idx] for v in vals]
        return float(np.mean(np.concatenate([np.ravel(v) for v in vals])))

    def _event_true_vs_pred_stats(self, pred_data: tuple[dict], mt: str, t: str, p: str, e: str) -> dict | None:
        '''
        arg1 pred_data: prediction database (baseline, champion)
        arg2 mt: model
        arg3 t: horizon
        arg4 p: phases
        arg5 e: event id
        return: regression statistics of true vs run-mean predicted protons for one event, pooled over the
                1-5 datasets it appears in (bootstrap means over datasets and runs); None if never in a test split
        source: Devore (2012), Ch. 12 (simple linear regression, CI and PI); pages UNVERIFIED
        '''
        record = next((d for d in pred_data if p in d['data'].get(mt, {}).get(t, {})), None)
        if record is None:
            return None
        datasets = [ds for ds, events in record['data'][mt][t][p].items() if e in events]
        if not datasets:
            return None
        key = (mt, t, p)
        x = np.concatenate([record['data'][mt][t][p][ds][e].mean(axis=1) for ds in datasets])
        y = np.concatenate([self.analysis.true_protons[t][ds][e] for ds in datasets])
        s = {name: self._pooled_mean(record, name, key, datasets, e)
             for name in ('b0', 'b1', 'b1_std_err', 'b0_std_err', 'mean', 'ssx', 's2', 't_crit', 'r2')}
        s['ci_b1'] = tuple(self._pooled_mean(record, 'ci', key, datasets, e, i) for i in (0, 1))
        s['ci_b0'] = tuple(self._pooled_mean(record, 'ci_b0', key, datasets, e, i) for i in (0, 1))
        half = s['t_crit'] * np.sqrt(s['s2'])
        s['pi_b0'] = (s['b0'] - half, s['b0'] + half)
        pi_lo, pi_hi = self.analysis.get_prediction_predictions_intervals(
            x, s['mean'], s['ssx'], s['s2'], s['t_crit'], s['b0'], s['b1'])
        s['pi_cover'] = float(np.mean((y >= pi_lo) & (y <= pi_hi)))
        s['x'], s['y'], s['n_datasets'] = x, y, len(datasets)
        return s

    def _draw_true_vs_pred(self, ax: matplotlib.axes.Axes, s: dict, title: str, fontsize: int = 10,
                           best: bool = False) -> None:
        '''
        arg1 ax: axes
        arg2 s: output of _event_true_vs_pred_stats
        arg3 title: panel title
        arg4 fontsize: size of the info box and legend text
        arg5 best: green border on the info box
        return: None; scatter, fitted line, 95 % CI lines of the slope, 95 % prediction interval, info box
        source: Devore (2012), Ch. 12 (simple linear regression, CI and PI); pages UNVERIFIED
        '''
        point_c, fit_c, ci_c, pi_c = self.palette[1], self.palette[0], self.palette[3], self.palette[7]
        x, y = s['x'], s['y']
        xs = np.linspace(x.min(), x.max(), 200)
        ax.scatter(x, y, s=10, alpha=0.5, color=point_c, linewidths=0, rasterized=True)
        ax.plot(xs, s['b1'] * xs + s['b0'], color=fit_c, linewidth=2, label='fit')
        ax.plot(xs, s['ci_b1'][0] * xs + s['b0'], '--', color=ci_c, linewidth=1.5, label=r'95% CI $\beta_1$')
        ax.plot(xs, s['ci_b1'][1] * xs + s['b0'], '--', color=ci_c, linewidth=1.5)
        pi_lo, pi_hi = self.analysis.get_prediction_predictions_intervals(
            xs, s['mean'], s['ssx'], s['s2'], s['t_crit'], s['b0'], s['b1'])
        ax.plot(xs, pi_lo, ':', color=pi_c, linewidth=2, label='95% PI')
        ax.plot(xs, pi_hi, ':', color=pi_c, linewidth=2)
        text = (fr"$\beta_1$ = {s['b1']:.3f}, $\beta_0$ = {s['b0']:.3f}" "\n"
                fr"SE $\beta_1$ = {s['b1_std_err']:.3f}, SE $\beta_0$ = {s['b0_std_err']:.3f}" "\n"
                fr"CI $\beta_1$: ({s['ci_b1'][0]:.3f}, {s['ci_b1'][1]:.3f})" "\n"
                fr"CI $\beta_0$: ({s['ci_b0'][0]:.3f}, {s['ci_b0'][1]:.3f})" "\n"
                fr"PI $\beta_1$ = {s['b1']:.3f}, PI $\beta_0$: ({s['pi_b0'][0]:.3f}, {s['pi_b0'][1]:.3f})" "\n"
                fr"within PI: {100 * s['pi_cover']:.3f}%" "\n"
                fr"$R^2$ = {s['r2']:.3f}")
        ax.text(0.03, 0.97, text, fontsize=fontsize, verticalalignment='top', transform=ax.transAxes,
                bbox=self._info_box(best))
        ax.set_title(title)
        ax.set_xlabel('predicted proton (mean of runs)')
        ax.set_ylabel('true proton')
        ax.legend(loc='lower right', fontsize=fontsize)

    def _event_title(self, e: str) -> str:
        '''
        arg1 e: event id, e.g. 'e22'
        return: e.g. "event 22 (onset 2001-01-28T17:07:27.264), in datasets 1, 3, 8"
        source: none (utility)
        '''
        a = self.analysis
        datasets = sorted({int(ds.split('_')[1]) for t in a.times for ds, events in a.event_slices[t].items()
                           if e in events})
        return f"event {int(e[1:])} (onset {a.event_onsets[e]}), in datasets {', '.join(map(str, datasets))}"

    def plot_true_vs_pred_events(self, pred_data: tuple[dict]) -> None:
        '''
        arg1 pred_data: prediction database (baseline, champion)
        return: None; one PNG per (event, phases), rows = models, columns = horizons, saved as
                results/true_vs_pred/<phases>/event_NN.png (green box = best R^2 in that column), plus
                best_model_counts.png; events never in a test split are skipped
        source: none (utility)
        '''
        a = self.analysis
        models = self._true_vs_pred_models(pred_data)
        events = sorted({e for t in a.times for ds in a.event_slices[t] for e in a.event_slices[t][ds]},
                        key=lambda e: int(e[1:]))
        for p in a.phases:
            out_dir = a.results_folder / 'true_vs_pred' / self.PHASE_FOLDERS[p]
            out_dir.mkdir(parents=True, exist_ok=True)
            wins = {t: {mt: 0 for mt in models} for t in a.times}
            for e in events:
                stats_ = {(mt, t): self._event_true_vs_pred_stats(pred_data, mt, t, p, e)
                          for mt in models for t in a.times}
                best_r2 = {}
                for (mt, t), st in stats_.items():
                    if st is not None and np.isfinite(st['r2']) and (t not in best_r2
                                                                     or st['r2'] > stats_[(best_r2[t], t)]['r2']):
                        best_r2[t] = mt
                for t, mt in best_r2.items():
                    wins[t][mt] += 1
                fig = Figure(figsize=(14, 6 * len(models)), dpi=100)
                axes = fig.subplots(len(models), len(a.times), squeeze=False)
                fig.suptitle(f'{self._event_title(e)}\n{p}: true vs predicted, onset to peak',
                             y=1 - 0.15 / (6 * len(models)))
                for row, mt in enumerate(models):
                    for col, t in enumerate(a.times):
                        ax = axes[row, col]
                        st = stats_[(mt, t)]
                        if st is None:
                            ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
                            ax.set_title(f'{mt}, {t}')
                            continue
                        self._draw_true_vs_pred(ax, st, title=f"{mt}, {t} ({st['n_datasets']} datasets)",
                                                fontsize=9, best=best_r2.get(t) == mt)
                fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (6 * len(models))))
                fig.savefig(out_dir / f'event_{int(e[1:]):02d}.png', dpi=100)
            self._plot_best_model_counts(wins, p, len(events), out_dir / 'best_model_counts.png')

    def _draw_win_bars(self, ax: matplotlib.axes.Axes, wins: dict, models: list[str]) -> None:
        '''
        arg1 ax: axes
        arg2 wins: {horizon: {model: number of events won}}
        arg3 models: models to show, in order
        return: None; grouped bars (first horizon navy, last orange) with their counts on top, light y grid
        source: none (utility)
        '''
        times = list(wins)
        colors = {times[0]: self.palette[0], times[-1]: self.palette[5]}
        width = 0.8 / len(times)
        x = np.arange(len(models))
        for i, t in enumerate(times):
            counts = [wins[t][mt] for mt in models]
            bars = ax.bar(x + (i - (len(times) - 1) / 2) * width, counts, width * 0.95, color=colors[t], label=t)
            ax.bar_label(bars, labels=[str(c) if c else '' for c in counts], padding=2, fontsize=9)
        ax.set_xticks(x, models)
        self._hide_spines(ax)
        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)

    def _plot_best_model_counts(self, wins: dict, phases: str, n_events: int, path: Path) -> None:
        '''
        arg1 wins: {horizon: {model: events with the best R^2}}
        arg2 phases: 'phases' or 'nophases'
        arg3 n_events: number of events
        arg4 path: output PNG
        return: None; how many events each model predicted best (highest R^2), per horizon
        source: none (utility)
        '''
        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.subplots()
        times = list(wins)
        models = list(wins[times[0]])
        self._draw_win_bars(ax, wins, models)
        ax.set_ylabel('events with the best $R^2$')
        ax.set_title(f'{phases}: which model predicted each event best (highest $R^2$, {n_events} events)')
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=150)

    # ---------- per-event metric histograms ('events' bootstrap mode) ----------

    def _best_event_models(self, means: dict, metric: str) -> list[str]:
        '''
        arg1 means: {model: mean of the metric on one event}
        arg2 metric: metric
        return: every model tied for the best mean (ties are shared wins); Posner cannot win a lag
        source: none (utility)
        '''
        rule = self.metric_best[metric]
        scored = {mt: v for mt, v in means.items()
                  if np.isfinite(v) and not (rule == 'zero' and mt in self.LAG_DISQUALIFIED)}
        if not scored:
            return []
        score = {mt: {'min': v, 'max': -v, 'zero': abs(v)}[rule] for mt, v in scored.items()}
        top = min(score.values())
        return [mt for mt, sc in score.items() if np.isclose(sc, top)]

    def _draw_event_histogram(self, ax: matplotlib.axes.Axes, values: np.ndarray, mean: float, se: float, sb: float,
                              best: bool) -> None:
        '''
        arg1 ax: axes
        arg2 values: one value per dataset (and seed)
        arg3 mean: bootstrap mean
        arg4 se: bootstrap standard error
        arg5 sb: bootstrap standard bias
        arg6 best: green border on the info box
        return: None; histogram, mean, mean ± SE (shaded), mean + SB, 95 % percentile interval, info box
        source: Devore (2012), p. 252 (bootstrap standard error); percentile interval: UNVERIFIED —
                Efron & Tibshirani (1993), An Introduction to the Bootstrap
        '''
        bar_c, mean_c, se_c, sb_c, ci_c = self.palette[:5]
        if len(values) == 0:
            ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            return
        if np.unique(values).size <= 1:
            self._draw_constant_panel(ax, f'all values = {values[0]:.3f}\n(n={len(values)})', best, fontsize=9)
            return
        ax.hist(values, bins=max(4, len(np.histogram_bin_edges(values, bins='auto')) - 1), color=bar_c,
                edgecolor='white')
        ci_lo, ci_hi = np.percentile(values, [2.5, 97.5])
        top = ax.get_ylim()[1]
        if np.isfinite(se):
            ax.axvspan(mean - se, mean + se, color=se_c, alpha=0.15, zorder=0)
            ax.vlines([mean - se, mean + se], 0, top, colors=se_c, linestyles='--', linewidth=1.5, label='mean ± SE')
        ax.vlines(mean, 0, top, colors=mean_c, linestyles='--', linewidth=1.5, label='mean')
        if np.isfinite(sb):
            ax.vlines(mean + sb, 0, top, colors=sb_c, linewidth=1.5, label='mean + SB')
        ax.vlines([ci_lo, ci_hi], 0, top, colors=ci_c, linestyles=':', linewidth=2, label='95% CI (percentile)')
        ax.set_ylim(0, top)
        ax.text(0.97, 0.95, f'n = {len(values)}\nmean = {mean:.3f}\nSE = {se:.3f}\nSB = {sb:.3f}\n'
                f'95% CI: ({ci_lo:.3f}, {ci_hi:.3f})', fontsize=8, ha='right', va='top', transform=ax.transAxes,
                bbox=self._info_box(best))

    def plot_event_metric_histograms(self, mean_estimate_data: tuple[pd.DataFrame]) -> None:
        '''
        arg1 mean_estimate_data: (baseline, champion) estimates, one row per dataset, seed and event
        return: None; needs Analysis in 'events' bootstrap mode; one PNG per (phases, metric, event), rows = models,
                columns = horizons, saved as metrics_analysis/hists/<phases>/<metric>/event_NN.png, plus a
                best_model_counts.png per metric folder
        source: none (utility)
        '''
        a = self.analysis
        values = pd.concat(mean_estimate_data, ignore_index=True)
        means = self._load_summaries('mean_bootstrap_estimates')
        ses = self._load_summaries('bootstrap_standard_errors')
        sbs = self._load_summaries('bootstrap_standard_bias')
        groups = {k: g for k, g in values.groupby(a.bootstrap_keys)}
        models = self._models_present(set(values['model_type']))
        events = sorted(values['event'].unique(), key=lambda e: int(e[1:]))
        for p in a.phases:
            for m in a.desired_results_metrics:
                out_dir = a.results_folder / a.hists_folder / self.PHASE_FOLDERS[p] / self.metric_folders[m]
                out_dir.mkdir(parents=True, exist_ok=True)
                wins = {t: {mt: 0 for mt in models} for t in a.times}
                for e in events:
                    best = {t: self._best_event_models({mt: means.loc[(mt, p, t, e), m] for mt in models
                                                        if (mt, p, t, e) in means.index}, m) for t in a.times}
                    for t in a.times:
                        for mt in best[t]:
                            wins[t][mt] += 1
                    fig = Figure(figsize=(12, 2.8 * len(models)), dpi=100)
                    axes = fig.subplots(len(models), len(a.times), squeeze=False)
                    fig.suptitle(f'{self._event_title(e)}\n{p}: {m} per event')
                    for row, mt in enumerate(models):
                        for col, t in enumerate(a.times):
                            ax = axes[row, col]
                            ax.set_title(f'{mt}, {t}', fontsize=10)
                            key = (mt, p, t, e)
                            v = groups[key][m].dropna().to_numpy() if key in groups else np.array([])
                            self._draw_event_histogram(ax, v, *(table.loc[key, m] if key in table.index else np.nan
                                                                for table in (means, ses, sbs)),
                                                       best=mt in best[t])
                    fig.legend(*self._first_legend_entries(axes), loc='upper right', ncol=3, fontsize=9)
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    fig.savefig(out_dir / f'event_{int(e[1:]):02d}.png', dpi=80)
                self._plot_event_best_counts(wins, p, m, len(events), out_dir / 'best_model_counts.png')

    def _plot_event_best_counts(self, wins: dict, phases: str, metric: str, n_events: int, path: Path) -> None:
        '''
        arg1 wins: {horizon: {model: events won}} for one metric
        arg2 phases: 'phases' or 'nophases'
        arg3 metric: metric
        arg4 n_events: number of events
        arg5 path: output PNG
        return: None; events each model was best on, per horizon; Posner is left out of the lags
        source: none (utility)
        '''
        rule = self.metric_best[metric]
        times = list(wins)
        models = [mt for mt in wins[times[0]] if not (rule == 'zero' and mt in self.LAG_DISQUALIFIED)]
        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.subplots()
        self._draw_win_bars(ax, wins, models)
        rule_text = {'min': 'lowest', 'max': 'highest', 'zero': 'closest to 0'}[rule]
        ax.set_title(f'{phases}: which model was best on each event, {metric} ({rule_text} mean, {n_events} events)')
        ax.set_ylabel('events where the model was best')
        ax.legend(frameon=False, loc='upper left')
        if rule == 'zero':
            ax.text(0.99, 0.98, self.LAG_NOTE, transform=ax.transAxes, ha='right', va='top', fontsize=8,
                    bbox=self._info_box(False))
        ax.text(0.0, -0.12, 'ties count as a win for every tied model', transform=ax.transAxes,
                fontsize=8, color='0.4', va='top')
        fig.tight_layout()
        fig.savefig(path, dpi=120)

    def plot_train_time(self, train_times: pd.DataFrame) -> None:
        '''
        arg1 train_times: metrics_analysis/csv/train_time.csv
        return: None; one PNG per phases, rows = models, columns = horizons, one train time per dataset (seeds
                averaged), saved as metrics_analysis/hists/<phases>/training_time.png (green = fastest model)
        source: Devore (2012), p. 252 (bootstrap standard error)
        '''
        a = self.analysis
        per_dataset = (train_times.groupby(['model_type', 'phases', 't', 'dataset'])['Train Time'].mean()
                       .reset_index())
        models = self._models_present(set(per_dataset['model_type']))
        groups = {k: g['Train Time'].dropna().to_numpy() for k, g in per_dataset.groupby(['model_type', 'phases', 't'])}
        for p in a.phases:
            out_dir = a.results_folder / a.hists_folder / self.PHASE_FOLDERS[p]
            out_dir.mkdir(parents=True, exist_ok=True)
            fig = Figure(figsize=(12, 2.8 * len(models)), dpi=100)
            axes = fig.subplots(len(models), len(a.times), squeeze=False)
            fig.suptitle(f'{p}: train time (s), one value per dataset (seeds averaged)')
            for col, t in enumerate(a.times):
                col_means = {mt: groups[(mt, p, t)].mean() for mt in models if len(groups.get((mt, p, t), [])) > 0}
                fastest = min(col_means, key=col_means.get) if col_means else None
                for row, mt in enumerate(models):
                    ax = axes[row, col]
                    v = groups.get((mt, p, t), np.array([]))
                    ax.set_title(f'{mt}, {t}', fontsize=10)
                    if len(v):
                        self._draw_event_histogram(ax, v, v.mean(), *self._standard_error_and_bias(v),
                                                   best=mt == fastest)
                    else:
                        self._draw_event_histogram(ax, v, np.nan, np.nan, np.nan, best=False)
                    ax.set_xlabel('seconds', fontsize=8)
            fig.legend(*self._first_legend_entries(axes), loc='upper right', ncol=4, fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            fig.savefig(out_dir / 'training_time.png', dpi=120)

    # ---------- data overview: the input series and the bootstrap datasets -> photos/ ----------

    def _flux_channels(self) -> dict:
        '''
        return: column -> (label, colour), the same in every event plot
        source: none (utility)
        '''
        return {'electron': ('Electron (low energy)', self.palette[1]),
                'electron_high': ('Electron (high energy)', self.palette[3]),
                'proton': ('Proton', self.palette[7])}

    @staticmethod
    def _event_rows(data_folder: str) -> list[tuple[int, int]]:
        '''
        arg1 data_folder: folder with event_indices.txt
        return: (first row, last row) of each event in data_0: 36 steps (3 h) before onset to the event end,
                as the bootstrap keeps them
        source: none (utility)
        '''
        e = np.loadtxt(f'{data_folder}/event_indices.txt', dtype=int, ndmin=2)
        return list(zip(np.maximum(e[:, 0] - 36, 0).tolist(), e[:, 3].tolist()))

    def _annotate_event_times(self, ax: matplotlib.axes.Axes, time: pd.Series,
                              marks: tuple[tuple[pd.Timestamp, str], ...]) -> None:
        '''
        arg1 ax: axes
        arg2 time: timestamps of the plotted window
        arg3 marks: (time, name) of onset, threshold and peak
        return: None; dotted line per mark with its time, labels staggered (onset and threshold are often close)
                and right-aligned in the last quarter so they stay inside; 30 % headroom keeps them off the data
        source: none (utility)
        '''
        y_low, y_high = ax.get_ylim()
        ax.set_ylim(y_low, y_high + 0.3 * (y_high - y_low))
        span = (time.iloc[-1] - time.iloc[0]).total_seconds()
        for k, (t, name) in enumerate(marks):
            ax.axvline(t, color='#898781', lw=0.8, ls=':')
            right = (t - time.iloc[0]).total_seconds() > 0.75 * span
            ax.annotate(f'{name} {t:%Y-%m-%d %H:%M}', (t, 1), xycoords=('data', 'axes fraction'),
                        xytext=(-3 if right else 3, -12 - 13 * k), textcoords='offset points',
                        ha='right' if right else 'left', fontsize=9, color='#5f5e5a',
                        bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))

    def plot_events(self, data_folder: str = 'data', out_dir: str = 'photos') -> None:
        '''
        arg1 data_folder: folder of data_0.csv and the event files
        arg2 out_dir: output folder
        return: None; every SEP event in its own PNG (3 h before onset to the event end, three channels, onset /
                threshold / peak marked), saved as <out_dir>/events/event_e<NN>.png
        source: none (utility)
        '''
        df = pd.read_csv(f'{data_folder}/data_0.csv', usecols=['time', 'electron', 'electron_high', 'proton'])
        timestamps = read_event_timestamps(f'{data_folder}/event_timestamps.txt')
        events_dir = Path(out_dir) / 'events'
        events_dir.mkdir(parents=True, exist_ok=True)
        for n, (start, end) in enumerate(self._event_rows(data_folder)):
            window = df.iloc[start:end + 1]
            time = pd.to_datetime(window['time'])
            onset, threshold, peak, event_end = (pd.to_datetime(t) for t in timestamps[n])
            fig = Figure(figsize=(12, 5.5))
            ax = fig.subplots()
            for col, (label, colour) in self._flux_channels().items():
                ax.plot(time, window[col], color=colour, lw=2, label=label)
            ax.axhline(np.log(10), color='#0b0b0b', ls='--', lw=0.8, label='ln(10) = 10 pfu')
            self._annotate_event_times(ax, time, ((onset, 'onset'), (threshold, 'threshold'), (peak, 'peak')))
            ax.set_title(f'Event e{n + 1}: onset {onset:%Y-%m-%d %H:%M}, end {event_end:%Y-%m-%d %H:%M} UTC',
                         fontsize=12)
            ax.set_ylabel('ln(flux)')
            ax.set_xlabel('Time (UTC)')
            locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.grid(axis='y', color=self.GRID_C, lw=0.5)
            self._hide_spines(ax)
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9, frameon=False)
            fig.tight_layout()
            fig.savefig(events_dir / f'event_e{n + 1:02d}.png', dpi=150)

    def collapsed_time_axis(self, time: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        '''
        arg1 time: timestamp of every row
        return: (x in days with every gap longer than FLUX_MIN_GAP shrunk to FLUX_SHOWN_GAP,
                 positions of the rows that start right after such a gap)
        source: none (utility)
        '''
        step = time.diff().fillna(pd.Timedelta(0))
        is_gap = step > self.FLUX_MIN_GAP
        removed = (step - self.FLUX_SHOWN_GAP).where(is_gap, pd.Timedelta(0)).cumsum()
        x = ((time - time.iloc[0] - removed).dt.total_seconds() / 86400).to_numpy()
        return x, np.flatnonzero(is_gap.to_numpy())

    @staticmethod
    def split_at_gaps(values: np.ndarray, breaks: np.ndarray) -> np.ndarray:
        '''
        arg1 values: one value per row
        arg2 breaks: positions of the rows that start right after a gap
        return: values with a NaN inserted before every break, so no line is drawn across a gap
        source: none (utility)
        '''
        return np.insert(np.asarray(values, dtype=float), breaks, np.nan)

    def set_year_ticks(self, ax: matplotlib.axes.Axes, time: pd.Series, x: np.ndarray) -> None:
        '''
        arg1 ax: the axes
        arg2 time: timestamp of every row
        arg3 x: the collapsed time axis of every row
        return: None; one tick per 1 January, placed on the collapsed axis
        source: none (utility)
        '''
        years = pd.date_range(f'{time.dt.year.min() + 1}-01-01', time.max(), freq='YS')
        ax.set_xticks(self.dates_on_axis(years, time, x), [str(y.year) for y in years])

    @staticmethod
    def dates_on_axis(dates: pd.DatetimeIndex, time: pd.Series, x: np.ndarray) -> np.ndarray:
        '''
        arg1 dates: dates to place
        arg2 time: timestamp of every row
        arg3 x: the collapsed time axis of every row
        return: the x position of each date, interpolated between rows in the series' own time unit
        source: none (utility)
        '''
        unit = time.dt.unit
        return np.interp(dates.as_unit(unit).asi8, time.astype(f'datetime64[{unit}]').astype('int64').to_numpy(), x)

    @staticmethod
    def event_row_mask(n_rows: int, spans: list[tuple[int, int]]) -> np.ndarray:
        '''
        arg1 n_rows: number of rows in the series
        arg2 spans: (first row, last row) of every event
        return: True for every row inside an event
        source: none (utility)
        '''
        starts, ends = np.array(spans, dtype=int).reshape(-1, 2).T
        steps = np.zeros(n_rows + 1, dtype=int)
        np.add.at(steps, np.clip(starts, 0, n_rows), 1)
        np.add.at(steps, np.clip(ends + 1, 0, n_rows), -1)
        return np.cumsum(steps[:-1]) > 0

    def mark_timeline_events(self, ax: matplotlib.axes.Axes, time: pd.Series, x: np.ndarray) -> None:
        '''
        arg1 ax: the axes
        arg2 time: timestamp of every row
        arg3 x: the collapsed time axis of every row
        return: None; a labelled dashed vertical line at each TIMELINE_MARKERS date inside the plotted period:
                (date, label side 'left' or 'right', colour, opacity, line height as a fraction of the axes);
                the label sits just below the top of its line
        source: solar cycle: NOAA SWPC observed-solar-cycle-indices.json, smoothed_ssn: Cycle 23 minimum 11.2 (1996-08),
                maximum 180.3 (2001-11), https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json;
                EPHIN failure mode 1996-10-31: UNVERIFIED — date given by the author, check the SOHO/EPHIN instrument documentation
        '''
        for name, (when, side, colour, alpha, height) in self.TIMELINE_MARKERS.items():
            if time.iloc[0] <= when <= time.iloc[-1]:
                position = self.dates_on_axis(pd.DatetimeIndex([when]), time, x)[0]
                ax.axvline(position, ymax=height, color=colour, alpha=alpha, lw=0.8, ls=(0, (4, 2)), zorder=4)
                ax.text(position, height - 0.02, f'{name} ' if side == 'left' else f' {name}',
                        transform=ax.get_xaxis_transform(), ha='right' if side == 'left' else 'left', va='top',
                        fontsize=7, color=colour, alpha=max(alpha, 0.8))

    def draw_flux_overview(self, ax: matplotlib.axes.Axes, time: pd.Series, df: pd.DataFrame,
                           events: np.ndarray, mark_cycles: bool = False) -> None:
        '''
        arg1 ax: the axes
        arg2 time: timestamp of every row
        arg3 df: the electron, electron_high and proton columns (ln flux)
        arg4 events: True for every row inside an SEP event
        arg5 mark_cycles: draw the solar-cycle start lines (only meaningful on real calendar dates)
        return: None; protons solid, both electron channels faded, SEP events shaded, 10 pfu line, long gaps collapsed
        source: none (utility)
        '''
        x, breaks = self.collapsed_time_axis(time)
        ax.fill_between(x, 0, 1, where=events, transform=ax.get_xaxis_transform(), color=self.sep_c, alpha=0.45,
                        lw=0, label='SEP events', zorder=0)
        series = [('electron', 'Electrons', self.palette[1], self.FLUX_ELECTRON_ALPHA, 0.4),
                  ('electron_high', 'High-energy electrons', self.palette[3], self.FLUX_ELECTRON_ALPHA, 0.4),
                  ('proton', 'Protons', self.palette[0], 1.0, 0.5)]
        for column, label, colour, alpha, width in series:
            ax.plot(self.split_at_gaps(x, breaks), self.split_at_gaps(df[column].to_numpy(), breaks), color=colour,
                    alpha=alpha, lw=width, label=label, rasterized=True)
        ax.axhline(np.log(10), color=self.palette[5], lw=0.8, ls=(0, (5, 2)), label='10 pfu', zorder=3)
        self.set_year_ticks(ax, time, x)
        if mark_cycles:
            self.mark_timeline_events(ax, time, x)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylabel('ln flux  [1/(cm² s sr)]')
        self._hide_spines(ax)
        legend = ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncol=5, borderaxespad=0.2)
        for line in legend.get_lines():
            line.set_alpha(min(1.0, 3 * (line.get_alpha() or 1.0)))
            line.set_linewidth(1.5)

    def save_flux_overview(self, time: pd.Series, df: pd.DataFrame, events: np.ndarray, path: Path,
                           xlabel: str | None = None, mark_cycles: bool = False) -> None:
        '''
        arg1 time: timestamp of every row
        arg2 df: the electron, electron_high and proton columns (ln flux)
        arg3 events: True for every row inside an SEP event
        arg4 path: output path without suffix; written as .png (300 dpi)
        arg5 xlabel: x-axis label, or None for none
        arg6 mark_cycles: draw the solar-cycle start lines
        return: None
        source: none (utility)
        '''
        with matplotlib.rc_context(self.AGU_RC):
            fig = Figure(figsize=(self.AGU_TWO_COL, 60 * self.MM))
            ax = fig.subplots()
            self.draw_flux_overview(ax, time, df, events, mark_cycles)
            if xlabel:
                ax.set_xlabel(xlabel)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path.with_suffix('.png'), dpi=300)

    def plot_flux_series(self, data_folder: str = 'data', out_dir: str = 'photos') -> None:
        '''
        arg1 data_folder: folder of the data_<k>.csv files
        arg2 out_dir: output folder
        return: None; the original series (data_0) as <out_dir>/flux_series.png
        source: none (utility)
        '''
        df = pd.read_csv(f'{data_folder}/data_0.csv', usecols=['time', 'electron', 'electron_high', 'proton'])
        events = self.event_row_mask(len(df), self._event_rows(data_folder))
        self.save_flux_overview(pd.to_datetime(df['time']), df, events, Path(out_dir) / 'flux_series',
                                mark_cycles=True)

    def plot_bootstrap_series(self, data_folder: str = 'data', out_dir: str = 'photos',
                              bootstraps: tuple[int, ...] | None = None) -> None:
        '''
        arg1 data_folder: folder of the data_<k>.csv files
        arg2 out_dir: output folder
        arg3 bootstraps: which data_<k>.csv to plot (k >= 1); None = all of them
        return: None; each as <out_dir>/bootstraps/bootstrap_<k>.png. The bootstrap shuffles background
                blocks and whole events, so its own timestamps are out of order: row i is drawn at data_0's start
                + 5 min x i, the order the models see the rows
        source: none (utility)
        '''
        original_times = pd.read_csv(f'{data_folder}/data_0.csv', usecols=['time'])['time']
        event_times = original_times[self.event_row_mask(len(original_times), self._event_rows(data_folder))]
        start = pd.to_datetime(original_times.iloc[0])
        if bootstraps is None:
            bootstraps = sorted(int(f.stem.split('_')[1]) for f in Path(data_folder).glob('data_*.csv')
                                if f.stem.split('_')[1] != '0')
        for k in bootstraps:
            df = pd.read_csv(f'{data_folder}/data_{k}.csv', usecols=['time', 'electron', 'electron_high', 'proton'])
            rows = pd.Series(start + pd.Timedelta(minutes=5) * np.arange(len(df)))
            self.save_flux_overview(rows, df, df['time'].isin(event_times).to_numpy(),
                                    Path(out_dir) / 'bootstraps' / f'bootstrap_{k}',
                                    xlabel='Date (data_0 start + 5 min per row)')

    # ---------- MAE / MSE comparison: box plots of the per-dataset values, bars of the bootstrap means ----------

    def _error_metric_axes_grid(self, figure: Figure, title: str) -> tuple[list[str], np.ndarray]:
        '''
        arg1 figure: figure
        arg2 title: figure title
        return: (['MAE', 'MSE'], axes grid with rows = those metrics, columns = horizons)
        source: none (utility)
        '''
        error_metrics = ['MAE', 'MSE']
        axes_grid = figure.subplots(len(error_metrics), len(self.analysis.times), squeeze=False)
        figure.suptitle(title, fontsize=13)
        return error_metrics, axes_grid

    def _group_colours(self, models: list[str]) -> list[str]:
        '''
        arg1 models: model names in plot order
        return: one colour per model: baselines orange, champions blue
        source: none (utility)
        '''
        return [self.baseline_c if name in self.analysis.baseline_names else self.champion_c for name in models]

    def _style_error_axes(self, axes: matplotlib.axes.Axes, ordered_models: list[str], metric: str,
                          horizon: str) -> None:
        '''
        arg1 axes: axes
        arg2 ordered_models: x tick labels
        arg3 metric: 'MAE' or 'MSE'
        arg4 horizon: horizon
        return: None; title, rotated model ticks, unit label, light y grid
        source: none (utility)
        '''
        axes.set_title(f'{metric}, {horizon}', fontsize=11)
        axes.set_xticks(np.arange(len(ordered_models)), ordered_models, rotation=35, ha='right', fontsize=9)
        axes.set_ylabel(f"{metric} ({'ln flux squared' if metric == 'MSE' else 'ln flux'})", fontsize=9)
        axes.grid(axis='y', color=self.GRID_C, lw=0.5)
        axes.set_axisbelow(True)
        self._hide_spines(axes)

    def _error_group_legend(self, figure: Figure) -> None:
        '''
        arg1 figure: figure
        return: None; baselines / champions colour legend at the top right
        source: none (utility)
        '''
        figure.legend(handles=[Line2D([], [], color=self.baseline_c, lw=8, label='Baselines'),
                               Line2D([], [], color=self.champion_c, lw=8, label='Champions')],
                      loc='upper right', ncol=2, fontsize=9, frameon=False)

    def plot_mae_mse(self, mean_estimates: tuple[pd.DataFrame], bootstrap_means: tuple[pd.DataFrame],
                     bootstrap_std_errors: tuple[pd.DataFrame]) -> None:
        '''
        arg1 mean_estimates: (baseline, champion) per-dataset estimates
        arg2 bootstrap_means: (baseline, champion) mean of the bootstrap estimates
        arg3 bootstrap_std_errors: (baseline, champion) bootstrap standard errors
        return: None; per phases in results/metrics_analysis/hists/<phases>/: mae_mse_boxplot.png (per-dataset
                values, points on top) and mae_mse_bars.png (bootstrap mean, error bar = bootstrap standard error)
        source: Devore (2012), p. 252 (bootstrap standard error)
        '''
        a = self.analysis
        per_dataset_values = pd.concat(mean_estimates, ignore_index=True)
        means_table = pd.concat(bootstrap_means, ignore_index=True).set_index(['model_type', 'phases', 't'])
        std_error_table = pd.concat(bootstrap_std_errors, ignore_index=True).set_index(['model_type', 'phases', 't'])
        ordered_models = self._models_present(set(per_dataset_values['model_type']))
        group_colours = self._group_colours(ordered_models)
        jitter = np.random.default_rng(0)
        for phases in a.phases:
            output_folder = a.results_folder / a.hists_folder / self.PHASE_FOLDERS[phases]
            output_folder.mkdir(parents=True, exist_ok=True)
            phase_values = per_dataset_values[per_dataset_values['phases'] == phases]
            n_datasets = phase_values.groupby(['model_type', 't']).size().max()

            box_figure = Figure(figsize=(14, 9))
            error_metrics, axes_grid = self._error_metric_axes_grid(
                box_figure, f'{phases}: MAE and MSE per dataset (each box = {n_datasets} per-dataset values, seeds averaged)')
            for row_index, metric in enumerate(error_metrics):
                for column_index, horizon in enumerate(a.times):
                    axes = axes_grid[row_index, column_index]
                    horizon_values = phase_values[phase_values['t'] == horizon]
                    model_values = [horizon_values.loc[horizon_values['model_type'] == name, metric].dropna().to_numpy()
                                    for name in ordered_models]
                    boxes = axes.boxplot(model_values, positions=np.arange(len(ordered_models)), widths=0.55,
                                         patch_artist=True, showfliers=False,
                                         medianprops=dict(color='#0b0b0b', lw=1.5))
                    for box, colour in zip(boxes['boxes'], group_colours):
                        box.set(facecolor=to_rgba(colour, 0.35), edgecolor=colour, lw=1.2)
                    for whisker_or_cap in boxes['whiskers'] + boxes['caps']:
                        whisker_or_cap.set(color='#898781', lw=1)
                    for position, (values, colour) in enumerate(zip(model_values, group_colours)):
                        axes.scatter(position + jitter.uniform(-0.15, 0.15, len(values)), values, s=12,
                                     color=colour, edgecolor='white', lw=0.4, zorder=3)
                    self._style_error_axes(axes, ordered_models, metric, horizon)
            self._error_group_legend(box_figure)
            box_figure.tight_layout(rect=(0, 0, 1, 0.96))
            box_figure.savefig(output_folder / 'mae_mse_boxplot.png', dpi=130)

            bar_figure = Figure(figsize=(14, 9))
            error_metrics, axes_grid = self._error_metric_axes_grid(
                bar_figure, f'{phases}: mean of the bootstrap estimates, error bars = bootstrap standard error')
            for row_index, metric in enumerate(error_metrics):
                for column_index, horizon in enumerate(a.times):
                    axes = axes_grid[row_index, column_index]
                    keys = [(name, phases, horizon) for name in ordered_models]
                    bar_heights = np.array([means_table[metric].get(key, np.nan) for key in keys], dtype=float)
                    bar_errors = np.array([std_error_table[metric].get(key, np.nan) for key in keys], dtype=float)
                    axes.bar(np.arange(len(ordered_models)), bar_heights, width=0.6, color=group_colours,
                             edgecolor='white', lw=2)
                    axes.errorbar(np.arange(len(ordered_models)), bar_heights, yerr=bar_errors, fmt='none',
                                  ecolor='#0b0b0b', elinewidth=1.2, capsize=4)
                    for position, (height, error) in enumerate(zip(bar_heights, bar_errors)):
                        if not np.isnan(height):
                            axes.annotate(f'{height:.2f}', (position, height + (0 if np.isnan(error) else error)),
                                          xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7.5,
                                          color='#5f5e5a')
                    self._style_error_axes(axes, ordered_models, metric, horizon)
            self._error_group_legend(bar_figure)
            bar_figure.tight_layout(rect=(0, 0, 1, 0.96))
            bar_figure.savefig(output_folder / 'mae_mse_bars.png', dpi=130)

    # ---------- bootstrap distribution of one model's metrics (paper, evaluation section) ----------

    def _model_dataset_metrics(self, model_type: str, phases: str, t: str) -> pd.DataFrame:
        '''
        arg1 model_type: model name, e.g. 'sin'
        arg2 phases: 'phases' or 'nophases'
        arg3 t: horizon, e.g. 't+6'
        return: one row per dataset of the event-averaged metrics (mean_estimates.csv, event_avg mode)
        source: none (utility)
        '''
        a = self.analysis
        group = 'baseline' if model_type in a.baseline_names else 'champion'
        d = pd.read_csv(a.csv_path(group, 'mean_estimates'))
        return d[(d.model_type == model_type) & (d.phases == phases) & (d.t == t)]

    def _model_bootstrap_summary(self, name: str, model_type: str, phases: str, t: str) -> pd.Series:
        '''
        arg1 name: summary csv stem, e.g. 'mean_bootstrap_estimates', 'bootstrap_standard_errors', 'bootstrap_ci'
        arg2 model_type: model name
        arg3 phases: 'phases' or 'nophases'
        arg4 t: horizon
        return: that csv's row for (model_type, phases, t)
        source: none (utility)
        '''
        group = 'baseline' if model_type in self.analysis.baseline_names else 'champion'
        return self._load_summary(group, name).loc[(model_type, phases, t)]

    def _draw_bootstrap_metric_panel(self, ax: matplotlib.axes.Axes, values: np.ndarray, mean: float, se: float,
                                     ci: tuple[float, float]) -> None:
        '''
        arg1 ax: axes
        arg2 values: one metric value per bootstrap dataset
        arg3 mean: bootstrap mean theta-bar
        arg4 se: bootstrap standard error S_theta-hat
        arg5 ci: (lower, upper) 95 % CI of theta-bar from bootstrap_ci.csv
        return: None; relative-frequency histogram (bar = count / B), CI band, theta-bar line, theta-bar ± S lines,
                values above the panel
        source: Devore (2012), Sec. 1.2, pp. 20-21 (relative frequency histogram) | [[density-histograms]]
        '''
        ax.axvspan(*ci, color=self.palette[7], alpha=0.3, lw=0, label=r'95 % CI of $\bar{\theta}$')
        heights, _, _ = ax.hist(values, bins=8, weights=np.full(len(values), 1 / len(values)), color=self.palette[0],
                                edgecolor='black', lw=0.6)
        ax.set_ylim(0, 1.2 * heights.max())
        ax.yaxis.set_major_locator(MultipleLocator(0.1 if heights.max() <= 0.3 else 0.2))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.axvline(mean, color=self.palette[5], ls='--', lw=1.2, label=r'$\bar{\theta}$')
        ax.vlines([mean - se, mean + se], 0, 1, transform=ax.get_xaxis_transform(), color=self.SUMMARY_SE_C, ls=':',
                  lw=1.2, label=r'$\bar{\theta} \pm S_{\hat{\theta}}$')
        ax.set_title(rf'$\bar{{\theta}}$ = {mean:.2f},  $S_{{\hat{{\theta}}}}$ = {se:.2f}' + '\n'
                     + f'95 % CI ({ci[0]:.2f}, {ci[1]:.2f})', fontsize=7, pad=2)
        ax.set_facecolor(self.SUMMARY_PANEL_BG)
        ax.set_axisbelow(True)
        ax.grid(color='white', lw=0.6)

    def _add_boxed_legend(self, fig: Figure, ax: matplotlib.axes.Axes) -> None:
        '''
        arg1 fig: figure
        arg2 ax: axes whose handles are used
        return: None; one-row legend at the top centre, black frame, light grey fill
        source: none (utility)
        '''
        legend = fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=3, fontsize=8, frameon=True,
                            fancybox=False)
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_linewidth(0.8)
        legend.get_frame().set_facecolor(self.SUMMARY_PANEL_BG)
        legend.get_frame().set_alpha(1)

    def plot_model_metric_summary(self, model_type: str = 'sin', phases: str = 'phases', t: str = 't+6',
                                  out_dir: str | Path = PAPER_FIGS / 'evaluation' / 'evaluation_of_sep_time_intensity_profile_prediction'
                                  / 'resampled_time_series_block_bootstrapping') -> None:
        '''
        arg1 model_type: model name
        arg2 phases: 'phases' or 'nophases'
        arg3 t: horizon
        arg4 out_dir: folder for <model>_metrics_<t>_<phases>.png (e.g. sin_metrics_t6_phases)
        return: None; bootstrap distribution of each metric over the B datasets, MAE/MSE/O2P lag/PE on top and
                F1/HSS/TSS centred below; needs Analysis in 'event_avg' bootstrap mode
        source: Devore (2012), p. 252 (bootstrap standard error, as in Analysis.get_bootstrap_standard_error)
        '''
        import matplotlib.pyplot as plt
        d = self._model_dataset_metrics(model_type, phases, t)
        means, ses, cis = (self._model_bootstrap_summary(n, model_type, phases, t)
                           for n in ('mean_bootstrap_estimates', 'bootstrap_standard_errors', 'bootstrap_ci'))
        with matplotlib.rc_context({'font.family': 'Times New Roman', 'font.size': 8}):
            fig = plt.figure(figsize=(190 * self.MM, 4.2))
            grid = fig.add_gridspec(2, 8)
            slots = [grid[0, 0:2], grid[0, 2:4], grid[0, 4:6], grid[0, 6:8], grid[1, 1:3], grid[1, 3:5], grid[1, 5:7]]
            axes = [fig.add_subplot(slot) for slot in slots]
            for ax, (col, label) in zip(axes, self.SUMMARY_TOP_METRICS + self.SUMMARY_BOTTOM_METRICS):
                self._draw_bootstrap_metric_panel(ax, d[col].to_numpy(float), float(means[col]), float(ses[col]),
                                                  literal_eval(cis[col]))
                ax.set_xlabel(label)
            self._add_boxed_legend(fig, axes[0])
            fig.tight_layout(rect=(0, 0, 1, 0.93))
            self._save_paper_figure(fig, out_dir, f'{model_type}_metrics_{t.replace("+", "")}_{phases}', png_dpi=200)

    # ---------- RQ1 summary figures (paper): every model against the persistence reference ----------

    def _rq1_setup(self, mean_estimates: tuple[pd.DataFrame], phases: str) -> dict:
        '''
        arg1 mean_estimates: load_mean_estimates(a) in 'event_avg' mode: (baseline, champion)
        arg2 phases: 'phases' or 'nophases'
        return: per-dataset estimates of every model for one phases setting, the model groups, the row order
                (persistence first), the model colours, what "best" means per RQ1 metric, the horizons, and the
                number of bootstrap resamples B (distinct 'dataset' values)
        source: none (utility)
        '''
        df = pd.concat(mean_estimates)
        df = df[df['phases'] == phases].copy()
        groups = self._model_groups(set(df['model_type']))
        return dict(df=df, groups=groups, models=['persistence'] + [m for g in groups for m in g],
                    colours=self.MODEL_COLOURS, best={m: self.metric_best[m] for m in self.RQ1_METRICS},
                    times=list(self.analysis.times), n_resamples=df['dataset'].nunique())

    @staticmethod
    def _rq1_values(df: pd.DataFrame, t: str, model: str, metric: str) -> np.ndarray:
        '''
        arg1 df: per-dataset estimates
        arg2 t: horizon
        arg3 model: model
        arg4 metric: metric
        return: that model's per-dataset values of the metric at that horizon, NaN dropped
        source: none (utility)
        '''
        return df[(df['t'] == t) & (df['model_type'] == model)][metric].dropna().to_numpy()

    @staticmethod
    def _horizon_label(t: str) -> str:
        '''
        arg1 t: horizon, e.g. 't+6'
        return: e.g. 't+6 (30 min ahead)'
        source: none (utility)
        '''
        return f'{t} ({int(t[2:]) * 5} min ahead)'

    def _style_grid_heatmap(self, ax: matplotlib.axes.Axes, n_rows: int, n_cols: int,
                            reference_line: bool = True) -> None:
        '''
        arg1 ax: axes holding an imshow grid
        arg2 n_rows: number of rows
        arg3 n_cols: number of columns
        arg4 reference_line: draw a black line under the first (reference) row
        return: None; ticks on top, white cell borders, no tick marks or spines
        source: none (utility)
        '''
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
        ax.grid(which='minor', color='white', lw=1.0)
        if reference_line:
            ax.axhline(0.5, color='#0b0b0b', lw=1.0)
        ax.tick_params(which='both', length=0)
        self._hide_spines(ax, ('top', 'right', 'bottom', 'left'))

    def _persistence_rows(self, test_table: pd.DataFrame, phases: str, t: str) -> pd.DataFrame:
        '''
        arg1 test_table: welch_test or levene_test CSV (Analysis.perform_welch_test / perform_levene_test)
        arg2 phases: 'phases' or 'nophases'
        arg3 t: horizon
        return: the rows testing a model against persistence for that phases setting and horizon
        source: none (utility)
        '''
        return test_table[(test_table['baseline'] == self.analysis.baseline_h0) & (test_table['phases'] == phases)
                          & (test_table['t'] == t)]

    def _test_grid(self, test_table: pd.DataFrame, phases: str, t: str, models: list[str], column: str) -> np.ndarray:
        '''
        arg1 test_table: welch_test or levene_test CSV
        arg2 phases: 'phases' or 'nophases'
        arg3 t: horizon
        arg4 models: row order
        arg5 column: column to tabulate, e.g. 'p_value'
        return: (len(models), len(RQ1_METRICS)) that column for each model against persistence, NaN where not tested
        source: none (utility)
        '''
        return (self._persistence_rows(test_table, phases, t)
                .pivot_table(index='model_type', columns='metric', values=column)
                .reindex(index=models, columns=list(self.RQ1_METRICS)).to_numpy(float))

    @staticmethod
    def _format_p_value(p: float, floor: float = 1e-6) -> str:
        '''
        arg1 p: p-value
        arg2 floor: smallest p the test can resolve (1/B for a bootstrap test with B resamples)
        return: '<floor' below the floor, one significant figure in e-notation below 0.001 (so cells near the
                Bonferroni level stay readable), else three decimals; '-' for NaN
        source: none (utility)
        '''
        return '-' if np.isnan(p) else f'<{floor:g}' if p < floor else f'{p:.0e}' if p < 0.001 else f'{p:.3f}'

    def _draw_test_panel(self, ax: matplotlib.axes.Axes, p: np.ndarray, models: list[str], alpha: float,
                         column_labels: list[str], p_floor: float = 1e-6) -> None:
        '''
        arg1 ax: axes
        arg2 p: (models, columns) one-sided p-values against persistence
        arg3 models: row names
        arg4 alpha: significance level
        arg5 column_labels: one label per column of p
        arg6 p_floor: smallest resolvable p, written as '<p_floor' (1/B for a bootstrap test)
        return: None; green = reject H0, red = don't reject, grey = not tested; p-value written in each cell
        source: none (utility)
        '''
        cmap = ListedColormap([self.KEEP_C, self.REJECT_C])
        cmap.set_bad(self.NA_C)
        ax.imshow(np.ma.masked_invalid(np.where(np.isnan(p), np.nan, p < alpha)), cmap=cmap,
                  norm=BoundaryNorm([-0.5, 0.5, 1.5], 2), aspect='auto')
        for (i, j), value in np.ndenumerate(p):
            ax.text(j, i, self._format_p_value(value, p_floor), ha='center', va='center', fontsize=7,
                    color='#0b0b0b' if np.isnan(value) else 'white')
        ax.set_xticks(range(p.shape[1]), column_labels)
        ax.set_yticks(range(len(models)), [self.RQ1_LABELS.get(m, m) for m in models])
        self._style_grid_heatmap(ax, len(models), p.shape[1], reference_line=False)

    def _plot_rq1_test_heatmap(self, test_table: pd.DataFrame, test_label: str, reject_label: str,
                               metric_labels: dict, stem: str, out_dir: str | Path, p_floor: float = 1e-6) -> None:
        '''
        arg1 test_table: welch_test, levene_test or paired_bootstrap_test CSV
        arg2 test_label: test name for the legend title
        arg3 reject_label: what rejecting H0 means, for the legend
        arg4 metric_labels: column label per metric
        arg5 stem: output file name without suffix
        arg6 out_dir: output folder (.png)
        arg7 p_floor: smallest resolvable p, written as '<p_floor'
        return: None; 2 x 2 panels: rows = no phases (top) / phases (bottom), columns = horizons; one row per model
                tested against persistence, one-sided p in each cell, green = reject H0 at the Bonferroni level
                (alpha / number of tests, the table's alpha_bonferroni column)
        source: Weisstein, "Bonferroni Correction", MathWorld, https://mathworld.wolfram.com/BonferroniCorrection.html
        '''
        import matplotlib.pyplot as plt
        a = self.analysis
        tested = set(test_table.loc[test_table['baseline'] == a.baseline_h0, 'model_type'])
        models = [m for g in self._model_groups(tested) for m in g]
        alpha = float(test_table['alpha_bonferroni'].iloc[0])
        phase_order = ('nophases', 'phases')
        with matplotlib.rc_context(self.AGU_RC):
            fig, axes = plt.subplots(len(phase_order), len(a.times), sharey=True, squeeze=False,
                                     figsize=(self.AGU_TWO_COL, len(phase_order) * (30 + 6 * len(models)) * self.MM))
            for r, phases in enumerate(phase_order):
                for c, t in enumerate(a.times):
                    ax = axes[r, c]
                    self._draw_test_panel(ax, self._test_grid(test_table, phases, t, models, 'p_value'), models,
                                          alpha, [metric_labels[m] for m in self.RQ1_METRICS], p_floor)
                    ax.set_xlabel(self._horizon_label(t), labelpad=4)
                    self.agu_panel_label(ax, 'abcdefgh'[r * len(a.times) + c], x=-0.01 if c else -0.32, y=1.13)
            handles = [Patch(facecolor=self.REJECT_C, label='Reject $H_0$\n' + reject_label),
                       Patch(facecolor=self.KEEP_C, label="Don't reject $H_0$")]
            fig.legend(handles=handles, title=f'{test_label}\ncells: one-sided p',
                       loc='center left', bbox_to_anchor=(0.86, 0.5), frameon=False, handlelength=1.2)
            fig.subplots_adjust(left=0.17, right=0.84, top=0.86, bottom=0.07, hspace=0.75, wspace=0.08)
            for r, phases in enumerate(phase_order):
                left, right = axes[r, 0].get_position(), axes[r, -1].get_position()
                fig.text((left.x0 + right.x1) / 2, left.y1 + 0.095, self.PHASE_TITLES[phases].capitalize(),
                         ha='center', va='bottom', fontsize=9, weight='bold')
            self._save_paper_figure(fig, out_dir, stem)

    def plot_rq1_welch_heatmap(self, welch_test: pd.DataFrame,
                               out_dir: str | Path = PAPER_FIGS / 'results' / 'rq1') -> None:
        '''
        arg1 welch_test: welch_test_event_avg.csv (Analysis.perform_welch_test, one-sided, H_A: model better)
        arg2 out_dir: output folder for rq1_welch.png
        return: None; 2 x 2 heatmap (no phases / phases x horizons) of the one-sided p-values against persistence;
                green = better than persistence, red = not; lags compared as |lag|
        source: Devore (2012), pp. 357-358, two-sample (Welch) t test
        '''
        self._plot_rq1_test_heatmap(welch_test, 'Welch t-test', '(better than\npersistence)',
                                    {**self.RQ1_METRIC_LABELS, 'ln10 lag': '|Lag|'}, 'rq1_welch', out_dir)

    def plot_rq1_levene_heatmap(self, levene_test: pd.DataFrame,
                                out_dir: str | Path = PAPER_FIGS / 'results' / 'rq1') -> None:
        '''
        arg1 levene_test: levene_test_event_avg.csv (Analysis.perform_levene_test, one-sided,
                          H_A: smaller spread than persistence)
        arg2 out_dir: output folder for rq1_levene.png
        return: None; 2 x 2 heatmap (no phases / phases x horizons) of the one-sided p-values against persistence;
                green = smaller spread across the bootstrap datasets, red = not; lags tested as raw (signed) values
        source: UNVERIFIED — course lecture notes p. 195 (Levene's test, median centre), as in Analysis.perform_levene_test
        '''
        self._plot_rq1_test_heatmap(levene_test, "Levene's test", '(smaller spread\nthan persistence)',
                                    self.RQ1_METRIC_LABELS, 'rq1_levene', out_dir)

    def plot_rq1_paired_bootstrap_heatmap(self, paired_bootstrap_test: pd.DataFrame,
                                          out_dir: str | Path = PAPER_FIGS / 'results' / 'rq1') -> None:
        '''
        arg1 paired_bootstrap_test: paired_bootstrap_test.csv (Analysis.perform_paired_bootstrap_test, one-sided,
                                    H_A: model better, pairs = the B test-set resamples)
        arg2 out_dir: output folder for rq1_paired_bootstrap.png
        return: None; 2 x 2 heatmap (no phases / phases x horizons) of the one-sided p-values against persistence;
                green = better than persistence, red = not; lags compared as mean |lag|
        source: Koehn (2004), EMNLP, Sec. 6 (paired bootstrap resampling) | [[bootstrap-before-or-after-train-test-split]]
        '''
        self._plot_rq1_test_heatmap(paired_bootstrap_test, 'Paired bootstrap', '(better than\npersistence)',
                                    {**self.RQ1_METRIC_LABELS, 'ln10 lag': '|Lag|'}, 'rq1_paired_bootstrap', out_dir,
                                    p_floor=1 / int(paired_bootstrap_test['n_resamples'].max()))

    def plot_rq1_dm_heatmap(self, dm_test: pd.DataFrame,
                            out_dir: str | Path = PAPER_FIGS / 'results' / 'rq1') -> None:
        '''
        arg1 dm_test: diebold_mariano_test.csv (Analysis.perform_diebold_mariano_test, one-sided,
                      H_A: smaller expected squared error than persistence, median p over seeds)
        arg2 out_dir: output folder for rq1_diebold_mariano.png
        return: None; one heatmap, rows = models, columns = (no phases, phases) x horizons, median one-sided p in each
                cell, green = reject H0 at the table's alpha_bonferroni (significance level / number of models)
        source: Real Statistics, "Diebold-Mariano Test",
                https://real-statistics.com/time-series-analysis/forecasting-accuracy/diebold-mariano-test/
        '''
        import matplotlib.pyplot as plt
        a = self.analysis
        models = [m for g in self._model_groups(set(dm_test['model_type'])) for m in g]
        columns = [(phases, t) for phases in ('nophases', 'phases') for t in a.times]
        p = (dm_test.set_index(['model_type', 'phases', 't'])['p_value']
             .unstack(['phases', 't']).reindex(index=models, columns=columns).to_numpy(float))
        labels = [f"{self.PHASE_TITLES[phases]}\n{t} ({int(t[2:]) * 5} min)" for phases, t in columns]
        with matplotlib.rc_context(self.AGU_RC):
            fig, ax = plt.subplots(figsize=(self.AGU_TWO_COL * 0.75, (30 + 6 * len(models)) * self.MM))
            self._draw_test_panel(ax, p, models, float(dm_test['alpha_bonferroni'].iloc[0]), labels)
            handles = [Patch(facecolor=self.REJECT_C, label='Reject $H_0$\n(smaller squared\nerror than\npersistence)'),
                       Patch(facecolor=self.KEEP_C, label="Don't reject $H_0$")]
            fig.legend(handles=handles, title='Diebold-Mariano\ncells: one-sided p', loc='center left',
                       bbox_to_anchor=(0.80, 0.5), frameon=False, handlelength=1.2)
            fig.subplots_adjust(left=0.24, right=0.78, top=0.80, bottom=0.04)
            self._save_paper_figure(fig, out_dir, 'rq1_diebold_mariano')

    def _rq1_box_rows(self, s: dict) -> dict:
        '''
        arg1 s: output of _rq1_setup
        return: model -> y position: persistence on top, then each model group with a small gap between groups
        source: none (utility)
        '''
        ypos, y = {'persistence': -1.4}, 0.0
        for g in s['groups']:
            for mod in g:
                ypos[mod] = y
                y += 1
            y += 0.4
        return ypos

    @staticmethod
    def _rq1_box_props(colour: str, horizon_index: int) -> dict:
        '''
        arg1 colour: model colour
        arg2 horizon_index: 0 for the first horizon (t+6), 1 for the second (t+12)
        return: boxprops: first horizon solid fill; second horizon light fill, diagonal hatching and dashed outline
        source: none (utility)
        '''
        if horizon_index == 0:
            return dict(facecolor=to_rgba(colour, 0.35), edgecolor=colour, linewidth=0.6)
        return dict(facecolor=to_rgba(colour, 0.12), edgecolor=colour, linewidth=0.6, linestyle=(0, (2, 1)),
                    hatch='//////')

    def _draw_rq1_box_panel(self, ax: matplotlib.axes.Axes, s: dict, metric: str, ypos: dict,
                            rng: np.random.Generator) -> None:
        '''
        arg1 ax: axes
        arg2 s: output of _rq1_setup
        arg3 metric: RQ1 metric
        arg4 ypos: model -> y position (_rq1_box_rows)
        arg5 rng: generator for the vertical jitter of the dots
        return: None; per model and horizon a horizontal box (median, quartiles, whiskers to the furthest point within
                1.5 IQR, Tukey's rule), every resample as a small dot (marker per horizon), persistence median per
                horizon as a vertical line (own colour and style)
        source: Devore (2012), Sec. 1.4 (boxplots, outliers beyond 1.5 fourth spreads); page UNVERIFIED
        '''
        times = s['times']
        offsets = dict(zip(times, np.linspace(-0.19, 0.19, len(times))))
        for i, t in enumerate(times):
            ax.axvline(np.median(self._rq1_values(s['df'], t, 'persistence', metric)), color=self.PERSISTENCE_LINE_C[i],
                       lw=0.8, ls=self.PERSISTENCE_LINE_LS[i], zorder=1)
            for mod in ypos:
                v = self._rq1_values(s['df'], t, mod, metric)
                if not len(v):
                    continue
                c, y0 = s['colours'].get(mod, '#777777'), ypos[mod] + offsets[t]
                ax.boxplot(v, positions=[y0], orientation='horizontal', widths=0.3, patch_artist=True,
                           showfliers=False, boxprops=self._rq1_box_props(c, i),
                           medianprops=dict(color=c, lw=1.2), whiskerprops=dict(color=c, lw=0.6),
                           capprops=dict(color=c, lw=0.6), zorder=2)
                ax.scatter(v, y0 + rng.uniform(-0.08, 0.08, len(v)), s=0.5, color=c, lw=0, alpha=0.5,
                           marker=self.HORIZON_MARKERS[i], zorder=3)
        ax.grid(axis='x', color=self.GRID_C, lw=0.5)
        ax.set_xlabel(self.RQ1_METRIC_LABELS[metric])
        ax.tick_params(axis='y', length=0)

    @staticmethod
    def _draw_better_arrow(ax: matplotlib.axes.Axes, rule: str, y: float = -0.3) -> None:
        '''
        arg1 ax: axes (x limits already final)
        arg2 rule: 'min' (arrow left), 'max' (arrow right) or 'zero' (two arrows pointing at x = 0)
        arg3 y: height of the arrow in axes fraction (negative = below the axis)
        return: None; arrow(s) under the panel pointing towards better values
        source: none (utility)
        '''
        style = dict(arrowstyle='-|>,head_width=0.25,head_length=0.5', lw=1.0, color='#0b0b0b')
        if rule == 'zero':
            lo, hi = ax.get_xlim()
            x0 = (0 - lo) / (hi - lo)
            pairs = [(max(x0 - 0.26, 0.0), x0 - 0.02), (min(x0 + 0.26, 1.0), x0 + 0.02)]
        else:
            pairs = [(0.66, 0.34)] if rule == 'min' else [(0.34, 0.66)]
        for tail, head in pairs:
            ax.annotate('', xy=(head, y), xytext=(tail, y), xycoords='axes fraction', arrowprops=style,
                        annotation_clip=False)

    def _rq1_box_legend(self, times: list[str], n_resamples: int) -> tuple[list, list[str]]:
        '''
        arg1 times: horizons
        arg2 n_resamples: number of bootstrap resamples B
        return: (handles, labels): box style + dot marker per horizon, persistence median line per horizon, and a
                blank-handle entry 'B = n_resamples'
        source: none (utility)
        '''
        handles = [(Patch(**self._rq1_box_props('#555555', i)),
                    Line2D([], [], marker=self.HORIZON_MARKERS[i], ls='', color='#555555', ms=2))
                   for i in range(len(times))]
        handles += [Line2D([], [], color=self.PERSISTENCE_LINE_C[i], lw=0.8, ls=self.PERSISTENCE_LINE_LS[i])
                    for i in range(len(times))]
        handles += [Line2D([], [], ls='')]
        labels = ([f'{t} ({int(t[2:]) * 5} min)' for t in times] + [f'Persistence median, {t}' for t in times]
                  + [f'$B$ = {n_resamples}'])
        return handles, labels

    def plot_rq1_box(self, mean_estimates: tuple[pd.DataFrame], phases: str = 'nophases',
                     out_dir: str | Path = PAPER_FIGS / 'results' / 'rq1') -> None:
        '''
        arg1 mean_estimates: load_mean_estimates(a) in 'event_avg' mode: (baseline, champion)
        arg2 phases: 'phases' or 'nophases'
        arg3 out_dir: output folder for rq1_box_<phases>.png
        return: None; one panel per RQ1 metric (_draw_rq1_box_panel) with a "better" arrow under each,
                titled 'Bootstrap Distributions of Metric Estimates - Phases' / '- No Phases'
        source: Devore (2012), Sec. 1.4 (boxplots); page UNVERIFIED
        '''
        import matplotlib.pyplot as plt
        s = self._rq1_setup(mean_estimates, phases)
        metrics = self.RQ1_METRICS
        ypos = self._rq1_box_rows(s)
        rng = np.random.default_rng(0)
        n_rows = int(np.ceil(len(metrics) / 2))
        height = min((26 + 8.5 * len(ypos)) * n_rows + 12, self.AGU_MAX_H_MM) * self.MM
        with matplotlib.rc_context(self.AGU_RC):
            fig, axs = plt.subplots(n_rows, 2, figsize=(self.AGU_TWO_COL, height), sharey=True)
            axs = axs.ravel()
            for k, (ax, m) in enumerate(zip(axs, metrics)):
                self._draw_rq1_box_panel(ax, s, m, ypos, rng)
                self.agu_panel_label(ax, 'abcdefgh'[k], x=0.0, y=1.02)
            axs[0].set_yticks(list(ypos.values()), [self.RQ1_LABELS.get(m, m) for m in ypos])
            axs[0].invert_yaxis()
            for ax in axs[len(metrics):]:
                ax.axis('off')
            fig.suptitle(f'Bootstrap Distributions of Metric Estimates - {self.PHASE_TITLES[phases]}', fontsize=9, weight='bold')
            fig.tight_layout(w_pad=0.6, h_pad=2.4, rect=(0, 0.06, 1, 1))
            for ax, m in zip(axs, metrics):
                self._draw_better_arrow(ax, s['best'][m], y=-0.215)
            handles, labels = self._rq1_box_legend(s['times'], s['n_resamples'])
            fig.legend(handles, labels, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.0),
                       handletextpad=0.4, columnspacing=1.2, handler_map={tuple: HandlerTuple(ndivide=None)})
            self._save_paper_figure(fig, out_dir, f'rq1_box_{phases}')

    def plot_rq1_box_metric(self, mean_estimates: tuple[pd.DataFrame], metric: str = 'MAE', phases: str = 'nophases',
                            out_dir: str | Path = PAPER_FIGS / 'results' / 'rq1') -> None:
        '''
        arg1 mean_estimates: load_mean_estimates(a) in 'event_avg' mode: (baseline, champion)
        arg2 metric: one RQ1 metric, e.g. 'MAE'
        arg3 phases: 'phases' or 'nophases'
        arg4 out_dir: output folder for rq1_box_<metric>_<phases>.png
        return: None; the single-metric version of plot_rq1_box, same panel, arrow and legend, titled e.g.
                'Bootstrap Distribution of MAE Estimates - No Phases'
        source: Devore (2012), Sec. 1.4 (boxplots); page UNVERIFIED
        '''
        import matplotlib.pyplot as plt
        s = self._rq1_setup(mean_estimates, phases)
        ypos = self._rq1_box_rows(s)
        with matplotlib.rc_context(self.AGU_RC):
            fig, ax = plt.subplots(figsize=(120 * self.MM, (40 + 8.5 * len(ypos)) * self.MM))
            self._draw_rq1_box_panel(ax, s, metric, ypos, np.random.default_rng(0))
            ax.set_yticks(list(ypos.values()), [self.RQ1_LABELS.get(m, m) for m in ypos])
            ax.invert_yaxis()
            ax.set_title(f'Bootstrap Distribution of {self.RQ1_METRIC_LABELS[metric]} Estimates - {self.PHASE_TITLES[phases]}',
                         fontsize=9, weight='bold')
            fig.tight_layout(rect=(0, 0.12, 1, 1))
            self._draw_better_arrow(ax, s['best'][metric], y=-0.125)
            handles, labels = self._rq1_box_legend(s['times'], s['n_resamples'])
            fig.legend(handles, labels, loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4,
                       columnspacing=1.2, handler_map={tuple: HandlerTuple(ndivide=None)})
            self._save_paper_figure(fig, out_dir, f'rq1_box_{metric.lower().replace(" ", "")}_{phases}')

    # ---------- RQ5 figure (paper) ----------

    def plot_rq5_warning(self, warning_times: pd.DataFrame, phases: str = 'nophases', show_bands: bool = False,
                         out_dir: str | Path = PAPER_FIGS / 'results' / 'rq5') -> None:
        '''
        arg1 warning_times: analysis.compute_warning_times(...) output
        arg2 phases: 'phases' or 'nophases'
        arg3 show_bands: add the 2.5-97.5 % range over datasets
        arg4 out_dir: output folder for rq5_warning_<phases>.png
        return: None; share of SEP events warned at least R minutes before the 10 pfu crossing against the assumed
                satellite response time R, one panel per horizon, one line per model (mean over datasets of the
                seed-averaged share); shaded: electron head start (~17-55 min); dotted vertical: forecast horizon
        source: none (utility); electron head start: UNVERIFIED — range given by the author
        '''
        import matplotlib.pyplot as plt
        a = self.analysis
        df = warning_times[warning_times['phases'] == phases]
        present = set(df['model_type'])
        order = [m for m in ['persistence'] + [m for g in self._model_groups(present) for m in g] if m in present]
        response = np.arange(5, 125, 5)
        with matplotlib.rc_context(self.AGU_RC):
            fig, axes = plt.subplots(1, len(a.times), sharey=True, figsize=(self.AGU_TWO_COL, 70 * self.MM))
            axes = np.atleast_1d(axes)
            for k, (ax, t) in enumerate(zip(axes, a.times)):
                h_min = int(t[2:]) * 5
                ax.axvspan(17, 55, color=self.GRID_C, alpha=0.6, lw=0, zorder=0)
                ax.axvline(h_min, color='#0b0b0b', lw=0.6, ls=':', zorder=1)
                for mod in order:
                    m = df[(df['t'] == t) & (df['model_type'] == mod)]
                    if m.empty:
                        continue
                    curves = np.array([(d['warning_min'].to_numpy()[:, None] >= response).mean(axis=0)
                                       for _, d in m.groupby('dataset')])
                    c = self.MODEL_COLOURS.get(mod, '#777777')
                    ax.plot(response, curves.mean(axis=0), '--' if mod in a.baseline_names else '-', color=c, lw=1.2,
                            label=self.RQ1_LABELS.get(mod, mod), zorder=3)
                    if show_bands and len(curves) > 1:
                        lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
                        ax.fill_between(response, lo, hi, color=c, alpha=0.10, lw=0, zorder=2)
                ax.set_xlim(response[0], response[-1])
                ax.set_ylim(0, 1)
                ax.set_xlabel('Assumed satellite response time R (min)')
                ax.set_title(f'{t} ({h_min} min ahead)')
                ax.grid(color=self.GRID_C, lw=0.5)
                self.agu_panel_label(ax, 'abcdefgh'[k], x=0.0, y=1.02)
            axes[0].set_ylabel('Share of events warned \u2265 R ahead')
            handles, labels = axes[0].get_legend_handles_labels()
            handles += [plt.Rectangle((0, 0), 1, 1, color=self.GRID_C, alpha=0.6),
                        Line2D([], [], color='#0b0b0b', lw=0.6, ls=':')]
            labels += ['Electron head start (~17\u201355 min)', 'Forecast horizon']
            fig.tight_layout(rect=(0, 0.16, 1, 1))
            fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0),
                       handletextpad=0.4, columnspacing=1.0)
            self._save_paper_figure(fig, out_dir, f'rq5_warning_{phases}')

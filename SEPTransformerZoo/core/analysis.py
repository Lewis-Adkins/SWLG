from pathlib import Path
import pickle
import shutil
import pandas as pd
import numpy as np
import re
import warnings
from scipy.stats import norm, t
from core.plotstuff import PlotStuff
from lib.utils.events import read_event_timestamps, n_test_samples, find_test_events
from lib.utils.paths import parse_results_path
from lib.torres.stats import heidke_skill_score_2, true_skill_score
from core.setup import SetUp, block_lengths, background_stretch_ids

EVENT_PAD_ROWS = 36
N_RESAMPLES = 1000

class Analysis:
    def __init__(self, results_folder: str = "results", train_split: float = .8, significance_level: float = .05):
        self.results_folder        = Path(results_folder)
        self.baseline_names        = ['linearregression', 'posner', 'persistence']
        self.champion_names        = ['nn', 'rnn', 'rope', 'sin', 'zero', 'nope', 'tft', 'chronos2']
        self.baseline_h0           = 'persistence' # TODO read from config?
        self.model_names_w_results = self.get_model_names_w_results()
        self.desired_results_metrics       = ['MAE', 'MSE', 'O2P lag', 'O2T lag', 'ln10 lag', 'PE', 'F1', 'HSS2', 'TSS']
        self.rq1_metrics           = ['MAE', 'PE', 'ln10 lag', 'F1', 'HSS2', 'TSS']
        self.skill_metrics         = ['HSS2', 'TSS']                                 # whole test set, from predictions.txt
        self.phases                = ['phases', 'nophases']
        self.file_type             = ['results', 'predictions']
        self.times                 = ['t+6', 't+12']
        self.train_split           = train_split
        self.true_protons          = self.get_true_protons()
        self.significance_level    = significance_level
        self.results_metrics       = self.desired_results_metrics                    # "Average ..." lines of results.txt
        self.event_metrics         = ['MAE', 'MSE', 'O2P lag', 'O2T lag', 'ln10 lag', 'PE', 'F1']  # "Event i" blocks (r2 = PE per event)
        # The one metric table: what "best" means (lowest, highest, closest to 0) and each metric's plot folder.
        self.metric_info = {
            'MAE':        {'best': 'min',  'folder': 'mae'},
            'MSE':        {'best': 'min',  'folder': 'mse'},
            'O2P lag':    {'best': 'zero', 'folder': 'o2p'},
            'O2T lag':    {'best': 'zero', 'folder': 'o2t'},
            'ln10 lag':   {'best': 'zero', 'folder': 'ln10lag'},
            'PE':         {'best': 'max',  'folder': 'pe'},
            'r2':         {'best': 'max',  'folder': 'r2'},
            'F1':         {'best': 'max',  'folder': 'f1'},
            'HSS2':       {'best': 'max',  'folder': 'hss2'},
            'TSS':        {'best': 'max',  'folder': 'tss'},
            'Train Time': {'best': 'min',  'folder': 'train_time'},
        }
        self.set_bootstrap_mode('event_avg')

    def set_bootstrap_mode(self, mode: str) -> None:
        # Which values the bootstrap functions below work on, grouped by what, and where they save:
        #   'event_avg': one value per run and bootstrap sample = the per-event metrics averaged over the original test
        #                events drawn with replacement (compile_event_resample_data); HSS2/TSS over the background plus
        #                the same drawn events.
        #                Bootstrapped per (model, phases, t) -> results/metrics_analysis/csv/<baseline|champion>/event_avg/
        #   'events':    one value per run per event = the "Event i" blocks of results.txt.
        #                Bootstrapped over the datasets (and seeds) that contain the event, per (model, phases, t, event)
        #                -> results/metrics_analysis/csv/<baseline|champion>/events/
        # bootstrap_keys: what one bootstrap estimate describes. estimate_keys: what one bootstrap sample is.
        self.bootstrap_mode = mode
        self.metrics_folder = 'metrics_analysis/csv'     # bootstrap CSVs
        self.hists_folder   = 'metrics_analysis/hists'   # histogram PNGs: hists/<phases>/<metric>/
        if mode == 'event_avg':
            self.desired_results_metrics = self.results_metrics
            self.bootstrap_keys = ['model_type', 'phases', 't']
            self.estimate_keys  = ['model_type', 'phases', 'dataset', 't']                    # seeds averaged per dataset
        elif mode == 'events':
            self.desired_results_metrics = self.event_metrics
            self.bootstrap_keys = ['model_type', 'phases', 't', 'event']
            self.estimate_keys  = ['model_type', 'phases', 'dataset', 't', 'event', 'run']    # seeds pooled
        else:
            raise ValueError(f"unknown bootstrap mode {mode!r} (use 'event_avg' or 'events')")

    def csv_path(self, group: str, name: str) -> Path:
        # Bootstrap CSVs: results/metrics_analysis/csv/<baseline|champion>/<event_avg|events>/<name>.csv
        return self.results_folder / self.metrics_folder / group / self.bootstrap_mode / f'{name}.csv'

    def save_csv(self, df: pd.DataFrame, name: str, index: bool = False, folder: str | None = None,
                 float_format: str = '%.4f') -> None:
        # Default: csv_path(...) for the current bootstrap mode. With folder given (e.g. 'true_vs_pred'):
        # results/<folder>/<baseline|champion>_<name>.csv
        group = 'baseline' if df['model_type'].iloc[0] in self.baseline_names else 'champion'
        path = self.csv_path(group, name) if folder is None else self.results_folder / folder / f'{group}_{name}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=index, float_format=float_format)

    def save_test_csv(self, test_table: pd.DataFrame, test_name: str) -> None:
        # Hypothesis test tables (all champion x baseline pairs in one file):
        # results/metrics_analysis/<name>_<event_avg|events>.csv. %.6g so small p-values are not rounded to 0.
        test_path = self.results_folder / 'metrics_analysis' / f'{test_name}_{self.bootstrap_mode}.csv'
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_table.to_csv(test_path, index=False, float_format='%.6g')

    def get_model_names_w_results(self)-> list[str]:
        known = set(self.baseline_names + self.champion_names)
        return [mrf.name for mrf in self.results_folder.iterdir() if mrf.is_dir() and mrf.name in known]

    def read_predictions_file(self, paths: pd.Series)-> np.array:
        all_data = []
        for path in paths:
            predictions = np.loadtxt(path)
            all_data.append(predictions)
        prediction_block=np.array(all_data).T   # (time steps, runs); reshape would interleave the runs


        return prediction_block

    def get_files_by_model(self,file_type: str)->pd.DataFrame:
        baseline_data = []
        champion_data = []

        for mn in self.model_names_w_results:
            for p in self.phases:
                for path in (self.results_folder / mn / p).rglob("*.txt"):
                    # root, model_type, phases, dataset, t, [model_name,] file, path
                    path_parts = parse_results_path(self.results_folder, path)

                    if mn in self.baseline_names:
                        baseline_data.append(path_parts)
                    else:
                        champion_data.append(path_parts)

        # print(baseline_data)
        b_df = pd.DataFrame(baseline_data, columns = ['root', 'model_type', 'phases','dataset','t','file', 'path'])
        c_df = pd.DataFrame(champion_data, columns = ['root', 'model_type', 'phases','dataset','t','model_name','file', 'path'])

        b_df = b_df[(b_df["file"] == file_type + ".txt") & b_df["t"].isin(self.times)]
        c_df = c_df[(c_df["file"] == file_type + ".txt") & c_df["t"].isin(self.times)]

        return b_df, c_df
    
    def pull_metrics_from_results_file(self, path: Path, desired_metric:str)-> dict[str, any]:

        with open(path, "r") as f:
            for line in reversed(f.readlines()):      
                metric_line = line.strip().split("=")[0].strip() 

                if desired_metric in metric_line:
                    line =line.strip().split("=")
                    if 'Train Time' in metric_line:

                        return pd.to_timedelta(line[1]).total_seconds()

                    else:
                        return float(line[1])


    def pull_averages_from_results_file(self, path: str) -> dict[str, float]:
        '''
        arg1 path: a results.txt
        return: {metric: value} from its "Average <metric> = value" lines
        source: none (utility)
        '''
        return {name: float(value) for name, value in re.findall(r'^Average (.+?) =\s*(\S+)$', open(path).read(), re.M)}

    def add_run_metrics(self, files: pd.DataFrame, skill_scores: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 files: one group's results.txt table from get_files_by_model
        arg2 skill_scores: output of compute_skill_scores, one row per run
        return: files plus the "Average ..." metrics of each results.txt and the run's whole-test-set HSS2 and TSS
        source: none (utility)
        '''
        keys = ['model_type', 'phases', 'dataset', 't', 'run']
        averages = pd.DataFrame([self.pull_averages_from_results_file(p) for p in files['path']], index=files.index)
        averages = averages.reindex(columns=[m for m in self.desired_results_metrics if m not in self.skill_metrics])
        runs = files.assign(run=files['model_name'] if 'model_name' in files else 'run')
        skill = runs.join(skill_scores.set_index(keys)[self.skill_metrics], on=keys)[self.skill_metrics]
        return files.join(averages).join(skill)

    def compile_bootstrap_data(self, file_type: str) -> tuple[pd.DataFrame]:
        '''
        arg1 file_type: 'results' (adds the "Average ..." metrics of every file) or 'predictions' (file list only)
        return: (baseline, champion) file tables; writes bootstrap_<file_type>.csv
        source: none (utility)
        '''
        files = self.get_files_by_model(file_type)
        if file_type == 'results':
            skill_scores = compute_skill_scores(self, 'data')
            files = tuple(self.add_run_metrics(f, skill_scores) for f in files)
        folder = None if file_type == 'results' else 'true_vs_pred'
        for f in files:
            self.save_csv(f, f'bootstrap_{file_type}', index=True, folder=folder)
        return files

    def pull_events_from_results_file(self, path: Path) -> dict[int, dict[str, float]]:
        '''
        arg1 path: a results.txt
        return: {i: {metric: value}} for every "Event i" block, i 1-based in file order
        source: none (utility)
        '''
        text = open(path).read()
        blocks = re.findall(r'^Event (\d+)\n((?:.+\n)+?)\n', text, re.M)
        return {int(i): {k: float(v) for k, v in re.findall(r'^(.+?) =\s*(\S+)$', body, re.M)} for i, body in blocks}

    def event_rows(self, f: dict) -> pd.DataFrame | None:
        '''
        arg1 f: one row of get_files_by_model('results'), as a dict
        return: one row per test event of that run with its "Event i" metrics; None if the event count doesn't match.
                "Event i" is the i-th test event of the dataset in event_timestamps.txt order
        source: none (utility)
        '''
        events = sorted(self.event_slices[f['t']][f['dataset']], key=lambda e: int(e[1:]))
        blocks = self.pull_events_from_results_file(f['path'])
        if len(blocks) != len(events):
            print(f"WARNING: {f['path']} has {len(blocks)} events, expected {len(events)}; skipped")
            return None
        metrics = pd.DataFrame([blocks[i] for i in range(1, len(events) + 1)]).reindex(columns=self.event_metrics)
        keys = {'model_type': f['model_type'], 'phases': f['phases'], 'dataset': f['dataset'], 't': f['t'],
                'run': f.get('model_name', 'run'), 'event': events}
        return metrics.assign(**keys)[list(keys) + self.event_metrics]

    def compile_event_bootstrap_data(self) -> tuple[pd.DataFrame]:
        '''
        return: (baseline, champion) tables with one row per run and test event; writes events/bootstrap_results.csv
        source: none (utility)
        '''
        tables = tuple(pd.concat([self.event_rows(f) for f in files.to_dict('records')], ignore_index=True)
                       for files in self.get_files_by_model('results'))
        for table in tables:
            self.save_csv(table, 'bootstrap_results', index=True)
        return tables

    @staticmethod
    def draw_event_resamples(n_events: int, n_resamples: int, seed: int = 0) -> np.ndarray:
        '''
        arg1 n_events: number of test events
        arg2 n_resamples: number of bootstrap samples B
        arg3 seed: generator seed, so every model gets the same draws (paired comparison)
        return: (B, n_events) event indices drawn with replacement
        source: UNVERIFIED — Efron & Tibshirani (1993), An Introduction to the Bootstrap (nonparametric bootstrap
                over i.i.d. units) | [[bootstrap-before-or-after-train-test-split]]
        '''
        return np.random.default_rng(seed).integers(0, n_events, size=(n_resamples, n_events))

    @staticmethod
    def mean_over_drawn_events(scores: np.ndarray, draws: np.ndarray, skip_nan: bool) -> np.ndarray:
        '''
        arg1 scores: (runs, events) per-event scores
        arg2 draws: (B, events) event indices from draw_event_resamples
        arg3 skip_nan: average with nanmean (F1, as in results.txt) instead of mean
        return: (runs, B) average score over the drawn events of each bootstrap sample
        source: Devore (2012), p. 28, sample mean
        '''
        return (np.nanmean if skip_nan else np.mean)(scores[:, draws], axis=2)

    def resample_events_at_horizon(self, events: pd.DataFrame, t: str, n_resamples: int, seed: int) -> pd.DataFrame:
        '''
        arg1 events: compile_event_bootstrap_data table (one row per run and event)
        arg2 t: horizon
        arg3 n_resamples: number of bootstrap samples B
        arg4 seed: generator seed shared by all models
        return: one row per (model_type, phases, t, run, resample_b): the event metrics averaged over the events of
                the original test set (dataset_0) drawn with replacement for sample b
        source: UNVERIFIED — Efron & Tibshirani (1993) | [[bootstrap-before-or-after-train-test-split]]
        '''
        keys = ['model_type', 'phases', 't', 'run']
        original = events[(events['dataset'] == 'dataset_0') & (events['t'] == t)]
        order = self.original_event_order(t)
        wide = original.set_index(keys + ['event'])[self.event_metrics].unstack('event')
        draws = self.draw_event_resamples(len(order), n_resamples, seed)
        runs = wide.index.to_frame(index=False)
        table = runs.loc[runs.index.repeat(n_resamples)].reset_index(drop=True)
        table['dataset'] = np.tile([f'resample_{b}' for b in range(n_resamples)], len(runs))
        for m in self.event_metrics:
            table[m] = self.mean_over_drawn_events(wide[m].reindex(columns=order).to_numpy(), draws,
                                                   skip_nan=m == 'F1').ravel()
        return table

    def original_event_order(self, t: str) -> list[str]:
        '''
        arg1 t: horizon
        return: ids of the events in the original test set (dataset_0), e.g. ['e22', 'e23', ...], in time order;
                the column order every event resample indexes into
        source: none (utility)
        '''
        return sorted(self.event_slices[t]['dataset_0'], key=lambda e: int(e[1:]))

    def event_span_labels(self, t: str, order: list[str]) -> np.ndarray:
        '''
        arg1 t: horizon
        arg2 order: event ids from original_event_order
        return: one label per test target of dataset_0: k for rows in the span of event order[k] (EVENT_PAD_ROWS before
                onset to end, the same segment the setup bootstrap moves; an earlier event keeps rows that overlap a
                later event's pad), -1 for background
        source: none (utility)
        '''
        times = pd.read_csv(Path('data') / 'data_0.csv', usecols=['time'])['time'].to_numpy()
        n_test = n_test_samples(len(times), int(t[2:]), self.train_split)
        position = {time: i for i, time in enumerate(times[-n_test:])}
        events = self.get_event_timestamps()
        labels = np.full(n_test, -1)
        for k in reversed(range(len(order))):
            onset, _, _, end = events[int(order[k][1:]) - 1]
            labels[max(position[onset] - EVENT_PAD_ROWS, 0): position.get(end, n_test - 1) + 1] = k
        return labels

    @staticmethod
    def contingency_categories(observed: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        '''
        arg1 observed: observed flux above threshold, per test target
        arg2 forecast: forecast flux above threshold, per test target
        return: contingency cell of every test target: 0 = TP, 1 = FP, 2 = FN, 3 = TN
        source: Camporeale (2019), Space Weather 17(8), Sec. 4.4.3, Table 3 (contingency table); [[forecast-skill-scores]]
        '''
        return np.where(forecast, np.where(observed, 0, 1), np.where(observed, 2, 3))

    def contingency_counts_by_label(self, observed: np.ndarray, forecast: np.ndarray, labels: np.ndarray,
                                    n_events: int) -> np.ndarray:
        '''
        arg1 observed: observed flux above threshold, per test target
        arg2 forecast: forecast flux above threshold, per test target
        arg3 labels: event_span_labels (-1 = background)
        arg4 n_events: number of events
        return: (n_events + 1, 4) [TP, FP, FN, TN] per event span, background in the last row
        source: Camporeale (2019), Space Weather 17(8), Sec. 4.4.3, Table 3 (contingency table); [[forecast-skill-scores]]
        '''
        row = np.where(labels < 0, n_events, labels)
        cell = row * 4 + self.contingency_categories(observed, forecast)
        return np.bincount(cell, minlength=(n_events + 1) * 4).reshape(n_events + 1, 4)

    @staticmethod
    def background_block_starts(stretch: np.ndarray, length: int) -> np.ndarray:
        '''
        arg1 stretch: background_stretch_ids of the background rows (ids change where an event was cut out)
        arg2 length: block length
        return: every start s whose block s .. s + length - 1 lies inside one stretch, i.e. the overlapping blocks of
                the moving block bootstrap that never cross a removed event
        source: Kunsch (1989), Ann. Statist. 17(3), p. 1218 (moving blocks) | [[block-bootstrap-cbb-vs-mbb]]
        '''
        s = np.arange(len(stretch) - length + 1)
        return s[stretch[s] == stretch[s + length - 1]]

    def draw_background_blocks(self, stretch: np.ndarray, block_size: int, n_resamples: int,
                               seed: int) -> tuple[np.ndarray, np.ndarray]:
        '''
        arg1 stretch: background_stretch_ids of the background rows
        arg2 block_size: block length l (setup's estimate on the test rows)
        arg3 n_resamples: number of bootstrap samples B
        arg4 seed: generator seed shared by all models (a separate stream from the event draws)
        return: (B, n_blocks) block starts drawn uniformly with replacement, and the (n_blocks,) block lengths:
                ceil(n_bg / l) blocks, the last trimmed, so each resample has as many background rows as the original
        source: Kunsch (1989), Ann. Statist. 17(3), p. 1218 (moving block bootstrap) | [[block-bootstrap-cbb-vs-mbb]]
        '''
        rng = np.random.default_rng([seed, 1])
        lengths = block_lengths(len(stretch), block_size)
        starts = np.empty((n_resamples, len(lengths)), dtype=int)
        for length in np.unique(lengths):
            columns = lengths == length
            starts[:, columns] = rng.choice(self.background_block_starts(stretch, length),
                                            size=(n_resamples, int(columns.sum())))
        return starts, lengths

    @staticmethod
    def resampled_background_counts(category: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        '''
        arg1 category: contingency_categories of the background rows, in time order
        arg2 starts: (B, n_blocks) block starts from draw_background_blocks
        arg3 lengths: (n_blocks,) block lengths
        return: (B, 4) [TP, FP, FN, TN] summed over the drawn background blocks of each resample
        source: none (utility)
        '''
        cumulative = np.vstack([np.zeros(4, dtype=int), np.cumsum(np.eye(4, dtype=int)[category], axis=0)])
        return (cumulative[starts + lengths] - cumulative[starts]).sum(axis=1)

    @staticmethod
    def resampled_contingency_counts(event_counts: np.ndarray, background_counts: np.ndarray,
                                     draws: np.ndarray) -> np.ndarray:
        '''
        arg1 event_counts: (n_events, 4) [TP, FP, FN, TN] per event span
        arg2 background_counts: (B, 4) resampled_background_counts
        arg3 draws: (B, n_events) event indices from draw_event_resamples
        return: (B, 4) [TP, FP, FN, TN] of each bootstrap test set: its resampled background plus every drawn event's
                counts, an event drawn twice counted twice
        source: UNVERIFIED — Efron & Tibshirani (1993) | [[bootstrap-before-or-after-train-test-split]]
        '''
        multiplicity = (draws[:, :, None] == np.arange(event_counts.shape[0])).sum(axis=1)
        return background_counts + multiplicity @ event_counts

    def resampled_counts_of_run(self, observed: np.ndarray, forecast: np.ndarray, labels: np.ndarray,
                                event_draws: np.ndarray, background_draws: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        '''
        arg1 observed: observed flux above threshold, per test target
        arg2 forecast: one run's forecast flux above threshold, per test target
        arg3 labels: event_span_labels (-1 = background)
        arg4 event_draws: (B, n_events) from draw_event_resamples
        arg5 background_draws: (starts, lengths) from draw_background_blocks
        return: (B, 4) [TP, FP, FN, TN] of each bootstrap test set of this run
        source: UNVERIFIED — Efron & Tibshirani (1993); Kunsch (1989) | [[bootstrap-before-or-after-train-test-split]]
        '''
        event_counts = self.contingency_counts_by_label(observed, forecast, labels, event_draws.shape[1])[:-1]
        background = self.contingency_categories(observed, forecast)[labels < 0]
        return self.resampled_contingency_counts(event_counts, self.resampled_background_counts(
            background, *background_draws), event_draws)

    def resample_skill_scores_at_horizon(self, files: pd.DataFrame, t: str, n_resamples: int,
                                         seed: int, block_size: int) -> pd.DataFrame:
        '''
        arg1 files: get_files_by_model('predictions') table of one group
        arg2 t: horizon
        arg3 n_resamples: number of bootstrap samples B
        arg4 seed: generator seed, the same as for resample_events_at_horizon so both use the same draws
        arg5 block_size: background block length l
        return: one row per (model_type, phases, t, run, resample_b) with HSS2 and TSS of bootstrap test set b
                (background blocks and events both drawn with replacement, threshold 10 pfu)
        source: Camporeale (2019), Sec. 4.4.3, Table 3 (HSS2, TSS) | [[forecast-skill-scores]]
        '''
        order = self.original_event_order(t)
        labels = self.event_span_labels(t, order)
        event_draws = self.draw_event_resamples(len(order), n_resamples, seed)
        background_draws = self.draw_background_blocks(background_stretch_ids(np.flatnonzero(labels < 0)),
                                                       block_size, n_resamples, seed)
        observed = test_set_protons('data', 'dataset_0', t, self.train_split) > np.log(10)
        runs = files[(files['dataset'] == 'dataset_0') & (files['t'] == t)]
        runs = runs.assign(run=runs['model_name'] if 'model_name' in runs else 'run')
        counts = np.stack([self.resampled_counts_of_run(observed, np.loadtxt(p) > np.log(10), labels, event_draws,
                                                        background_draws) for p in runs['path']]).reshape(-1, 4)
        table = runs[['model_type', 'phases', 't', 'run']].loc[runs.index.repeat(n_resamples)].reset_index(drop=True)
        table['dataset'] = np.tile([f'resample_{b}' for b in range(n_resamples)], len(runs))
        table['HSS2'] = heidke_skill_score_2(*counts.T)
        table['TSS'] = true_skill_score(*counts.T)
        return table

    def compile_event_resample_data(self, event_tables: tuple[pd.DataFrame], prediction_files: tuple[pd.DataFrame],
                                    block_size: int, n_resamples: int = N_RESAMPLES, seed: int = 0) -> tuple[pd.DataFrame]:
        '''
        arg1 event_tables: (baseline, champion) compile_event_bootstrap_data tables
        arg2 prediction_files: (baseline, champion) get_files_by_model('predictions') tables
        arg3 block_size: background block length l
        arg4 n_resamples: number of bootstrap samples B
        arg5 seed: generator seed shared by all models, horizons and metrics
        return: (baseline, champion) one row per run and bootstrap sample of the dataset_0 test set: the 18 events
                (sliced out whole) drawn with replacement, and the background between them resampled with replacement
                in blocks of l rows (moving block bootstrap); event metrics averaged over the drawn events, HSS2/TSS
                over the resampled background + drawn events; writes bootstrap_event_resamples.csv
        source: UNVERIFIED — Efron & Tibshirani (1993) | [[bootstrap-before-or-after-train-test-split]]
        '''
        keys = ['model_type', 'phases', 't', 'run', 'dataset']
        tables = tuple(
            pd.concat([self.resample_events_at_horizon(events, t, n_resamples, seed) for t in self.times],
                      ignore_index=True)
            .merge(pd.concat([self.resample_skill_scores_at_horizon(files, t, n_resamples, seed, block_size)
                                       for t in self.times],
                             ignore_index=True), on=keys, how='left')
            for events, files in zip(event_tables, prediction_files))
        for table in tables:
            self.save_csv(table, 'bootstrap_event_resamples')
        return tables

    def get_train_times(self) -> pd.DataFrame:
        '''
        return: Train Time (s) of every run, one row per model / phases / dataset / t / run; writes
                metrics_analysis/csv/train_time.csv
        source: none (utility)
        '''
        files = pd.concat(self.get_files_by_model('results'), ignore_index=True)
        train_times = files[['model_type', 'phases', 'dataset', 't']].assign(
            run=files['model_name'].fillna('run') if 'model_name' in files else 'run',
            **{'Train Time': files['path'].map(lambda p: self.pull_metrics_from_results_file(p, 'Train Time'))})
        out_dir = self.results_folder / self.metrics_folder
        out_dir.mkdir(parents=True, exist_ok=True)
        train_times.to_csv(out_dir / 'train_time.csv', index=False, float_format='%.4f')
        return train_times

    def get_predictions_by_dataset(self, data:tuple[pd.DataFrame])-> tuple[dict]:

        all_data = []
        prediction_datakeys = []
        for d in data:
            predictions = {}

            model_predictions_groups  =  d.groupby(["model_type", "t","phases",'dataset'])
            current_datakeys = list(model_predictions_groups.groups.keys())
            prediction_datakeys += current_datakeys

            block_of_dataset_predictions = model_predictions_groups['path'].apply(lambda x: self.read_predictions_file(x))

            predictions['data'] = {}

            for  i, (mt, t, p, ds) in enumerate(current_datakeys):
                    # one entry per event in this dataset's test split: rows onset -> peak, shape (n_e, runs)
                    raw = block_of_dataset_predictions.values[i]
                    for e, event_rows in self.event_slices[t][ds].items():
                        predictions['data'].setdefault(mt, {}).setdefault(t, {}).setdefault(p, {}).setdefault(ds, {})[e] = raw[event_rows]

            all_data.append(predictions)
        # keys are now (model_type, t, phases, dataset, event), e.g. ('nn', 't+6', 'phases', 'dataset_3', 'e22')
        self.prediction_datakeys = {(mt, t, p, ds, e) for (mt, t, p, ds) in prediction_datakeys
                                    for e in self.event_slices[t][ds]}
        return tuple(all_data)
    
    # TODO: create function to extend prediction database. 
    #  - takes in pred/true data
    #  - function to act on data (mean, ssx, b1, b0, sse etc), 
    #   - name of new extension
    #  -Do it by events in dataset not by dataset
    # 
    def extend_prediction_database(self, pred_data: tuple[dict], extension_name:str, extension_action: callable, *sources:str) -> tuple[dict]:
        all_data = []
        for d in pred_data:
            d[extension_name] = {}
            for (mt, t, p, ds, e) in self.prediction_datakeys:
                try:
                    # 'true' is this event's true protons from self.true_protons, as an (n_e, 1) column
                    inputs = [self.true_protons[t][ds][e][:, None] if s == 'true' else d[s][mt][t][p][ds][e]
                              for s in sources]
                    extension_value = extension_action(*inputs)

                    d[extension_name].setdefault(mt, {}).setdefault(t, {}).setdefault(p, {}).setdefault(ds, {})[e] = extension_value
                except KeyError:
                    pass
            all_data.append(d)
        return tuple(all_data)

    def get_event_timestamps(self) -> list[list[str]]:
        # Each line: onset, threshold, peak, end (same reader as SetUp)
        return read_event_timestamps(str(Path("data") / "event_timestamps.txt"))

    def get_true_protons(self)-> dict[str, dict[str, dict[str, np.ndarray]]]:
        files = sorted(Path("data").glob("data_*.csv"), key=lambda f: int(f.stem.split('_')[1]))
        frames = {f"dataset_{f.stem.split('_')[1]}": pd.read_csv(f, usecols=["time", "proton"]) for f in files}
        events = self.get_event_timestamps()
        self.event_onsets = {f"e{i + 1}": ev[0] for i, ev in enumerate(events)}

        true_protons, self.event_slices = {}, {}
        for t in self.times:
            h = int(t[2:])
            true_protons[t], self.event_slices[t] = {}, {}
            for ds, df in frames.items():
                # same split and same event rule as the models (lib/utils/events.py)
                n_test = n_test_samples(len(df), h, self.train_split)
                test_times = df["time"].to_numpy()[-n_test:]
                test_protons = df["proton"].to_numpy()[-n_test:]

                true_protons[t][ds], self.event_slices[t][ds] = {}, {}
                for i, (onset_row, _threshold_row, peak_row) in find_test_events(test_times, events).items():
                    e = f"e{i + 1}"
                    rows = slice(onset_row, peak_row + 1)
                    self.event_slices[t][ds][e] = rows
                    true_protons[t][ds][e] = test_protons[rows]
        return true_protons
    
    def get_prediction_mean(self, raw:np.array)->np.array:
        return raw.mean(axis=0)

    def get_prediction_ssx(self, raw:np.array, mean:np.array)->np.array:
        return ((raw - mean) ** 2).sum(axis=0)

    def get_prediction_b1(self, raw:np.array, mean:np.array, ssx:np.array, true:np.array)->np.array:
        return ((raw - mean) * true).sum(axis=0) / ssx # name b1

    def get_prediction_b0(self, mean:np.array, b1:np.array, true:np.array)->np.array:
        return true.mean(axis = 0) - b1 * mean #name b0

    def get_prediction_sse(self, raw:np.array, b0: np.array, b1:np.array, true:np.array)-> np.array:
        return (true**2).sum(axis = 0) - b0 * true.sum(axis = 0) - b1 * (raw * true).sum(axis = 0) #name sse

    def get_prediction_ssr(self, raw:np.array, true:np.array)-> np.array:
        # residual sum of squares of the raw predictions (not of the fitted line)
        return ((true - raw)**2).sum(axis = 0) #name ssr

    def get_prediction_sst(self, true:np.array)->np.array:
        return ((true - true.mean(axis = 0))**2).sum(axis = 0) #name sst

    def get_prediction_r2(self, ssr:np.array, sst:np.array)-> np.array:
        return 1 - (ssr/sst) #name r2

    def get_prediction_sample_variance(self, raw:np.array, sse:np.array)-> np.array:
        return sse/ (raw.shape[0] - 2) #name s2

    def get_prediction_b1_std_err(self, s2:np.array, sxx: np.array)-> np.array:
        return np.sqrt(s2/sxx) #name b1_std_err

    def get_prediction_b0_std_err(self, raw:np.array, mean:np.array, ssx:np.array, s2:np.array)-> np.array:
        return np.sqrt(s2 * (1 / raw.shape[0] + mean**2 / ssx)) #name b0_std_err

    def get_prediction_t_critical_values(self, raw:np.array)-> np.array:
        return t.ppf((1 - self.significance_level / 2), raw.shape[0] - 2) #name t_crit

    def get_prediction_confidence_intervals(self, b1:np.array, b1_std_err:np.array, t_crit:np.array) ->np.array:
        l_bound = b1 - t_crit * b1_std_err
        u_bound = b1 + t_crit * b1_std_err
        return (l_bound, u_bound) # name ci
        
    def get_prediction_predictions_intervals(self, raw:np.array, mean:np.array, ssx:np.array, s2:np.array, t_crit:np.array, b0:np.array, b1:np.array) ->np.array:
        n = raw.shape[0]

        true_est = b0+b1*raw
        l_bound = true_est - t_crit * np.sqrt(s2 * (1 + 1/n + (raw- mean)**2 / ssx))
        u_bound = true_est + t_crit * np.sqrt(s2 * (1 + 1/n + (raw- mean)**2 / ssx))
        return (l_bound, u_bound) # name pi

    def save_true_vs_pred_stats(self, pred_data: tuple[dict]) -> tuple[pd.DataFrame]:
        # One row per (model_type, phases, t, dataset, run) with every regression value, saved to
        # results/true_vs_pred/{baseline|champion}_true_vs_pred_stats.csv, plus the bootstrap means
        # per (model_type, phases, t) in {baseline|champion}_true_vs_pred_mean_stats.csv.
        # PI: its lines run parallel to the fit, so it's stored as the two intercepts b0 -/+ t*s
        # (pi_b0_lower/upper); pi_within is the share of points inside the exact PI.
        scalars = ['mean', 'ssx', 'b1', 'b1_std_err', 'b0', 'b0_std_err', 'sse', 's2', 'ssr', 'sst', 'r2', 'r2_event_mean']
        tables = []
        for d in pred_data:
            rows, event_rows = [], []
            for (mt, t, p, ds) in sorted(self.prediction_datakeys):
                try:
                    raw = d['data'][mt][t][p][ds]
                    v = {name: d[name][mt][t][p][ds] for name in scalars}
                    t_crit = d['t_crit'][mt][t][p][ds]
                    ci_b1, ci_b0 = d['ci'][mt][t][p][ds], d['ci_b0'][mt][t][p][ds]
                except KeyError:
                    continue

                true = self.true_protons[t][int(ds.split('_')[1])][:, None]
                pi_lo, pi_hi = self.get_prediction_predictions_intervals(
                    raw, v['mean'], v['ssx'], v['s2'], t_crit, v['b0'], v['b1'])
                pi_within = ((true >= pi_lo) & (true <= pi_hi)).mean(axis=0)
                pi_within = np.where(np.isnan(v['s2']), np.nan, pi_within)   # NaN fit -> NaN, not 0% inside
                pi_half = t_crit * np.sqrt(v['s2'])

                # one row per (run, event) for the per-event csv
                k = int(ds.split('_')[1])
                event_r2 = d['event_r2'][mt][t][p][ds]
                for i, e in enumerate(np.unique(self.event_ids[t][k])):
                    n_e = int((self.event_ids[t][k] == e).sum())
                    for run in range(raw.shape[1]):
                        event_rows.append({'model_type': mt, 'phases': p, 't': t, 'dataset': ds, 'run': run,
                                           'event': int(e), 'onset': self.event_onsets[e], 'n': n_e,
                                           'r2': event_r2[i][run]})

                for run in range(raw.shape[1]):
                    row = {'model_type': mt, 'phases': p, 't': t, 'dataset': ds, 'run': run, 'n': raw.shape[0]}
                    # broadcast so one-per-key values (sst has shape (1,)) work like one-per-run values
                    row.update({name: np.broadcast_to(v[name], (raw.shape[1],))[run] for name in scalars})
                    row.update({
                        't_crit': t_crit,
                        'ci_b1_lower': ci_b1[0][run], 'ci_b1_upper': ci_b1[1][run],
                        'ci_b0_lower': ci_b0[0][run], 'ci_b0_upper': ci_b0[1][run],
                        'pi_b0_lower': v['b0'][run] - pi_half[run], 'pi_b0_upper': v['b0'][run] + pi_half[run],
                        'pi_within': pi_within[run],
                    })
                    rows.append(row)
            if not rows:
                continue

            df = pd.DataFrame(rows)
            # more precision than the default %.4f: the standard errors are ~1e-4
            self.save_csv(df, 'true_vs_pred_stats', folder='true_vs_pred', float_format='%.8g')
            mean_df = df.drop(columns=['dataset', 'run']).groupby(['model_type', 'phases', 't'], as_index=False).mean()
            self.save_csv(mean_df, 'true_vs_pred_mean_stats', folder='true_vs_pred', float_format='%.8g')
            # per-event R^2 for every (model, phases, t, dataset, run, event)
            self.save_csv(pd.DataFrame(event_rows), 'true_vs_pred_event_stats', folder='true_vs_pred', float_format='%.8g')
            tables.append(df)
        return tuple(tables)

    def save_csvs(self, tables: tuple[pd.DataFrame], name: str) -> None:
        '''
        arg1 tables: (baseline, champion) tables
        arg2 name: table name
        return: None; writes each table with save_csv
        source: none (utility)
        '''
        for table in tables:
            self.save_csv(table, name)

    def grouped_metrics(self, data: pd.DataFrame, keys: list[str]) -> pd.api.typing.DataFrameGroupBy:
        '''
        arg1 data: table with key and metric columns
        arg2 keys: columns to group by
        return: the metric columns of data grouped by keys
        source: none (utility)
        '''
        return data.groupby(keys)[self.desired_results_metrics]

    def get_mean_estimates(self, data: tuple[pd.DataFrame]) -> tuple[pd.DataFrame]:
        '''
        arg1 data: (baseline, champion) run tables
        return: (baseline, champion) bootstrap estimates: the mean of the runs per estimate key
        source: Devore (2012), p. 28, sample mean
        '''
        mean_estimates = tuple(self.grouped_metrics(d, self.estimate_keys).mean().reset_index() for d in data)
        self.save_csvs(mean_estimates, 'mean_estimates')
        return mean_estimates
    
    def get_median(self, data: tuple[pd.DataFrame]) -> tuple[pd.DataFrame]:

        median = tuple(self.grouped_metrics(d, self.estimate_keys).median().reset_index() for d in data)
        self.save_csvs(median, 'median')
        return median

    def get_mean_bootstrap_estimates(self, estimate_data: tuple[pd.DataFrame], save: bool = True) -> tuple[pd.DataFrame]:
        '''
        arg1 estimate_data: (baseline, champion) bootstrap estimates
        arg2 save: write mean_bootstrap_estimates.csv
        return: (baseline, champion) mean of the bootstrap estimates per bootstrap key
        source: Devore (2012), p. 252, mean of the bootstrap estimates
        '''
        means = tuple(self.grouped_metrics(ed, self.bootstrap_keys).mean().reset_index() for ed in estimate_data)
        if save:
            self.save_csvs(means, 'mean_bootstrap_estimates')
        return means

    def deviations_from_group_centre(self, estimates: pd.DataFrame, centres: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 estimates: bootstrap estimates
        arg2 centres: one centre (mean or median) per bootstrap key
        return: estimate keys, then every metric minus its group's centre
        source: none (utility)
        '''
        centre = estimates[self.bootstrap_keys].merge(centres, on=self.bootstrap_keys, how='left')
        deviations = estimates[self.estimate_keys].copy()
        deviations[self.desired_results_metrics] = (estimates[self.desired_results_metrics].to_numpy()
                                                    - centre[self.desired_results_metrics].to_numpy())
        return deviations

    def get_bootstrap_mean_diffs(self, estimate_data: tuple[pd.DataFrame], mean_data: tuple[pd.DataFrame],
                                 save: bool = True) -> tuple[pd.DataFrame]:
        '''
        arg1 estimate_data: (baseline, champion) bootstrap estimates
        arg2 mean_data: (baseline, champion) mean of the bootstrap estimates per bootstrap key
        arg3 save: write bootstrap_mean_diffs.csv
        return: (baseline, champion) theta_i - mean(theta) for every estimate
        source: Devore (2012), p. 252, deviations in the bootstrap standard error
        '''
        diffs = tuple(self.deviations_from_group_centre(ed, md) for ed, md in zip(estimate_data, mean_data))
        if save:
            self.save_csvs(diffs, 'bootstrap_mean_diffs')
        return diffs

    def sum_of_squares_per_group(self, deviations: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 deviations: estimate keys and metric deviations
        return: sum of squared deviations per bootstrap key (NaN skipped)
        source: none (utility)
        '''
        squares = deviations[self.bootstrap_keys].join(deviations[self.desired_results_metrics] ** 2)
        return self.grouped_metrics(squares, self.bootstrap_keys).sum()

    def standard_error_table(self, deviations: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 deviations: theta_i - mean(theta) for every estimate
        return: sqrt(sum(deviation^2) / (B - 1)) per bootstrap key, B = non-missing estimates; NaN when B < 2
        source: Devore (2012), p. 252, bootstrap estimate of the standard error
        '''
        n_valid = self.grouped_metrics(deviations, self.bootstrap_keys).count()
        return np.sqrt(self.sum_of_squares_per_group(deviations) / (n_valid - 1)).where(n_valid >= 2).reset_index()

    def standard_bias_table(self, deviations: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 deviations: theta_i - mean(theta) for every estimate
        return: sqrt(sum(deviation^2) / n) per bootstrap key, n = rows in the group including NaN rows
        source: Devore (2012), p. 252, the bootstrap-literature form with B in place of B - 1; here B counts NaN rows too
        '''
        n_rows = deviations.groupby(self.bootstrap_keys).size()
        return np.sqrt(self.sum_of_squares_per_group(deviations).div(n_rows, axis=0)).reset_index()

    def get_bootstrap_standard_error(self, mean_diff_data: tuple[pd.DataFrame], save: bool = True) -> tuple[pd.DataFrame]:
        '''
        arg1 mean_diff_data: (baseline, champion) theta_i - mean(theta)
        arg2 save: write bootstrap_standard_errors.csv
        return: (baseline, champion) bootstrap standard error per bootstrap key
        source: Devore (2012), p. 252
        '''
        std_errors = tuple(self.standard_error_table(mdd) for mdd in mean_diff_data)
        if save:
            self.save_csvs(std_errors, 'bootstrap_standard_errors')
        return std_errors

    def get_bootstrap_standard_bias(self, mean_diff_data: tuple[pd.DataFrame]) -> None:
        '''
        arg1 mean_diff_data: (baseline, champion) theta_i - mean(theta)
        return: None; writes bootstrap_standard_bias.csv
        source: Devore (2012), p. 252
        '''
        self.save_csvs(tuple(self.standard_bias_table(mdd) for mdd in mean_diff_data), 'bootstrap_standard_bias')

    def confidence_interval_table(self, estimates: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 estimates: bootstrap estimates
        return: one (lower, upper) tuple per bootstrap key and metric: mean -/+ t_{alpha/2, n} sqrt(var / n), var with divisor n
        source: Devore (2012), p. 287, one-sample t CI, but with df = n and a divisor-n variance instead of Devore's n - 1
        '''
        grouped = self.grouped_metrics(estimates, self.bootstrap_keys)
        n_rows = grouped.size()
        half = np.sqrt(grouped.var(ddof=0).div(n_rows, axis=0)).mul(
            t.ppf(1 - self.significance_level / 2, n_rows), axis=0)
        lower, upper = grouped.mean() - half, grouped.mean() + half
        return pd.DataFrame({m: list(zip(lower[m].astype(float), upper[m].astype(float)))
                             for m in self.desired_results_metrics}, index=lower.index).reset_index()

    def get_bootstrap_confidence_intervals(self, mean_bootstrap_estimates: tuple[pd.DataFrame]) -> None:
        '''
        arg1 mean_bootstrap_estimates: (baseline, champion) bootstrap estimates
        return: None; writes bootstrap_ci.csv
        source: Devore (2012), p. 287 (see confidence_interval_table)
        '''
        self.save_csvs(tuple(self.confidence_interval_table(mbe) for mbe in mean_bootstrap_estimates), 'bootstrap_ci')

    def get_median_bootstrap_estimates(self, estimate_data: tuple[pd.DataFrame]) -> tuple[pd.DataFrame]:
        '''
        arg1 estimate_data: (baseline, champion) bootstrap estimates
        return: (baseline, champion) median of the bootstrap estimates per bootstrap key
        source: Devore (2012), p. 30, sample median
        '''
        medians = tuple(self.grouped_metrics(ed, self.bootstrap_keys).median().reset_index() for ed in estimate_data)
        self.save_csvs(medians, 'median_bootstrap_estimates')
        return medians

    def get_bootstrap_median_diffs(self, estimate_data: tuple[pd.DataFrame],
                                   median_data: tuple[pd.DataFrame]) -> tuple[pd.DataFrame]:
        '''
        arg1 estimate_data: (baseline, champion) bootstrap estimates
        arg2 median_data: (baseline, champion) median of the bootstrap estimates per bootstrap key
        return: (baseline, champion) theta_i - median(theta) for every estimate
        source: UNVERIFIED — course lecture notes p. 195 (Levene's test, steps 1-2)
        '''
        diffs = tuple(self.deviations_from_group_centre(ed, md) for ed, md in zip(estimate_data, median_data))
        self.save_csvs(diffs, 'bootstrap_median_diffs')
        return diffs

    def champion_baseline_pairs(self, baseline_table: pd.DataFrame, champion_table: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 baseline_table: one summary row per baseline group
        arg2 champion_table: one summary row per champion group
        return: one row per (champion, baseline) with the same phases and t; champion columns end _c, baseline _b
        source: none (utility)
        '''
        match_keys = [key for key in self.bootstrap_keys if key != 'model_type']
        baselines = baseline_table.rename(columns={'model_type': 'baseline'})
        return champion_table.merge(baselines, on=match_keys, suffixes=('_c', '_b'))

    def tested_pairs(self, baseline_table: pd.DataFrame, champion_table: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 baseline_table: one summary row per baseline group
        arg2 champion_table: one summary row per champion group
        return: the pairs the hypothesis tests compare: every other model (champions and the other baselines)
                against persistence (baseline_h0) only; columns as champion_baseline_pairs
        source: none (utility)
        '''
        challengers = pd.concat([champion_table, baseline_table[baseline_table['model_type'] != self.baseline_h0]])
        pairs = self.champion_baseline_pairs(baseline_table, challengers)
        return pairs[pairs['baseline'] == self.baseline_h0]

    def bonferroni_significance_level(self, n_tests: int) -> float:
        '''
        arg1 n_tests: number of hypothesis tests in the family (Welch, Levene, paired t: the 6 RQ1 metrics of one model
                      in one panel; Diebold-Mariano: the models tested against persistence in one panel)
        return: alpha / n_tests, the per-test level that keeps the family-wise error rate at most alpha
        source: Weisstein, "Bonferroni Correction", MathWorld, https://mathworld.wolfram.com/BonferroniCorrection.html
        '''
        return self.significance_level / n_tests

    def mark_rejections(self, test_table: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 test_table: Welch or Levene table with a p_value column
        return: the table plus alpha_bonferroni (alpha / number of RQ1 metrics, 6) and
                reject_h0 = p_value < alpha_bonferroni
        source: Weisstein, "Bonferroni Correction", MathWorld, https://mathworld.wolfram.com/BonferroniCorrection.html
        '''
        alpha = self.bonferroni_significance_level(len(self.rq1_metrics))
        return test_table.assign(alpha_bonferroni=alpha, reject_h0=test_table['p_value'] < alpha)

    def pairs_per_metric(self, pairs: pd.DataFrame, statistics: list[str]) -> pd.DataFrame:
        '''
        arg1 pairs: output of champion_baseline_pairs, columns <metric><statistic>_<c|b>
        arg2 statistics: column suffixes to keep, e.g. ['', '_se', '_B']
        return: one row per pair and metric, columns <statistic>_c and <statistic>_b
        source: none (utility)
        '''
        id_columns = ['model_type', 'baseline'] + [key for key in self.bootstrap_keys if key != 'model_type']
        return pd.concat([pairs[id_columns].assign(metric=m, **{f'{s}_{side}': pairs[f'{m}{s}_{side}']
                                                                for s in statistics for side in 'cb'})
                          for m in self.desired_results_metrics], ignore_index=True)

    def welch_t_stat(self, baseline_mean: np.ndarray, baseline_std_error: np.ndarray, baseline_n: np.ndarray,
                     champion_mean: np.ndarray, champion_std_error: np.ndarray, champion_n: np.ndarray,
                     best_direction: np.ndarray) -> dict[str, np.ndarray]:
        '''
        arg1 baseline_mean: baseline means
        arg2 baseline_std_error: baseline bootstrap standard errors
        arg3 baseline_n: baseline number of estimates
        arg4 champion_mean: champion means
        arg5 champion_std_error: champion bootstrap standard errors
        arg6 champion_n: champion number of estimates
        arg7 best_direction: 'max', 'min' or 'zero' per row
        return: n, means, standard error of the difference, t, df and one-sided p-value per row; NaN where undefined
        source: Devore (2012), pp. 357-358, Theorem (9.2) two-sample t test with df v; v is not rounded down here
        '''
        with np.errstate(divide='ignore', invalid='ignore'):
            defined = ((baseline_n >= 2) & (champion_n >= 2) & ~np.isnan(baseline_std_error)
                       & ~np.isnan(champion_std_error))
            baseline_mean_variance = baseline_std_error ** 2 / baseline_n
            champion_mean_variance = champion_std_error ** 2 / champion_n
            std_error_of_difference = np.where(defined, np.sqrt(baseline_mean_variance + champion_mean_variance), np.nan)
            testable = defined & (std_error_of_difference != 0)
            degrees_of_freedom = np.where(testable, (baseline_mean_variance + champion_mean_variance) ** 2 / (
                baseline_mean_variance ** 2 / (baseline_n - 1) + champion_mean_variance ** 2 / (champion_n - 1)), np.nan)
            sign = np.where(best_direction == 'max', 1.0, -1.0)
            t_stat = np.where(testable, sign * (champion_mean - baseline_mean) / std_error_of_difference, np.nan)
        return {'n_baseline': baseline_n, 'n_champion': champion_n, 'mean_baseline': baseline_mean,
                'mean_champion': champion_mean, 'std_error_of_difference': std_error_of_difference, 't_stat': t_stat,
                'df': degrees_of_freedom, 'p_value': t.sf(t_stat, degrees_of_freedom)}

    def welch_summary(self, estimates: pd.DataFrame, bootstrap_means: pd.DataFrame, std_errors: pd.DataFrame,
                      lag_bootstrap_means: pd.DataFrame, lag_std_errors: pd.DataFrame, lag_metrics: list[str]
                      ) -> pd.DataFrame:
        '''
        arg1 estimates: bootstrap estimates
        arg2 bootstrap_means: mean of the estimates per bootstrap key
        arg3 std_errors: bootstrap standard error per bootstrap key
        arg4 lag_bootstrap_means: the same means of |estimate|
        arg5 lag_std_errors: the same standard errors of |estimate|
        arg6 lag_metrics: metrics whose best value is 0, summarised as |lag|
        return: one row per bootstrap key: <metric> mean, <metric>_se, <metric>_B (non-missing estimates)
        source: none (utility)
        '''
        means = bootstrap_means.set_index(self.bootstrap_keys)
        means[lag_metrics] = lag_bootstrap_means.set_index(self.bootstrap_keys)[lag_metrics]
        errors = std_errors.set_index(self.bootstrap_keys)
        errors[lag_metrics] = lag_std_errors.set_index(self.bootstrap_keys)[lag_metrics]
        counts = self.grouped_metrics(estimates, self.bootstrap_keys).count()
        return means.join(errors, rsuffix='_se').join(counts, rsuffix='_B').reset_index()

    def perform_welch_test(self, mean_estimates: tuple[pd.DataFrame], mean_of_bootstrap_estimates: tuple[pd.DataFrame],
                           std_err: tuple[pd.DataFrame]) -> pd.DataFrame:
        '''
        arg1 mean_estimates: (baseline, champion) bootstrap estimates
        arg2 mean_of_bootstrap_estimates: (baseline, champion) mean of the estimates per bootstrap key
        arg3 std_err: (baseline, champion) bootstrap standard errors
        return: one-sided Welch test of every other model against persistence (baseline_h0), per phases, t and metric
                (|lag| for lags), rejected at the Bonferroni level (mark_rejections); writes welch_test_<mode>.csv
        source: Devore (2012), pp. 357-358, two-sample t test
        '''
        lag_metrics = [m for m in self.desired_results_metrics if self.metric_info[m]['best'] == 'zero']
        abs_lag_estimates = tuple(e.assign(**{m: e[m].abs() for m in lag_metrics}) for e in mean_estimates)
        abs_lag_bootstrap_means = self.get_mean_bootstrap_estimates(abs_lag_estimates, save=False)
        abs_lag_std_errors = self.get_bootstrap_standard_error(
            self.get_bootstrap_mean_diffs(abs_lag_estimates, abs_lag_bootstrap_means, save=False), save=False)
        baseline_summary, champion_summary = (
            self.welch_summary(*parts, lag_metrics) for parts in
            zip(mean_estimates, mean_of_bootstrap_estimates, std_err, abs_lag_bootstrap_means, abs_lag_std_errors))
        pairs = self.pairs_per_metric(self.tested_pairs(baseline_summary, champion_summary), ['', '_se', '_B'])
        best = pairs['metric'].map(lambda m: self.metric_info[m]['best']).to_numpy()
        result = self.welch_t_stat(pairs['_b'].to_numpy(), pairs['_se_b'].to_numpy(), pairs['_B_b'].to_numpy(),
                                   pairs['_c'].to_numpy(), pairs['_se_c'].to_numpy(), pairs['_B_c'].to_numpy(), best)
        alternatives = {'min': 'mean(champion) < mean(baseline)', 'zero': 'mean(|champion|) < mean(|baseline|)',
                        'max': 'mean(champion) > mean(baseline)'}
        welch_test = pairs[['model_type', 'baseline'] + [k for k in self.bootstrap_keys if k != 'model_type']
                           + ['metric']].assign(h_a=[alternatives[b] for b in best], **result)
        welch_test = self.mark_rejections(welch_test)
        self.save_test_csv(welch_test, 'welch_test')
        return welch_test

    def levene_sample(self, median_diffs: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 median_diffs: theta_i - median(theta) for every estimate
        return: |theta_i - median|, with the smallest one (the median itself) set to NaN in groups with an odd count
        source: UNVERIFIED — course lecture notes p. 195 (Levene's test, steps 3-4)
        '''
        metrics = self.desired_results_metrics
        absolute = median_diffs.copy()
        absolute[metrics] = absolute[metrics].abs()
        group_keys = [absolute[k] for k in self.bootstrap_keys]
        odd = (absolute[metrics].groupby(group_keys).count() % 2 == 1).to_numpy()
        smallest = absolute[metrics].fillna(np.inf).groupby(group_keys).idxmin().to_numpy()
        values = absolute[metrics].to_numpy()
        values[absolute.index.get_indexer(smallest[odd]), np.nonzero(odd)[1]] = np.nan
        absolute[metrics] = values
        return absolute

    def get_levene_samples(self, median_diff_data: tuple[pd.DataFrame]) -> tuple[pd.DataFrame]:
        '''
        arg1 median_diff_data: (baseline, champion) theta_i - median(theta)
        return: (baseline, champion) Levene samples, see levene_sample
        source: UNVERIFIED — course lecture notes p. 195 (Levene's test, steps 3-4)
        '''
        return tuple(self.levene_sample(median_diffs) for median_diffs in median_diff_data)

    def levene_pooled_t_stat(self, baseline_mean: np.ndarray, baseline_sd: np.ndarray, baseline_n: np.ndarray,
                             champion_mean: np.ndarray, champion_sd: np.ndarray, champion_n: np.ndarray
                             ) -> dict[str, np.ndarray]:
        '''
        arg1 baseline_mean: mean |theta_i - median| of the baseline
        arg2 baseline_sd: their sample standard deviation
        arg3 baseline_n: their count
        arg4 champion_mean: mean |theta_i - median| of the champion
        arg5 champion_sd: their sample standard deviation
        arg6 champion_n: their count
        return: n, means, pooled sd, t, df and p per row for HA: mean(champion) < mean(baseline); NaN where n < 2
        source: Devore (2012), pp. 360-361, pooled t procedures; Levene step 5 from course lecture notes p. 195 (UNVERIFIED)
        '''
        with np.errstate(divide='ignore', invalid='ignore'):
            defined = (baseline_n >= 2) & (champion_n >= 2)
            degrees_of_freedom = np.where(defined, baseline_n + champion_n - 2, np.nan)
            pooled_std = np.where(defined, np.sqrt(((baseline_n - 1) * baseline_sd ** 2
                                                    + (champion_n - 1) * champion_sd ** 2) / degrees_of_freedom), np.nan)
            testable = defined & (pooled_std != 0)
            t_stat = np.where(testable, (baseline_mean - champion_mean)
                              / (pooled_std * np.sqrt(1 / baseline_n + 1 / champion_n)), np.nan)
        return {'n_baseline': baseline_n, 'n_champion': champion_n,
                'mean_baseline': np.where(defined, baseline_mean, np.nan),
                'mean_champion': np.where(defined, champion_mean, np.nan), 'pooled_std': pooled_std,
                't_stat': t_stat, 'df': degrees_of_freedom, 'p_value': t.sf(t_stat, degrees_of_freedom)}

    def levene_summary(self, levene_sample: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 levene_sample: output of levene_sample
        return: one row per bootstrap key: <metric> mean, <metric>_sd, <metric>_n
        source: Devore (2012), pp. 28 and 36, sample mean and standard deviation
        '''
        grouped = self.grouped_metrics(levene_sample, self.bootstrap_keys)
        return grouped.mean().join(grouped.std(ddof=1), rsuffix='_sd').join(grouped.count(), rsuffix='_n').reset_index()

    def perform_levene_test(self, median_diff_data: tuple[pd.DataFrame]) -> pd.DataFrame:
        '''
        arg1 median_diff_data: (baseline, champion) theta_i - median(theta)
        return: one-sided Levene test, HA: var(champion) < var(baseline), of every other model against persistence
                (baseline_h0), per phases, t and metric, rejected at the Bonferroni level (mark_rejections);
                writes levene_test_<mode>.csv
        source: UNVERIFIED — course lecture notes p. 195 (Levene's test); pooled t from Devore (2012), pp. 360-361
        '''
        baseline_summary, champion_summary = (self.levene_summary(s) for s in self.get_levene_samples(median_diff_data))
        pairs = self.pairs_per_metric(self.tested_pairs(baseline_summary, champion_summary), ['', '_sd', '_n'])
        result = self.levene_pooled_t_stat(pairs['_b'].to_numpy(), pairs['_sd_b'].to_numpy(), pairs['_n_b'].to_numpy(),
                                           pairs['_c'].to_numpy(), pairs['_sd_c'].to_numpy(), pairs['_n_c'].to_numpy())
        levene_test = pairs[['model_type', 'baseline'] + [k for k in self.bootstrap_keys if k != 'model_type']
                            + ['metric']].assign(h_a='var(champion) < var(baseline)', **result)
        levene_test = self.mark_rejections(levene_test)
        self.save_test_csv(levene_test, 'levene_test')
        return levene_test

    def autocovariance(self, d_i: np.ndarray, k: int) -> np.ndarray:
        '''
        arg1 d_i: loss differential, last axis = time
        arg2 k: lag, 0 <= k < n
        return: gamma_k = (1/n) * sum_{i=k+1}^{n} (d_i - d_bar)(d_{i-k} - d_bar), per series
        source: Real Statistics, "Diebold-Mariano Test" (spreadsheet: SUMPRODUCT(...)/n),
                https://real-statistics.com/time-series-analysis/forecasting-accuracy/diebold-mariano-test/ | [[diebold-mariano-test]]
        '''
        n = d_i.shape[-1]
        centred = d_i - d_i.mean(axis=-1, keepdims=True)
        return (centred[..., k:] * centred[..., :n - k]).sum(axis=-1) / n

    def diebold_mariano(self, f_i: np.ndarray, g_i: np.ndarray, y_i: np.ndarray, h: int) -> np.ndarray:
        '''
        arg1 f_i: forecast 1 (the model), last axis = time
        arg2 g_i: forecast 2 (persistence), same shape
        arg3 y_i: observations, same shape
        arg4 h: forecast horizon in steps; lags 1 .. h-1 enter the long-run variance
        return: DM = d_bar / sqrt((gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k) / n) with d_i = (f_i - y_i)^2 - (g_i - y_i)^2;
                ~ N(0, 1) under H0: equal expected loss; DM < 0 means forecast 1 is better; NaN if the variance is <= 0
        source: Real Statistics, "Diebold-Mariano Test",
                https://real-statistics.com/time-series-analysis/forecasting-accuracy/diebold-mariano-test/ | [[diebold-mariano-test]]
        '''
        d_i = (f_i - y_i) ** 2 - (g_i - y_i) ** 2
        n = d_i.shape[-1]
        long_run_variance = self.autocovariance(d_i, 0) + 2 * sum(self.autocovariance(d_i, k) for k in range(1, h))
        with np.errstate(invalid='ignore'):
            return d_i.mean(axis=-1) / np.sqrt(np.where(long_run_variance > 0, long_run_variance, np.nan) / n)

    def diebold_mariano_at_horizon(self, files: pd.DataFrame, t: str) -> pd.DataFrame:
        '''
        arg1 files: get_files_by_model('predictions') tables of both groups, concatenated
        arg2 t: horizon
        return: one row per (model_type, phases, run) against persistence (same phases) on the original test set
                (dataset_0), event spans only (event_span_labels >= 0, joined in time order): DM and the one-sided
                p-value for H_A: the model has the smaller expected squared error, p = Phi(DM)
        source: Real Statistics, "Diebold-Mariano Test" (DM ~ N(0, 1)) | [[diebold-mariano-test]]
        '''
        in_events = self.event_span_labels(t, self.original_event_order(t)) >= 0
        observed = test_set_protons('data', 'dataset_0', t, self.train_split)[in_events]
        runs = files[(files['dataset'] == 'dataset_0') & (files['t'] == t)]
        runs = runs.assign(run=runs['model_name'].fillna('run') if 'model_name' in runs else 'run')
        reference = {p: np.loadtxt(path)[in_events] for p, path in
                     runs.loc[runs['model_type'] == self.baseline_h0, ['phases', 'path']].itertuples(index=False)}
        challengers = runs[runs['model_type'] != self.baseline_h0]
        dm = np.array([self.diebold_mariano(np.loadtxt(path)[in_events], reference[p], observed, int(t[2:]))
                       for p, path in challengers[['phases', 'path']].itertuples(index=False)])
        return challengers[['model_type', 'phases', 't', 'run']].assign(baseline=self.baseline_h0, dm=dm,
                                                                       p_value=norm.cdf(dm))

    def perform_diebold_mariano_test(self, prediction_files: tuple[pd.DataFrame]) -> pd.DataFrame:
        '''
        arg1 prediction_files: (baseline, champion) get_files_by_model('predictions') tables
        return: one row per (model_type, phases, t) against persistence: median DM and median one-sided p over the
                seeds, the number of seeds, alpha_bonferroni = significance_level / number of models tested against
                persistence (one family = all models in one phases x horizon panel), and reject_h0 = median p <
                alpha_bonferroni; writes metrics_analysis/diebold_mariano_runs.csv (every seed) and
                diebold_mariano_test.csv (the summary)
        source: Real Statistics, "Diebold-Mariano Test" | [[diebold-mariano-test]]; Demsar (2006), JMLR 7, Sec. 3.2.2,
                p. 12 (Bonferroni-Dunn: alpha / (k - 1) comparisons with a control) | [[bonferroni-correction]]
        '''
        files = pd.concat(prediction_files, ignore_index=True)
        runs = pd.concat([self.diebold_mariano_at_horizon(files, t) for t in self.times], ignore_index=True)
        summary = (runs.groupby(['model_type', 'baseline', 'phases', 't'])
                   .agg(dm=('dm', 'median'), p_value=('p_value', 'median'), n_runs=('p_value', 'size')).reset_index())
        alpha = self.bonferroni_significance_level(summary['model_type'].nunique())
        summary = summary.assign(alpha_bonferroni=alpha, reject_h0=summary['p_value'] < alpha)
        out = self.results_folder / 'metrics_analysis'
        out.mkdir(parents=True, exist_ok=True)
        runs.to_csv(out / 'diebold_mariano_runs.csv', index=False, float_format='%.6g')
        summary.to_csv(out / 'diebold_mariano_test.csv', index=False, float_format='%.6g')
        return summary

    @staticmethod
    def paired_bootstrap_test(d_b: np.ndarray, greater: np.ndarray) -> dict[str, np.ndarray]:
        '''
        arg1 d_b: (tests, B) model - persistence on each bootstrap resample, both scored on the same draws
        arg2 greater: per test, True if higher is better (H_A: d > 0), False if lower is better (H_A: d < 0)
        return: n_resamples, mean_diff, ci_low and ci_high (2.5 and 97.5 percentiles of d_b, a 95 % percentile CI),
                and the one-sided p_value = share of resamples in which the model is not better than persistence
        source: Koehn (2004), EMNLP, Sec. 6 (paired bootstrap resampling); percentile CI: UNVERIFIED — Efron &
                Tibshirani (1993), Ch. 13 | [[bootstrap-before-or-after-train-test-split]]
        '''
        valid = ~np.isnan(d_b)
        not_better = np.where(greater[:, None], d_b <= 0, d_b >= 0) & valid
        with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return {'n_resamples': valid.sum(axis=1), 'mean_diff': np.nanmean(d_b, axis=1),
                    'ci_low': np.nanpercentile(d_b, 2.5, axis=1), 'ci_high': np.nanpercentile(d_b, 97.5, axis=1),
                    'p_value': not_better.sum(axis=1) / valid.sum(axis=1)}

    def abs_lag_resample_scores(self, event_tables: tuple[pd.DataFrame], n_resamples: int,
                                seed: int) -> pd.DataFrame:
        '''
        arg1 event_tables: (baseline, champion) compile_event_bootstrap_data tables
        arg2 n_resamples: number of bootstrap samples B
        arg3 seed: the seed of compile_event_resample_data, so the events drawn are the same
        return: one row per (model_type, phases, t, run, dataset = resample_b) with each lag metric as the mean |lag|
                over the drawn events (the resample tables hold the mean signed lag, where early and late events cancel)
        source: Devore (2012), p. 28, sample mean | [[bootstrap-before-or-after-train-test-split]]
        '''
        lags = [m for m in self.rq1_metrics if self.metric_info[m]['best'] == 'zero']
        keys = ['model_type', 'phases', 't', 'run', 'dataset']
        return pd.concat([self.resample_events_at_horizon(events.assign(**{m: events[m].abs() for m in lags}),
                                                          horizon, n_resamples, seed)[keys + lags]
                          for events in event_tables for horizon in self.times], ignore_index=True)

    def seed_averaged_resample_scores(self, resample_tables: tuple[pd.DataFrame],
                                      abs_lags: pd.DataFrame) -> pd.DataFrame:
        '''
        arg1 resample_tables: (baseline, champion) compile_event_resample_data tables
        arg2 abs_lags: abs_lag_resample_scores table
        return: long table (model_type, phases, t, dataset, metric, value): every RQ1 metric of each bootstrap resample,
                averaged over seeds, lags as mean |lag|
        source: Devore (2012), p. 28, sample mean
        '''
        keys = ['model_type', 'phases', 't', 'run', 'dataset']
        lags = list(abs_lags.columns.difference(keys))
        table = pd.concat(resample_tables, ignore_index=True).drop(columns=lags).merge(abs_lags, on=keys)
        averaged = table.groupby(keys[:3] + ['dataset'])[self.rq1_metrics].mean()
        return averaged.rename_axis(columns='metric').stack().rename('value').reset_index()

    def perform_paired_bootstrap_test(self, resample_tables: tuple[pd.DataFrame], event_tables: tuple[pd.DataFrame],
                                      n_resamples: int, seed: int) -> pd.DataFrame:
        '''
        arg1 resample_tables: (baseline, champion) compile_event_resample_data tables
        arg2 event_tables: (baseline, champion) compile_event_bootstrap_data tables (for |lag|)
        arg3 n_resamples: number of bootstrap samples B used by compile_event_resample_data
        arg4 seed: its seed
        return: one-sided paired bootstrap test of every other model against persistence (baseline_h0), per phases, t
                and RQ1 metric; pairs = the B bootstrap resamples of the test set (seed-averaged, same draws for every
                model), H_A: the model is better (lower MAE and |lag|, higher PE, F1, HSS2, TSS); rejected at the
                Bonferroni level (mark_rejections); writes metrics_analysis/paired_bootstrap_test.csv
        source: Koehn (2004), EMNLP, Sec. 6 (paired bootstrap resampling) | [[bootstrap-before-or-after-train-test-split]]
        '''
        scores = self.seed_averaged_resample_scores(resample_tables,
                                                    self.abs_lag_resample_scores(event_tables, n_resamples, seed))
        pair_keys = ['phases', 't', 'dataset', 'metric']
        reference = scores[scores['model_type'] == self.baseline_h0].drop(columns='model_type')
        pairs = scores[scores['model_type'] != self.baseline_h0].merge(reference, on=pair_keys, suffixes=('', '_ref'))
        pairs['d'] = pairs['value'] - pairs['value_ref']
        d = pairs.pivot_table(index=['model_type', 'phases', 't', 'metric'], columns='dataset', values='d')
        tests = d.index.to_frame(index=False)
        best = tests['metric'].map(lambda m: self.metric_info[m]['best']).to_numpy()
        alternatives = {'min': 'd < 0 (model lower)', 'zero': 'd < 0 (model |lag| lower)', 'max': 'd > 0 (model higher)'}
        paired = tests.assign(baseline=self.baseline_h0, h_a=[alternatives[b] for b in best],
                              **self.paired_bootstrap_test(d.to_numpy(float), best == 'max'))
        paired = self.mark_rejections(paired)
        out = self.results_folder / 'metrics_analysis'
        out.mkdir(parents=True, exist_ok=True)
        paired.to_csv(out / 'paired_bootstrap_test.csv', index=False, float_format='%.6g')
        return paired


# ---------- pipeline stages (called from main.py: analyze / plot) ----------

def run_bootstrap(a: Analysis, bootstrap_data: tuple[pd.DataFrame]) -> tuple[pd.DataFrame]:
    mean_estimates = a.get_mean_estimates(bootstrap_data)
    median = a.get_median(bootstrap_data)
    mean_of_bootstrap_estimates = a.get_mean_bootstrap_estimates(mean_estimates)
    diffs = a.get_bootstrap_mean_diffs(mean_estimates, mean_of_bootstrap_estimates)

    std_err = a.get_bootstrap_standard_error(diffs)
    a.get_bootstrap_standard_bias(diffs)
    a.get_bootstrap_confidence_intervals(mean_estimates)

    median_of_bootstrap_estimates = a.get_median_bootstrap_estimates(mean_estimates)
    median_diffs = a.get_bootstrap_median_diffs(mean_estimates, median_of_bootstrap_estimates)

    if a.bootstrap_mode == 'event_avg':
        a.perform_welch_test(mean_estimates, mean_of_bootstrap_estimates, std_err)
        a.perform_levene_test(median_diffs)

    return mean_estimates


def run_results_analysis(a: Analysis, background_block_size: int) -> None:
    a.set_bootstrap_mode('events')
    event_tables = a.compile_event_bootstrap_data()
    run_bootstrap(a, event_tables)
    a.set_bootstrap_mode('event_avg')
    a.compile_bootstrap_data('results')
    resample_tables = a.compile_event_resample_data(event_tables, a.get_files_by_model('predictions'),
                                                    background_block_size, N_RESAMPLES)
    run_bootstrap(a, resample_tables)
    # Diebold-Mariano vs persistence on the original test set's event spans -> metrics_analysis/diebold_mariano_*.csv
    a.perform_diebold_mariano_test(a.get_files_by_model('predictions'))
    # Paired bootstrap test vs persistence over the B test-set resamples -> metrics_analysis/paired_bootstrap_test.csv
    a.perform_paired_bootstrap_test(resample_tables, event_tables, N_RESAMPLES, seed=0)
    # Train Time per run -> results/metrics_analysis/csv/train_time.csv
    a.get_train_times()


def contingency_counts(observed: np.ndarray, forecast: np.ndarray, threshold: float = np.log(10)) -> dict[str, int]:
    '''
    arg1 observed: true ln(proton flux) at every test step
    arg2 forecast: predicted ln(proton flux) at the same steps
    arg3 threshold: positive class is flux above this (default ln(10), the 10 pfu SEP threshold)
    return: {'TP', 'FP', 'FN', 'TN'} counts over every step
    source: Camporeale (2019), Space Weather 17(8), 1166-1207, doi:10.1029/2018SW002061, Sec. 4.4.3, Table 3 (TP/FP/FN/TN); [[forecast-skill-scores]]
    '''
    observed_yes, forecast_yes = observed > threshold, forecast > threshold
    return {'TP': int(np.sum(observed_yes & forecast_yes)), 'FP': int(np.sum(~observed_yes & forecast_yes)),
            'FN': int(np.sum(observed_yes & ~forecast_yes)), 'TN': int(np.sum(~observed_yes & ~forecast_yes))}


def test_set_protons(data_folder: str, dataset: str, t: str, train_split: float) -> np.ndarray:
    '''
    arg1 data_folder: folder of the data_<k>.csv files
    arg2 dataset: dataset name, e.g. 'dataset_3'
    arg3 t: horizon, e.g. 't+6'
    arg4 train_split: fraction used for training
    return: true ln(proton flux) of every test target, in predictions.txt order
    source: none (utility)
    '''
    protons = pd.read_csv(Path(data_folder) / f"data_{dataset.split('_')[1]}.csv", usecols=['proton'])['proton']
    return protons.to_numpy()[-n_test_samples(len(protons), int(t[2:]), train_split):]


def compute_skill_scores(a: Analysis, data_folder: str) -> pd.DataFrame:
    '''
    arg1 a: the analysis
    arg2 data_folder: folder of the data_<k>.csv files
    return: one row per run with TP/FP/FN/TN, HSS2 and TSS over its whole test set (quiet periods included),
            positive = flux above 10 pfu; writes results/metrics_analysis/csv/skill_scores.csv
    source: Camporeale (2019), Space Weather 17(8), 1166-1207, doi:10.1029/2018SW002061, Sec. 4.4.3, Table 3; [[forecast-skill-scores]]
    '''
    files = pd.concat(a.get_files_by_model('predictions'), ignore_index=True)
    files['run'] = files['model_name'].fillna('run') if 'model_name' in files else 'run'
    observed = {key: test_set_protons(data_folder, *key, a.train_split) for key in
                files[['dataset', 't']].drop_duplicates().itertuples(index=False)}
    counts = pd.DataFrame([contingency_counts(observed[(f['dataset'], f['t'])], np.loadtxt(f['path']))
                           for f in files.to_dict('records')])
    scores = files[['model_type', 'phases', 'dataset', 't', 'run']].join(counts).assign(
        HSS2=lambda s: heidke_skill_score_2(s['TP'], s['FP'], s['FN'], s['TN']),
        TSS=lambda s: true_skill_score(s['TP'], s['FP'], s['FN'], s['TN']))
    out = a.results_folder / a.metrics_folder / 'skill_scores.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out, index=False, float_format='%.4f')
    return scores




def build_prediction_database(a: Analysis) -> tuple[dict]:
    # Per-event database from every predictions.txt: bb[i][name][mt][t][p][ds][e]
    bootstrap_data_predictions = a.compile_bootstrap_data('predictions')
    bb = a.get_predictions_by_dataset(bootstrap_data_predictions)

    # mean and ssx of predictions
    bb = a.extend_prediction_database(bb, 'mean', a.get_prediction_mean, 'data')
    bb = a.extend_prediction_database(bb, 'ssx', a.get_prediction_ssx, 'data', 'mean')

    # regression of true protons on predictions
    bb = a.extend_prediction_database(bb, 'b1', a.get_prediction_b1, 'data', 'mean', 'ssx', 'true')
    bb = a.extend_prediction_database(bb, 'b0', a.get_prediction_b0, 'mean', 'b1', 'true')
    bb = a.extend_prediction_database(bb, 'sse', a.get_prediction_sse, 'data', 'b0', 'b1', 'true')
    bb = a.extend_prediction_database(bb, 's2', a.get_prediction_sample_variance, 'data', 'sse')
    bb = a.extend_prediction_database(bb, 'b1_std_err', a.get_prediction_b1_std_err, 's2', 'ssx')
    bb = a.extend_prediction_database(bb, 't_crit', a.get_prediction_t_critical_values, 'data')
    bb = a.extend_prediction_database(bb, 'ci', a.get_prediction_confidence_intervals, 'b1', 'b1_std_err', 't_crit')
    bb = a.extend_prediction_database(bb, 'b0_std_err', a.get_prediction_b0_std_err, 'data', 'mean', 'ssx', 's2')
    bb = a.extend_prediction_database(bb, 'ci_b0', a.get_prediction_confidence_intervals, 'b0', 'b0_std_err', 't_crit')

    # R^2 of the predictions themselves: 1 - sum((true - pred)^2) / sum((true - mean(true))^2)
    bb = a.extend_prediction_database(bb, 'ssr', a.get_prediction_ssr, 'data', 'true')
    bb = a.extend_prediction_database(bb, 'sst', a.get_prediction_sst, 'true')
    bb = a.extend_prediction_database(bb, 'r2', a.get_prediction_r2, 'ssr', 'sst')

    # PI is not stored: PlotStuff computes it from the bootstrap-mean parameters for what it plots.
    return bb


def prediction_database_path(a: Analysis) -> Path:
    return a.results_folder / 'true_vs_pred' / 'prediction_database.pkl'


def save_prediction_database(a: Analysis, bb: tuple[dict]) -> None:
    # Handoff from the analyze stage to the plot stage
    path = prediction_database_path(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(bb, f)


def load_prediction_database(a: Analysis) -> tuple[dict]:
    with open(prediction_database_path(a), 'rb') as f:
        return pickle.load(f)


def load_mean_estimates(a: Analysis) -> tuple[pd.DataFrame]:
    # The estimates written by get_mean_estimates for the current bootstrap mode, for the histogram plots
    folder = a.results_folder / a.metrics_folder
    return tuple(pd.read_csv(a.csv_path(group, 'mean_estimates')) for group in ('baseline', 'champion'))


# ---------- F1 per alerting approach (Torres's W / EW / EAW / AW) ----------
# Port of Torres's time_series_classification.py (legacy code, since removed), but on each dataset's own test targets (row positions
# within the test set, events found by timestamp) instead of data_0's absolute rows, so it works for every
# bootstrap dataset. An alert starts when the prediction reaches ln(10) and ends alert_window steps after the
# last prediction above it. The approaches differ in two switches:
#   extend: keep extending the alert while another prediction >= ln(10) comes within alert_window (EW, EAW)
#           instead of only while the predictions stay above ln(10) step after step (W, AW)
#   early:  the alert starts when the forecast is issued (target time - t) instead of at the target time (EAW, AW)
# TP = event whose threshold crossing falls inside an alert, FN = event with none, FP = alert that touches no event.
F1_APPROACHES = {'W': (False, False), 'EW': (True, False), 'EAW': (True, True), 'AW': (False, True)}
ALERT_WINDOWS = [1, 3, 6, 9, 12, 24, 72]   # 5-min steps: 5 min to 6 h


def alert_periods(predictions: np.ndarray, prediction_time: int, extend: bool, early: bool,
                  alert_window: int) -> np.ndarray:
    # (start, end) test positions of every alert, following _count_tp_fp_fn in the legacy code
    above = predictions >= np.log(10)
    n = len(predictions)
    above_positions = np.flatnonzero(above)
    alerts = []
    t = above_positions[0] if len(above_positions) else n
    while t < n:
        start = t - prediction_time if early else t
        if extend:
            window = above[t + 1: t + alert_window + 1]
            while window.any():
                t += len(window) - int(np.argmax(window[::-1]))   # jump to the last prediction above ln(10)
                window = above[t + 1: t + alert_window + 1]
        else:
            while t + 1 < n and above[t + 1]:
                t += 1
        alerts.append((start, t + alert_window))
        t += alert_window + (prediction_time if early else 0)
        # skip ahead to the next prediction above ln(10)
        later = np.searchsorted(above_positions, t)
        t = above_positions[later] if later < len(above_positions) else n
    return np.array(alerts, dtype=float).reshape(-1, 2)


def alert_f1(alerts: np.ndarray, events: np.ndarray) -> tuple[int, int, int, float]:
    # TP / FP / FN / F1 of the alerts against the events, each an (n, 2) array of (start, end) test positions
    # (events: threshold crossing, event end)
    if len(events) == 0:
        return 0, len(alerts), 0, 0.0
    a0, a1 = alerts[:, :1], alerts[:, 1:]
    e0, e1 = events[:, 0][None, :], events[:, 1][None, :]
    catches_start = (a0 < e0) & (e0 < a1)                     # alert covers the threshold crossing
    inside = (e0 < a0) & (a1 < e1)                            # alert entirely inside the event
    covers_end = (e0 < a0) & (a0 < e1) & (e1 < a1)            # alert overlaps the end only
    tp = int(catches_start.any(axis=0).sum())
    fn = len(events) - tp
    fp = int((~(catches_start | inside | covers_end).any(axis=1)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return tp, fp, fn, f1


def compute_f1_approaches(a: Analysis, data_folder: str, event_timestamps: list[list[str]]) -> pd.DataFrame:
    # F1 of every run's saved predictions.txt for each approach and alert window.
    # One row per (model_type, phases, dataset, t, run, approach, alert_window) -> metrics_analysis/csv/f1_approaches.csv
    rows = []
    prediction_files = sorted(a.results_folder.rglob('predictions.txt'))
    for dataset_name in sorted({parse_results_path(a.results_folder, f)['dataset'] for f in prediction_files}):
        data = pd.read_csv(Path(data_folder) / f"data_{dataset_name.split('_')[1]}.csv", usecols=['time'])
        for prediction_time in (6, 12):
            n_test = n_test_samples(len(data), prediction_time, a.train_split)
            test_times = data['time'].iloc[len(data) - n_test:].tolist()
            position = {time: i for i, time in enumerate(test_times)}
            events = np.array([(position[threshold], position.get(end, n_test - 1))
                               for _, threshold, _, end in event_timestamps if threshold in position], dtype=float)
            events = events.reshape(-1, 2)
            for f in prediction_files:
                info = parse_results_path(a.results_folder, f)
                if info['dataset'] != dataset_name or info['t'] != f't+{prediction_time}':
                    continue
                predictions = np.loadtxt(f)
                if len(predictions) != n_test:
                    print(f"  SKIPPED {f}: {len(predictions)} predictions for {n_test} test targets")
                    continue
                for approach, (extend, early) in F1_APPROACHES.items():
                    for alert_window in ALERT_WINDOWS:
                        tp, fp, fn, f1 = alert_f1(alert_periods(predictions, prediction_time, extend, early,
                                                                alert_window), events)
                        rows.append(dict(model_type=info['model_type'], phases=info['phases'], dataset=dataset_name,
                                         t=info['t'], run=info.get('model_name', 'run'), approach=approach,
                                         alert_window=alert_window, TP=tp, FP=fp, FN=fn, F1=f1))
        print(f"  F1 approaches: {dataset_name} done")
    table = pd.DataFrame(rows)
    out = a.results_folder / a.metrics_folder / 'f1_approaches.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format='%.4f')
    return table


# ---------- RQ5: warning time per event (causal alert rule) ----------
# An operator never knows the crossing time, so alerts are built only from the forecasts: Torres's EAW alert
# (alert_periods with extend=True, early=True) starts at the ISSUE time of the first forecast >= 10 pfu and stays on
# while another forecast >= 10 pfu comes within RQ5_ALERT_WINDOW steps. Scored afterwards against the true crossing c:
#   hit     = an alert is on at c (inclusive, so an alert starting exactly at c counts, e.g. persistence)
#   warning = (c - alert start) x 5 min; a missed event gets warning 0
RQ5_ALERT_WINDOW = 12   # 1 h


def warning_minutes(alerts: np.ndarray, crossings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    '''
    arg1 alerts: (n_alerts, 2) array of (start, end) test positions
    arg2 crossings: (n_events,) test positions of the true threshold crossings
    return: (hit, warning in minutes): hit if an alert is on at the crossing (inclusive),
            warning = crossing - earliest such alert start, 0 if missed
    source: Research Questions.md, "Warning time = t_threshold - t_issue time of warning"
    '''
    on = (alerts[:, :1] <= crossings[None]) & (crossings[None] <= alerts[:, 1:])
    hit = on.any(axis=0)
    earliest_start = np.where(on, alerts[:, :1], np.inf).min(axis=0, initial=np.inf)
    return hit, np.where(hit, (crossings - earliest_start) * 5, 0.0)


def compute_warning_times(a: Analysis, data_folder: str, event_timestamps: list[list[str]],
                          models: list[str] | None = None, check_alignment: bool = True,
                          save: bool = True) -> pd.DataFrame:
    # One row per (model_type, phases, dataset, t, run, event) -> metrics_analysis/csv/rq5_warning_times.csv
    # check_alignment: skip predictions.txt files older than their data_<k>.csv (the bootstrap data was regenerated
    # after those runs, so their test rows no longer line up with the events).
    rows, skipped = [], 0
    prediction_files = sorted(a.results_folder.rglob('predictions.txt'))
    cache = {}
    for f in prediction_files:
        info = parse_results_path(a.results_folder, f)
        if models is not None and info['model_type'] not in models:
            continue
        h = int(info['t'].split('+')[1])
        data_path = Path(data_folder) / f"data_{info['dataset'].split('_')[1]}.csv"
        if check_alignment and f.stat().st_mtime < data_path.stat().st_mtime:
            skipped += 1
            continue
        key = (info['dataset'], h)
        if key not in cache:
            times = pd.read_csv(data_path, usecols=['time'])['time']
            n_test = n_test_samples(len(times), h, a.train_split)
            position = {time: i for i, time in enumerate(times.iloc[len(times) - n_test:])}
            cache[key] = (n_test, [(i, position[thr]) for i, (_, thr, _, _) in enumerate(event_timestamps)
                                   if thr in position])
        n_test, events = cache[key]
        predictions = np.loadtxt(f)
        if len(predictions) != n_test or not events:
            continue
        alerts = alert_periods(predictions, h, extend=True, early=True, alert_window=RQ5_ALERT_WINDOW)
        hit, warning = warning_minutes(alerts, np.array([c for _, c in events], dtype=float))
        rows += [dict(model_type=info['model_type'], phases=info['phases'], dataset=info['dataset'], t=info['t'],
                      run=info.get('model_name', 'run'), event=event + 1, hit=bool(h_), warning_min=float(w))
                 for (event, _), h_, w in zip(events, hit, warning)]
    if skipped:
        print(f"  RQ5 warning times: skipped {skipped} prediction files older than their data file (re-train them)")
    table = pd.DataFrame(rows)
    if save:
        out = a.results_folder / a.metrics_folder / 'rq5_warning_times.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
    return table


def run_plots(a: Analysis, plots: PlotStuff, bb: tuple[dict]) -> None:
    # Histograms per dataset -> results/metrics_analysis/hists/<phases>/<metric>/events_avg.png
    a.set_bootstrap_mode('event_avg')
    plots.plot_mean_estimates(load_mean_estimates(a))
    # Histograms per event + best-model counts -> results/metrics_analysis/hists/<phases>/<metric>/
    a.set_bootstrap_mode('events')
    plots.plot_event_metric_histograms(load_mean_estimates(a))
    a.set_bootstrap_mode('event_avg')
    # Train time per model -> results/metrics_analysis/hists/<phases>/training_time.png
    plots.plot_train_time(pd.read_csv(a.results_folder / a.metrics_folder / 'train_time.csv'))
    # MAE / MSE box plots and bars of the bootstrap means (+- bootstrap standard error)
    # -> results/metrics_analysis/hists/<phases>/mae_mse_boxplot.png, mae_mse_bars.png
    plots.plot_mae_mse(load_mean_estimates(a),
                       tuple(pd.read_csv(a.csv_path(group, 'mean_bootstrap_estimates')) for group in ('baseline', 'champion')),
                       tuple(pd.read_csv(a.csv_path(group, 'bootstrap_standard_errors')) for group in ('baseline', 'champion')))
    # Bootstrap distribution of every metric for sin, t+6, phases -> SWLG-Paper/figs/evaluation/.../resampled_time_series_block_bootstrapping/sin_metrics_t6_phases.png
    plots.plot_model_metric_summary('sin', 'phases', 't+6')
    # RQ1 box plots vs persistence in AGU print style -> SWLG-Paper/figs/results/rq1/rq1_box_<phases>.png
    paper_rq1 = Path(r'C:\Users\Lewis\Documents\SWLG-Paper\figs\results\rq1')
    for phases in a.phases:
        plots.plot_rq1_box(load_mean_estimates(a), phases=phases, out_dir=paper_rq1)
    # One-sided Welch / Levene p-values vs persistence, 2 x 2 (no phases / phases x horizons) -> rq1_welch.png, rq1_levene.png
    plots.plot_rq1_welch_heatmap(pd.read_csv(a.results_folder / 'metrics_analysis' / 'welch_test_event_avg.csv'),
                                 out_dir=paper_rq1)
    plots.plot_rq1_levene_heatmap(pd.read_csv(a.results_folder / 'metrics_analysis' / 'levene_test_event_avg.csv'),
                                  out_dir=paper_rq1)
    # One-sided Diebold-Mariano p-values vs persistence -> rq1_diebold_mariano.png
    plots.plot_rq1_dm_heatmap(pd.read_csv(a.results_folder / 'metrics_analysis' / 'diebold_mariano_test.csv'),
                              out_dir=paper_rq1)
    # One-sided paired bootstrap p-values vs persistence, 2 x 2 (no phases / phases x horizons) -> rq1_paired_bootstrap.png
    plots.plot_rq1_paired_bootstrap_heatmap(
        pd.read_csv(a.results_folder / 'metrics_analysis' / 'paired_bootstrap_test.csv'), out_dir=paper_rq1)
    # PNG copies inside the repo so the Research Questions.md preview can show them (VS Code only loads images
    # from inside the workspace) -> results/metrics_analysis/rq1/
    repo_rq1 = a.results_folder / 'metrics_analysis' / 'rq1'
    repo_rq1.mkdir(parents=True, exist_ok=True)
    for png in paper_rq1.glob('rq1_*.png'):
        shutil.copy2(png, repo_rq1 / png.name)
    # RQ5: share of events warned >= R ahead vs assumed response time R
    # -> metrics_analysis/csv/rq5_warning_times.csv, SWLG-Paper/figs/results/rq5/rq5_warning_<phases>.png,
    #    PNG copy in results/metrics_analysis/rq5/
    warning_times = compute_warning_times(a, 'data', read_event_timestamps(str(Path('data') / 'event_timestamps.txt')))
    paper_rq5 = Path(r'C:\Users\Lewis\Documents\SWLG-Paper\figs\results\rq5')
    repo_rq5 = a.results_folder / 'metrics_analysis' / 'rq5'
    repo_rq5.mkdir(parents=True, exist_ok=True)
    for phases in a.phases:
        if (warning_times['phases'] == phases).any():
            plots.plot_rq5_warning(warning_times, phases=phases, out_dir=paper_rq5)
    for png in paper_rq5.glob('rq5_*.png'):
        shutil.copy2(png, repo_rq5 / png.name)
    # Per-event true vs pred + best-model counts -> results/true_vs_pred/
    plots.plot_true_vs_pred_events(bb)




if __name__ == "__main__":
    # Running this file directly does analyze + plot (same as: python main.py analyze, then python main.py plot --show)
    a = Analysis()

    run_results_analysis(a, int(SetUp().get_bootstrap_block_size().max()))
    bb = build_prediction_database(a)
    save_prediction_database(a, bb)
    run_plots(a, PlotStuff(a, show=True), bb)

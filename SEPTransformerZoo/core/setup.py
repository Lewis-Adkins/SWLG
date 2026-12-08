from pathlib import Path
import yaml
import pandas as pd
import sys
import numpy as np

from colorama import Fore, Style


import inspect
from models.linear_regression import LinearRegression
from models.rope import RoPE
from models.sin import Sin
from models.zero import Zero
from models.nope import Nope

from models.persistence import Persistence
from models.posner import Posner
from models.nn import NN
from models.rnn import RNN
from models.champion_model import ChampionModel
from lib.utils.events import read_event_timestamps
from torch import nn

# AutoGluon champions (models/autogluon.py). Only importable under Python 3.12 (.venv), so they are
# imported inside get_model instead of above; main.py starts that interpreter for them.
AUTOGLUON_MODELS = ("chronos2",) # ("tft", "chronos2")


def slice_event_segments(event_indices: np.ndarray, pad: int) -> tuple[np.ndarray, np.ndarray]:
    '''
    arg1 event_indices: (n_events, 4) onset, threshold, peak, end rows in data_0
    arg2 pad: rows kept before each onset
    return: segment starts and exclusive stops (end + 1, so the end row stays with its event), never overlapping the previous event
    source: none (utility)
    '''
    stops = event_indices[:, 3] + 1
    starts = np.maximum(event_indices[:, 0] - pad, np.r_[0, stops[:-1]])
    return starts, stops


def train_test_cut_row(n_rows: int, train_split: float) -> int:
    '''
    arg1 n_rows: rows in data_0
    arg2 train_split: fraction of the series used for training
    return: first row of the test part; rows before it are the training part, kept as is; only the test part is bootstrapped
    source: none (utility) | [[bootstrap-before-or-after-train-test-split]]
    '''
    return int(train_split * n_rows)


def test_event_segments(starts: np.ndarray, stops: np.ndarray, cut: int) -> tuple[np.ndarray, np.ndarray]:
    '''
    arg1 starts: event segment starts in data_0
    arg2 stops: event segment stops (exclusive) in data_0
    arg3 cut: first test row
    return: starts and stops of the segments inside the test part, counted from the cut; raises if a segment straddles the cut
    source: none (utility)
    '''
    if np.any((starts < cut) & (stops > cut)):
        raise ValueError(f"an SEP event segment straddles the train/test cut at row {cut}")
    inside = starts >= cut
    return starts[inside] - cut, stops[inside] - cut


def make_repeated_timestamps_unique(times: np.ndarray) -> np.ndarray:
    '''
    arg1 times: ISO timestamps 'YYYY-MM-DDTHH:MM:SS.mmm' of a resampled series; background blocks drawn with
                replacement repeat some of them
    return: the same timestamps with the j-th repeat (j >= 1) of a value given a microsecond suffix ('.496' -> '.496001'),
            so every row has a unique key for the timestamp-keyed scoring; first occurrences, and so every SEP event
            row (never repeated), keep their original timestamp
    source: none (utility)
    '''
    repeat = pd.Series(times).groupby(times).cumcount().to_numpy()
    suffix = np.char.zfill(repeat.astype(str), 3)
    return np.where(repeat > 0, np.char.add(times.astype(str), suffix), times)


def split_events_and_background(data: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    '''
    arg1 data: (n, n_columns) rows of data_0
    arg2 starts: event segment starts
    arg3 stops: event segment stops (exclusive)
    return: whole event segments, and the remaining background rows in original order
    source: none (utility)
    '''
    in_event = np.zeros(len(data), dtype=bool)
    for start, stop in zip(starts, stops):
        in_event[start:stop] = True
    return [data[start:stop] for start, stop in zip(starts, stops)], data[~in_event]


def block_lengths(n_bg: int, block_size: int) -> np.ndarray:
    '''
    arg1 n_bg: number of background rows
    arg2 block_size: block length l
    return: ceil(n_bg / l) block lengths, the last trimmed so they sum to n_bg
    source: none (utility)
    '''
    n_blocks = int(np.ceil(n_bg / block_size))
    return np.r_[np.full(n_blocks - 1, block_size), n_bg - block_size * (n_blocks - 1)]


def kernel_matching_bandwidth(z: np.ndarray, n_candidates: int, c: float) -> np.ndarray:
    '''
    arg1 z: (n_bg, n_channels) matching variables over the whole background
    arg2 n_candidates: number of candidate blocks b
    arg3 c: bandwidth constant (the paper used 1/2, 1 or 2)
    return: (n_channels,) h = c * b^(-1/5) * sigma_hat per channel
    source: Carlstein, Do, Hall, Hesterberg & Kunsch (1998), Bernoulli 4(3), Sec. 4, p. 312 | [[block-bootstrap-cbb-vs-mbb]]
    '''
    return c * n_candidates ** (-1 / 5) * z.std(axis=0, ddof=1)


def standardized_channels(rows: np.ndarray, cols: list[int], mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    '''
    arg1 rows: (n, n_columns) data rows
    arg2 cols: columns of the ln flux channels (proton, electron, electron_high)
    arg3 mean: background mean of each channel
    arg4 sd: background standard deviation of each channel
    return: (n, n_channels) channels standardized with the background mean and sd
    source: none (utility)
    '''
    return (rows[:, cols].astype(float) - mean) / sd


def background_stretch_ids(original_index: np.ndarray) -> np.ndarray:
    '''
    arg1 original_index: data_0 row number of every background row
    return: (n_bg,) id of the uninterrupted stretch each row belongs to; ids change where an event was cut out
    source: none (utility)
    '''
    return np.r_[0, np.cumsum(np.diff(original_index) != 1)]


def valid_block_starts(stretch: np.ndarray, length: int, needs_successor: bool) -> np.ndarray:
    '''
    arg1 stretch: stretch id of every background row
    arg2 length: block length
    arg3 needs_successor: also require the row after the block (used to match into a following event)
    return: block starts s whose predecessor s-1, the block itself (and its successor) lie inside one stretch, so no block crosses a removed event
    source: none (utility)
    '''
    tail = length + int(needs_successor)
    s = np.arange(1, len(stretch) - tail + 1)
    return s[stretch[s - 1] == stretch[s + tail - 1]]


def draw_matched_block_start(z: np.ndarray, starts: np.ndarray, length: int, previous_end: np.ndarray | None,
                             next_start: np.ndarray | None, h: np.ndarray, rng: np.random.Generator) -> int:
    '''
    arg1 z: (n_bg, n_channels) standardized channels over the whole background
    arg2 starts: valid candidate block starts
    arg3 length: block length
    arg4 previous_end: (n_channels,) last row of the previous piece, or None for the first piece
    arg5 next_start: (n_channels,) first row of a following event, or None if no event follows
    arg6 h: (n_channels,) kernel bandwidths
    arg7 rng: seeded generator
    return: next block start, drawn with probability proportional to the product over channels of K((previous_end - z[s-1]) / h) * K((next_start - z[s+length]) / h), K the normal kernel
    source: Carlstein, Do, Hall, Hesterberg & Kunsch (1998), Bernoulli 4(3), Eq. 2.1, p. 307 (product kernels, p. 308) | [[block-bootstrap-cbb-vs-mbb]]
    '''
    q = np.zeros(len(starts))
    if previous_end is not None:
        q += (((previous_end - z[starts - 1]) / h) ** 2).sum(axis=1)
    if next_start is not None:
        q += (((next_start - z[starts + length]) / h) ** 2).sum(axis=1)
    weights = np.exp(-0.5 * (q - q.min()))
    return int(rng.choice(starts, p=weights / weights.sum()))


def order_blocks_and_events(n_blocks: int, n_events: int, rng: np.random.Generator) -> np.ndarray:
    '''
    arg1 n_blocks: number of background blocks
    arg2 n_events: number of events
    arg3 rng: seeded generator
    return: piece order; values >= 0 are block numbers, value -1-j is event j; every event sits in its own gap between blocks, so no two events touch,
            and never before the first block, so the series (the test part) opens with background and each event's 36-row lead-in lies inside the test targets
    source: none (utility)
    '''
    gaps = np.sort(rng.choice(np.arange(1, n_blocks + 1), n_events, replace=False))
    return np.insert(rng.permutation(n_blocks), gaps, -1 - rng.permutation(n_events))


def draw_matched_bootstrap(background: np.ndarray, events: list[np.ndarray], channel_cols: list[int], index_col: int,
                           block_size: int, rng: np.random.Generator, c: float = 0.25) -> np.ndarray:
    '''
    arg1 background: (n_bg, n_columns) event-free rows
    arg2 events: whole event segments, each used once
    arg3 channel_cols: columns of the ln flux channels used for matching
    arg4 index_col: column holding the data_0 row number
    arg5 block_size: block length l
    arg6 rng: seeded generator
    arg7 c: bandwidth constant; 0.25 (not 1) because it halved the share of visible jumps at joins (scratchpad tests,
            2026-12-07) | [[block-bootstrap-cbb-vs-mbb]]
    return: one bootstrap series: kernel-matched background blocks that never cross a removed event, with every event
            inserted once and never next to another event; a block followed by an event is matched to that event's first
            row only (a gap anchored at both ends cannot match both joins, so the unmatched join is left in quiet
            background, not right before the event's lead-in); every other block is matched to the previous piece's end
    source: Carlstein, Do, Hall, Hesterberg & Kunsch (1998), Bernoulli 4(3), Sec. 2, pp. 307-308; Kunsch (1989), Ann. Statist. 17(3), p. 1218 | [[block-bootstrap-cbb-vs-mbb]]
    '''
    channels = background[:, channel_cols].astype(float)
    mean, sd = channels.mean(axis=0), channels.std(axis=0, ddof=1)
    z = standardized_channels(background, channel_cols, mean, sd)
    event_starts = [standardized_channels(e[:1], channel_cols, mean, sd)[0] for e in events]
    stretch = background_stretch_ids(background[:, index_col].astype(int))
    lengths = block_lengths(len(z), block_size)
    starts = {(length, succ): valid_block_starts(stretch, length, succ) for length in set(lengths) for succ in (False, True)}
    h = kernel_matching_bandwidth(z, len(starts[(block_size, False)]), c)
    order = order_blocks_and_events(len(lengths), len(events), rng)
    pieces, previous_end = [], None
    for k, unit in enumerate(order):
        if unit < 0:
            piece = events[-1 - unit]
        else:
            following = order[k + 1] if k + 1 < len(order) else 0
            next_start = event_starts[-1 - following] if following < 0 else None
            length = lengths[unit]
            matched_end = previous_end if next_start is None else None
            s = draw_matched_block_start(z, starts[(length, next_start is not None)], length, matched_end, next_start, h, rng)
            piece = background[s:s + length]
        pieces.append(piece)
        previous_end = standardized_channels(piece[-1:], channel_cols, mean, sd)[0]
    return np.vstack(pieces)


class SetUp:
    def __init__(self):

        self.ERROR_TEXT    = Fore.RED    + "[ERROR]"   + Style.RESET_ALL
        self.PROCESS_TEXT  = Fore.YELLOW + "[PROCESS]" + Style.RESET_ALL
        self.TRAINING_TEXT = Fore.BLUE + "[TRAINING]" + Style.RESET_ALL
        try:

            self.config        = self.get_config()
            self.model         = self.get_model()
            self.get_data()
        except FileNotFoundError as fe:
            print(f"{self.ERROR_TEXT} Input files not found, check locations of files {fe}")

    def get_config(self)-> dict:
        with open("config.yaml", "r") as f:
            try:
                print(f"{self.PROCESS_TEXT} Reading config.yaml... ")
                return yaml.safe_load(f)
                
            except yaml.YAMLError as exc:
                print(f"{self.ERROR_TEXT} Reading config.yaml failed: {exc}")

    def check_data_files(self)->None:
        data_folder_path = Path("data")

        if not data_folder_path.is_dir():
            print(f"{self.ERROR_TEXT} 'data' folder does not exist")
            sys.exit()

        data_files = [df.name for df in  data_folder_path.iterdir()]
        file_list_check = ["event_timestamps.txt", "data_0.csv", "event_indices.txt"]

        for flc in file_list_check:
            if not flc in data_files:
                print(f"{self.ERROR_TEXT} {flc} not found in data folder")
                sys.exit()
        
    def get_event_timestamps(self) -> None:
        print(f"{self.PROCESS_TEXT} Reading event timestamps...")

        self.event_timestamps = read_event_timestamps(
            self.config["admin"]["data_folder_path"] + "/event_timestamps.txt")

    def get_particle_data(self) -> None:
        print(f"{self.PROCESS_TEXT} Reading particle data...")
        self.particle_data = pd.read_csv(self.config["admin"]["data_folder_path"]+"/data_0.csv")

    def get_event_indices(self) -> None:
        print(f"{self.PROCESS_TEXT} Reading event indices...")

        with open(self.config["admin"]["data_folder_path"] + "/event_indices.txt", 'r') as f:
            lines = f.readlines()

        event_indices = [line.split() for line in lines]
        self.event_indices = event_indices

    def get_seeds(self)-> None:
        print(f"{self.PROCESS_TEXT} Getting seeds...")

        with open(self.config["admin"]["data_folder_path"]+"/seeds.txt","r") as f:
            lines = f.read().split()
        self.seeds = [int(seed) for seed in lines]

    def get_model(self)-> object:
        if self.config["model"]["type"] in AUTOGLUON_MODELS:
            from models.autogluon import MODELS   # needs autogluon, i.e. Python 3.12
            print(f"{self.PROCESS_TEXT} Getting {self.config['model']['type']} forecasting model...")
            return MODELS[self.config["model"]["type"]](config=self.config)
        for name, obj in inspect.getmembers(sys.modules[__name__]):
            if inspect.isclass(obj):

                if name.lower() == self.config["model"]["type"]:
                    print(f"{self.PROCESS_TEXT} Getting {name} forecasting model...")
                    if issubclass(obj, nn.Module):
                        return ChampionModel(config=self.config, network_cls=obj)
                    return obj(config=self.config)
                
    def get_data(self)-> None:
        self.check_data_files()
        self.get_event_indices()
        self.get_event_timestamps()
        self.get_particle_data()
        self.get_seeds()


    def get_bootstrap_seed(self, bootstrap_name: str) -> int:
        bootstrap_number = int(bootstrap_name.split("_")[1])
        if bootstrap_number > len(self.seeds):
            print(f"{self.ERROR_TEXT} {bootstrap_name} needs seed {bootstrap_number} but seeds.txt only has {len(self.seeds)}")
            sys.exit()
        return self.seeds[bootstrap_number - 1]
    
# https://www.askpython.com/python-modules/numpy/calculating-auto-covariance-numpy
    def get_test_particle_data(self) -> pd.DataFrame:
        '''
        return: the rows of data_0 from the train/test cut on
        source: none (utility) | [[bootstrap-before-or-after-train-test-split]]
        '''
        cut = train_test_cut_row(len(self.particle_data), self.config["data"]["train_split"])
        return self.particle_data.iloc[cut:]

    def get_autocovriance_of_fluxes(self, k: int) -> np.ndarray:
        # X: shape (3, N), one row per channel (proton, electron, electron_high), test rows only (the part that is bootstrapped). Returns gamma(k) per row, shape (3,)
        X = self.get_test_particle_data()[['proton', 'electron', 'electron_high']].to_numpy(dtype=np.float64).T
        N = X.shape[1]
        Xs = X.mean(axis=1, keepdims=True)                # (3, 1) mean of each row
        autoCov = ((X[:, k:] - Xs) * (X[:, :N - k] - Xs)).sum(axis=1)

        return (1 / (N - 1)) * autoCov

    def get_G_and_D_bootstrap_block(self, M: int = 100) -> tuple[np.ndarray, np.ndarray]:
        '''
        arg1 M: largest lag k summed (100 five-minute steps = 8.3 h)
        return: G = sum_{|k|<=M} |k| gamma(k) and D = (4/3) g(0)^2 with g(0) = sum_{|k|<=M} gamma(k), per channel, shape (3,)
        source: Bertail & Dudek (2024), Bernoulli 30(3); HAL preprint hal-03472199v2, Sec. 2, Prop. 2.2, p. 4 (MBB/CBB constants, from Nordman 2009) | [[block-bootstrap-cbb-vs-mbb]]
        '''
        G = np.zeros(3)
        g0 = self.get_autocovriance_of_fluxes(0)
        for k in range(1, M + 1):
            gamma_k = self.get_autocovriance_of_fluxes(k)
            G += 2 * k * gamma_k
            g0 += 2 * gamma_k
        D = (4 / 3) * g0 ** 2
        return G, D

    def get_bootstrap_block_size(self, M: int = 100) -> np.ndarray:
        '''
        arg1 M: largest lag k summed in G and D
        return: block length b = (2 G^2 N / D)^(1/3) per channel, rounded up to whole steps, shape (3,)
        source: Bertail & Dudek (2024), HAL preprint hal-03472199v2, Sec. 2, p. 4 (b_opt minimizing the MSE of the MBB/CBB variance estimator) | [[block-bootstrap-cbb-vs-mbb]]
        '''
        G, D = self.get_G_and_D_bootstrap_block(M)
        N = len(self.get_test_particle_data())
        b_opt = (2 * G ** 2 / D) ** (1 / 3) * N ** (1 / 3)
        return np.maximum(1, np.ceil(b_opt)).astype(int)




        

    def block_bootstrap_particle_data(self, path: Path, bootstrap_names: list[str]) -> None:
        '''
        arg1 path: data folder the bootstrap CSVs are written to
        arg2 bootstrap_names: dataset names to create, e.g. ['data_1', 'data_2']
        return: None; writes one CSV per name: the original training part (rows before the train/test cut) unchanged,
                followed by the test part resampled as matched-block background with every test SEP event inserted
                whole, once, in random order, so every dataset shares the same training set
        source: Carlstein, Do, Hall, Hesterberg & Kunsch (1998), Bernoulli 4(3); Kunsch (1989), Ann. Statist. 17(3), p. 1218 | [[block-bootstrap-cbb-vs-mbb]] | [[bootstrap-before-or-after-train-test-split]]
        '''
        particle_data_pd = self.particle_data.reset_index()
        cut = train_test_cut_row(len(particle_data_pd), self.config["data"]["train_split"])
        rows = particle_data_pd.to_numpy()
        event_indices = np.array(self.event_indices, dtype=int)
        starts, stops = test_event_segments(*slice_event_segments(event_indices, pad=36), cut)
        events, background = split_events_and_background(rows[cut:], starts, stops)
        print(f"{self.PROCESS_TEXT} Train/test cut at row {cut}: training part kept as is, {len(events)} test events bootstrapped")
        block_size = int(self.get_bootstrap_block_size().max())
        print(f"{self.PROCESS_TEXT} Background block size: {block_size} rows")
        header = ",".join(particle_data_pd.columns.tolist())
        channel_cols = [particle_data_pd.columns.get_loc(c) for c in ("proton", "electron", "electron_high")]
        index_col = particle_data_pd.columns.get_loc("index")
        time_col = particle_data_pd.columns.get_loc("time")

        for bn in bootstrap_names:
            rng = np.random.default_rng(self.get_bootstrap_seed(bn))
            test_part = draw_matched_bootstrap(background, events, channel_cols, index_col, block_size, rng)
            test_part[:, time_col] = make_repeated_timestamps_unique(test_part[:, time_col])
            bootstrap = np.vstack([rows[:cut], test_part])
            np.savetxt(f"{str(path)}/{bn}.csv", bootstrap, fmt='%s', header=header, comments="", delimiter=",")

    def check_boostrap_data_exists(self, recreate: bool = False)->dict:


        data_indices = self.config["training"]["n_datasets"] - 1
        data_path = Path(self.config["admin"]["data_folder_path"])

        data_files_check = ['data_'+str(i+1) for i in range(data_indices)]
        data_files_present = [] if recreate else [df.stem for df in data_path.iterdir()]

        missing_bootstraps = []

        for df in data_files_check:
            if df not in data_files_present:
                print(f"{self.PROCESS_TEXT} Creating {df}.csv bootstrap data")
                missing_bootstraps.append(df)
                

        self.block_bootstrap_particle_data(data_path, missing_bootstraps)

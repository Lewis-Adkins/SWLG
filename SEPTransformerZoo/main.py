"""
Pipeline entry point. Each stage reads what the previous one wrote to disk, so any stage can be rerun alone.

    python main.py setup                    # (re)build every bootstrap dataset (data_1.csv ...) and the results folder;
                                            # the ONLY stage that makes bootstraps, run it once before training
    python main.py train [--datasets 0-4] [--models sin,tft]
                                            # train every model (or only --models) ONCE per seed on the training
                                            # part every dataset shares, then score it on each dataset's own
                                            # (bootstrapped) test part; writes predictions.txt / results.txt per
                                            # dataset. tft / chronos2 (AutoGluon) need Python 3.12:
                                            # when run with 3.14, main.py starts config admin.python312_path for them
    python main.py analyze                  # bootstrap CSVs + per-event prediction database (after ALL training is done)
    python main.py plot [--show]            # histograms, per-event true vs pred, best-model counts
    python main.py all [--show]             # train -> analyze -> plot in one go (uses the datasets setup made)
    python main.py photos [--bootstraps 1,2]     # default: every bootstrap dataset
                                            # data plots -> photos/: flux series, every event, bootstrap datasets

run_parallel.ps1 runs setup once, then one `train --datasets <group>` window per group; run analyze and
plot after every window has finished. Each window trains its own copy of every seed, so splitting the datasets
over windows repeats training; one window with all datasets trains each seed only once.
"""
import argparse
import importlib.util
import subprocess
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from core.setup import SetUp, AUTOGLUON_MODELS, train_test_cut_row
from core.model_run import ModelRun

from core.analysis import Analysis
from core.analysis import load_prediction_database, run_plots
from core.plotstuff import PlotStuff
from core.analysis import run_results_analysis, build_prediction_database, save_prediction_database

BASELINES = ["linearregression", "posner", "persistence"]
CHAMPIONS = ["sin", "rnn", "nn", "zero", "rope", "nope"]  
AUTOGLUON = list(AUTOGLUON_MODELS)   # tft, chronos2: champions too, but trained under Python 3.12
ALL_MODELS = BASELINES + CHAMPIONS #+ AUTOGLUON


# ---------- setup ----------

def make_results_folder(setup: SetUp) -> None:
    '''
    arg1 setup: the run setup
    return: None; creates the results folder if it is missing
    source: none (utility)
    '''
    Path(setup.config["admin"]["results_folder_path"]).mkdir(parents=True, exist_ok=True)


def stage_setup(setup: SetUp) -> None:
    '''
    arg1 setup: the run setup
    return: None; rebuilds every bootstrap dataset data_1.csv ... data_{n-1}.csv and creates the results folder.
            Only the setup stage calls this, so train / analyze / plot never rewrite the datasets
    source: none (utility)
    '''
    setup.check_boostrap_data_exists(recreate=True)
    make_results_folder(setup)


# ---------- train ----------

def load_datasets(setup: SetUp, datasets: list[int]) -> dict[int, pd.DataFrame]:
    '''
    arg1 setup: the run setup
    arg2 datasets: dataset ids to load
    return: dataset id -> data_<id>.csv
    source: none (utility)
    '''
    folder = Path(setup.config["admin"]["data_folder_path"])
    missing = [f"data_{ds}.csv" for ds in datasets if not (folder / f"data_{ds}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"{missing} not in {folder}; run `py -3.14 main.py setup` first")
    return {ds: ModelRun(model=setup.model, config=setup.config).get_data(ds) for ds in datasets}


def training_parts_match(first: pd.DataFrame, other: pd.DataFrame, cut: int) -> bool:
    '''
    arg1 first: reference dataset
    arg2 other: dataset to compare
    arg3 cut: first test row
    return: True if both have the same length and the same rows before the cut in every column of first
            (numbers equal to 1e-12 relative, NaN equal to NaN: reading and rewriting a CSV can change the last bit)
    source: none (utility)
    '''
    if len(first) != len(other) or not set(first.columns) <= set(other.columns):
        return False
    a, b = first.iloc[:cut], other[first.columns].iloc[:cut]
    numeric = a.select_dtypes("number").columns
    other_cols = a.columns.difference(numeric)
    return (np.isclose(a[numeric].to_numpy(float), b[numeric].to_numpy(float), rtol=1e-12, atol=0, equal_nan=True).all()
            and (a[other_cols].to_numpy() == b[other_cols].to_numpy()).all())


def check_shared_training_part(datas: dict[int, pd.DataFrame], train_split: float) -> None:
    '''
    arg1 datas: dataset id -> DataFrame
    arg2 train_split: fraction of rows in the training part
    return: None; raises if any dataset's training part differs from the first one's (e.g. data_k files made
            by an older bootstrap that resampled the training part), since each model is trained only once
    source: none (utility) | [[bootstrap-before-or-after-train-test-split]]
    '''
    first_id, first = next(iter(datas.items()))
    cut = train_test_cut_row(len(first), train_split)
    differing = [ds for ds, d in datas.items() if not training_parts_match(first, d, cut)]
    if differing:
        raise ValueError(f"datasets {differing} do not share dataset {first_id}'s training part (rows 0-{cut - 1}); "
                         f"regenerate them with `python main.py setup` before training")


def run_model_on_datasets(setup: SetUp, model_type: str, datas: dict[int, pd.DataFrame]) -> None:
    '''
    arg1 setup: the run setup
    arg2 model_type: model to run
    arg3 datas: dataset id -> DataFrame, all with the same training part
    return: None; for each phases setting and horizon, trains the model on the shared training part and scores
            it on every dataset's test part (BaselineModel.run_on_datasets / ChampionModel.run_on_datasets)
    source: none (utility) | [[bootstrap-before-or-after-train-test-split]]
    '''
    for use_phases in (False, True):
        setup.config["model"]["type"]       = model_type
        setup.config["data"]["use_phases"] = use_phases
        forecast_model = setup.get_model()

        model_run      = ModelRun(model = forecast_model, config = setup.config)
        print(f"{setup.TRAINING_TEXT} {forecast_model.name} | test sets {list(datas)} | phases {use_phases}")

        for pt in setup.config["data"]["prediction_time"]:
            print("-"*2,f"pt {pt}:","-" * 2)
            paths = {ds: model_run.create_results_path(ds, pt) for ds in datas}
            try:
                forecast_model.run_on_datasets(datas, pt, setup.event_timestamps, paths)
            except Exception:
                print(f"{setup.ERROR_TEXT} {model_type} datasets {list(datas)} phases {use_phases} t+{pt} failed, continuing")
                traceback.print_exc()


def parse_datasets(spec: str | None, n_datasets: int) -> list[int]:
    # "0,1,2" or "3-5" runs only those datasets, so several processes can split the work
    # without ever touching the same dataset. Default: all datasets.
    if spec is None:
        return list(range(n_datasets))

    datasets = []
    for part in spec.split(","):
        if "-" in part:
            start, end = part.split("-")
            datasets.extend(range(int(start), int(end) + 1))
        else:
            datasets.append(int(part))

    out_of_range = [ds for ds in datasets if not 0 <= ds < n_datasets]
    if out_of_range:
        raise ValueError(f"--datasets {out_of_range} outside 0-{n_datasets - 1} (n_datasets in config.yaml)")
    return datasets


def parse_models(spec: str | None) -> list[str]:
    # "sin,tft" runs only those models. Default: all of them.
    if spec is None:
        return ALL_MODELS
    models = [m.strip().lower() for m in spec.split(",")]
    unknown = [m for m in models if m not in ALL_MODELS + AUTOGLUON]
    if unknown:
        raise ValueError(f"--models {unknown} unknown; choose from {ALL_MODELS + AUTOGLUON}")
    return models


def run_in_python312(setup: SetUp, models: list[str], dataset_spec: str | None) -> None:
    # AutoGluon can't be installed for Python 3.14, so train these models in a second process on the
    # 3.12 interpreter (config admin.python312_path). Its output goes to this window / log too.
    python312 = setup.config["admin"].get("python312_path")
    if not python312:
        print(f"{setup.ERROR_TEXT} {models} need Python 3.12: set admin.python312_path in config.yaml")
        return
    python312 = str((Path(__file__).parent / python312).resolve())
    cmd = [python312, "-u", "main.py", "train", "--models", ",".join(models)]
    if dataset_spec is not None:
        cmd += ["--datasets", dataset_spec]
    print(f"{setup.PROCESS_TEXT} Training {', '.join(models)} with {python312}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    if result.returncode != 0:
        print(f"{setup.ERROR_TEXT} {', '.join(models)} training exited with code {result.returncode}")


def stage_train(setup: SetUp, dataset_spec: str | None, model_spec: str | None = None) -> None:
    datasets = parse_datasets(dataset_spec, int(setup.config["training"]["n_datasets"]))
    models   = parse_models(model_spec)
    print(f"{setup.PROCESS_TEXT} Running datasets {datasets}")

    # AutoGluon models run here only if this Python has AutoGluon (the 3.12 .venv); otherwise hand them off
    has_autogluon = importlib.util.find_spec("autogluon") is not None
    elsewhere     = [m for m in models if m in AUTOGLUON and not has_autogluon]

    datas = load_datasets(setup, datasets)
    check_shared_training_part(datas, setup.config["data"]["train_split"])
    for model_types in (BASELINES, CHAMPIONS, AUTOGLUON):
        for model_type in [m for m in model_types if m in models and m not in elsewhere]:
            run_model_on_datasets(setup, model_type, datas)

    if elsewhere:
        run_in_python312(setup, elsewhere, dataset_spec)


# ---------- analyze / plot ----------

def make_analysis(setup: SetUp):

    return Analysis(results_folder=setup.config["admin"]["results_folder_path"],
                    train_split=setup.config["data"]["train_split"])


def stage_analyze(setup: SetUp) -> None:
 
    a = make_analysis(setup)
    print(f"{setup.PROCESS_TEXT} Analysing results files...")
    run_results_analysis(a, int(setup.get_bootstrap_block_size().max()))
    print(f"{setup.PROCESS_TEXT} Building per-event prediction database...")
    save_prediction_database(a, build_prediction_database(a))


def stage_plot(setup: SetUp, show: bool) -> None:

    a = make_analysis(setup)
    print(f"{setup.PROCESS_TEXT} Plotting...")
    run_plots(a, PlotStuff(a, show=show), load_prediction_database(a))


def stage_photos(setup: SetUp, bootstraps: str, out_dir: str) -> None:
    # Input-data plots (no results needed): whole flux series, every event, bootstrap datasets -> photos/
    data_folder = setup.config["admin"]["data_folder_path"]
    plots = PlotStuff()
    print(f"{setup.PROCESS_TEXT} Plotting data overview to {out_dir}/...")
    plots.plot_flux_series(data_folder, out_dir)
    plots.plot_events(data_folder, out_dir)
    which = None if bootstraps == "all" else tuple(int(k) for k in bootstraps.split(","))
    plots.plot_bootstrap_series(data_folder, out_dir, which)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("setup", help="rebuild every bootstrap dataset and the results folder (only stage that makes bootstraps)")
    train = stages.add_parser("train", help="train every model on the given datasets")
    train.add_argument("--datasets", help="e.g. 0-4 or 0,2,5 (default: all)")
    train.add_argument("--models", help=f"e.g. sin,tft (default: all of {','.join(ALL_MODELS)})")
    stages.add_parser("analyze", help="bootstrap CSVs + per-event prediction database")
    plot = stages.add_parser("plot", help="histograms, per-event true vs pred, best-model counts")
    plot.add_argument("--show", action="store_true", help="open the histogram booklet window")
    photos = stages.add_parser("photos", help="data plots: flux series, every event, bootstrap datasets")
    photos.add_argument("--bootstraps", default="all", help="which bootstrap datasets to plot, e.g. 1,2 (default: all)")
    photos.add_argument("--out", default="photos", help="output folder (default: photos)")
    everything = stages.add_parser("all", help="train -> analyze -> plot (run setup first)")
    everything.add_argument("--show", action="store_true", help="open the histogram booklet window")
    args = parser.parse_args()

    setup = SetUp()
    if args.stage == "setup":
        stage_setup(setup)
    if args.stage in ("train", "all"):
        make_results_folder(setup)
        stage_train(setup, getattr(args, "datasets", None), getattr(args, "models", None))
    if args.stage in ("analyze", "all"):
        stage_analyze(setup)
    if args.stage in ("plot", "all"):
        stage_plot(setup, show=args.show)
    if args.stage == "photos":
        stage_photos(setup, args.bootstraps, args.out)


if __name__ == "__main__":
    main()

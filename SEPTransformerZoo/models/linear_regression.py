from datetime import datetime

import numpy as np
import pandas as pd
from sklearn import linear_model

from models.baseline_model import BaselineModel


def flatten_windows(windows: np.ndarray) -> np.ndarray:
    '''
    arg1 windows: (n, channels, 25) input windows from pair_input_output
    return: (n, channels * 25) design matrix, one predictor per channel and time step
    source: none (utility)
    '''
    return windows.reshape(len(windows), -1).astype(np.float64)


def fit_direct_regression(train_windows: np.ndarray, train_targets: np.ndarray) -> linear_model.LinearRegression:
    '''
    arg1 train_windows: (n, channels, 25) training windows (electron, electron_high, proton, and the phase channels if used)
    arg2 train_targets: (n,) ln proton flux at t + prediction_time for each window
    return: least-squares multiple linear regression of the future proton flux on every channel and step of the window
    source: Devore (2012), Sec. 13.4, p. 553 (general additive multiple regression model) and p. 557 (least squares estimates)
    '''
    return linear_model.LinearRegression().fit(flatten_windows(train_windows), train_targets)


class LinearRegression(BaselineModel):
    '''
    Direct multiple linear regression baseline: the proton flux at t + prediction_time as a linear function
    of the whole 2 h input window of every channel (electrons and protons, plus phases when use_phases is set).
    '''

    def __init__(self, config: dict) -> None:
        '''
        arg1 config: the run configuration
        return: None
        source: none (utility)
        '''
        super().__init__(config)
        self.name = "linearregression"
        self.type = "baseline"

    def run(self, data: pd.DataFrame, prediction_time: float, event_times: list, path: str) -> np.ndarray:
        '''
        arg1 data: one bootstrap dataset
        arg2 prediction_time: forecast horizon in 5-min steps
        arg3 event_times: event timestamps
        arg4 path: run folder for predictions.txt and results.txt
        return: the test-set predictions; also writes predictions.txt and the evaluation
        source: Devore (2012), Sec. 13.4, pp. 553-557, multiple regression fitted by least squares
        '''
        train, targets_train, test, targets_test = super().run(data=data, prediction_time=prediction_time)
        start_time = datetime.now()
        model = fit_direct_regression(train, targets_train)
        y_pred = model.predict(flatten_windows(test))
        train_time = datetime.now() - start_time
        event_times_test = self.test_events(event_times, targets_test)
        predictions = dict(zip(targets_test.keys(), y_pred))
        np.savetxt(f"{path}/predictions.txt", y_pred, fmt='%.7f')
        self.evaluate(targets_test, predictions, event_times_test, data, path=path, train_time=train_time)
        return y_pred

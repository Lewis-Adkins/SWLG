import pandas as pd
from datetime import datetime
import numpy as np
from sklearn import linear_model
from models.baseline_model import BaselineModel

PROTON_ROW = 2  # pair_input_output stacks rows as [electron, electron_high, proton, (phases...)]


class LinearRegression(BaselineModel):
    """Proton-only autoregressive linear model.

    Fits a one-step-ahead AR(25) on the past 2 h of proton flux (no electron or
    phase inputs), then rolls it out recursively, feeding each prediction back in,
    until it reaches t + prediction_time.
    """
    def __init__(self, config:dict):
        super().__init__(config)

        self.name = "linearregression"
        self.type = "baseline"


    def run(self, data:pd.DataFrame, prediction_time:float, event_times:any, path:str)-> np.array:
        # Same instances / split / test targets as every other baseline, so scoring lines up
        trains, _, tests, targets_tests = super().run(data=data, prediction_time=prediction_time)
        proton = data['proton'].values.astype(np.float64)

        # Proton window only; train instance i is the window ending at t = 24 + i
        X_train = trains[:, PROTON_ROW, :].astype(np.float64)
        X_test = tests[:, PROTON_ROW, :].astype(np.float64)
        y_train_1step = proton[24 + 1: 24 + 1 + len(X_train)]  # proton[t + 1]

        start_time = datetime.now()
        lr_model = linear_model.LinearRegression()
        lr_model.fit(X_train, y_train_1step)

        # Recursive rollout: slide the window forward, appending each 1-step prediction
        window = X_test.copy()
        for _ in range(int(prediction_time)):
            next_step = lr_model.predict(window)
            window = np.concatenate([window[:, 1:], next_step[:, None]], axis=1)
        y_pred = window[:, -1]
        train_time = datetime.now() - start_time


        # Only events whose full onset..peak span is present in this variant's
        # test set (works for the real dataset and any block-partitioned variant).
        event_times_test = self.test_events(event_times, targets_tests)
        target_times = list(targets_tests.keys())
        predictions = {target_times[i]: y_pred[i] for i in range(len(y_pred))}


        np.savetxt(f"{path}/predictions.txt", y_pred, fmt='%.7f')
        self.evaluate(targets_tests, predictions, event_times_test, data, path=path, train_time=train_time)

        return y_pred

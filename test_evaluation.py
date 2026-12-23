import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def test_fixed_origin():
    notebook = Path(__file__).with_name("sales_forecasting_project.ipynb")
    code = ["".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf8"))["cells"]
            if c["cell_type"] == "code"]
    scope = dict(np=np, pd=pd, MinMaxScaler=MinMaxScaler)
    data = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=200),
                         "sales": range(200), "onpromotion": range(200)})
    scope["df"] = data
    exec(code[2][code[2].index("daily ="):], scope)
    exec(code[8][code[8].index("n_steps ="):], scope)
    assert scope["promo_scale"] == 109
    assert scope["scaler"].data_max_[0] == 109
    assert list(scope["weekly"][:8]) == [103, 104, 105, 106, 107, 108, 109, 103]
    exec(code[10].split("y_pred_final =")[0], scope)

    # A missing weekday falls back to its previous occurrence.
    gap = dict(pd=pd, np=np, df=data.drop(index=106))
    exec(code[2][code[2].index("daily ="):], gap)
    assert list(gap["weekly"][:8]) == [103, 104, 105, 99, 107, 108, 109, 103]

    # The state-space model needs a supported calendar even with a holiday gap.
    exec(code[3].split("sarimax_model =")[0], gap)
    calendar = gap["calendar_train"]
    assert calendar.index.freqstr == "D"
    assert pd.isna(calendar.iloc[106].sales)
    assert gap["exog_train"].iloc[106, 0] == 0
    assert calendar.index[-1] + pd.Timedelta(days=1) == gap["test"].index[0]

    def plus_one(window, training):
        return window[:, -1, 0:1] + 1 / 109

    values = scope["recursive_forecast"](plus_one, scope["history_scaled"],
                                         np.zeros(90), scope["scaler"], 30)
    np.testing.assert_allclose(values, np.arange(110, 200))


if __name__ == "__main__":
    test_fixed_origin()

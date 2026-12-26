"""Split conformal prediction for SaO2 (global, normalised and predicted-band)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

ALPHA = 0.10                       # 0.10 means a target of 90% coverage
FEATURES = ["spo2", "age_at_encounter", "fitzpatrick", "device_type"]
PRED_BANDS = [0, 88, 94, 101]      # bands of PREDICTED SaO2 (known at deployment)


def prepare(df):
    """Clip SaO2 to 100: values above 100 are co-oximeter noise."""
    d = df.copy()
    d["sao2_c"] = d["sao2"].clip(upper=100)
    return d


def conf_quantile(resid, alpha=ALPHA):
    """Finite-sample corrected quantile of absolute calibration errors."""
    n = len(resid)
    return np.quantile(resid, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))


def patient_split(d, seed):
    """60/20/20 train/calibration/test split, by PATIENT (never by row)."""
    g1 = GroupShuffleSplit(n_splits=1, train_size=0.6, random_state=seed)
    tr_i, rest_i = next(g1.split(d, groups=d["patient_id"]))
    train, rest = d.iloc[tr_i], d.iloc[rest_i]
    g2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=seed)
    cal_i, te_i = next(g2.split(rest, groups=rest["patient_id"]))
    return train, rest.iloc[cal_i].copy(), rest.iloc[te_i].copy()


def run_split(d, seed, features=FEATURES):
    """One full run: fit models, calibrate, return test rows with interval columns."""
    train, cal, test = patient_split(d, seed)

    # Main model: predicts SaO2
    model = HistGradientBoostingRegressor(random_state=seed)
    model.fit(train[features], train["sao2_c"])
    cal["pred"] = model.predict(cal[features])
    test["pred"] = model.predict(test[features])
    cal["res"] = (cal["sao2_c"] - cal["pred"]).abs()
    test["res"] = (test["sao2_c"] - test["pred"]).abs()

    # Spread model: learns how big the error tends to be. It is trained on
    # OUT-OF-FOLD errors, because in-sample errors are unrealistically small.
    oof = cross_val_predict(HistGradientBoostingRegressor(random_state=seed),
                            train[features], train["sao2_c"],
                            groups=train["patient_id"], cv=GroupKFold(5))
    spread = HistGradientBoostingRegressor(random_state=seed)
    spread.fit(train[features], np.abs(train["sao2_c"] - oof))
    sigma = lambda x: np.clip(spread.predict(x[features]), 0.5, None)  # floor avoids dividing by ~0

    # (1) Global: one q for everyone
    q_g = conf_quantile(cal["res"])
    test["half_global"] = q_g

    # (2) Normalised: error is divided by the expected error, so hard cases get wide intervals
    q_n = conf_quantile(cal["res"] / sigma(cal))
    test["half_norm"] = q_n * sigma(test)

    # (3) Mondrian by predicted-SaO2 band: a separate q per band
    cal["pband"] = pd.cut(cal["pred"], PRED_BANDS)
    test["pband"] = pd.cut(test["pred"], PRED_BANDS)
    q_p = cal.groupby("pband", observed=True)["res"].apply(conf_quantile).to_dict()
    test["half_pband"] = test["pband"].map(q_p).astype(float).fillna(q_g)  # fallback if a band is empty

    for m in ["global", "norm", "pband"]:
        test[f"cov_{m}"] = test["res"] <= test[f"half_{m}"]
        test[f"lo_{m}"] = test["pred"] - test[f"half_{m}"]
    test["seed"] = seed
    return test
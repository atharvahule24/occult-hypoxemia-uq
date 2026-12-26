from pathlib import Path   # builds file paths safely
import pandas as pd        # tables (DataFrames)

# Folder (inside the repo) that holds the OpenOximetry CSV files
DATA = Path(__file__).resolve().parents[1] / "data" / "openox"

# Max allowed gap (in % points) between replicate SaO2 readings of the same sample.
# Samples with a bigger gap are dropped. 2.0 is our own choice, so state it in the report.
MAX_SPREAD = 2.0


def agree(s):
    """Used for duplicate encounters: keep the value only if all non-empty
    entries are identical, otherwise return NaN (blank).
    We do not guess which conflicting value is correct."""
    values = s.dropna().unique()
    return values[0] if len(values) == 1 else float("nan")


def load_data():
    # --- 1. Pulse oximeter readings (SpO2) ---
    pox = pd.read_csv(DATA / "pulseoximeter.csv")
    pox = pox.rename(columns={"sample_number": "sample", "saturation": "spo2"})

    # --- 2. Blood gas (SaO2, the gold-standard value) ---
    bg = pd.read_csv(DATA / "bloodgas.csv", usecols=["encounter_id", "sample", "so2"])
    bg = bg.rename(columns={"so2": "sao2"}).dropna()

    # Several replicate rows per (encounter, sample): collapse to one row using the median
    g = bg.groupby(["encounter_id", "sample"])["sao2"]
    bg = g.agg(sao2="median", lo="min", hi="max").reset_index()

    # Drop samples whose replicates disagree too much (likely measurement error)
    bad = (bg["hi"] - bg["lo"]) > MAX_SPREAD
    print("dropped samples:", bad.sum())
    bg = bg.loc[~bad, ["encounter_id", "sample", "sao2"]]

    # --- 3. Encounter, patient and device tables ---
    enc = pd.read_csv(DATA / "encounter.csv", usecols=[
        "patient_id", "encounter_id", "age_at_encounter",
        "fitzpatrick", "monk_dorsal", "monk_forehead"])
    # A few encounter_ids appear twice: one row each, conflicting values left blank
    enc = enc.groupby("encounter_id").agg(agree).reset_index()
    pat = pd.read_csv(DATA / "patient.csv")
    dev = pd.read_csv(DATA / "devices.csv")

    # --- 4. Join everything into one table ---
    # validate="many_to_one" raises an error if the right table has duplicate keys
    df = pox.merge(bg, on=["encounter_id", "sample"], validate="many_to_one")
    df = df.merge(enc, on="encounter_id", how="left", validate="many_to_one")
    df = df.merge(pat, on="patient_id", how="left", validate="many_to_one")
    df = df.merge(dev, left_on="device", right_on="device_number",
                  how="left", validate="many_to_one")

    # We need both readings, so drop rows where either is missing
    df = df.dropna(subset=["spo2", "sao2"])

    # SpO2 cannot be outside 0-100 (e.g. 493), so these are data errors: drop them.
    # SaO2 up to 100.65 is co-oximeter noise, so we do NOT drop those.
    bad = (df["spo2"] < 0) | (df["spo2"] > 100)
    print("dropped (spo2 outside 0-100):", bad.sum())
    df = df[~bad].copy()

    # --- 5. New columns ---
    # error > 0 means the oximeter read higher than the true value
    df["error"] = df["spo2"] - df["sao2"]
    # Occult hypoxaemia (our working definition): true SaO2 < 88 but SpO2 >= 92
    df["occult"] = (df["sao2"] < 88) & (df["spo2"] >= 92)
    return df


if __name__ == "__main__":
    df = load_data()
    print("rows:", len(df))
    print("patients:", df["patient_id"].nunique())
    print("occult rows:", df["occult"].sum())
    print("occult patients:", df.loc[df["occult"], "patient_id"].nunique())
    print(df["error"].describe())
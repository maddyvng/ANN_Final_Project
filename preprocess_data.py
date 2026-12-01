"""
Preprocessing for the Online Shoppers Purchasing Intention dataset

Produces arrays for the MLP and the tabular transformer and autoencoder:
  - 10 numeric features, standardised
  - 7 categorical features, one-hot encoded
  - 70 / 15 / 15 train / validation / test split
  - class weights for the 84.5 / 15.5 imbalance

"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Revenue"

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_shoppers(
    csv_path: str = "online_shoppers_intention.csv",
    *,
    drop_page_values: bool = False,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    """Load and preprocess the dataset.

    Parameters
    ----------
    csv_path
        Path to ``online_shoppers_intention.csv``.
    drop_page_values
        Drop the ``PageValues`` column. 
    test_size, val_size
        Fractions of the full dataset. Both splits are stratified on the label.
    random_state
        Seed, so the split is identical for every model you compare.

    Returns
    -------
    dict with keys:
        X_train, y_train, X_val, y_val, X_test, y_test   -- float32 / int arrays
        feature_names          -- names of the encoded columns, in order
        numeric_slice          -- slice of X covering the scaled numeric block
        categorical_slice      -- slice of X covering the one-hot block
        class_weight           -- {0: w0, 1: w1} for Keras ``class_weight=``
        pos_weight             -- scalar weight of the positive class (PyTorch)
        cat_codes_train / _val / _test  -- integer category codes (transformer)
        cat_cardinalities      -- number of categories per categorical feature
        scaler, encoder        -- the fitted transformers, for new data later
    """
    df = pd.read_csv(csv_path)

    # ---------------------------------------------------------------
    # normalise target to 0 / 1.
    # ---------------------------------------------------------------
    y_raw = df[TARGET]
    if y_raw.dtype == bool:
        y = y_raw.astype(int).to_numpy()
    else:
        y = (
            y_raw.astype(str).str.strip().str.upper().map({"TRUE": 1, "FALSE": 0})
        ).astype(int).to_numpy()

    if np.isnan(y).any():
        raise ValueError("Unparsed values in the Revenue column.")

    # ---------------------------------------------------------------
    # drop duplicate rows
    # ---------------------------------------------------------------
    X_df = df.drop(columns=[TARGET])

    n_before = len(X_df)
    keep = ~pd.concat([X_df, pd.Series(y, name=TARGET)], axis=1).duplicated()
    X_df, y = X_df[keep].reset_index(drop=True), y[keep.to_numpy()]
    n_dupes = n_before - len(X_df)

    numeric = list(NUMERIC_FEATURES)
    if drop_page_values:
        numeric.remove("PageValues")
        X_df = X_df.drop(columns=["PageValues"])

    missing = [c for c in numeric + CATEGORICAL_FEATURES if c not in X_df.columns]
    if missing:
        raise ValueError(f"Columns absent from the CSV: {missing}")

    # Convert weekend from a boolean to a plain string category
    X_df["Weekend"] = X_df["Weekend"].astype(str).str.strip().str.upper()
    X_df["Month"] = pd.Categorical(X_df["Month"], categories=MONTH_ORDER, ordered=True)
    if X_df["Month"].isna().any():
        raise ValueError("Unexpected value in the Month column.")

    X_num = X_df[numeric].astype(np.float64)
    X_cat = X_df[CATEGORICAL_FEATURES].astype(str)

    # ---------------------------------------------------------------
    # Split 70 / 15 / 15. 
    # ---------------------------------------------------------------
    idx = np.arange(len(y))
    idx_fit, idx_test = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=random_state
    )
    val_fraction_of_fit = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(
        idx_fit,
        test_size=val_fraction_of_fit,
        stratify=y[idx_fit],
        random_state=random_state,
    )

    # ---------------------------------------------------------------
    # Scale numerics. 
    # ---------------------------------------------------------------
    scaler = StandardScaler().fit(X_num.iloc[idx_train])
    num_train = scaler.transform(X_num.iloc[idx_train])
    num_val = scaler.transform(X_num.iloc[idx_val])
    num_test = scaler.transform(X_num.iloc[idx_test])

    # ---------------------------------------------------------------
    # One-hot encode categoricals
    # ---------------------------------------------------------------
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    encoder.fit(X_cat.iloc[idx_train])
    cat_train = encoder.transform(X_cat.iloc[idx_train])
    cat_val = encoder.transform(X_cat.iloc[idx_val])
    cat_test = encoder.transform(X_cat.iloc[idx_test])

    X_train = np.hstack([num_train, cat_train]).astype(np.float32)
    X_val = np.hstack([num_val, cat_val]).astype(np.float32)
    X_test = np.hstack([num_test, cat_test]).astype(np.float32)

    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]

    feature_names = numeric + list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    numeric_slice = slice(0, len(numeric))
    categorical_slice = slice(len(numeric), X_train.shape[1])

    # ---------------------------------------------------------------
    # Integer category codes for the transformer's learned embeddings.
    # ---------------------------------------------------------------
    cat_codes, cat_cardinalities = {}, []
    code_maps = {}
    for col in CATEGORICAL_FEATURES:
        cats = sorted(X_cat[col].iloc[idx_train].unique())
        code_maps[col] = {c: i for i, c in enumerate(cats)}
        cat_cardinalities.append(len(cats) + 1)  # +1 for unknown

    for name, split_idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        block = np.empty((len(split_idx), len(CATEGORICAL_FEATURES)), dtype=np.int64)
        for j, col in enumerate(CATEGORICAL_FEATURES):
            mapping = code_maps[col]
            unknown = len(mapping)
            block[:, j] = (
                X_cat[col].iloc[split_idx].map(mapping).fillna(unknown).to_numpy()
            )
        cat_codes[name] = block

    # ---------------------------------------------------------------
    # Class weights
    # ---------------------------------------------------------------
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    class_weight = {
        0: len(y_train) / (2.0 * n_neg),
        1: len(y_train) / (2.0 * n_pos),
    }
    pos_weight = n_neg / n_pos

    for name, arr in (("train", X_train), ("val", X_val), ("test", X_test)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in X_{name}.")

    data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "numeric_slice": numeric_slice,
        "categorical_slice": categorical_slice,
        "class_weight": class_weight,
        "pos_weight": pos_weight,
        "cat_codes_train": cat_codes["train"],
        "cat_codes_val": cat_codes["val"],
        "cat_codes_test": cat_codes["test"],
        "cat_cardinalities": cat_cardinalities,
        "scaler": scaler,
        "encoder": encoder,
        "n_duplicates_dropped": n_dupes
    }

    if verbose:
        _summarise(data)
    return data


def _summarise(d: dict) -> None:
    def balance(y):
        return f"{len(y):>6,} rows, {y.mean() * 100:5.1f}% buyers"

    print("Online Shoppers Purchasing Intention — preprocessed")
    print(f"  duplicate rows dropped : {d['n_duplicates_dropped']}")
    print(f"  input features         : {d['X_train'].shape[1]}"
          f" ({d['numeric_slice'].stop} numeric"
          f" + {d['categorical_slice'].stop - d['categorical_slice'].start} one-hot)")
    print(f"  train : {balance(d['y_train'])}")
    print(f"  val   : {balance(d['y_val'])}")
    print(f"  test  : {balance(d['y_test'])}")
    print(f"  class_weight           : "
          f"{{0: {d['class_weight'][0]:.3f}, 1: {d['class_weight'][1]:.3f}}}")
    print(f"  pos_weight (PyTorch)   : {d['pos_weight']:.3f}")


def save_npz(data: dict, path: str = "shoppers_preprocessed.npz") -> str:
    """Save the arrays to a .npz, so training needs no pandas or sklearn."""
    payload = {
        "X_train": data["X_train"],
        "y_train": data["y_train"],
        "X_val": data["X_val"],
        "y_val": data["y_val"],
        "X_test": data["X_test"],
        "y_test": data["y_test"],
        "feature_names": np.array(data["feature_names"], dtype=object),
        "cat_cardinalities": np.array(data["cat_cardinalities"]),
        "class_weight_0": np.float32(data["class_weight"][0]),
        "class_weight_1": np.float32(data["class_weight"][1]),
    }
    for split in ("train", "val", "test"):
        codes = data[f"cat_codes_{split}"]
        if codes is not None:
            payload[f"cat_codes_{split}"] = codes
    np.savez_compressed(path, **payload)
    return path


if __name__ == "__main__":
    import sys

    csv = sys.argv[1] if len(sys.argv) > 1 else "online_shoppers_intention.csv"
    d = load_shoppers(csv)
    print()
    print(f"Saved: {save_npz(d)}")

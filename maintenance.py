"""Generate equipment data and train or score a maintenance-risk model."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd


FEATURES = ("equipment_age_days", "load_ratio", "temperature_c", "vibration_mm_s", "power_kw")
GROUP = "machine_id"
TARGET = "failure_next_24h"


def simulate(machines: int, readings: int, seed: int) -> pd.DataFrame:
    if machines < 20 or readings < 10:
        raise ValueError("simulation requires at least 20 machines and 10 readings per machine")
    rng = np.random.default_rng(seed)
    equipment = np.repeat(np.arange(machines), readings)
    count = len(equipment)
    machine_offset = rng.normal(0, 0.6, machines)[equipment]
    age = np.repeat(rng.integers(120, 2400, machines), readings) + np.tile(np.arange(readings), machines) / 24
    load = rng.uniform(0.2, 1.1, count)
    wear = np.maximum(age - 1050, 0) / 1600 + rng.gamma(1.2, 0.36, count)
    heat = 31 + 34 * load + 6 * wear + 4 * machine_offset + rng.normal(0, 3.5, count)
    vibration = np.maximum(0.18, 0.65 + 1.2 * load + 1.1 * wear + 0.35 * machine_offset + rng.normal(0, 0.26, count))
    power = 1.1 + 5.1 * load + 0.55 * wear + rng.normal(0, 0.25, count)
    interaction = np.maximum(vibration - 1.95, 0) * np.maximum(heat - 57, 0) / 18
    chance = 1 / (1 + np.exp(-(-4.1 + 1.75 * wear + 1.4 * interaction + 0.30 * machine_offset)))
    return pd.DataFrame({
        GROUP: [f"M{identifier:03d}" for identifier in equipment],
        FEATURES[0]: age, FEATURES[1]: load, FEATURES[2]: heat,
        FEATURES[3]: vibration, FEATURES[4]: power, TARGET: rng.binomial(1, chance),
    })


def split_groups(frame: pd.DataFrame, seed: int):
    groups = np.random.default_rng(seed).permutation(frame[GROUP].unique())
    test_count = int(np.ceil(len(groups) * 0.20))
    validation_count = int(np.ceil((len(groups) - test_count) * 0.25))
    test, validation, training = np.split(groups, [test_count, test_count + validation_count])
    return tuple(np.flatnonzero(frame[GROUP].isin(selection)) for selection in (training, validation, test))


def features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError("missing feature columns: " + ", ".join(sorted(missing)))
    values = frame.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise")
    if not len(values) or not np.isfinite(values.to_numpy()).all():
        raise ValueError("features must contain at least one row and all measurements must be finite")
    return values


def threshold_for(labels, probabilities) -> float:
    thresholds = np.unique(np.r_[0.05, np.round(np.arange(0.06, 1.00, 0.02), 2), 0.99])
    scores = []
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    for threshold in thresholds:
        predicted = probabilities >= threshold
        true_positives = int((labels & predicted).sum())
        denominator = 4 * positives + int(predicted.sum())
        scores.append(5 * true_positives / denominator if denominator else 0.0)
    return float(thresholds[np.flatnonzero(np.array(scores) == max(scores))[-1]])


def rank_metrics(labels, probabilities) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=int)
    order = np.argsort(-probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    cutoffs = np.flatnonzero(np.r_[sorted_probabilities[1:] != sorted_probabilities[:-1], True])
    true_positives = np.cumsum(labels[order])[cutoffs]
    false_positives = cutoffs + 1 - true_positives
    recall = np.r_[0, true_positives / labels.sum()]
    precision = true_positives / (cutoffs + 1)
    false_positive_rate = np.r_[0, false_positives / (len(labels) - labels.sum())]
    average_precision = np.sum(np.diff(recall) * precision)
    roc_auc = np.sum(np.diff(false_positive_rate) * (recall[1:] + recall[:-1]) / 2)
    return float(average_precision), float(roc_auc)


def design(values: np.ndarray, nonlinear: bool) -> np.ndarray:
    if not nonlinear:
        return values
    interactions = [values[:, first] * values[:, second] for first, second in combinations(range(values.shape[1]), 2)]
    return np.column_stack((values, values**2, *interactions))


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def fit(values, labels, nonlinear: bool) -> dict:
    raw_center = values.mean(axis=0)
    raw_scale = values.std(axis=0)
    raw_scale[raw_scale == 0] = 1.0
    expanded = design((values - raw_center) / raw_scale, nonlinear)
    center = expanded.mean(axis=0)
    scale = expanded.std(axis=0)
    scale[scale == 0] = 1.0
    matrix = (expanded - center) / scale
    weights = np.zeros(matrix.shape[1])
    bias = float(np.log(labels.mean() / (1 - labels.mean())))
    regularization = 0.04
    step = 1 / (0.25 * (np.square(matrix).mean(axis=0).sum() + 1) + regularization)
    for _ in range(500):
        errors = sigmoid(matrix @ weights + bias) - labels
        weights -= step * ((matrix.T @ errors) / len(labels) + regularization * weights)
        bias -= step * float(errors.mean())
    return {
        "nonlinear": nonlinear, "raw_center": raw_center.tolist(), "raw_scale": raw_scale.tolist(),
        "center": center.tolist(), "scale": scale.tolist(), "weights": weights.tolist(), "bias": bias,
    }


def predict(artifact: dict, values: pd.DataFrame) -> np.ndarray:
    normalized = (values.to_numpy() - artifact["raw_center"]) / artifact["raw_scale"]
    matrix = (design(normalized, artifact["nonlinear"]) - artifact["center"]) / artifact["scale"]
    return sigmoid(matrix @ artifact["weights"] + artifact["bias"])


def evaluate(labels, probabilities, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=bool)
    predicted = probabilities >= threshold
    tp = int((labels & predicted).sum())
    fp = int(predicted.sum()) - tp
    fn = int(labels.sum()) - tp
    tn = len(labels) - tp - fp - fn
    average_precision, roc_auc = rank_metrics(labels, probabilities)
    return {
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "brier_score": float(np.square(probabilities - labels).mean()),
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "alert_fraction": float(predicted.mean()),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train(frame: pd.DataFrame, seed: int):
    values = features(frame)
    if GROUP not in frame or TARGET not in frame:
        raise ValueError("training requires machine_id and failure_next_24h")
    groups, labels = frame[GROUP], frame[TARGET]
    if groups.isna().any() or groups.nunique() < 10 or not labels.isin([0, 1]).all():
        raise ValueError("training requires at least 10 non-null machine groups and binary labels")
    labels = labels.astype(int)
    train_rows, validation, test = split_groups(frame, seed)
    if any(labels.iloc[rows].nunique() != 2 for rows in (train_rows, validation, test)):
        raise ValueError("train, validation, and test must each contain both classes")
    models = {}
    validation_ap = {}
    cutoffs = {}
    for name, nonlinear in (("logistic_baseline", False), ("interaction_logistic", True)):
        model = fit(values.iloc[train_rows].to_numpy(), labels.iloc[train_rows].to_numpy(), nonlinear)
        models[name] = model
        validation_probs = predict(model, values.iloc[validation])
        validation_ap[name] = rank_metrics(labels.iloc[validation], validation_probs)[0]
        cutoffs[name] = threshold_for(labels.iloc[validation], validation_probs)
    chosen = max(validation_ap, key=validation_ap.get)
    report = {
        "seed": seed,
        "chosen_model": chosen,
        "validation_average_precision": validation_ap,
        "split": {
            label: {"rows": len(rows), "machines": int(groups.iloc[rows].nunique()),
                    "positive_fraction": float(labels.iloc[rows].mean())}
            for label, rows in (("train", train_rows), ("validation", validation), ("test", test))
        },
        "held_out_test": {
            name: evaluate(labels.iloc[test], predict(model, values.iloc[test]), cutoffs[name])
            for name, model in models.items()
        },
    }
    return {**models[chosen], "threshold": cutoffs[chosen], "features": FEATURES}, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--out", required=True, type=Path)
    generate.add_argument("--machines", type=int, default=80)
    generate.add_argument("--readings", type=int, default=32)
    generate.add_argument("--seed", type=int, default=41)
    fit = commands.add_parser("train")
    fit.add_argument("--input", required=True, type=Path)
    fit.add_argument("--out-dir", required=True, type=Path)
    fit.add_argument("--seed", type=int, default=41)
    score = commands.add_parser("score")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--model", required=True, type=Path, help="JSON artifact from the training command")
    score.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            frame = simulate(args.machines, args.readings, args.seed)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(args.out, index=False)
        elif args.command == "train":
            artifact, report = train(pd.read_csv(args.input), args.seed)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "model.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
            (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report["held_out_test"][report["chosen_model"]], indent=2))
        else:
            frame = pd.read_csv(args.input)
            artifact = json.loads(args.model.read_text(encoding="utf-8"))
            if artifact.get("features") != list(FEATURES):
                raise ValueError("model feature schema does not match this version")
            probabilities = predict(artifact, features(frame))
            scored = frame.assign(failure_risk=probabilities, maintenance_alert=probabilities >= artifact["threshold"])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            scored.to_csv(args.out, index=False)
    except (OSError, ValueError) as error:
        parser.exit(2, f"maintenance: {error}\n")


if __name__ == "__main__":
    main()

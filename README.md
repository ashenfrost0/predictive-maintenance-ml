# Predictive Maintenance ML

Estimate the probability of equipment failure within 24 hours from temperature, vibration, load, age, and power readings. The project provides a seeded equipment simulator, a grouped evaluation pipeline, and a batch scoring CLI.

```sh
python -m pip install -r requirements.txt
python maintenance.py generate --out artifacts/readings.csv
python maintenance.py train --input artifacts/readings.csv --out-dir artifacts/run
python maintenance.py score --input artifacts/readings.csv --model artifacts/run/model.json --out artifacts/scored.csv
python -m unittest -v
```

## Evaluation

The code holds out complete machines. It compares regularized logistic regression on raw measurements with a model using quadratic and pairwise interaction terms. Both models use feature scaling fitted on the training machines. Validation average precision selects the model, and validation F2 selects its alert threshold. A separate set of machines supplies final metrics for both models, including average precision, ROC AUC, Brier score, precision, recall, and the confusion matrix. The selected model is saved as JSON coefficients and scaling parameters.

Training expects `machine_id`, `failure_next_24h` (0 or 1), and the five numeric columns listed in `FEATURES`. Scoring requires just those feature columns and retains any other input columns. Ratings from synthetic data describe this simulation. Validate the feature ranges, target definition, calibration, and operating threshold against labeled equipment data before using the alerts for maintenance decisions.

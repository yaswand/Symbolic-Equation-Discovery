"""Step 5: PySR symbolic regression on RAW neighbour angles only.
PySR gets d1..dK (neighbour heading minus own heading) and n_neighbors.
It is NOT given the mean heading / angle_diff -- it must discover the averaging itself."""
import pickle
import numpy as np
import pandas as pd
from pysr import PySRRegressor
from generate_data import FEATURES, K

N_FIT = 6000   # subsample rows for speed (raise for better results)

if __name__ == "__main__":
    df = pd.read_csv("train_data.csv")
    df = df[df.n_neighbors <= K]                         # all neighbours visible -> features complete
    df = df.sample(min(N_FIT, len(df)), random_state=0)
    X, y = df[FEATURES].values, df["dtheta"].values
    print(f"Fitting PySR on {len(df)} rows, features = {FEATURES}")

    model = PySRRegressor(
        niterations=100,
        populations=24,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos"],
        maxsize=25,                       # cap complexity
        parsimony=0.01,                   # penalise complex equations
        model_selection="best",           # accuracy/complexity trade-off
        elementwise_loss="L2DistLoss()",
        random_state=0,
        parallelism="serial", deterministic=True,   # reproducible (slower); remove for speed
        verbosity=1,
    )
    model.fit(X, y, variable_names=FEATURES)

    print("\n=== Pareto front ===")
    print(model.equations_[["complexity", "loss", "equation"]].to_string())
    print("\n=== Chosen equation ===")
    print("dtheta =", model.sympy())

    with open("pysr_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("equation.txt", "w") as f:
        f.write(f"dtheta = {model.sympy()}\n")

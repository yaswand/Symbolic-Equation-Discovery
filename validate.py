"""Step 6: RMSE / R^2 / scatter on training sims and the unseen 4th sim."""
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from vicsek_sim import wrap_angle
from generate_data import FEATURES, K


def evaluate(name, model, df):
    df = df[df.n_neighbors <= K]
    y, p = df["dtheta"].values, wrap_angle(model.predict(df[FEATURES].values))
    rmse, r2 = np.sqrt(mean_squared_error(y, p)), r2_score(y, p)
    noise_floor = np.sqrt(np.mean(df["eta"] ** 2 / 12))    # irreducible uniform-noise std
    print(f"[{name}] rows={len(df)}  RMSE={rmse:.4f}  R2={r2:.4f}  (noise floor RMSE ~ {noise_floor:.4f})")
    return y, p, rmse, r2


if __name__ == "__main__":
    model = pickle.load(open("pysr_model.pkl", "rb"))
    tr, va = pd.read_csv("train_data.csv"), pd.read_csv("val_data.csv")
    res = [evaluate("train (3 sims)", model, tr), evaluate("unseen (4th sim)", model, va)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, (y, p, rmse, r2), t in zip(ax, res, ["Train", "Unseen"]):
        a.scatter(y, p, s=3, alpha=0.2); a.plot([-np.pi, np.pi], [-np.pi, np.pi], "r--", lw=1)
        a.set_xlabel("actual dtheta"); a.set_ylabel("predicted dtheta"); a.set_title(f"{t} (RMSE={rmse:.3f}, R2={r2:.3f})")
    plt.tight_layout(); plt.savefig("validation_scatter.png", dpi=110)

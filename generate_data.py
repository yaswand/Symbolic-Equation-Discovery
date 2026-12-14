"""Step 3-4: run 3 training sims + 1 unseen sim; record RAW local features and target dtheta."""
import numpy as np
import pandas as pd
from vicsek_sim import VicsekModel, wrap_angle

K = 5                                            # number of nearest neighbours given to PySR
FEATURES = [f"d{k+1}" for k in range(K)] + ["n_neighbors"]   # d_k = theta_neighbor_k - theta_i

CASES = {
    "low_noise":  dict(N=60, L=12.0, v=0.3, R=1.0, eta=0.2, dt=1.0, seed=1),
    "mid_noise":  dict(N=60, L=12.0, v=0.3, R=1.0, eta=0.6, dt=1.0, seed=2),
    "high_noise": dict(N=60, L=12.0, v=0.3, R=1.0, eta=1.0, dt=1.0, seed=3),
    "unseen":     dict(N=70, L=14.0, v=0.4, R=1.0, eta=0.8, dt=1.0, seed=99),
}
N_STEPS, BURN_IN = 300, 20


def run_case(name, params):
    m = VicsekModel(**params)
    rows = []
    for t in range(N_STEPS):
        theta_t, pos_t = m.theta.copy(), m.pos.copy()
        rel, n_nb = m.raw_neighbor_features(K)          # features at time t
        mean_theta, _ = m.neighbor_info()
        m.step()
        if t < BURN_IN:
            continue
        d = {"case": name, "t": t, "agent": np.arange(m.N), "theta": theta_t,
             "pos_x": pos_t[:, 0], "pos_y": pos_t[:, 1], "n_neighbors": n_nb,
             "eta": params["eta"], "R": params["R"],
             "mean_neighbor_theta": mean_theta,            # kept for reference only (NOT a PySR input)
             "dtheta": wrap_angle(m.theta - theta_t)}      # target
        for k in range(K):
            d[f"d{k+1}"] = rel[:, k]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    train = pd.concat([run_case(n, CASES[n]) for n in ["low_noise", "mid_noise", "high_noise"]], ignore_index=True)
    val = run_case("unseen", CASES["unseen"])
    train.to_csv("train_data.csv", index=False); val.to_csv("val_data.csv", index=False)
    print("train:", train.shape, " val:", val.shape)
    print(f"rows with n_neighbors <= {K} (usable): train {(train.n_neighbors<=K).mean():.1%}, val {(val.n_neighbors<=K).mean():.1%}")

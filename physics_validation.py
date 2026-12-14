"""Step 7: swap the discovered equation into the simulator and compare collective behaviour."""
import pickle
import numpy as np
import matplotlib.pyplot as plt
from vicsek_sim import VicsekModel
from generate_data import FEATURES, K


class DiscoveredVicsek(VicsekModel):
    """Same simulator; the direction update uses the PySR equation instead of the circular mean."""
    def __init__(self, sr_model, **kw):
        super().__init__(**kw); self.sr = sr_model

    def step(self):
        rel, n_nb = self.raw_neighbor_features(K)
        n_nb = np.minimum(n_nb, K)                          # only K neighbours are visible to the equation
        X = np.column_stack([rel, n_nb])                    # same column order as FEATURES
        dtheta = self.sr.predict(X)
        self.advance(self.theta + dtheta + self.noise())


def run(model, steps=300):
    o = []
    for _ in range(steps):
        model.step(); o.append(model.order_parameter())
    return np.array(o)


if __name__ == "__main__":
    sr = pickle.load(open("pysr_model.pkl", "rb"))
    P = dict(N=60, L=12.0, v=0.3, R=1.0, eta=0.6, dt=1.0)
    seeds = [0, 1, 2, 3, 4]
    O, D = [], []
    for s in seeds:                                         # several seeds -> trustworthy numbers
        O.append(run(VicsekModel(seed=s, **P))); D.append(run(DiscoveredVicsek(sr, seed=s, **P)))
    O, D = np.array(O), np.array(D)
    mo, md = O[:, -50:].mean(), D[:, -50:].mean()
    print(f"steady-state polarization (last 50 steps, {len(seeds)} seeds): original={mo:.3f}  discovered={md:.3f}  "
          f"abs diff={abs(mo-md):.3f}  rel diff={abs(mo-md)/mo:.1%}")

    orig, disc = VicsekModel(seed=0, **P), DiscoveredVicsek(sr, seed=0, **P)
    run(orig); run(disc)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, m, t in [(ax[0], orig, "Original rule"), (ax[1], disc, "PySR-discovered rule")]:
        a.quiver(m.pos[:, 0], m.pos[:, 1], np.cos(m.theta), np.sin(m.theta), m.theta, cmap="hsv")
        a.set_xlim(0, P["L"]); a.set_ylim(0, P["L"]); a.set_aspect("equal"); a.set_title(t + " (final state)")
    ax[2].plot(O.mean(0), label="original"); ax[2].plot(D.mean(0), "--", label="discovered")
    ax[2].fill_between(range(O.shape[1]), O.min(0), O.max(0), alpha=.15); ax[2].fill_between(range(D.shape[1]), D.min(0), D.max(0), alpha=.15)
    ax[2].set_xlabel("timestep"); ax[2].set_ylabel("order parameter"); ax[2].set_title("Polarization (mean, min-max over seeds)"); ax[2].legend()
    plt.tight_layout(); plt.savefig("physics_validation.png", dpi=110)

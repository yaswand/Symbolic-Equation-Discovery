"""Step 1-2: 2D Vicsek simulator (periodic box, circular-mean alignment + uniform noise)."""
import numpy as np


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class VicsekModel:
    def __init__(self, N=60, L=12.0, v=0.3, R=1.0, eta=0.5, dt=1.0, seed=None):
        self.N, self.L, self.v, self.R, self.eta, self.dt = N, L, v, R, eta, dt
        self.rng = np.random.default_rng(seed)
        self.pos = self.rng.uniform(0, L, size=(N, 2))
        self.theta = self.rng.uniform(-np.pi, np.pi, size=N)

    def _neighbor_mask(self):
        """Boolean NxN matrix (True if j within R of i, self excluded) + distances (periodic)."""
        d = self.pos[:, None, :] - self.pos[None, :, :]
        d -= self.L * np.round(d / self.L)
        dist = np.sqrt((d ** 2).sum(-1))
        mask = dist <= self.R
        np.fill_diagonal(mask, False)
        return mask, dist

    def neighbor_info(self):
        """Mean heading of agent + neighbors (circular mean) and neighbor count."""
        mask, _ = self._neighbor_mask()
        incl = mask | np.eye(self.N, dtype=bool)          # classic Vicsek: include self
        c, s = np.cos(self.theta), np.sin(self.theta)
        mean_theta = np.arctan2(incl @ s, incl @ c)
        return mean_theta, mask.sum(1)

    def raw_neighbor_features(self, K):
        """RAW features only: relative angles (theta_j - theta_i) of the K nearest
        neighbours inside R, zero-padded if fewer, plus the neighbour count.
        No averaging is done here -- that is left for PySR to discover."""
        mask, dist = self._neighbor_mask()
        dist = np.where(mask, dist, np.inf)
        idx = np.argsort(dist, axis=1)[:, :K]              # nearest K (inf = not a neighbour)
        valid = np.take_along_axis(mask, idx, axis=1)
        rel = wrap_angle(self.theta[idx] - self.theta[:, None])
        rel = np.where(valid, rel, 0.0)
        return rel, mask.sum(1)

    def advance(self, new_theta):
        """Move with CURRENT heading, then set the new heading, apply periodic BC."""
        self.pos[:, 0] += self.v * np.cos(self.theta) * self.dt
        self.pos[:, 1] += self.v * np.sin(self.theta) * self.dt
        self.pos %= self.L
        self.theta = wrap_angle(new_theta)

    def noise(self):
        return self.rng.uniform(-self.eta / 2, self.eta / 2, size=self.N)

    def step(self):
        mean_theta, _ = self.neighbor_info()
        self.advance(mean_theta + self.noise())

    def order_parameter(self):
        return np.hypot(np.cos(self.theta).sum(), np.sin(self.theta).sum()) / self.N


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    m = VicsekModel(seed=0)
    ords = []
    for _ in range(200):
        m.step(); ords.append(m.order_parameter())
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].quiver(m.pos[:, 0], m.pos[:, 1], np.cos(m.theta), np.sin(m.theta), m.theta, cmap="hsv")
    ax[0].set_xlim(0, m.L); ax[0].set_ylim(0, m.L); ax[0].set_aspect("equal"); ax[0].set_title("Agents (t=200)")
    ax[1].plot(ords); ax[1].set_xlabel("timestep"); ax[1].set_ylabel("order parameter")
    plt.tight_layout(); plt.savefig("sim_check.png", dpi=110)
    print("final order parameter:", ords[-1])

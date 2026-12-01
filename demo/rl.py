"""Library for the demo notebook diffusion_rl.ipynb: everything the notebook calls.

Sections, in order: common utilities, configs, data, networks, the reward and its tilted target, samplers,
metrics, the base model, x-space and the decoupled loss, the RL trainers, the gradient check, the training
driver, the exports, the figures and animations, then the orchestration used by the notebook. Training runs
are launched as subprocesses of this file:

    python rl.py base [--steps 20000] [--threads 8]
    python rl.py train --method nft --seed 0 --k-roll 16 --group main_k16 ...

Run artifacts go to demo/artifacts/, figures and animations of the post to materials/.
"""
import argparse
import base64
import copy
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import av
import numpy as np
import torch
import torch.nn as nn

# Every number in the post was produced on CPU with one thread per process (runs go side by side instead).
os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

# ====================================================================================================
# common: paths, seeding, logging
# ====================================================================================================
ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
MATERIALS = ROOT.parent / "materials"
DIM = 2


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cpu_randn(shape, seed):
    """Device-independent noise: drawn on CPU with a fixed generator."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def cosine_lr(step, total, lr, lr_min, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1 - d)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable))


def load_json(path):
    return json.loads(Path(path).read_text())


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


class CSVLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []

    def add(self, **row):
        self.rows.append(row)

    def save(self):
        if not self.rows:
            return
        keys = []
        for r in self.rows:
            keys += [k for k in r if k not in keys]
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)


def read_csv(path):
    with Path(path).open() as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# ====================================================================================================
# configs
# ====================================================================================================
@dataclass
class BaseCfg:
    """The pretrained flow-matching model that RL fine-tunes (the teacher recipe of the first post)."""
    width: int = 256
    depth: int = 4
    n_freq: int = 16
    steps: int = 20_000
    batch: int = 1024
    lr: float = 2e-3
    lr_min: float = 1e-5
    warmup: int = 500
    ema: float = 0.9995
    clip: float = 1.0
    log_every: int = 1000


@dataclass
class EvalCfg:
    n: int = 2000            # samples per snapshot cloud and per metric during training
    n_final: int = 4000      # samples of the final evaluation
    n_ref: int = 4000        # data, base and tilted-target reference sets
    n_pool: int = 100_000    # base samples behind the tilted target, and behind the frontier
    knn_k: int = 5
    n_proj: int = 500
    ks: tuple = (8, 16)
    rk4: int = 100
    betas: tuple = (0.1, 0.2, 0.5)
    beta_star: float = 0.2


@dataclass
class RewardCfg:
    a_hi: float = 1.0
    a_lo: float = 0.5
    sigma: float = 0.5


@dataclass
class RLCfg:
    method: str = "nft"
    reward: str = "on"
    seed: int = 0
    group: str = "main_k16"
    tag: str = ""
    k_roll: int = 16          # sampler steps of the rollouts (and of the SDE transitions of FlowGRPO)
    iters: int = 300          # outer iterations
    groups: int = 32          # rollouts per iteration = groups * group_size
    group_size: int = 16
    n_inner: int = 4          # optimizer steps per outer iteration, one fresh query per rollout each
    lr: float = 3e-5
    clip: float = 1.0
    ema_rate: float = 0.005   # old policy: theta_old <- eta theta_old + (1 - eta) theta, eta = min(rate * it, cap)
    ema_cap: float = 0.5
    adv_clip: float = 5.0
    lam_kl: float = 0.0       # velocity penalty lam |v_theta - v_ref|^2 at the query state
    kl_to: str = "ref"        # ref (the base model) or old
    t_lo: float = 0.02
    t_hi: float = 0.98
    t_small: float = 0.98     # upper end of the query law of DiffusionOPSD and ReFL; lowered only in the range ablations
    beta: float = 1.0         # DiffusionNFT / DiffusionOPSD branch coefficient
    # DiffusionNFT's weight: "derivation" W = beta^2 / t^2, the gradient of its two-branch loss; "code" W = beta / t^2,
    # the loss divided by beta, as in the official DiffusionNFT code.
    nft_weight: str = "derivation"
    # Per-sample weight of DiffusionNFT and AWM: "theory" 1 / t^2, or "adaptive" as in the official DiffusionNFT code,
    # each squared error divided by its detached mean absolute residual gamma against the rollout.
    weight_norm: str = "theory"
    clip_eps: float = 0.2     # FlowGRPO ratio clip
    sde_a: float = 0.7        # FlowGRPO noise level a, sigma_t = a sqrt(t / (1 - t))
    m_tgt: int = 2            # DiffusionOPSD reward-gradient steps
    eta: float = 1.0          # DiffusionOPSD step budget eta * kappa, as a fraction eta of the trust radius
    kappa: float = 0.1        # DiffusionOPSD trust radius (absolute; the data have unit RMS radius)
    opsd_step: str = "norm"   # DiffusionOPSD target steps along grad R / |grad R| (norm) or grad R (raw)
    opsd_gamma: str = "adaptive"  # branch normalizer: mean absolute residual (adaptive) or eta kappa (const)
    refl_lambda: float = 1.0
    w_reg: str = "default"    # ablations: default | 0 | old
    base: str = "default"     # ablations: default | moving | old
    omega: str = "default"    # ablations: default | raw | clip | sign | pos | neg
    eval_every: int = 10
    n_vis: int = 256
    t_vis: float = 0.3


def run_name(method, tag=""):
    return method + (f"+{tag}" if tag else "")


# ====================================================================================================
# data: two moons
# ====================================================================================================
def moons_raw(n, noise, generator=None):
    """Classic two moons. Label 1 is the upper moon, the one with the high reward."""
    phi = torch.rand(n, generator=generator) * math.pi
    upper = torch.rand(n, generator=generator) < 0.5
    xu = torch.stack([torch.cos(phi), torch.sin(phi)], 1)
    xl = torch.stack([1 - torch.cos(phi), 0.5 - torch.sin(phi)], 1)
    x = torch.where(upper[:, None], xu, xl)
    x = x + noise * torch.randn(n, 2, generator=generator)
    return x, upper.long()


class Moons:
    """Two moons with noise 0.05, standardized with one isotropic scale (as in the first post)."""

    def __init__(self, noise=0.05):
        path = ART / "data" / "data_stats.json"
        if path.exists():
            s = load_json(path)
        else:
            x, _ = moons_raw(1_000_000, noise, torch.Generator().manual_seed(12345))
            s = dict(noise=noise, mean=x.mean(0).tolist(), scale=x.var(0).mean().sqrt().item())
            save_json(path, s)
        self.noise = noise
        self.mean = torch.tensor(s["mean"])
        self.scale = s["scale"]

    def standardize(self, x):
        return (x - self.mean) / self.scale

    def sample(self, n):
        return self.standardize(moons_raw(n, self.noise)[0])

    def fixed(self, n, seed):
        x, lab = moons_raw(n, self.noise, torch.Generator().manual_seed(seed))
        return self.standardize(x), lab


# ====================================================================================================
# nets: the velocity network v(x, t) of the base model and of every policy
# ====================================================================================================
def as_col(t, x):
    """Broadcast a time given as float, 0-d, [B] or [B, 1] to a [B, 1] column like x."""
    if not torch.is_tensor(t):
        return torch.full((x.shape[0], 1), float(t), dtype=x.dtype)
    t = t.to(dtype=x.dtype)
    if t.dim() == 0:
        return t.reshape(1, 1).expand(x.shape[0], 1)
    if t.dim() == 1:
        return t.unsqueeze(-1)
    return t


class TimeEmbed(nn.Module):
    """[t, sin(w_k t), cos(w_k t)] with w_k geometric between pi and 16 pi."""

    def __init__(self, n_freq=16):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.linspace(0, 4, n_freq))
        self.dim = 1 + 2 * n_freq

    def forward(self, t):
        a = t * self.freqs
        return torch.cat([t, torch.sin(a), torch.cos(a)], dim=-1)


class VelocityNet(nn.Module):
    def __init__(self, width=256, depth=4, n_freq=16):
        super().__init__()
        self.cfg = dict(width=width, depth=depth, n_freq=n_freq)
        self.emb = TimeEmbed(n_freq)
        layers = [nn.Linear(DIM + self.emb.dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, DIM))

    def forward(self, x, t):
        return self.net(torch.cat([x, self.emb(as_col(t, x))], -1))


def save_net(path, net, **extra):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(cfg=net.cfg, state=net.state_dict(), **extra), path)


def load_net(path):
    d = torch.load(path, map_location="cpu")
    net = VelocityNet(**d["cfg"])
    net.load_state_dict(d["state"])
    return net.eval()


def freeze(net):
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


# ====================================================================================================
# reward: two Gaussian bumps, a high one on the upper moon and a lower one on the lower moon
# ====================================================================================================
# Peak positions in raw two-moon coordinates. "on": the midpoints of the two arcs, on the data. "hack": the high
# peak moved 0.3 above the top of the upper moon (six times the noise of the moons), off the data, so that
# maximizing the reward leaves the moons.
REWARD_PEAKS = {"on": ((0.0, 1.0), (1.0, -0.5)), "hack": ((0.0, 1.3), (1.0, -0.5))}
# Discrete rewards, like an OCR check that a text is right or wrong: R = 1 inside a disk around the midpoint of the
# upper arc and 0 elsewhere (centre in raw coordinates, radius in standardized coordinates). No useful gradient.
REWARD_REGIONS = {"region": ((0.0, 1.0), 0.5), "region-small": ((0.0, 1.0), 0.25)}
REWARD_KINDS = tuple(REWARD_PEAKS) + tuple(REWARD_REGIONS)


class Reward:
    """R(x) = a_hi exp(-|x - mu_hi|^2 / 2 s^2) + a_lo exp(-|x - mu_lo|^2 / 2 s^2), in standardized coordinates; or,
    for the discrete kinds, R(x) = 1[|x - c| < radius], whose gradient vanishes wherever it is defined."""

    def __init__(self, kind="on", data=None, cfg=RewardCfg()):
        data = data or Moons()
        self.kind = kind
        self.discrete = kind in REWARD_REGIONS
        if self.discrete:
            centre, self.radius = REWARD_REGIONS[kind]
            self.mu = data.standardize(torch.tensor([centre], dtype=torch.float32))
            self.a = torch.tensor([1.0])
        else:
            self.mu = data.standardize(torch.tensor(REWARD_PEAKS[kind], dtype=torch.float32))
            self.a = torch.tensor([cfg.a_hi, cfg.a_lo])
        self.s2 = cfg.sigma ** 2

    def bumps(self, x):
        d2 = ((x[:, None, :] - self.mu.to(x)[None]) ** 2).sum(-1)
        if self.discrete:
            return (d2 < self.radius ** 2).to(x.dtype)
        return self.a.to(x) * torch.exp(-d2 / (2 * self.s2))

    def __call__(self, x):
        return self.bumps(x).sum(-1)

    def grad(self, x):
        if self.discrete:
            return torch.zeros_like(x)
        b = self.bumps(x)
        return -(b[:, :, None] * (x[:, None, :] - self.mu.to(x)[None])).sum(1) / self.s2


# ====================================================================================================
# samplers: K uniform Euler steps of the ODE, and the Euler-Maruyama SDE of FlowGRPO
# ====================================================================================================
def time_grid(K):
    return torch.linspace(1.0, 0.0, K + 1).tolist()


@torch.no_grad()
def ode_sample(net, eps, K):
    ts, x = time_grid(K), eps
    for k in range(K):
        x = x - (ts[k] - ts[k + 1]) * net(x, ts[k])
    return x


@torch.no_grad()
def rk4_sample(net, eps, n=100):
    x, h = eps, 1.0 / n
    for i in range(n):
        t = 1.0 - i * h
        k1 = net(x, t)
        k2 = net(x - 0.5 * h * k1, t - 0.5 * h)
        k3 = net(x - 0.5 * h * k2, t - 0.5 * h)
        k4 = net(x - h * k3, t - h)
        x = x - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def sde_coeffs(t, r, K, a):
    """Euler-Maruyama step of the reverse SDE from level t to level r < t on the linear path,
    x_r = alpha x_t - b v(x_t, t) + s xi, with sigma_t = a sqrt(t / (1 - t)) and, at t = 1, the
    denominator taken at the first grid level t_1 = 1 - 1/K (the boundary condition of the FlowGRPO code)."""
    t, r = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(r, dtype=torch.float32)
    top = t >= 1 - 1e-6
    sig2 = a * a * torch.where(top, torch.full_like(t, K), t / (1 - t).clamp_min(1e-6))
    dt = t - r
    alpha = 1 - sig2 * dt / (2 * t)
    b = (1 + sig2 * (1 - t) / (2 * t)) * dt
    return alpha, b, (sig2 * dt).sqrt()


@torch.no_grad()
def sde_sample(net, eps, K, a, generator=None):
    """Returns the endpoint and all K + 1 visited states (the transitions FlowGRPO scores)."""
    ts, x, path = time_grid(K), eps, [eps]
    for k in range(K):
        alpha, b, s = sde_coeffs(ts[k], ts[k + 1], K, a)
        xi = torch.randn(x.shape, generator=generator)
        x = alpha * x - b * net(x, ts[k]) + s * xi
        path.append(x)
    return x, torch.stack(path)


# ====================================================================================================
# metrics: kNN KL and entropy, SW2, off-manifold fraction, reward and the mass on the high moon
# ====================================================================================================
CHUNK = 2048


def sqdist(a, b):
    return ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T).clamp_min(0)


def sw2(x, y, n_proj=500, seed=0):
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    th = cpu_randn((n_proj, x.shape[1]), seed).to(x)
    th = th / th.norm(dim=1, keepdim=True)
    px, py = (x @ th.T).sort(0).values, (y @ th.T).sort(0).values
    return ((px - py) ** 2).mean().sqrt().item()


def nn_dist(a, b):
    ds, idx = [], []
    for i in range(0, len(a), CHUNK):
        m = sqdist(a[i:i + CHUNK], b).min(1)
        ds.append(m.values.sqrt())
        idx.append(m.indices)
    return torch.cat(ds), torch.cat(idx)


def knn_radius(a, k):
    rs = []
    for i in range(0, len(a), CHUNK):
        d2 = sqdist(a[i:i + CHUNK], a)
        rs.append(d2.topk(k + 1, dim=1, largest=False).values[:, -1].sqrt())
    return torch.cat(rs)


def knn_kl(p, q, k=5):
    """kNN estimate of KL(P || Q) in nats from samples p ~ P and q ~ Q (Wang, Kulkarni & Verdu, 2009)."""
    n, m, d = len(p), len(q), p.shape[1]
    rho = knn_radius(p, k)
    nu = torch.cat([sqdist(p[i:i + CHUNK], q).topk(k, dim=1, largest=False).values[:, -1].sqrt()
                    for i in range(0, n, CHUNK)])
    return (d * torch.log(nu.clamp_min(1e-12) / rho.clamp_min(1e-12)).mean() + np.log(m / (n - 1))).item()


def knn_entropy(x, k=5):
    """Kozachenko-Leonenko entropy estimate in nats."""
    n, d = x.shape
    rho = knn_radius(x, k)
    log_vd = (d / 2) * math.log(math.pi) - math.lgamma(d / 2 + 1)
    return (torch.digamma(torch.tensor(float(n))) - torch.digamma(torch.tensor(float(k))) + log_vd
            + d * torch.log(rho.clamp_min(1e-12)).mean()).item()


def off_manifold(x, ref, tau):
    d, _ = nn_dist(x, ref)
    return (d > tau).float().mean().item()


def p_upper(x, ref, ref_lab):
    _, idx = nn_dist(x, ref)
    return ref_lab[idx].float().mean().item()


class EvalCtx:
    """References behind every metric: held-out data (with moon labels), the base model's own K-step samples and
    the tilted target p*_tau of the base model for the reward in use."""

    def __init__(self, reward_kind="on"):
        d = torch.load(BDIR / "refs.pt")
        self.A, self.A_lab, self.tau = d["A"], d["A_lab"], d["tau"]
        self.ref = {int(K): x for K, x in d["ref"].items()}
        self.pstar = {int(K): d["pstar"][f"{reward_kind}_K{K}_b{EvalCfg.beta_star}"] for K in self.ref}
        self.inside = {int(K): d["inside"][f"{reward_kind}_K{K}"] for K in self.ref} if reward_kind in REWARD_REGIONS \
            else None
        self.reward = Reward(reward_kind)

    def metrics(self, x, K):
        x = x.float()
        out = dict(
            reward=self.reward(x).mean().item(),
            p_high=p_upper(x, self.A, self.A_lab),
            kl_ref=knn_kl(x, self.ref[K]),
            kl_ref_fwd=knn_kl(self.ref[K], x),
            kl_star=knn_kl(x, self.pstar[K]),
            kl_data=knn_kl(x, self.A),
            off=off_manifold(x, self.A, self.tau),
            entropy=knn_entropy(x),
        )
        if self.inside is not None:
            # The shape inside the rewarded region: KL from the model's successful samples to the base model
            # restricted to the region, the limit of the tilted targets as tau -> 0.
            xin = x[self.reward(x) > 0.5]
            out["kl_in"] = knn_kl(xin, self.inside[K]) if len(xin) >= 50 else float("nan")
        return out


METRICS = ("reward", "p_high", "kl_ref", "kl_ref_fwd", "kl_star", "kl_data", "off", "entropy", "kl_in")


# ====================================================================================================
# base model: flow matching on the two moons, its K-step samples and the tilted targets
# ====================================================================================================
BDIR = ART / "base"


def train_base(cfg=BaseCfg(), threads=8):
    torch.set_num_threads(threads)
    seed_all(0)
    data = Moons()
    net = VelocityNet(cfg.width, cfg.depth, cfg.n_freq)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.0)
    ema = EMA(net, cfg.ema)
    log = CSVLog(BDIR / "train_log.csv")
    t0 = time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, cfg.steps, cfg.lr, cfg.lr_min, cfg.warmup)
        x0 = data.sample(cfg.batch)
        eps = torch.randn_like(x0)
        t = torch.rand(cfg.batch, 1)
        loss = ((net((1 - t) * x0 + t * eps, t) - (eps - x0)) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip)
        opt.step()
        ema.update(net)
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            log.add(step=step, loss=loss.item(), elapsed=time.time() - t0)
            print(f"[base] step {step:6d} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    log.save()
    save_net(BDIR / "base.pt", ema.shadow, train_cfg=asdict(cfg))
    torch.set_num_threads(1)
    return freeze(ema.shadow)


def load_base():
    return freeze(load_net(BDIR / "base.pt"))


@torch.no_grad()
def tilted(pool, R, beta, n, seed):
    """Importance resampling of base samples with weights exp(R / tau): samples of p*_tau ~ p_base exp(R / tau)."""
    w = torch.exp((R - R.max()) / beta)
    idx = torch.multinomial(w, n, replacement=False, generator=torch.Generator().manual_seed(seed))
    return pool[idx]


@torch.no_grad()
def prepare_refs(base, ecfg=EvalCfg(), threads=8):
    """Held-out data, the base model's K-step ODE samples (fresh noise) and the tilted targets for both rewards."""
    torch.set_num_threads(threads)
    data = Moons()
    A, A_lab = data.fixed(ecfg.n_ref, seed=1)
    B, _ = data.fixed(ecfg.n_ref, seed=2)
    d_ab, _ = nn_dist(B, A)
    tau = torch.quantile(d_ab, 0.99).item()
    out = dict(A=A, A_lab=A_lab, B=B, tau=tau, ref={}, pstar={}, inside={}, pool_stats={})
    for K in ecfg.ks:
        out["ref"][K] = ode_sample(base, cpu_randn((ecfg.n_ref, DIM), 200), K)
        pool = ode_sample(base, cpu_randn((ecfg.n_pool, DIM), 300), K)
        for kind in REWARD_KINDS:
            R = Reward(kind, data)(pool)
            for beta in ecfg.betas:
                out["pstar"][f"{kind}_K{K}_b{beta}"] = tilted(pool, R, beta, ecfg.n_ref, seed=301)
            if kind in REWARD_REGIONS:
                inside = pool[R > 0.5]
                out["inside"][f"{kind}_K{K}"] = inside[:ecfg.n_ref]
                out["pool_stats"][f"{kind}_K{K}"] = dict(p0=(R > 0.5).float().mean().item(), n_inside=len(inside))
    torch.save(out, BDIR / "refs.pt")
    torch.set_num_threads(1)
    return out


@torch.no_grad()
def evaluate_base(base, ecfg=EvalCfg(), sde_a=0.7):
    """E0: the base model with K = 8 and 16 Euler steps (ODE) and the FlowGRPO SDE, against held-out data; the
    reward it collects under both rewards; and the tilted targets p*_tau that KL-regularized RL would reach."""
    refs = torch.load(BDIR / "refs.pt")
    A, A_lab, B, tau = refs["A"], refs["A_lab"], refs["B"], refs["tau"]
    rewards = {k: Reward(k) for k in REWARD_KINDS}

    def row(x):
        r = dict(kl_data=knn_kl(x, A), kl_data_fwd=knn_kl(A, x), sw2=sw2(x, A, ecfg.n_proj),
                 p_high=p_upper(x, A, A_lab), off=off_manifold(x, A, tau), entropy=knn_entropy(x))
        r.update({f"reward_{k}": rw(x).mean().item() for k, rw in rewards.items()})
        return r

    eps = cpu_randn((ecfg.n_ref, DIM), 100)
    out = dict(tau=tau, data=row(B), rk4=row(rk4_sample(base, eps, ecfg.rk4)))
    show = dict(data=A.numpy(), rk4=rk4_sample(base, eps[:2000], ecfg.rk4).numpy())
    for K in ecfg.ks:
        x = ode_sample(base, eps, K)
        out[f"ode_K{K}"] = row(x)
        show[f"ode_K{K}"] = x[:2000].numpy()
        xs, _ = sde_sample(base, eps, K, sde_a, torch.Generator().manual_seed(7))
        out[f"sde_K{K}"] = row(xs)
        show[f"sde_K{K}"] = xs[:2000].numpy()
        out[f"self_K{K}"] = dict(kl_ref=knn_kl(x, refs["ref"][K]), kl_ref_fwd=knn_kl(refs["ref"][K], x))
        for key, xp in refs["pstar"].items():
            if key.split("_K")[1].startswith(f"{K}_"):
                out[f"pstar_{key}"] = row(xp)
                if K == 16:
                    show[f"pstar_{key}"] = xp[:2000].numpy()
    save_json(BDIR / "eval.json", out)
    np.savez_compressed(BDIR / "samples.npz", **show)
    return out


def print_base_table(ev=None):
    ev = ev or load_json(BDIR / "eval.json")
    cols = ("kl_data", "kl_data_fwd", "sw2", "p_high", "off", "reward_on", "reward_hack")
    print(f"{'':28s}" + "".join(f"{c:>13s}" for c in cols))
    for key in ["data", "rk4"] + [f"{s}_K{K}" for K in EvalCfg.ks for s in ("ode", "sde")] + \
               sorted(k for k in ev if k.startswith("pstar_") and "_K16_" in k):
        print(f"{key:28s}" + "".join(f"{ev[key][c]:13.3f}" for c in cols))


# ====================================================================================================
# x-space and the decoupled loss
#
# Every method below moves one differentiated point x_z and is specified by three detached anchors and three
# detached weights. Its gradient is
#
#     grad_theta L = 2 (d x_z / d theta)^T [ W_reg (x_z - x_reg)  -  W_rwd omega (x_rwd - x_base) ]
#                                            self-regression          reward augmentation
#
# and the loss with that gradient is W_reg |x_z - x_reg|^2 + W_rwd |x_z - sg(x_z + g)|^2 with
# g = omega (x_rwd - x_base). omega > 0 pulls x_z toward x_rwd, omega < 0 pushes it away.
# ====================================================================================================
def X(x_t, v, t, r=0.0):
    """Transport x_t with velocity v from level t to level r: X[x_t, v, r] = x_t - (t - r) v."""
    return x_t - (as_col(t, x_t) - as_col(r, x_t)) * v


@dataclass
class Points:
    x_z: torch.Tensor                 # the only tensor with a gradient
    x_reg: torch.Tensor = None        # None switches the self-regression off
    x_base: torch.Tensor = None       # None switches the reward augmentation off
    x_rwd: object = None              # a tuple of rewarded points for DiffusionOPSD's two branches


def _col(w, x):
    if not torch.is_tensor(w):
        return torch.full((x.shape[0], 1), float(w), dtype=x.dtype)
    return w.reshape(-1, 1).to(x.dtype)


def self_regression(x_z, x_reg, W_reg):
    return (_col(W_reg, x_z) * (x_z - x_reg) ** 2).sum(-1).mean()


def reward_augmentation(x_z, x_rwd, x_base, omega, W_rwd):
    g = (_col(omega, x_z) * (x_rwd - x_base)).detach()
    return (_col(W_rwd, x_z) * (x_z - (x_z + g).detach()) ** 2).sum(-1).mean()


def _branches(p, omega):
    if isinstance(p.x_rwd, tuple):
        return list(zip(p.x_rwd, omega))
    return [(p.x_rwd, omega)]


def decoupled_loss(p, W_reg, W_rwd, omega):
    loss = 0.0
    if p.x_reg is not None:
        loss = loss + self_regression(p.x_z, p.x_reg, W_reg)
    if p.x_base is not None:
        for x_rwd, om in _branches(p, omega):
            loss = loss + reward_augmentation(p.x_z, x_rwd, p.x_base, om, W_rwd)
    return loss


@torch.no_grad()
def forces(p, W_reg, W_rwd, omega):
    """The two vectors in the bracket of the gradient, as forces on x_z: gradient descent moves x_z along
    F_reg + F_rwd, with F_reg = -W_reg (x_z - x_reg) and F_rwd = W_rwd sum_k omega_k (x_rwd_k - x_base)."""
    xz = p.x_z.detach()
    F_reg = torch.zeros_like(xz) if p.x_reg is None else -_col(W_reg, xz) * (xz - p.x_reg)
    F_rwd = torch.zeros_like(xz)
    if p.x_base is not None:
        for x_rwd, om in _branches(p, omega):
            F_rwd = F_rwd + _col(W_rwd, xz) * _col(om, xz) * (x_rwd - p.x_base)
    return F_reg, F_rwd


def clip_gate(rho, A, eps):
    """Detached unclipped-gradient gate of the PPO surrogate -min(A rho, A clip(rho, 1 - eps, 1 + eps))."""
    return (((A > 0) & (rho <= 1 + eps)) | ((A < 0) & (rho >= 1 - eps))).to(rho.dtype)


# ====================================================================================================
# RL trainers
#
# One outer iteration of every trainer, with the method-specific stages as hooks:
#   1. rollout   the old policy samples groups of rollouts x_hat (ODE, or the SDE for FlowGRPO), detached
#   2. advantage the rewards become a group-normalized advantage A and the mixing weight r_hat
#   3. query     a fresh state per rollout: x_hat renoised to a level t, or a replayed SDE transition
#      anchors   the prediction x_z and the anchors x_reg, x_base, x_rwd
#      weights   W_reg, W_rwd and the signed scalar omega
#   4. loss      the decoupled loss (plus the optional velocity penalty), one optimizer step per query
#   5. refresh   the old policy becomes an EMA of the policy
# ====================================================================================================
@dataclass
class Batch:
    x_hat: torch.Tensor
    R: torch.Tensor
    A: torch.Tensor
    r_hat: torch.Tensor
    path: torch.Tensor = None          # SDE states [K + 1, B, 2], FlowGRPO only


@dataclass
class Query:
    x_t: torch.Tensor
    t: torch.Tensor
    x_hat: torch.Tensor
    A: torch.Tensor
    r_hat: torch.Tensor
    eps: torch.Tensor = None
    v_cond: torch.Tensor = None
    x_r: torch.Tensor = None           # FlowGRPO: the action, the next state of the transition
    r: torch.Tensor = None
    alpha: torch.Tensor = None
    b: torch.Tensor = None
    s: torch.Tensor = None
    v_th: torch.Tensor = None
    v_old: torch.Tensor = None
    x_old: torch.Tensor = None         # the old policy's counterpart of x_z
    extra: dict = field(default_factory=dict)


class RLTrainer:
    label = ""
    sampler = "ode"
    t_law = "uniform"        # or "small": t in [t_lo, t_small]
    omega_default = "raw"    # how the advantage enters omega: raw | clip

    def __init__(self, cfg, base, reward):
        self.cfg, self.reward, self.K = cfg, reward, cfg.k_roll
        self.policy = copy.deepcopy(base).train()
        for p in self.policy.parameters():
            p.requires_grad_(True)
        self.old = freeze(copy.deepcopy(base))
        self.ref = freeze(copy.deepcopy(base))
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)

    # ---------------------------------------------------------------- stage 1: rollout
    @torch.no_grad()
    def rollout(self, eps, generator=None):
        if self.sampler == "sde":
            x, path = sde_sample(self.old, eps, self.K, self.cfg.sde_a, generator)
        else:
            x, path = ode_sample(self.old, eps, self.K), None
        R = self.reward(x)
        A, r_hat = self.advantage(R)
        return Batch(x, R, A, r_hat, path)

    # ---------------------------------------------------------------- stage 2: advantage
    def advantage(self, R):
        """Per-group mean, batch standard deviation, clipped at adv_clip."""
        g = R.view(-1, self.cfg.group_size)
        A = ((g - g.mean(1, keepdim=True)) / (R.std() + 1e-4)).reshape(-1).clamp(-self.cfg.adv_clip, self.cfg.adv_clip)
        return A, 0.5 + 0.5 * A.clamp(-1, 1)

    def phi(self, A):
        """The advantage as it enters omega; the ablation flag --omega overrides the method's default."""
        kind = self.omega_default if self.cfg.omega == "default" else self.cfg.omega
        return {"raw": A, "clip": A.clamp(-1, 1), "sign": torch.sign(A), "pos": A.clamp_min(0), "neg": A.clamp_max(0)}[kind]

    # ---------------------------------------------------------------- stage 3: query, anchors, weights
    def draw_t(self, n):
        hi = self.cfg.t_small if self.t_law == "small" else self.cfg.t_hi
        return self.cfg.t_lo + (hi - self.cfg.t_lo) * torch.rand(n, 1)

    def query(self, b, t=None, eps=None, **_):
        n = len(b.x_hat)
        t = self.draw_t(n) if t is None else as_col(t, b.x_hat)
        eps = torch.randn_like(b.x_hat) if eps is None else eps
        x_t = (1 - t) * b.x_hat + t * eps
        return Query(x_t=x_t, t=t, x_hat=b.x_hat, A=b.A, r_hat=b.r_hat, eps=eps, v_cond=eps - b.x_hat)

    def fields(self, q):
        q.v_th = self.policy(q.x_t, q.t)
        with torch.no_grad():
            q.v_old = self.old(q.x_t, q.t)
        q.x_old = X(q.x_t, q.v_old, q.t)

    def anchors(self, q):
        raise NotImplementedError

    def weights(self, q, p):
        raise NotImplementedError

    def ablate(self, q, p, W_reg, W_rwd, omega):
        c = self.cfg
        if c.w_reg == "0":
            p.x_reg = None
        elif c.w_reg == "old":
            p.x_reg, W_reg = q.x_old, W_rwd
        if c.base == "moving":
            p.x_base = p.x_z.detach()
        elif c.base == "old":
            p.x_base = q.x_old
        return p, W_reg, W_rwd, omega

    def points(self, q):
        self.fields(q)
        p = self.anchors(q)
        W_reg, W_rwd, omega = self.weights(q, p)
        return self.ablate(q, p, W_reg, W_rwd, omega)

    # ---------------------------------------------------------------- stage 4: loss
    def loss(self, p, W_reg, W_rwd, omega):
        return decoupled_loss(p, W_reg, W_rwd, omega)

    def kl(self, q):
        """lam |v_theta - v_ref|^2 = (lam / t^2) |x_z - X[x_t, v_ref, 0]|^2: a self-regression toward the reference."""
        net = self.ref if self.cfg.kl_to == "ref" else self.old
        with torch.no_grad():
            v = net(q.x_t, q.t)
        return self.cfg.lam_kl * ((q.v_th - v) ** 2).sum(-1).mean()

    def original_loss(self, q):
        """The method's loss in its own space (likelihood ratio, velocity regression, reward), for the gradient check."""
        raise NotImplementedError

    # ---------------------------------------------------------------- one outer iteration
    def step(self, it, eps):
        b = self.rollout(eps)
        acc = defaultdict(float)
        for _ in range(self.cfg.n_inner):
            q = self.query(b)
            p, W_reg, W_rwd, omega = self.points(q)
            loss = self.loss(p, W_reg, W_rwd, omega)
            if self.cfg.lam_kl > 0:
                loss = loss + self.kl(q)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.clip)
            self.opt.step()
            F_reg, F_rwd = forces(p, W_reg, W_rwd, omega)
            om = omega[0] if isinstance(omega, tuple) else omega
            acc["loss"] += loss.item()
            acc["grad_norm"] += gn.item()
            acc["f_reg"] += F_reg.norm(dim=-1).mean().item()
            acc["f_rwd"] += F_rwd.norm(dim=-1).mean().item()
            acc["omega_pos"] += (_col(om, p.x_z) > 0).float().mean().item()
            acc["drift"] += (p.x_z.detach() - q.x_old).norm(dim=-1).mean().item()
            for k, v in q.extra.items():
                if k in ("rho", "chi"):
                    acc[k] += v.float().mean().item()
        self.refresh_old(it)
        out = {k: v / self.cfg.n_inner for k, v in acc.items()}
        g = b.R.view(-1, self.cfg.group_size)
        # A group whose rollouts all have the same reward has A = 0 and gives no signal.
        out.update(reward_rollout=b.R.mean().item(), informative=(g.max(1).values > g.min(1).values).float().mean().item())
        return out

    # ---------------------------------------------------------------- stage 5: refresh the old policy
    def ema_decay(self, it):
        return min(self.cfg.ema_rate * it, self.cfg.ema_cap)

    @torch.no_grad()
    def refresh_old(self, it):
        eta = self.ema_decay(it)
        for o, p in zip(self.old.parameters(), self.policy.parameters()):
            o.mul_(eta).add_(p.detach(), alpha=1 - eta)


class FlowGRPO(RLTrainer):
    """PPO on the Gaussian transitions of the SDE sampler. x_z is the transition mean at level r (FlowGRPO's
    mu_theta), the rewarded point is the action x_r that the sampler took, the base anchor is sg(x_z)."""
    label = "FlowGRPO"
    sampler = "sde"

    def query(self, b, k=None, **_):
        n, K = len(b.x_hat), self.K
        k = torch.randint(K, (n,)) if k is None else torch.full((n,), int(k))
        ts = torch.tensor(time_grid(K))
        t, r = ts[k][:, None], ts[k + 1][:, None]
        i = torch.arange(n)
        alpha, bb, s = sde_coeffs(t, r, K, self.cfg.sde_a)
        return Query(x_t=b.path[k, i], t=t, r=r, x_r=b.path[k + 1, i], x_hat=b.x_hat, A=b.A, r_hat=b.r_hat,
                     alpha=alpha, b=bb, s=s)

    def fields(self, q):
        q.v_th = self.policy(q.x_t, q.t)
        with torch.no_grad():
            q.v_old = self.old(q.x_t, q.t)
        q.x_old = q.alpha * q.x_t - q.b * q.v_old

    def anchors(self, q):
        x_z = q.alpha * q.x_t - q.b * q.v_th
        return Points(x_z=x_z, x_reg=None, x_base=x_z.detach(), x_rwd=q.x_r)

    def weights(self, q, p):
        s2 = q.s[:, 0] ** 2
        l_new = ((p.x_z.detach() - q.x_r) ** 2).sum(-1)
        l_old = ((q.x_old - q.x_r) ** 2).sum(-1)
        rho = torch.exp((l_old - l_new) / (2 * s2))
        A = self.phi(q.A)
        chi = clip_gate(rho, A, self.cfg.clip_eps)
        q.extra.update(rho=rho, chi=chi)
        return 0.0, rho, chi * A / (2 * s2)

    def original_loss(self, q):
        x_z = q.alpha * q.x_t - q.b * self.policy(q.x_t, q.t)
        s2 = q.s[:, 0] ** 2
        rho = torch.exp((((q.x_old - q.x_r) ** 2).sum(-1) - ((x_z - q.x_r) ** 2).sum(-1)) / (2 * s2))
        e = self.cfg.clip_eps
        return -torch.min(q.A * rho, q.A * rho.clamp(1 - e, 1 + e)).mean()


class AWM(RLTrainer):
    """Advantage-weighted flow matching, A |v_theta - v_cond|^2, i.e. (A / t^2) |x_z - x_hat|^2 in x-space."""
    label = "AWM"

    def anchors(self, q):
        x_z = X(q.x_t, q.v_th, q.t)
        return Points(x_z=x_z, x_reg=None, x_base=x_z.detach(), x_rwd=q.x_hat)

    def weights(self, q, p):
        if self.cfg.weight_norm == "adaptive":
            gamma = (p.x_z.detach() - q.x_hat).abs().mean(-1).clamp_min(1e-5)
            return 0.0, 1.0 / gamma, self.phi(q.A)
        return 0.0, 1.0 / q.t[:, 0] ** 2, self.phi(q.A)

    def original_loss(self, q):
        v = self.policy(q.x_t, q.t)
        if self.cfg.weight_norm == "adaptive":
            x_z = X(q.x_t, v, q.t)
            gamma = (x_z - q.x_hat).detach().abs().mean(-1).clamp_min(1e-5)
            return (q.A * ((x_z - q.x_hat) ** 2).sum(-1) / gamma).mean()
        return (q.A * ((v - q.v_cond) ** 2).sum(-1)).mean()


class DiffusionNFT(RLTrainer):
    """Two implicit policies v^(+-) = (1 -+ beta) v_old +- beta v_theta regressed onto v_cond with weights r_hat and
    1 - r_hat. In x-space: self-regression toward x_old and a fixed displacement omega (x_hat - x_old)."""
    label = "DiffusionNFT"
    omega_default = "clip"

    def anchors(self, q):
        x_z = X(q.x_t, q.v_th, q.t)
        return Points(x_z=x_z, x_reg=q.x_old, x_base=q.x_old, x_rwd=q.x_hat)

    def loss_scale(self):
        """1 for the derivation; 1 / beta for the convention of the official code, which divides the loss by beta."""
        return 1.0 if self.cfg.nft_weight == "derivation" else 1.0 / self.cfg.beta

    def weights(self, q, p):
        s, beta = self.loss_scale(), self.cfg.beta
        if self.cfg.weight_norm == "adaptive":
            # a_+- = r_hat / gamma_+, (1 - r_hat) / gamma_-; at theta = theta_old gamma_+ = gamma_-, so omega is
            # clip(A, -1, 1) / beta as with the theoretical weight, and only W changes, from beta^2 / t^2 to beta^2 / gamma.
            dev = p.x_z.detach() - q.x_old
            g_pos = (q.x_old + beta * dev - q.x_hat).abs().mean(-1).clamp_min(1e-5)
            g_neg = (q.x_old - beta * dev - q.x_hat).abs().mean(-1).clamp_min(1e-5)
            a_pos, a_neg = q.r_hat / g_pos, (1 - q.r_hat) / g_neg
            W = s * beta ** 2 * (a_pos + a_neg)
            # An --omega ablation keeps the adaptive weight and replaces the scalar, as with the weight 1 / t^2.
            omega = (a_pos - a_neg) / (beta * (a_pos + a_neg)) if self.cfg.omega == "default" else self.phi(q.A) / beta
            return W, W, omega
        W = s * beta ** 2 / q.t[:, 0] ** 2
        return W, W, self.phi(q.A) / beta

    def original_loss(self, q):
        v, beta = self.policy(q.x_t, q.t), self.cfg.beta
        v_pos = (1 - beta) * q.v_old + beta * v
        v_neg = (1 + beta) * q.v_old - beta * v
        if self.cfg.weight_norm == "adaptive":
            x_pos, x_neg = X(q.x_t, v_pos, q.t), X(q.x_t, v_neg, q.t)
            gamma = lambda x: (x - q.x_hat).detach().abs().mean(-1).clamp_min(1e-5)
            return self.loss_scale() * (q.r_hat * ((x_pos - q.x_hat) ** 2).sum(-1) / gamma(x_pos)
                                        + (1 - q.r_hat) * ((x_neg - q.x_hat) ** 2).sum(-1) / gamma(x_neg)).mean()
        return self.loss_scale() * (q.r_hat * ((v_pos - q.v_cond) ** 2).sum(-1)
                                    + (1 - q.r_hat) * ((v_neg - q.v_cond) ** 2).sum(-1)).mean()


class DiffusionOPSD(DiffusionNFT):
    """DiffusionNFT's two branches regressed onto points constructed from x_old by normalized reward-gradient steps,
    one ascending (x_+) and one descending (x_-). Both branches move x_z along +grad R.

    With normalized steps and adaptive normalizers, |grad R| is lost twice: the steps are normalized, and the branch normalizers gamma ~ |x_+- - x_old|
    divide the remaining step length out, so the force on x_z has the same length for every sample. With
    opsd_step="raw" and opsd_gamma="const" the force is proportional to grad R, as in ReFL."""
    label = "DiffusionOPSD"
    t_law = "small"
    directions = (+1, -1)

    def targets(self, x0, M):
        radius = self.cfg.kappa
        h = self.cfg.eta * radius / M
        out = []
        for d in self.directions:
            x = x0.clone()
            for _ in range(M):
                g = self.reward.grad(x)
                if self.cfg.opsd_step == "norm":
                    g = g / (g.norm(dim=-1, keepdim=True) + 1e-12)
                x = x + d * h * g
                disp = x - x0
                x = x0 + disp * (radius / (disp.norm(dim=-1, keepdim=True) + 1e-12)).clamp(max=1.0)
            out.append(x)
        return tuple(out)

    def gamma(self, residual):
        """The detached normalizer of a branch: its mean absolute residual, or the step budget eta kappa."""
        if self.cfg.opsd_gamma == "const":
            return torch.full(residual.shape[:1], self.cfg.eta * self.cfg.kappa, dtype=residual.dtype)
        return residual.abs().mean(-1).clamp_min(1e-5)

    def anchors(self, q):
        x_z = X(q.x_t, q.v_th, q.t)
        return Points(x_z=x_z, x_reg=q.x_old, x_base=q.x_old, x_rwd=self.targets(q.x_old, self.cfg.m_tgt))

    def branch_weights(self, q, p):
        """a_+- = r_hat / gamma_+, (1 - r_hat) / gamma_-, with gamma the detached mean absolute residual of a branch."""
        beta, dev = self.cfg.beta, p.x_z.detach() - q.x_old
        x_pos, x_neg = p.x_rwd
        g_pos = self.gamma(q.x_old + beta * dev - x_pos)
        g_neg = self.gamma(q.x_old - beta * dev - x_neg)
        return q.r_hat / g_pos, (1 - q.r_hat) / g_neg

    def weights(self, q, p):
        a_pos, a_neg = self.branch_weights(q, p)
        q.extra.update(a_pos=a_pos, a_neg=a_neg, x_pm=p.x_rwd)
        W = self.cfg.beta ** 2 * (a_pos + a_neg)
        s = self.cfg.beta * (a_pos + a_neg)
        return W, W, (a_pos / s, -a_neg / s)

    def original_loss(self, q):
        x_z, beta = X(q.x_t, self.policy(q.x_t, q.t), q.t), self.cfg.beta
        dev = x_z - q.x_old
        (x_pos, x_neg), a_pos, a_neg = q.extra["x_pm"], q.extra["a_pos"], q.extra["a_neg"]
        return (a_pos * ((q.x_old + beta * dev - x_pos) ** 2).sum(-1)
                + a_neg * ((q.x_old - beta * dev - x_neg) ** 2).sum(-1)).mean()


class ReFL(RLTrainer):
    """Maximize R at the one-step clean prediction from a renoised rollout: L = -lambda R(x_z). In x-space the
    rewarded point is sg(x_z) + grad R(sg(x_z)), measured from the moving base anchor sg(x_z)."""
    label = "ReFL"
    t_law = "small"

    def anchors(self, q):
        x_z = X(q.x_t, q.v_th, q.t)
        xs = x_z.detach()
        return Points(x_z=x_z, x_reg=None, x_base=xs, x_rwd=xs + self.reward.grad(xs))

    def weights(self, q, p):
        n = len(q.t)
        return 0.0, torch.ones(n), torch.full((n,), self.cfg.refl_lambda / 2)

    def original_loss(self, q):
        x_z = X(q.x_t, self.policy(q.x_t, q.t), q.t)
        return -self.cfg.refl_lambda * self.reward(x_z).mean()


class ReFLProxy(DiffusionOPSD):
    """DiffusionOPSD with one ascent step, no descent branch, no self-regression and r_hat = 1, and an old policy
    copied every iteration: a detached proxy of ReFL."""
    label = "ReFL (OPSD proxy)"
    directions = (+1,)

    def anchors(self, q):
        x_z = X(q.x_t, q.v_th, q.t)
        return Points(x_z=x_z, x_reg=None, x_base=q.x_old, x_rwd=self.targets(q.x_old, 1))

    def weights(self, q, p):
        beta = self.cfg.beta
        g_pos = self.gamma(q.x_old + beta * (p.x_z.detach() - q.x_old) - p.x_rwd[0])
        return 0.0, beta ** 2 / g_pos, (torch.full_like(g_pos, 1 / beta),)

    def ema_decay(self, it):
        return 0.0


METHODS = {"grpo": FlowGRPO, "awm": AWM, "nft": DiffusionNFT, "opsd": DiffusionOPSD, "refl": ReFL,
           "refl-proxy": ReFLProxy}
MAIN = ("grpo", "awm", "nft", "opsd", "refl")
# The runs shown in the main comparison: DiffusionOPSD with the settings of Section 5.4 (OPSD_SETTINGS).
MAIN_SHOW = ("grpo", "awm", "nft", "opsd+tuned", "refl")
LABELS = {k: v.label for k, v in METHODS.items()}


# ====================================================================================================
# gradient check: the decoupled loss has exactly the gradient of each method's own loss
# ====================================================================================================
def gradient_check(seed=0):
    """In float64, on one batch with the policy perturbed away from the old policy (so that FlowGRPO's ratio and
    DiffusionNFT's self-regression are active): relative difference between the gradients of the original loss
    and of the decoupled loss, for every method and for the velocity penalty."""
    torch.set_default_dtype(torch.float64)
    try:
        base = load_base().double()
        reward = Reward("on")
        reward.mu, reward.a = reward.mu.double(), reward.a.double()
        # A small clip radius, so that the gate of FlowGRPO's clipped surrogate is exercised on part of the batch.
        cfg = RLCfg(k_roll=8, groups=8, group_size=16, clip_eps=0.02)
        rows = []

        def rel(g1, g2):
            a, b = torch.cat([x.reshape(-1) for x in g1]), torch.cat([x.reshape(-1) for x in g2])
            return ((a - b).norm() / b.norm()).item(), b.norm().item()

        variants = [(name, LABELS[name], cfg) for name in MAIN]
        variants.insert(3, ("nft", "DiffusionNFT, weight of the code",
                            replace(cfg, beta=0.1, nft_weight="code")))
        variants.insert(4, ("nft", "DiffusionNFT, adaptive weights", replace(cfg, weight_norm="adaptive")))
        variants.insert(2, ("awm", "AWM, adaptive weight", replace(cfg, weight_norm="adaptive")))
        for name, label, vcfg in variants:
            seed_all(seed)
            tr = METHODS[name](vcfg, base, reward)
            with torch.no_grad():
                for p in tr.policy.parameters():
                    p.add_(0.05 * p.abs().mean() * torch.randn_like(p))
            b = tr.rollout(torch.randn(128, DIM, dtype=torch.float64))
            q = tr.query(b)
            p, W_reg, W_rwd, omega = tr.points(q)
            params = list(tr.policy.parameters())
            g_dec = torch.autograd.grad(tr.loss(p, W_reg, W_rwd, omega), params)
            g_org = torch.autograd.grad(tr.original_loss(q), params)
            err, norm = rel(g_dec, g_org)
            extra = dict(clipped=1 - q.extra["chi"][q.A != 0].mean().item()) if "chi" in q.extra else {}
            rows.append(dict(method=label, rel_err=err, grad_norm=norm, **extra))
        # The velocity penalty as a self-regression toward the reference prediction.
        tr = DiffusionNFT(cfg, base, reward)
        with torch.no_grad():
            for p in tr.policy.parameters():
                p.add_(0.01 * p.abs().mean() * torch.randn_like(p))
        q = tr.query(tr.rollout(torch.randn(128, DIM, dtype=torch.float64)))
        tr.fields(q)
        params = list(tr.policy.parameters())
        cfg.lam_kl = 1.0
        g_org = torch.autograd.grad(tr.kl(q), params)
        x_z = X(q.x_t, tr.policy(q.x_t, q.t), q.t)
        x_ref = X(q.x_t, tr.ref(q.x_t, q.t), q.t)
        g_dec = torch.autograd.grad(self_regression(x_z, x_ref, 1.0 / q.t[:, 0] ** 2), params)
        err, norm = rel(g_dec, g_org)
        rows.append(dict(method="velocity penalty", rel_err=err, grad_norm=norm))
        # ReFL against its DiffusionOPSD proxy at theta = theta_old: per-sample x-space directions, the spread of the
        # per-sample force lengths relative to |grad R|, and the parameter gradients. With normalized steps and the
        # adaptive normalizer, and with raw steps and a fixed normalizer (inside the trust radius: kappa 0.2, eta 0.5).
        def compare(pcfg):
            seed_all(seed)
            tr_refl, tr_prox = ReFL(pcfg, base, reward), ReFLProxy(pcfg, base, reward)
            b = tr_refl.rollout(torch.randn(128, DIM, dtype=torch.float64))
            q1 = tr_refl.query(b)
            q2 = tr_prox.query(b, t=q1.t, eps=q1.eps)
            p1, *w1 = tr_refl.points(q1)
            p2, *w2 = tr_prox.points(q2)
            F1, F2 = forces(p1, *w1)[1], forces(p2, *w2)[1]
            ratio = F2.norm(dim=-1) / F1.norm(dim=-1)
            g1 = torch.autograd.grad(tr_refl.loss(p1, *w1), list(tr_refl.policy.parameters()))
            g2 = torch.autograd.grad(tr_prox.loss(p2, *w2), list(tr_prox.policy.parameters()))
            a, c = torch.cat([x.reshape(-1) for x in g1]), torch.cat([x.reshape(-1) for x in g2])
            return dict(min_cos_x=torch.nn.functional.cosine_similarity(F1, F2, dim=-1).min().item(),
                        length_ratio_spread=(ratio.max() / ratio.min()).item(),
                        cos_theta=(a @ c / (a.norm() * c.norm())).item())

        out = dict(rows=rows, refl_proxy=compare(cfg),
                   refl_proxy_raw=compare(replace(cfg, kappa=0.2, eta=0.5, opsd_step="raw", opsd_gamma="const")))
    finally:
        torch.set_default_dtype(torch.float32)
    save_json(ART / "gradient_check.json", out)
    return out


# ====================================================================================================
# training driver: one run of one method, its snapshots and its final evaluation
# ====================================================================================================
RUNS = ART / "runs"


def run_dir(cfg):
    return RUNS / cfg.group / run_name(cfg.method, cfg.tag) / f"seed{cfg.seed}"


@torch.no_grad()
def visual(trainer, eps_vis, eps_q, seed):
    """Stage 3 on a fixed visual batch: rollouts of the current old policy from fixed noises, queried at level t_vis
    (FlowGRPO: the replayed transition that starts nearest t_vis). Returns the points and the two forces."""
    b = trainer.rollout(eps_vis, generator=torch.Generator().manual_seed(seed))
    k = int(round((1 - trainer.cfg.t_vis) * trainer.K))
    q = trainer.query(b, t=trainer.cfg.t_vis, eps=eps_q, k=k)
    p, W_reg, W_rwd, omega = trainer.points(q)
    F_reg, F_rwd = forces(p, W_reg, W_rwd, omega)
    nan = torch.full_like(p.x_z, float("nan"))
    rw = p.x_rwd if isinstance(p.x_rwd, tuple) else (p.x_rwd,)
    om = omega if isinstance(omega, tuple) else (omega,)
    return dict(x_hat=b.x_hat, x_t=q.x_t, x_z=p.x_z.detach(), x_old=q.x_old,
                x_reg=nan if p.x_reg is None else p.x_reg, x_base=nan if p.x_base is None else p.x_base,
                x_rwd=rw[0], x_rwd2=rw[1] if len(rw) > 1 else nan, F_reg=F_reg, F_rwd=F_rwd,
                omega=_col(om[0], p.x_z)[:, 0], omega2=_col(om[1], p.x_z)[:, 0] if len(om) > 1 else nan[:, 0],
                A=b.A, R=b.R)


def train_rl(cfg, ecfg=EvalCfg()):
    seed_all(cfg.seed)
    out = run_dir(cfg)
    save_json(out / "config.json", asdict(cfg))
    reward = Reward(cfg.reward)
    ctx = EvalCtx(cfg.reward)
    trainer = METHODS[cfg.method](cfg, load_base(), reward)
    eps_eval = cpu_randn((ecfg.n, DIM), 4242)
    eps_vis, eps_q = cpu_randn((cfg.n_vis, DIM), 4343), cpu_randn((cfg.n_vis, DIM), 4344)
    log, quick = CSVLog(out / "train_log.csv"), CSVLog(out / "quick_log.csv")
    snaps = defaultdict(list)
    B = cfg.groups * cfg.group_size
    t0 = time.time()
    for it in range(cfg.iters + 1):
        if it % cfg.eval_every == 0 or it == cfg.iters:
            snaps["steps"].append(it)
            row = dict(it=it)
            for K in ecfg.ks:
                x = ode_sample(trainer.policy, eps_eval, K)
                snaps[f"k{K}"].append(x.numpy().astype(np.float32))
                for m, v in ctx.metrics(x, K).items():
                    snaps[f"{m}_k{K}"].append(v)
                    row[f"{m}_k{K}"] = v
            for k, v in visual(trainer, eps_vis, eps_q, cfg.seed + 77).items():
                snaps[f"vis__{k}"].append(v.numpy().astype(np.float32))
            quick.add(**row, elapsed=time.time() - t0)
            print(f"[{run_name(cfg.method, cfg.tag)} s{cfg.seed}] it {it:4d}  reward {row['reward_k16']:.3f}  "
                  f"p_high {row['p_high_k16']:.3f}  kl_ref {row['kl_ref_k16']:.3f}  off {row['off_k16']:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if it == cfg.iters:
            break
        stats = trainer.step(it, torch.randn(B, DIM))
        log.add(it=it, **stats)
    log.save()
    quick.save()
    np.savez_compressed(out / "snapshots.npz", **{k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v)
                                                for k, v in snaps.items()})
    final = {}
    eps_f = cpu_randn((ecfg.n_final, DIM), 4545)
    with torch.no_grad():
        for K in ecfg.ks:
            final.update({f"{m}_k{K}": v for m, v in ctx.metrics(ode_sample(trainer.policy, eps_f, K), K).items()})
    final["elapsed"] = time.time() - t0
    save_net(out / "policy.pt", trainer.policy)
    save_json(out / "final.json", final)
    return final


def parse_cfg(argv):
    p = argparse.ArgumentParser()
    for f in fields(RLCfg):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    return RLCfg(**vars(p.parse_args(argv)))


# ====================================================================================================
# exports: the snapshots and final metrics of every seed of a group of runs, and the tables of the post
# ====================================================================================================
def load_group(group, runs):
    """d[run] = dict(steps, clouds k8/k16 of seed 0, metrics [seeds, snapshots], vis__* of seed 0, final [seeds])."""
    out = {}
    for run in runs:
        seeds = sorted((RUNS / group / run).glob("seed*"))
        seeds = [s for s in seeds if (s / "final.json").exists()]
        snaps = [np.load(s / "snapshots.npz") for s in seeds]
        s0 = snaps[0]
        d = dict(steps=s0["steps"], n_seeds=len(seeds))
        for key in s0.files:
            if key.startswith("vis__") or key in ("k8", "k16"):
                d[key] = s0[key]
        for K in EvalCfg.ks:
            for m in METRICS:
                if f"{m}_k{K}" in s0.files:
                    d[f"{m}_k{K}"] = np.stack([s[f"{m}_k{K}"] for s in snaps])
        finals = [load_json(s / "final.json") for s in seeds]
        d["final"] = {k: np.array([f[k] for f in finals]) for k in finals[0]}
        logs = [read_csv(s / "train_log.csv") for s in seeds]
        d["log"] = {k: np.array([[row[k] for row in lg] for lg in logs]) for k in logs[0][0]
                    if all(isinstance(row[k], float) for lg in logs for row in lg)}
        out[run] = d
    return out


RUN_LABELS = {}


def run_label(run):
    """DiffusionOPSD with OPSD_SETTINGS (tag "tuned") is plain DiffusionOPSD."""
    if run in RUN_LABELS:
        return RUN_LABELS[run]
    m, _, tag = run.partition("+")
    if m == "opsd" and tag.startswith("tuned"):
        tag = tag[len("tuned"):].lstrip("-")
    return LABELS.get(m, m) + (f" +{tag}" if tag else "")


def with_tag(run, tag):
    """The run name of `run` with one more tag, e.g. nft -> nft+kl0.1 and opsd+tuned -> opsd+tuned-kl0.1."""
    return f"{run}-{tag}" if "+" in run else f"{run}+{tag}"


def kl_budget_table(group="main_k16", runs=None, budgets=(0.3, 1, 3), K=16, n_pool=100_000):
    """Reward of each training trajectory (mean over seeds) when it first spends a given KL(model || base),
    linearly interpolated between evaluations, next to the exact frontier of the tilted targets."""
    runs = list(runs or MAIN_SHOW)
    d = load_group(group, runs)
    base = load_base()
    R = Reward("on")(ode_sample(base, cpu_randn((n_pool, DIM), 300), K)).double()
    fr = []
    for tau in np.logspace(-2.3, 1, 400):
        w = torch.softmax(R / tau, 0)
        er = (w * R).sum().item()
        fr.append((er / tau - (torch.logsumexp(R / tau, 0) - math.log(len(R))).item(), er))
    fr = np.array(sorted(fr))

    def first(kl, rw, b):
        i = int(np.argmax(kl >= b))
        if kl[i] < b:
            return float("nan")
        if i == 0:
            return rw[0]
        return rw[i - 1] + (b - kl[i - 1]) / (kl[i] - kl[i - 1]) * (rw[i] - rw[i - 1])

    lines = ["| KL(model ‖ base) | frontier | " + " | ".join(run_label(r) for r in runs) + " |",
             "|---" * (len(runs) + 2) + "|"]
    for b in budgets:
        cells = [f"{first(d[r][f'kl_ref_k{K}'].mean(0), d[r][f'reward_k{K}'].mean(0), b):.2f}" for r in runs]
        lines.append(f"| {b:g} nat{'s' if b != 1 else ''} | {np.interp(b, fr[:, 0], fr[:, 1]):.2f} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def table(group, runs, K=16, cols=("reward", "p_high", "kl_ref", "kl_ref_fwd", "kl_star", "off"), labels=None):
    """Markdown table of the final metrics (4000 samples, mean +- sd over seeds)."""
    d = load_group(group, runs)
    names = dict(reward="reward", p_high="mass on high moon", kl_ref="KL(model || base)",
                 kl_ref_fwd="KL(base || model)", kl_star="KL(model || p*)", off="off-manifold", entropy="entropy",
                 kl_in="KL inside the region")
    lines = ["| method | " + " | ".join(names[c] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for run in runs:
        f = d[run]["final"]
        cells = [f"{f[f'{c}_k{K}'].mean():.3f} ± {f[f'{c}_k{K}'].std():.3f}" for c in cols]
        lines.append(f"| {(labels or {}).get(run, run_label(run))} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def base_table():
    ev = load_json(BDIR / "eval.json")
    rows = [("held-out data", "data"), ("RK4, 100 steps", "rk4"), ("ODE, 8 Euler steps", "ode_K8"),
            ("ODE, 16 Euler steps", "ode_K16"), ("SDE (FlowGRPO), 8 steps", "sde_K8"),
            ("SDE (FlowGRPO), 16 steps", "sde_K16")]
    rows += [(f"tilted p*, tau = {b}", f"pstar_on_K16_b{b}") for b in EvalCfg.betas]
    rows += [(f"tilted p* (off-manifold reward), tau = {EvalCfg.beta_star}", f"pstar_hack_K16_b{EvalCfg.beta_star}")]
    cols = [("KL(samples || data)", "kl_data"), ("KL(data || samples)", "kl_data_fwd"), ("SW2", "sw2"),
            ("mass on high moon", "p_high"), ("off-manifold", "off"), ("reward", "reward_on"),
            ("off-manifold reward", "reward_hack")]
    lines = ["| samples | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, key in rows:
        lines.append(f"| {name} | " + " | ".join(f"{ev[key][k]:.3f}" for _, k in cols) + " |")
    return "\n".join(lines)


# ====================================================================================================
# figures and animations
# ====================================================================================================
OUT = MATERIALS
# The reward is drawn as a yellow-green gradient, so no method is drawn in green.
COLORS = {"grpo": "#D62728", "awm": "#FF7F0E", "nft": "#E377C2", "opsd": "#9467BD", "refl": "#1F77B4",
          "refl-proxy": "#17BECF"}
C_DATA, C_POS, C_NEG, C_REG = "#6F6F6F", "#1F77B4", "#E8743B", "#7F7F7F"
C_RWD, C_LINES, C_PSTAR = "#F2B701", "#1B5E20", "#C2185B"
XLIM, YLIM = (-2.45, 2.45), (-1.75, 1.95)
REWARD_CMAP, REWARD_LEVELS = "YlGn", (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def color_of(run):
    return COLORS.get(run.split("+")[0], "k")


def grab(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def write(frames, name, fps=6, hold=10):
    frames = frames + [frames[-1]] * hold
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(OUT / f"{name}.gif", save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0,
                 optimize=True)
    h, w = (s - s % 2 for s in frames[0].shape[:2])
    with av.open(str(OUT / f"{name}.mp4"), "w") as box:
        stream = box.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f[:h, :w], format="rgb24")):
                box.mux(packet)
        for packet in stream.encode():
            box.mux(packet)
    print(f"[anim] {OUT / name}.gif / .mp4 ({len(frames)} frames)", flush=True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {OUT / name}.png", flush=True)


def plane(ax, title=None, lim=(XLIM, YLIM)):
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.85")
    if title:
        ax.set_title(title, fontsize=9)


_GRID = None


REWARD_EXTENT = (-4.0, 4.0, -3.5, 3.5)


def reward_contours(ax, kind="on", alpha=1.0):
    """The reward as a gradient (yellow to green) with contour lines every 0.1, and its two peaks as stars."""
    global _GRID
    if _GRID is None:
        x0, x1, y0, y1 = REWARD_EXTENT
        gx, gy = np.meshgrid(np.linspace(x0, x1, 480), np.linspace(y0, y1, 420))
        _GRID = (gx, gy, torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32))
    gx, gy, pts = _GRID
    R = Reward(kind)(pts).numpy().reshape(gx.shape)
    discrete = kind in REWARD_REGIONS
    im = ax.imshow(R, extent=REWARD_EXTENT, origin="lower", cmap=REWARD_CMAP, vmin=0, vmax=1.8 if discrete else 1.05,
                   alpha=0.8 * alpha, interpolation="bilinear", aspect="auto", zorder=0)
    ax.contour(gx, gy, R, levels=(0.5,) if discrete else REWARD_LEVELS, colors=C_LINES,
               linewidths=1.0 if discrete else 0.55, alpha=(0.8 if discrete else 0.55) * alpha, zorder=0.5)
    rw = Reward(kind)
    mu = rw.mu.numpy()
    ax.scatter(mu[:, 0], mu[:, 1], marker="*", s=[95, 50][:len(mu)], c="white", edgecolors=C_LINES, linewidths=0.8,
               zorder=3)
    return im


def dots(ax, x, c, s=1.5, alpha=0.5, z=1):
    ax.scatter(x[:, 0], x[:, 1], s=s, c=c, alpha=alpha, lw=0, zorder=z)


def data_ref(n=2000):
    return torch.load(BDIR / "refs.pt")["A"][:n].numpy()


def arrow(ax, p, q, c, lw=1.8, z=5, ls="-"):
    ax.annotate("", xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=11, ls=ls))


def fig_reward(name="reward_landscape"):
    """E0: the reward, the base model's 16-step samples and the tilted targets p*_0.2 of both rewards."""
    s = np.load(BDIR / "samples.npz")
    ev = load_json(BDIR / "eval.json")
    b = EvalCfg.beta_star
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.3), layout="constrained")
    cs = reward_contours(axs[0], "on")
    dots(axs[0], s["data"], "#4C72B0", s=1.2, alpha=0.35)
    plane(axs[0], "(a) reward R(x) and the data")
    fig.colorbar(cs, ax=axs[0], shrink=0.75, label="R(x)")
    reward_contours(axs[1], "on")
    dots(axs[1], s["ode_K16"], "k", s=1.5, alpha=0.45)
    e = ev["ode_K16"]
    plane(axs[1], f"(b) base model, 16 Euler steps\nmean reward {e['reward_on']:.2f}, "
                  f"mass on high moon {e['p_high']:.2f}")
    reward_contours(axs[2], "on")
    dots(axs[2], s[f"pstar_on_K16_b{b}"], C_PSTAR, s=1.5, alpha=0.5)
    e = ev[f"pstar_on_K16_b{b}"]
    plane(axs[2], f"(c) tilted target p* ~ p_base exp(R / {b})\nmean reward {e['reward_on']:.2f}, "
                  f"mass on high moon {e['p_high']:.2f}")
    reward_contours(axs[3], "hack")
    dots(axs[3], s[f"pstar_hack_K16_b{b}"], C_PSTAR, s=1.5, alpha=0.5)
    e = ev[f"pstar_hack_K16_b{b}"]
    plane(axs[3], f"(d) off-manifold reward and its p* (tau = {b})\nmean reward {e['reward_hack']:.2f}, "
                  f"off-manifold {e['off']:.3f}")
    save(fig, name)


def _band(ax, steps, y, c, label, ls="-", lw=1.6):
    m = y.mean(0)
    ax.plot(steps, m, c=c, lw=lw, ls=ls, label=label)
    if len(y) > 1:
        ax.fill_between(steps, y.min(0), y.max(0), color=c, alpha=0.15, lw=0)


CURVE_TITLES = dict(reward="mean reward", p_high="mass on the high moon", kl_ref="KL(model || base)",
                    kl_ref_fwd="KL(base || model)", kl_star="KL(model || p*)", off="off-manifold fraction",
                    entropy="entropy (nats)", kl_data="KL(model || data)")


def fig_curves(group, runs, name, K=16, metrics=("reward", "p_high", "kl_ref", "off"), labels=None, styles=None):
    d = load_group(group, runs)
    fig, axs = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), layout="constrained")
    for ax, m in zip(np.atleast_1d(axs), metrics):
        for run in runs:
            c, ls = (styles or {}).get(run, (color_of(run), "-"))
            _band(ax, d[run]["steps"], d[run][f"{m}_k{K}"], c, (labels or {}).get(run, run_label(run)), ls)
        if m in ("kl_ref", "kl_ref_fwd", "kl_star"):
            ax.set_yscale("symlog", linthresh=0.1)
        ax.set(xlabel="outer iteration", title=CURVE_TITLES[m])
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25)
    np.atleast_1d(axs)[0].legend(fontsize=8)
    save(fig, name)


def anim_samples(group, runs, name, K=16, kind="on", labels=None, curve="reward", title=None, legend_loc="lower right"):
    """Samples of each run (seed 0) over training on top of the reward, and the reward curves (mean over seeds). The
    legend of the curves stays at legend_loc in every frame."""
    d = load_group(group, runs)
    steps = d[runs[0]]["steps"]
    data = data_ref()
    ncols = 3
    nrows = math.ceil((len(runs) + 1) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.9 * nrows), layout="constrained")
    axs = axs.ravel()
    frames = []
    for p in range(len(steps)):
        for ax, run in zip(axs, runs):
            ax.cla()
            reward_contours(ax, kind)
            dots(ax, data, C_DATA, s=1.0, alpha=0.35)
            dots(ax, d[run][f"k{K}"][p], color_of(run), s=2.0, alpha=0.55, z=2)
            r, ph, off = (d[run][f"{m}_k{K}"][0, p] for m in ("reward", "p_high", "off"))
            plane(ax, f"{(labels or {}).get(run, run_label(run))}\nreward {r:.2f}   high moon {ph:.2f}   "
                      f"off-manifold {off:.2f}")
        ax = axs[len(runs)]
        ax.cla()
        for run in runs:
            _band(ax, steps, d[run][f"{curve}_k{K}"], color_of(run), (labels or {}).get(run, run_label(run)))
        ax.axvline(steps[p], c="0.3", lw=1)
        ax.set(xlabel="outer iteration", title=f"{CURVE_TITLES[curve]} (mean over {d[runs[0]]['n_seeds']} seeds)")
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc=legend_loc)
        for ax in axs[len(runs) + 1:]:
            ax.axis("off")
        fig.suptitle(f"{title or 'RL fine-tuning'}: {K}-step samples, iteration {int(steps[p])}   "
                     f"(data in grey; reward: yellow-to-green gradient with contour lines)", fontsize=11)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name)


def fig_pareto(name="pareto", K=16, n_pool=100_000):
    """Reward against KL(model || base) for every run, with the exact frontier traced by the tilted targets:
    for p*_tau ~ p exp(R / tau), KL(p* || p) = E_p*[R] / tau - log E_p[exp(R / tau)], and no policy can
    collect more reward at the same KL."""
    base, reward = load_base(), Reward("on")
    pool = ode_sample(base, cpu_randn((n_pool, DIM), 300), K)
    R = reward(pool).double()
    fr = []
    for tau in np.logspace(-2.3, 1, 60):
        w = torch.softmax(R / tau, 0)
        er = (w * R).sum().item()
        fr.append((er / tau - (torch.logsumexp(R / tau, 0) - math.log(len(R))).item(), er))
    fr = np.array(fr)
    main = load_group(f"main_k{K}", MAIN_SHOW)
    kl = load_group("abl_kl", [with_tag(m, f"kl{lam}") for m in MAIN_SHOW for lam in ("1", "0.1", "0.01")])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    i_max = int(np.argmax(fr[:, 0]))
    for ax in axs:
        ax.plot(fr[:, 0], fr[:, 1], c="k", lw=2, label="frontier: tilted targets p*_tau")
        # Beyond the largest KL of the tilted targets, F(K) stays at the best reward of the base samples.
        ax.plot([fr[i_max, 0], 60], [fr[i_max, 1]] * 2, c="k", lw=1.2, ls=":")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set(xlabel="KL(model || base)  (kNN estimate, nats)", ylabel="mean reward")
        ax.grid(alpha=0.25)
    for m in MAIN_SHOW:
        r, c = main[m], color_of(m)
        axs[0].plot(r[f"kl_ref_k{K}"].mean(0), r[f"reward_k{K}"].mean(0), c=c, lw=1.6, marker="o", ms=2.5,
                    label=run_label(m))
        fin = [kl[with_tag(m, f"kl{lam}")]["final"] for lam in ("1", "0.1", "0.01")] + [r["final"]]
        pts = np.array([(f[f"kl_ref_k{K}"].mean(), f[f"reward_k{K}"].mean()) for f in fin])
        # Points only: a straight segment between two end points can pass above the frontier on a log axis.
        axs[1].scatter(pts[:, 0], pts[:, 1], color=c, s=34, zorder=3, label=run_label(m))
        for (x, y), lam in zip(pts, ("1", "0.1", "0.01", "0")):
            axs[1].annotate(lam, (x, y), textcoords="offset points", xytext=(4, -9), fontsize=7, color=c)
    axs[1].legend(fontsize=8, loc="lower right")
    axs[0].set_title("training trajectories, no velocity penalty (mean over seeds)", fontsize=10)
    axs[1].set_title("end points after 300 iterations, velocity penalty weight lambda annotated", fontsize=10)
    axs[0].legend(fontsize=8, loc="lower right")
    save(fig, name)


VARIANT = ["-", "--", ":", "-."]


def fig_ablation(group, rows, name, metrics=("reward", "kl_ref", "kl_ref_fwd"), K=16, palette=None, labels=None):
    """Curves of one ablation group: rows of runs (one row per method), the unablated run solid."""
    runs = [r for row in rows for r in row]
    d = load_group(group, runs)
    fig, axs = plt.subplots(len(rows), len(metrics), figsize=(4.3 * len(metrics), 3.1 * len(rows)),
                            layout="constrained", squeeze=False)
    for a, row in enumerate(rows):
        for b_, m in enumerate(metrics):
            ax = axs[a, b_]
            for j, run in enumerate(row):
                c = (palette or {}).get(run, color_of(run))
                _band(ax, d[run]["steps"], d[run][f"{m}_k{K}"], c, (labels or {}).get(run, run_label(run)),
                      ls=VARIANT[j % 4])
            if m in ("kl_ref", "kl_ref_fwd", "kl_star"):
                ax.set_yscale("symlog", linthresh=0.1)
            ax.set_title(CURVE_TITLES[m], fontsize=10)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25)
            if a == len(rows) - 1:
                ax.set_xlabel("outer iteration")
        axs[a, 0].legend(fontsize=7.5)
    save(fig, name)


OPSD_ROWS = [["opsd+tuned", "opsd+tuned-norm", "opsd+tuned-adapt", "opsd+tuned-normadapt"],
             ["opsd+tuned", "refl"]]
OPSD_LABELS = {"opsd+tuned": "DiffusionOPSD (raw steps, fixed normalizer)",
               "opsd+tuned-norm": "normalized steps", "opsd+tuned-adapt": "adaptive normalizer",
               "opsd+tuned-normadapt": "normalized steps and adaptive normalizer",
               "opsd+tuned-t0.5": "DiffusionOPSD, t <= 0.5", "opsd+tuned-t0.8": "DiffusionOPSD, t <= 0.8",
               "refl": "ReFL", "refl+t0.8": "ReFL, t <= 0.8", "refl+t0.5": "ReFL, t <= 0.5"}
# Changes to the settings of DiffusionOPSD (OPSD_SETTINGS) in Part III of Section 5.4.
OPSD_VARIANTS = (("raw steps and fixed normalizer", {}),
                 ("normalized steps", dict(opsd_step="norm")),
                 ("adaptive normalizer", dict(opsd_gamma="adaptive")),
                 ("normalized steps and adaptive normalizer", dict(opsd_step="norm", opsd_gamma="adaptive")))


@torch.no_grad()
def fig_opsd_grad(n=8192, t=0.3, t_field=0.5, K=16, name="opsd_grad", seed=0):
    """Where DiffusionOPSD loses the length of grad R. (a) The length of the reward force on each prediction at the
    start of training against |grad R| at the old prediction, for the four combinations of step and normalizer and for
    ReFL (each divided by its median). (b-d) The mean update at t_field for DiffusionOPSD with normalized steps and the
    adaptive normalizer, for DiffusionOPSD with its settings (raw steps, fixed normalizer), and for ReFL."""
    seed_all(seed)
    base, reward = load_base(), Reward("on")
    fig, axs = plt.subplots(1, 4, figsize=(18.5, 4.1), layout="constrained",
                            gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1]))
    eps = torch.randn(n, DIM)
    tr = ReFL(RLCfg(method="refl", groups=n // 16), base, reward)
    b = tr.rollout(eps)
    q = tr.query(b, t=t)
    p, *w = tr.points(q)
    F = forces(p, *w)[1].norm(dim=-1)
    axs[0].scatter(reward.grad(p.x_z.detach()).norm(dim=-1)[:2500], (F / F.median())[:2500], s=22, c=COLORS["refl"],
                   alpha=0.35, lw=0, label="ReFL")
    shades = ["#3E1F7A", "#8E66C6", "#B496DB", "#D9C6F0"]
    for (label, kw), c, mk in zip(OPSD_VARIANTS, shades, ("o", "s", "^", "o")):
        tr = DiffusionOPSD(RLCfg(method="opsd", groups=n // 16, **{**OPSD_SETTINGS, **kw}), base, reward)
        b = tr.rollout(eps)
        q = tr.query(b, t=t)
        p, *w = tr.points(q)
        F = forces(p, *w)[1].norm(dim=-1)
        g = reward.grad(q.x_old).norm(dim=-1)
        axs[0].scatter(g[:2500], (F / F.median())[:2500], s=4, c=c, marker=mk, alpha=0.8, lw=0,
                       label=f"DiffusionOPSD, {label}")
    axs[0].set(xlabel="|grad R| at the prediction", ylabel="|reward force| / median",
               title=f"Length of the reward force at the start of training (t = {t})")
    axs[0].title.set_fontsize(10)
    axs[0].legend(fontsize=7.5, markerscale=2, loc="upper left")
    axs[0].grid(alpha=0.25)
    for ax, (m, kw, title) in zip(axs[1:], (("opsd", dict(opsd_step="norm", opsd_gamma="adaptive"),
                                             "DiffusionOPSD, normalized steps, adaptive normalizer"),
                                            ("opsd", {}, "DiffusionOPSD, raw steps, fixed normalizer"),
                                            ("refl", {}, "ReFL"))):
        tr = METHODS[m](RLCfg(method=m, groups=n // 16, **({**OPSD_SETTINGS, **kw} if m == "opsd" else {})), base,
                        reward)
        draw_field(ax, m, *mean_field(tr, tr.rollout(eps), t_field, K))
        plane(ax, f"{title}\nmean update at t = {t_field}")
    save(fig, name)


def _lam_x(lam):
    return 3e-4 if float(lam) == 0 else float(lam)


def stale_table(K=16, ns=(4, 16, 64), steps=1200):
    """Part II with a lagging old policy: KL(model || base) and the mean |x_z - x_old| over training, for the same
    budget of optimizer steps spent as 4, 16 or 64 steps on each batch of rollouts."""
    cols = [("DiffusionNFT: KL, with its self-regression", "nft", ""), ("DiffusionNFT: KL, without", "nft", "-wreg0"),
            ("AWM: KL, plus a self-regression toward x_old", "awm", "-wregold"),
            ("AWM: KL, moving base anchor only", "awm", "")]
    out = ["| optimizer steps per batch | mean \\|x_z - x_old\\| | " + " | ".join(t for t, _, _ in cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    for n in ns:
        d = load_group("abl_stale", [f"{m}+n{n}{t}" for _, m, t in cols])
        drift = [np.nanmean(v["log"]["drift"]) for v in d.values()]
        kl = lambda r: d[r]["final"][f"kl_ref_k{K}"]
        cells = [f"{kl(f'{m}+n{n}{t}').mean():.1f} ± {kl(f'{m}+n{n}{t}').std():.1f}" for _, m, t in cols]
        out.append(f"| {n}, on {steps // n} batches{f' ({n * (steps // n):,} steps)' if n * (steps // n) != steps else ''} | {min(drift):.3f} to {max(drift):.3f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


# The four runs of the lagging-old-policy study: (run tag, label, colour, line style); solid with a self-regression
# toward x_old, dashed without.
STALE_SHOW = (("nft+n{n}", "DiffusionNFT, with its self-regression", COLORS["nft"], "-"),
              ("nft+n{n}-wreg0", "DiffusionNFT, without", COLORS["nft"], "--"),
              ("awm+n{n}-wregold", "AWM, plus a self-regression toward x_old", COLORS["awm"], "-"),
              ("awm+n{n}", "AWM, moving base anchor only", COLORS["awm"], "--"))


def fig_stale(name="abl_stale", K=16, ns=(4, 16, 64), n_curve=64):
    """Part II with a lagging old policy. Top: final reward, KL(model || base) and off-manifold fraction against the
    number of optimizer steps per batch (each seed a dot, the line through the means). Bottom: the curves at
    n_curve steps per batch against optimizer steps, the band spanning the seeds."""
    runs = [t.format(n=n) for n in ns for t, *_ in STALE_SHOW]
    d = load_group("abl_stale", runs)
    keys = ("reward", "kl_ref", "off")
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), layout="constrained")
    x = np.log2(ns)
    for j, (t, label, c, ls) in enumerate(STALE_SHOW):
        off = (j - 1.5) * 0.07
        for b_, key in enumerate(keys):
            v = np.array([d[t.format(n=n)]["final"][f"{key}_k{K}"] for n in ns])
            ax = axs[0, b_]
            ax.plot(x + off, v.mean(1), c=c, ls=ls, lw=1.8, marker="o", ms=5, mfc="white" if ls == "--" else c,
                    label=label)
            ax.scatter(np.repeat(x + off, v.shape[1]), v.ravel(), s=14, color=c, alpha=0.55, lw=0)
            r = d[t.format(n=n_curve)]
            _band(axs[1, b_], np.asarray(r["steps"]) * n_curve, r[f"{key}_k{K}"], c, label, ls)
    for b_, key in enumerate(keys):
        ax = axs[0, b_]
        ax.set_xticks(x, [f"{n}\n({1200 // n} batches)" for n in ns])
        ax.set_xlabel("optimizer steps per batch of rollouts")
        ax.set_title(f"final {CURVE_TITLES[key]}", fontsize=11)
        axs[1, b_].set_title(f"{CURVE_TITLES[key]}, {n_curve} steps per batch", fontsize=11)
        axs[1, b_].set_xlabel("optimizer steps")
        for ax in axs[:, b_]:
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=9)
    axs[1, 1].set_yscale("symlog", linthresh=0.1)
    axs[0, 1].legend(fontsize=9)
    save(fig, name)


def fig_stale_samples(name="stale_samples", K=16, n=64, half=(0.75, 0.5)):
    """Final 16-step samples of each seed at n optimizer steps per batch, one row per run of STALE_SHOW, with the
    final metrics of that seed, in the zoom window of Part I around the high peak."""
    data = data_ref()
    cx, cy = Reward("on").mu[0].tolist()
    lim = ((cx - half[0], cx + half[0]), (cy - half[1] - 0.05, cy + half[1] - 0.05))
    fig, axs = plt.subplots(len(STALE_SHOW), 3, figsize=(15, 3.6 * len(STALE_SHOW)), layout="constrained")
    for a, (t, label, c, _) in enumerate(STALE_SHOW):
        run = t.format(n=n)
        for s, seed in enumerate(sorted((RUNS / "abl_stale" / run).glob("seed*"))):
            x = np.load(seed / "snapshots.npz")[f"k{K}"][-1]
            f = json.loads((seed / "final.json").read_text())
            ax = axs[a, s]
            reward_contours(ax, alpha=0.4)
            dots(ax, data, "0.25", s=4, alpha=0.6)
            dots(ax, x, c, s=3.5, alpha=0.8, z=2)
            plane(ax, f"{label}, seed {s}\nreward {f[f'reward_k{K}']:.3f},  KL(model||base) "
                      f"{f[f'kl_ref_k{K}']:.1f},  off-manifold {f[f'off_k{K}']:.2f}", lim=lim)
            ax.title.set_fontsize(10)
    fig.suptitle(f"{n} optimizer steps per batch of rollouts, final {K}-step samples of each seed around the high "
                 "peak (data in dark grey)", fontsize=12)
    save(fig, name)


def fig_beta(name="abl_beta", K=16, lam=0.1):
    """The branch coefficient beta. (a) Without a penalty, with the weights of the derivation: final reward against
    beta for DiffusionNFT, and for DiffusionOPSD with its settings (raw
    steps, fixed normalizer) and with normalized steps and the adaptive normalizer, against ReFL. (b, c) With a velocity penalty of weight lam: DiffusionNFT with the
    derivation's weight beta^2 / t^2 and the code's beta / t^2. (d) The same runs against the effective weight of the
    penalty, lam / beta for the derivation and lam for the code, on the sweep of Section 5.5 (beta = 1)."""
    fin = lambda d, runs, key="reward": np.array([d[r]["final"][f"{key}_k{K}"] for r in runs])

    def curve(ax, x, v, **kw):
        ax.errorbar(x, v.mean(1), yerr=v.std(1), marker="o", ms=4.5, lw=1.5, capsize=2, **kw)

    xb, xs = np.array(BETAS, float), np.array(BETAS_SMALL + BETAS, float)
    d = load_group("abl_beta", [*(f"nft+b{b}" for b in BETAS), *(f"opsd+tuned-normadapt-b{b}" for b in BETAS),
                                *(f"opsd+tuned-b{b}" for b in BETAS_SMALL + BETAS)])
    refl = load_group("abl_opsd", ["refl"])["refl"]
    conv = {w: [f"nft+kl{lam:g}-b{b}-{w}" for b in BETAS] for w in ("derivation", "code")}
    dw = load_group("abl_nftweight", conv["derivation"] + conv["code"])
    sweep = [(l, f"nft+kl{l}" if l != "0" else "nft") for l in KL_SWEEP if l != "0"]
    dk = load_group("abl_klsweep", [r for _, r in sweep])
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained")
    ax = axs[0, 0]
    curve(ax, xb, fin(d, [f"nft+b{b}" for b in BETAS]), c=COLORS["nft"], label="DiffusionNFT")
    curve(ax, xs, fin(d, [f"opsd+tuned-b{b}" for b in BETAS_SMALL + BETAS]), c="#3E1F7A",
          label="DiffusionOPSD (raw steps, fixed normalizer)")
    curve(ax, xb, fin(d, [f"opsd+tuned-normadapt-b{b}" for b in BETAS]), c=COLORS["opsd"], ls="--", mfc="white",
          label="DiffusionOPSD, normalized steps and adaptive normalizer")
    ax.axhline(refl["final"][f"reward_k{K}"].mean(), c=COLORS["refl"], ls=":", lw=1.8, label="ReFL")
    ax.set(xscale="log", xlabel="beta", ylabel="final mean reward",
           title="(a) No penalty, weights of the derivation")
    styles = dict(derivation=dict(c=COLORS["nft"], label="weight beta^2 / t^2 (derivation)"),
                  code=dict(c="#555555", ls="--", mfc="white", label="weight beta / t^2 (official code)"))
    for ax, key, ylabel in ((axs[0, 1], "reward", "final mean reward"), (axs[1, 0], "kl_ref", "KL(model || base)")):
        for w, runs in conv.items():
            curve(ax, xb, fin(dw, runs, key), **styles[w])
        ax.set(xscale="log", xlabel="beta", ylabel=ylabel,
               title=f"({'b' if key == 'reward' else 'c'}) DiffusionNFT with a velocity penalty of weight {lam:g}")
    ax = axs[1, 1]
    x = np.array([float(l) for l, _ in sweep])
    curve(ax, x, fin(dk, [r for _, r in sweep]), c="#9E9E9E", label="beta = 1, lambda swept (Section 5.5)")
    for w, runs in conv.items():
        xe = lam / xb if w == "derivation" else np.full_like(xb, lam)
        v = fin(dw, runs)
        ax.scatter(xe, v.mean(1), s=55 if w == "derivation" else 30, zorder=3, c=styles[w]["c"],
                   marker="o" if w == "derivation" else "x", label=styles[w]["label"] + f", lambda = {lam:g}")
        if w == "derivation":
            for b, xx, yy in zip(BETAS, xe, v.mean(1)):
                ax.annotate(f"beta = {b}", (xx, yy), textcoords="offset points", fontsize=7.5, color=COLORS["nft"],
                            xytext=(-22, 9) if float(b) >= 1 else (7, -3))
    ax.set(xscale="log", xlabel="effective weight: lambda / beta (derivation), lambda (code)",
           ylabel="final mean reward", title="(d) DiffusionNFT: beta only rescales the penalty")
    for ax in axs.flat:
        ax.title.set_fontsize(10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    axs[1, 0].set_yscale("log")
    axs[1, 1].set_ylim(top=1.05)
    for ax in (axs[0, 0], axs[0, 1], axs[1, 0]):
        ticks = xs if ax is axs[0, 0] else xb
        ax.set_xticks(ticks, [f"{b:g}" for b in ticks])
        ax.minorticks_off()
    axs[1, 0].set_yticks([0.3, 0.5, 1, 2, 5], ["0.3", "0.5", "1", "2", "5"])
    save(fig, name)


def fig_kl_sweep(K=16, n_pool=100_000):
    """The weight of the velocity penalty for DiffusionNFT and ReFL, one figure per reward: kl_sweep with the
    two-moons reward (Section 5.5, which also sweeps ReFL with t <= 0.8) and hack_sweep with the off-manifold
    reward (Section 5.6). Final reward, final
    divergences or off-manifold fraction, and the end points in the plane of KL and reward against the frontier."""
    base = load_base()
    pool = ode_sample(base, cpu_randn((n_pool, DIM), 300), K)
    for name, group, kind in (("kl_sweep", "abl_klsweep", "on"), ("hack_sweep", "hack_klsweep", "hack")):
        fig, (ax_r, ax_k, ax_p) = plt.subplots(1, 3, figsize=(16, 4.3), layout="constrained")
        R = Reward(kind)(pool).double()
        fr = []
        for tau in np.logspace(-2.3, 1, 80):
            w = torch.softmax(R / tau, 0)
            er = (w * R).sum().item()
            fr.append((er / tau - (torch.logsumexp(R / tau, 0) - math.log(len(R))).item(), er))
        fr = np.array(fr)
        i_max = int(np.argmax(fr[:, 0]))
        series = [("nft", LABELS["nft"], COLORS["nft"], "-", ""), ("refl", LABELS["refl"], COLORS["refl"], "-", "")]
        runs = {lab: [(lam, f"{m}+{pre}kl{lam}" if lam != "0" else (f"{m}+{pre[:-1]}" if pre else m))
                      for lam in KL_SWEEP] for m, lab, _, _, pre in series}
        d = load_group(group, [r for lab in runs for _, r in runs[lab]])
        ax_p.plot(fr[:, 0], fr[:, 1], c="k", lw=2, label="frontier: tilted targets p*_tau")
        ax_p.plot([fr[i_max, 0], 60], [fr[i_max, 1]] * 2, c="k", lw=1.2, ls=":")
        for m, lab, col, ls, _ in series:
            lst = runs[lab]
            x = np.array([_lam_x(lam) for lam, _ in lst])
            fin = lambda key: np.array([d[r]["final"][f"{key}_k{K}"] for _, r in lst])
            rew = fin("reward")
            ax_r.errorbar(x, rew.mean(1), yerr=rew.std(1), c=col, ls=ls, marker="o", ms=4, lw=1.5, capsize=2,
                          mfc="white" if ls == "--" else col, label=lab)
            if kind == "on":
                for key, style in (("kl_ref", "-"), ("kl_ref_fwd", ":")):
                    if ls == "--" and key == "kl_ref_fwd":
                        continue
                    v = fin(key)
                    ax_k.plot(x, v.mean(1), c=col, ls=ls if key == "kl_ref" else style, marker="o", ms=4, lw=1.5,
                              mfc="white" if ls == "--" else col,
                              label=f"{lab}, {'KL(model || base)' if key == 'kl_ref' else 'KL(base || model)'}")
            else:
                v = fin("off")
                ax_k.plot(x, v.mean(1), c=col, marker="o", ms=4, lw=1.5, label=lab)
            kl, rw = fin("kl_ref").mean(1), rew.mean(1)
            # Points only: a straight segment between two end points can pass above the frontier on a log axis.
            ax_p.scatter(kl, rw, color=col, s=30, zorder=3, marker="o" if ls == "-" else "^", label=lab)
            for (lam, _), xx, yy in zip(lst, kl, rw):
                ax_p.annotate(lam, (xx, yy), textcoords="offset points", xytext=(4, -9), fontsize=7, color=col)
        title = "two-moons reward" if kind == "on" else "off-manifold reward"
        for ax in (ax_r, ax_k):
            ax.set_xscale("log")
            ax.set_xticks([3e-4, 1e-3, 1e-2, 1e-1, 1])
            ax.set_xticklabels(["0", "0.001", "0.01", "0.1", "1"])
            ax.set_xlabel("velocity penalty weight lambda")
            ax.grid(alpha=0.25)
        ax_r.set(ylabel="final mean reward", title=f"{title}: reward at the end of training")
        if kind == "on":
            ax_k.set(yscale="symlog", ylabel="nats (kNN)", title=f"{title}: divergence from the base model")
        else:
            ax_k.set(ylabel="off-manifold fraction", title=f"{title}: samples off the data")
        ax_p.set(xscale="symlog", xlabel="KL(model || base)", ylabel="mean reward",
                 title=f"{title}: end points against the frontier (lambda annotated)")
        ax_p.grid(alpha=0.25)
        for ax in (ax_r, ax_k, ax_p):
            ax.title.set_fontsize(10)
            ax.legend(fontsize=7.5)
        save(fig, name)


T_RANGE = {"nft": 0.98, "refl": 0.98}   # upper end of the noise levels each method draws from


@torch.no_grad()
def fig_kl_t(n=32768, ts=tuple(np.linspace(0.04, 0.96, 24)), K=16, name="kl_t", seed=0, min_count=30):
    """Where the velocity penalty binds, at the start of training. With a penalty lam |v - v_ref|^2, whose x-space
    weight is lam / t^2, the prediction settles where the penalty balances the reward force, at a distance d(t) from
    the reference prediction (lam = 1 here; d scales as 1 / lam):
      DiffusionNFT (beta = 1): the reward force has the same 1 / t^2, so d = beta |E[clip(A) (x_hat - x_old) | x_t]|,
        the covariance of Section 2, large at high noise and small near the data;
      ReFL: the reward force (1/2) grad R has no 1 / t^2, so d = t^2 |E[grad R | x_t]| / 2, small at every level."""
    from matplotlib.legend_handler import HandlerTuple
    seed_all(seed)
    base, reward = load_base(), Reward("on")
    nb = (22, 17)
    ex = np.linspace(*XLIM, nb[0] + 1), np.linspace(*YLIM, nb[1] + 1)
    fig, ax = plt.subplots(1, 1, figsize=(7.6, 4.4), layout="constrained")
    handles = []
    for m in ("nft", "refl"):
        tr = METHODS[m](RLCfg(method=m, groups=n // 16), base, reward)
        b = tr.rollout(torch.randn(n, DIM))
        med, lo, hi = [], [], []
        for t in ts:
            q = tr.query(b, t=float(t))
            tr.fields(q)
            if m == "nft":
                vec = tr.cfg.beta * q.A.clamp(-1, 1)[:, None] * (q.x_hat - q.x_old)
            else:
                vec = 0.5 * t ** 2 * reward.grad(q.x_old)
            xt = q.x_t.numpy()
            ix = np.clip(np.digitize(xt[:, 0], ex[0]) - 1, 0, nb[0] - 1)
            iy = np.clip(np.digitize(xt[:, 1], ex[1]) - 1, 0, nb[1] - 1)
            cnt, S = np.zeros(nb), np.zeros(nb + (2,))
            np.add.at(cnt, (ix, iy), 1)
            np.add.at(S, (ix, iy), vec.numpy())
            ok = cnt >= min_count
            d = np.linalg.norm(S[ok] / cnt[ok][:, None], axis=-1)
            med.append(np.median(d)); lo.append(np.quantile(d, 0.25)); hi.append(np.quantile(d, 0.75))
        # Solid with the quartile band on the levels the method trains on, faded outside them.
        t_max = T_RANGE[m]
        a = np.asarray(ts, float)
        med, lo, hi = map(np.asarray, (med, lo, hi))
        k = int(np.searchsorted(a, t_max)) + 1
        ax.plot(a, med, c=COLORS[m], lw=1.2, alpha=0.3, zorder=1)
        line, = ax.plot(a[:k], med[:k], c=COLORS[m], lw=2.2, zorder=3)
        band = ax.fill_between(a[:k], lo[:k], hi[:k], color=COLORS[m], alpha=0.18, lw=0, zorder=2)
        handles.append(((line, band), LABELS[m]))
    ax.set(yscale="log", xlabel="noise level t",
           ylabel="distance from the reference prediction at balance, lambda = 1",
           title="How far the reward can hold a prediction against the velocity penalty\n"
                 "(line: median over regions of the plane; band: the 25-75% range over them)")
    ax.title.set_fontsize(10)
    ax.grid(alpha=0.25, which="both")
    ax.legend([h for h, _ in handles], [l for _, l in handles], fontsize=8, loc="lower right",
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)}, handlelength=3.2)
    save(fig, name)


def fig_kl_curves(name="kl_sweep_curves", K=16, lams=("0", "0.003", "0.01", "0.03", "0.1", "0.3", "1")):
    """Training curves of DiffusionNFT and ReFL for several weights of the velocity penalty (two-moons reward)."""
    runs = [f"{m}+kl{lam}" if lam != "0" else m for m in ("nft", "refl") for lam in lams]
    d = load_group("abl_klsweep", runs)
    cmap = plt.get_cmap("viridis")
    metrics = ("reward", "p_high", "kl_ref")
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.6), layout="constrained")
    for a, m in enumerate(("nft", "refl")):
        for b_, key in enumerate(metrics):
            ax = axs[a, b_]
            for j, lam in enumerate(lams):
                r = f"{m}+kl{lam}" if lam != "0" else m
                _band(ax, d[r]["steps"], d[r][f"{key}_k{K}"], cmap(j / (len(lams) - 1)), f"lambda = {lam}")
            if key == "kl_ref":
                ax.set_yscale("symlog", linthresh=0.1)
            ax.set_title(f"{LABELS[m]}: {CURVE_TITLES[key]}", fontsize=10)
            ax.grid(alpha=0.25)
            if a == 1:
                ax.set_xlabel("outer iteration")
        axs[a, 0].legend(fontsize=7.5)
    save(fig, name)


# ----------------------------------------------------------------------------------------------------
# the title animation: one dimension, two Gaussian peaks, the transport curves and the forces on them
# ----------------------------------------------------------------------------------------------------
INTRO = dict(mu=(-1.0, 1.0), sd=0.15, w=(0.5, 0.5), a=(0.3, 1.0), rs=0.5, betas=(3.0, 0.25))


class Dist1D:
    """A 1D clean distribution given by weights on a grid, carried along the linear path x_t = (1 - t) x_0 + t eps.
    In one dimension the probability-flow ODE is the monotone map between marginals, so the transport curve of the
    noise quantile q is x_t = F_t^{-1}(q), computed exactly from the marginals; and the clean prediction from x_t,
    X[x_t, v, 0] = x_t - t v, is the posterior mean E[x_0 | x_t]."""

    def __init__(self, x0, w):
        self.x0, self.w = x0, w / w.sum()

    def kernel(self, x, t):
        return np.exp(-(x[:, None] - (1 - t) * self.x0[None]) ** 2 / (2 * t * t)) * self.w[None]

    def curve(self, q, ts, xg):
        out = []
        for t in ts:
            if t < 2e-3:
                cdf = np.cumsum(self.w)
                out.append(np.interp(q, cdf, self.x0))
            else:
                cdf = np.cumsum(self.kernel(xg, t).sum(1))
                out.append(np.interp(q, cdf / cdf[-1], xg))
        return np.stack(out, 1)                              # [quantile, time]

    def post(self, x, t, f=None):
        K = self.kernel(np.atleast_1d(x), max(t, 2e-3))
        K = K / K.sum(1, keepdims=True)
        return K @ (self.x0 if f is None else f)


# Style of the title video: a whiteboard card on a light background, with the pixel font of the project page.
WB = dict(bg="#EEF2F7", card="#FCFCFD", edge="#C9D3DF", ink="#1E2A3A", muted="#7A8796", navy="#1F4E8C",
          chip="#E6EBF1", blue="#3F6FD8", orange="#EE9A3A", green="#2E7D32", arrow="#24324A")
FONT_DIR = Path(__file__).resolve().parent / "fonts"


def pixel_font():
    """The family name of Fusion Pixel (OFL, fonts/FusionPixel-LICENSE.txt), or a monospace fallback."""
    from matplotlib import font_manager
    path = FONT_DIR / "FusionPixel-Latin.ttf"
    if not path.exists():
        return "DejaVu Sans Mono"
    font_manager.fontManager.addfont(str(path))
    return font_manager.FontProperties(fname=str(path)).get_name()


class VideoWriter:
    """Frames straight into an H.264 mp4 without audio; `put(frame, n)` shows one frame for n video frames."""

    def __init__(self, path, fps, crf=20):
        self.box, self.path, self.fps, self.crf, self.stream, self.n = av.open(str(path), "w"), path, fps, crf, None, 0

    def put(self, frame, n=1):
        if self.stream is None:
            self.h, self.w = (s - s % 2 for s in frame.shape[:2])
            self.stream = self.box.add_stream("libx264", rate=self.fps, options={"crf": str(self.crf)})
            self.stream.width, self.stream.height, self.stream.pix_fmt = self.w, self.h, "yuv420p"
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame[:self.h, :self.w]), format="rgb24")
        for _ in range(n):
            for packet in self.stream.encode(vf):
                self.box.mux(packet)
        self.n += n

    def close(self):
        for packet in self.stream.encode():
            self.box.mux(packet)
        self.box.close()
        print(f"[video] {self.path} ({self.n} frames, {self.n / self.fps:.1f} s)", flush=True)


def anim_intro(name="intro", fps=24, n_curves=40):
    """The title video (one dimension, no audio). Two Gaussian peaks, the upper one with the high reward. (1) The
    base model's ODE carries noise to the two peaks along non-crossing transport curves. (2) Each rollout is scored
    against the batch: blue rollouts (above the mean) attract, orange ones (below) repel. (3) At a noise level t the
    point x_t of a curve makes the clean prediction X[x_t, v, 0], the end of its tangent, which is pulled toward the
    blue endpoints and pushed away from the orange ones; this part is slowed down. (4) Averaged over the rollouts
    that pass through x_t this is Cov(clip(A), x_0 | x_t), the mean force on the curve there. (5) Training,
    idealized as moving along the tilted targets p*_tau ~ p exp(Reward / tau) with tau decreasing: the curves bend
    toward the high peak and the generator moves its mass there. Writes materials/<name>.mp4 and a poster
    materials/<name>.png."""
    import textwrap
    from matplotlib.patches import FancyBboxPatch
    P = INTRO
    x0 = np.linspace(-2.3, 2.3, 1201)
    xg = np.linspace(-3.6, 3.6, 1601)
    base_w = sum(w * np.exp(-(x0 - m) ** 2 / (2 * P["sd"] ** 2)) for w, m in zip(P["w"], P["mu"]))
    R = sum(a * np.exp(-(x0 - m) ** 2 / (2 * P["rs"] ** 2)) for a, m in zip(P["a"], P["mu"]))
    base = Dist1D(x0, base_w)
    q = (np.arange(n_curves) + 0.5) / n_curves
    ts = np.linspace(1, 0, 141)
    C_HI, C_LO = WB["blue"], WB["orange"]

    def stage(beta):
        d = base if beta is None else Dist1D(x0, base.w * np.exp((R - R.max()) / beta))
        Er = (d.w * R).sum()
        sd = np.sqrt((d.w * (R - Er) ** 2).sum())
        c = np.clip((R - Er) / (sd + 1e-9), -1, 1)
        return dict(d=d, c=c, X=d.curve(q, ts, xg), mass_hi=d.w[x0 > 0].sum())

    def force(d, c, t, x):
        """Mean reward force on the prediction from x_t = x: E[clip(A)(x_0 - E[x_0 | x_t]) | x_t] (NFT, beta = 1)."""
        m = d.post(x, t)
        return d.post(x, t, c * x0) - d.post(x, t, c) * m, m

    S0 = stage(None)
    grid_t = np.linspace(0.92, 0.08, 12)
    grid_x = np.linspace(-2.0, 2.0, 15)

    def field(st):
        out = []
        for t in grid_t:
            xs = grid_x[np.abs(grid_x) <= 1.25 + 0.75 * t]
            F, _ = force(st["d"], st["c"], t, xs)
            out.append((t, xs, F))
        return out

    fscale = 0.16 / max(np.abs(F).max() for _, _, F in field(S0))
    picks = [int(n_curves * f) for f in (0.08, 0.3, 0.45, 0.55, 0.7, 0.92)]
    ylim = (-2.35, 2.35)
    eps_den = np.exp(-xg ** 2 / 2) / np.sqrt(2 * np.pi)
    dx = x0[1] - x0[0]
    base_den = base.w / dx
    fam = pixel_font()
    rc = {"font.family": fam, "mathtext.fontset": "cm", "text.color": WB["ink"], "axes.edgecolor": WB["edge"],
          "xtick.color": WB["muted"], "axes.labelcolor": WB["muted"]}
    saved = {k: plt.rcParams[k] for k in rc}
    plt.rcParams.update(rc)

    fig = plt.figure(figsize=(16, 10), dpi=100, facecolor=WB["bg"])
    fig.add_artist(FancyBboxPatch((0.02, 0.115), 0.96, 0.775, boxstyle="round,pad=0,rounding_size=0.004",
                                  transform=fig.transFigure, fc=WB["card"], ec=WB["edge"], lw=1.2, zorder=0))
    fig.add_artist(plt.Line2D([0.02, 0.98], [0.912, 0.912], transform=fig.transFigure, c=WB["edge"], lw=1))
    head = fig.text(0.02, 0.945, "Contrastive Generation", fontsize=30, va="center", color=WB["ink"])
    fig.canvas.draw()
    x_end = head.get_window_extent().transformed(fig.transFigure.inverted()).x1
    roman = fig.text(x_end + 0.008, 0.945, "II", fontsize=30, va="center", color=WB["blue"])
    fig.canvas.draw()
    x_end = roman.get_window_extent().transformed(fig.transFigure.inverted()).x1
    fig.add_artist(plt.Line2D([x_end + 0.014] * 2, [0.928, 0.962], transform=fig.transFigure, c=WB["edge"], lw=1.2))
    fig.text(x_end + 0.026, 0.945, "Decoupling diffusion reinforcement learning as signed pull and push",
             fontsize=15, va="center", color="#3C4A5C")
    labels = ["① Base model", "② Score the rollouts", "③ Pull and push", "④ Mean force", "⑤ Training"]
    tabs, x = [], 0.038
    for lab in labels:
        tb = fig.text(x, 0.852, lab, fontsize=13, va="center",
                      bbox=dict(boxstyle="square,pad=0.45", fc=WB["chip"], ec="none"))
        fig.canvas.draw()
        x = tb.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.016
        tabs.append(tb)
    title = fig.text(0.605, 0.79, "", fontsize=25, va="top", color=WB["ink"])
    body = fig.text(0.605, 0.725, "", fontsize=15, va="top", color="#2C3A4E", linespacing=1.6)
    m_label = fig.text(0.605, 0.335, "mass on the high-Reward peak", fontsize=13, color=WB["muted"])
    m_value = fig.text(0.605, 0.255, "", fontsize=44, color=WB["blue"])
    m_note = fig.text(0.735, 0.272, "", fontsize=13, color=WB["muted"])
    fig.add_artist(plt.Line2D([0.605, 0.955], [0.37, 0.37], transform=fig.transFigure, c=WB["edge"], lw=1))
    subtitle = fig.text(0.5, 0.06, "", fontsize=16, ha="center", va="center", color=WB["ink"])
    axl = fig.add_axes([0.045, 0.22, 0.045, 0.56])
    ax = fig.add_axes([0.095, 0.22, 0.39, 0.56])
    axr = fig.add_axes([0.49, 0.22, 0.075, 0.56])

    def density(d):
        return d.w / dx

    def draw(st, step, head_text, body_text, sub_text, reveal=1.0, particles=None, show_adv=False, t_star=None,
             show_field=0.0, ghost=None):
        for i, tb in enumerate(tabs):
            on = i == step
            tb.set_color("white" if on else WB["muted"])
            tb.get_bbox_patch().set_facecolor(WB["navy"] if on else WB["chip"])
        title.set_text(head_text)
        body.set_text("\n".join(textwrap.wrap(body_text, 46)))
        subtitle.set_text(sub_text)
        m_value.set_text(f"{st['mass_hi']:.2f}")
        m_note.set_text("" if ghost is None else f"base model {S0['mass_hi']:.2f}")
        for a in (axl, ax, axr):
            a.cla()
            a.set_facecolor("none")
            for s in a.spines.values():
                s.set_visible(False)
        # left: the noise at t = 1
        axl.plot(eps_den, xg, c="#5B6573", lw=1.4)
        axl.set(xlim=(0.55, 0), ylim=ylim, xticks=[], yticks=[])
        axl.set_title("noise", fontsize=13, color=WB["muted"], loc="left")
        # middle: the transport curves against the noise level
        ax.set(xlim=(1.0, -0.075), ylim=ylim, yticks=[])
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_bounds(1.0, 0.0)
        ax.set_xticks([1, 0.75, 0.5, 0.25, 0], ["1", "0.75", "0.5", "0.25", "0"])
        ax.tick_params(labelsize=12, length=5, color=WB["muted"])
        ax.set_xlabel("noise level t   (sampling runs left → right)", fontsize=13, labelpad=8)
        strip = np.interp(np.linspace(*ylim, 300), x0, R)[:, None]
        ax.imshow(strip, extent=(-0.012, -0.07, ylim[0], ylim[1]), origin="lower", cmap=REWARD_CMAP, vmin=0,
                  vmax=1.05, aspect="auto", zorder=0, alpha=0.85)
        ax.text(-0.041, ylim[0] + 0.12, "Reward", fontsize=13, ha="center", va="bottom", rotation=90,
                color=WB["green"], zorder=1)
        if ghost is not None:
            for xs in ghost["X"]:
                ax.plot(ts, xs, c="#C4CBD4", lw=0.9, zorder=1)
        n_show = max(2, int(round(reveal * (len(ts) - 1))) + 1)
        ends = st["X"][:, -1]
        for i, xs in enumerate(st["X"]):
            ax.plot(ts[:n_show], xs[:n_show], c=C_HI if ends[i] > 0 else C_LO, lw=1.1, alpha=0.5, zorder=2)
        if particles is not None:
            ax.scatter(np.full(n_curves, ts[particles]), st["X"][:, particles], s=16, c=WB["ink"], zorder=4)
        if show_adv:
            cA = np.interp(ends, x0, st["c"])
            ax.scatter(np.zeros(n_curves), ends, s=40, c=[C_HI if v > 0 else C_LO for v in cA], edgecolors="white",
                       linewidths=0.8, zorder=5)
        if show_field > 0:
            for t, xs, F in field(st):
                for xx, ff in zip(xs, F):
                    L = abs(ff) * fscale
                    if L > 0.03:
                        a = show_field * min(1.0, 0.35 + L / 0.16)
                        ax.annotate("", xy=(t, xx + fscale * ff), xytext=(t, xx), zorder=3,
                                    arrowprops=dict(arrowstyle="-|>", color=(0.14, 0.2, 0.29, a), lw=1.5,
                                                    shrinkA=0, shrinkB=0, mutation_scale=11))
        if t_star is not None:
            ax.axvline(t_star, c=WB["muted"], lw=1, ls=":", zorder=1)
            ax.text(t_star, ylim[1] + 0.04, f"t = {t_star:.2f}", fontsize=12, ha="center", va="bottom",
                    color=WB["muted"])
            k = int(np.argmin(np.abs(ts - t_star)))
            for i in picks:
                xt, xh = st["X"][i, k], ends[i]
                F, m = force(st["d"], st["c"], t_star, np.array([xt]))
                cA = float(np.interp(xh, x0, st["c"]))
                col = C_HI if cA > 0 else C_LO
                ax.plot([t_star, 0], [xt, m[0]], c="#5B6573", lw=1.1, ls="--", zorder=4)
                if abs(F[0]) * fscale > 0.02:
                    ax.annotate("", xy=(t_star, xt + fscale * F[0]), xytext=(t_star, xt), zorder=7,
                                arrowprops=dict(arrowstyle="-|>", color=WB["arrow"], lw=2.2, shrinkA=0, shrinkB=0,
                                                mutation_scale=13))
                ax.scatter([t_star], [xt], s=46, c=WB["ink"], zorder=6)
                ax.scatter([0], [m[0]], s=60, facecolors="white", edgecolors="#5B6573", linewidths=1.5, zorder=6)
                ax.scatter([0], [xh], marker="*", s=170, c=col, edgecolors="white", linewidths=0.6, zorder=7)
                g = cA * (xh - m[0])
                ax.annotate("", xy=(-0.006, m[0] + 0.55 * g), xytext=(-0.006, m[0]), zorder=8,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, shrinkA=0, shrinkB=0,
                                            mutation_scale=14))
            ax.legend(handles=[
                plt.Line2D([], [], marker="o", ls="", c=WB["ink"], label="point $x_t$ on a curve, and the mean force"),
                plt.Line2D([], [], c="#5B6573", ls="--", label="tangent to the clean prediction (circle)"),
                plt.Line2D([], [], marker="*", ls="", c=C_HI, ms=11, label="rollout, advantage > 0 (attracts)"),
                plt.Line2D([], [], marker="*", ls="", c=C_LO, ms=11, label="rollout, advantage < 0 (repels)"),
            ], loc="lower left", fontsize=11, framealpha=0.95, edgecolor=WB["edge"], facecolor=WB["card"])
        # right: the generator's distribution at t = 0, and the reward
        den = density(st["d"])
        for mask, col in ((x0 > 0, C_HI), (x0 <= 0, C_LO)):
            axr.fill_betweenx(x0[mask], 0, den[mask], color=col, alpha=0.3, lw=0)
            axr.plot(den[mask], x0[mask], c=col, lw=1.6)
        if ghost is not None:
            axr.plot(base_den, x0, c="#8A94A3", lw=1.1, ls="--")
        rr = R / R.max() * 0.9 * base_den.max()
        axr.plot(rr, x0, c=WB["green"], lw=1.3, alpha=0.8)
        axr.text(rr.max() * 1.02, x0[np.argmax(rr)] + 0.25, "Reward", fontsize=11, color=WB["green"])
        axr.set(xlim=(0, 1.25 * max(base_den.max(), den.max())), ylim=ylim, xticks=[], yticks=[])
        axr.set_title("data", fontsize=13, color=WB["muted"], loc="left")
        return grab(fig)

    out = OUT / f"{name}.mp4"
    OUT.mkdir(parents=True, exist_ok=True)
    vw = VideoWriter(out, fps)
    sec = lambda s: max(1, int(round(s * fps)))
    T = [
        ("① The base model",
         "The ODE of the base model carries the noise (left) to the data (right) along transport curves that do "
         "not cross. The data have two peaks, and the upper one has the higher Reward.",
         "Each curve is one sample: blue curves end on the high-Reward peak, orange ones on the low peak."),
        ("② Score the rollouts",
         "Each rollout is compared with the mean Reward of its group. A rollout above the mean has a positive "
         "advantage and attracts (blue); one below the mean has a negative advantage and repels (orange).",
         "The advantage gives each rollout a sign: move toward it, or away from it."),
        ("③ Pull and push",
         "From a point $x_t$ on a curve, the tangent ends at the clean prediction (circle). Each rollout pulls this "
         "prediction toward its endpoint if it did better than its group, and pushes it away if it did worse.",
         "At high noise both the pull and the push point toward the high-Reward peak; near the data they act locally."),
        ("④ The mean force",
         "Averaged over all rollouts that pass through a point, the pulls and pushes give the mean force on the "
         "curves. It is global at high noise, where the prediction lies between the peaks, and local near the data.",
         "The arrows show the mean force of the reward term at each point (DiffusionNFT, β = 1)."),
        ("⑤ Training",
         "Training, idealized here as following the tilted targets $p^*\\propto p\\,e^{\\mathrm{Reward}/\\tau}$ with $\\tau$ "
         "decreasing, bends "
         "the curves toward the high peak. The noise that reaches the low peak shrinks, and the force fades as "
         "fewer rollouts land there.",
         "The grey curves are those of the base model."),
    ]
    # 1. the base model, the curves drawn from the noise to the data
    for k in range(0, len(ts), 2):
        vw.put(draw(S0, 0, *T[0], reveal=k / (len(ts) - 1), particles=k))
    vw.put(draw(S0, 0, *T[0]), sec(1.5))
    # 2. the rollouts scored against the batch
    vw.put(draw(S0, 1, *T[1], show_adv=True), sec(4))
    # 3. pull and push, swept slowly over the noise levels
    sweep = np.linspace(0.9, 0.1, 216)
    poster = draw(S0, 2, *T[2], show_adv=True, t_star=float(sweep[0]))
    vw.put(poster, sec(2.5))
    for t_star in sweep:
        frame = draw(S0, 2, *T[2], show_adv=True, t_star=float(t_star))
        vw.put(frame)
        if abs(t_star - 0.5) < 1.9e-3:
            poster = frame
            vw.put(frame, sec(1.5))
    vw.put(frame, sec(1.5))
    # 4. the mean force
    for a in np.linspace(0.1, 1, sec(1.5)):
        vw.put(draw(S0, 3, *T[3], show_adv=True, show_field=float(a)))
    vw.put(draw(S0, 3, *T[3], show_adv=True, show_field=1.0), sec(3.5))
    # 5. training along the tilted targets
    betas = np.geomspace(*P["betas"], 72)
    for beta in betas:
        vw.put(draw(stage(float(beta)), 4, *T[4], show_adv=True, show_field=1.0, ghost=S0), 2)
    st = stage(float(betas[-1]))
    end = ("⑤ After training",
           "The generator now sends most of the noise to the high-Reward peak, and fewer curves end on the low peak.",
           f"Mass on the high-Reward peak: {S0['mass_hi']:.2f} before training, {st['mass_hi']:.2f} after.")
    vw.put(draw(st, 4, *end, ghost=S0), sec(4))
    vw.close()
    Image.fromarray(poster).save(OUT / f"{name}.png", optimize=True)
    plt.close(fig)
    plt.rcParams.update(saved)


DISC_STYLES = {"refl": (COLORS["refl"], ":"), "opsd+tuned": (COLORS["opsd"], ":")}


def bernoulli_kl(s, p0):
    """The smallest KL(q || p) of any q with success rate s, when p has success rate p0 (a binary reward)."""
    s = np.clip(s, 1e-9, 1 - 1e-9)
    return s * np.log(s / p0) + (1 - s) * np.log((1 - s) / (1 - p0))


def _smooth(y, w=10):
    k = np.ones(w) / w
    return np.stack([np.convolve(np.pad(r, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid") for r in y])


def fig_discrete_landscape(name="discrete_landscape"):
    """The two discrete rewards with the base model's 16-step samples, and the base model restricted to the region,
    which is the limit of the tilted targets as tau -> 0 (the closest distribution with success rate 1)."""
    s = np.load(BDIR / "samples.npz")
    refs = torch.load(BDIR / "refs.pt")
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), layout="constrained")
    for ax, kind in zip(axs[:2], REWARD_REGIONS):
        reward_contours(ax, kind)
        dots(ax, s["ode_K16"], "k", s=1.5, alpha=0.45)
        p0 = refs["pool_stats"][f"{kind}_K16"]["p0"]
        plane(ax, f"region of radius {REWARD_REGIONS[kind][1]}: R = 1 inside, 0 outside\n"
                  f"base model, 16 steps: success rate {p0:.3f}")
    reward_contours(axs[2], "region")
    dots(axs[2], refs["inside"]["region_K16"][:2000].numpy(), C_PSTAR, s=1.5, alpha=0.5)
    p0 = refs["pool_stats"]["region_K16"]["p0"]
    plane(axs[2], f"base model restricted to the region (tau -> 0)\nsuccess rate 1 at KL = -log {p0:.3f} = "
                  f"{-np.log(p0):.2f} nats")
    save(fig, name)


def fig_discrete_curves(name="discrete_curves", K=16):
    """Success rate, KL(model || base), the share of groups whose rollouts do not all have the same reward, and the
    off-manifold fraction, for both discrete rewards."""
    rows = [("region", ["grpo", "awm", "nft", "refl", "opsd+tuned"]), ("region_small", ["grpo", "awm", "nft"])]
    fig, axs = plt.subplots(2, 4, figsize=(17, 6.6), layout="constrained")
    for a, (group, runs) in enumerate(rows):
        d = load_group(group, runs)
        title = "large region" if group == "region" else "small region"
        for run in runs:
            c, ls = DISC_STYLES.get(run, (color_of(run), "-"))
            r = d[run]
            _band(axs[a, 0], r["steps"], r[f"reward_k{K}"], c, run_label(run), ls)
            _band(axs[a, 1], r["steps"], r[f"kl_ref_k{K}"], c, run_label(run), ls)
            _band(axs[a, 2], np.arange(r["log"]["informative"].shape[1]), _smooth(r["log"]["informative"]), c,
                  run_label(run), ls)
            _band(axs[a, 3], r["steps"], r[f"off_k{K}"], c, run_label(run), ls)
        for ax, t in zip(axs[a], ("success rate", "KL(model || base)", "groups with a signal (not all equal)",
                                  "off-manifold fraction")):
            ax.set_title(f"{title}: {t}", fontsize=10)
            ax.grid(alpha=0.25)
            if a == 1:
                ax.set_xlabel("outer iteration")
        axs[a, 1].set_yscale("symlog", linthresh=0.1)
        axs[a, 0].legend(fontsize=8)
    save(fig, name)


def fig_discrete_pareto(name="discrete_pareto", K=16):
    """Success rate against KL(model || base) over training, against the exact frontier of a binary reward,
    KL_Bernoulli(s || p0), without and with a velocity penalty."""
    refs = torch.load(BDIR / "refs.pt")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for ax, (group, kind, runs) in zip(axs, (("region", "region", ["grpo", "awm", "nft", "grpo+kl0.1", "awm+kl0.1",
                                                                    "nft+kl0.1"]),
                                             ("region_small", "region-small", ["grpo", "awm", "nft"]))):
        p0 = refs["pool_stats"][f"{kind}_K16"]["p0"]
        s = np.linspace(p0, 0.9995, 300)
        ax.plot(bernoulli_kl(s, p0), s, c="k", lw=2, label=f"frontier: KL_Bernoulli(s || {p0:.3f})")
        d = load_group(group, runs)
        for run in runs:
            ls = "--" if "+kl" in run else "-"
            ax.plot(d[run][f"kl_ref_k{K}"].mean(0), d[run][f"reward_k{K}"].mean(0), c=color_of(run), ls=ls, lw=1.6,
                    marker="o", ms=2.5, label=run_label(run))
        ax.set(xscale="symlog", xlabel="KL(model || base)  (kNN estimate, nats)", ylabel="success rate",
               title=f"{'large' if group == 'region' else 'small'} region: training trajectories (mean over seeds)")
        ax.title.set_fontsize(10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    save(fig, name)


def fig_discrete_group(name="discrete_group", K=16):
    """The group size with the small region: success rate and the share of groups with a signal."""
    d = load_group("region_small", ["grpo+g4", "grpo", "grpo+g64", "nft+g4", "nft", "nft+g64"])
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.5), layout="constrained")
    for b_, m in enumerate(("grpo", "nft")):
        for j, (g, run) in enumerate(((4, f"{m}+g4"), (16, m), (64, f"{m}+g64"))):
            r = d[run]
            _band(axs[2 * b_], r["steps"], r[f"reward_k{K}"], color_of(m), f"group of {g}", VARIANT[j])
            _band(axs[2 * b_ + 1], np.arange(r["log"]["informative"].shape[1]), _smooth(r["log"]["informative"]),
                  color_of(m), f"group of {g}", VARIANT[j])
        axs[2 * b_].set_title(f"{LABELS[m]}: success rate", fontsize=10)
        axs[2 * b_ + 1].set_title(f"{LABELS[m]}: groups with a signal", fontsize=10)
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.set_xlabel("outer iteration")
        ax.legend(fontsize=8)
    save(fig, name)


def make_figures():
    """Every figure and animation of the post."""
    anim_intro()
    fig_reward()
    fig_teaser()
    update_field()
    forces_figures()
    main_figures()
    fig_pareto()
    fig_omega_curves()
    fig_stale()
    fig_stale_samples()
    anim_omega_samples()
    fig_ablation("abl_selfreg", [["nft", "nft+wreg0"], ["awm", "awm+wregold"]], "abl_selfreg",
                 metrics=("reward", "kl_ref", "off"))
    fig_ablation("abl_base", [["awm", "awm+baseold"], ["nft", "nft+basemoving"]], "abl_base",
                 metrics=("reward", "kl_ref", "off"))
    fig_ablation("abl_grpo", [["grpo", "grpo+clip0.05", "grpo+clip1"]], "abl_grpo",
                 metrics=("reward", "p_high", "kl_ref"))
    fig_opsd_grad()
    fig_ablation("abl_opsd", OPSD_ROWS, "abl_opsd", metrics=("reward", "p_high", "kl_ref"), labels=OPSD_LABELS)
    fig_kl_sweep()
    fig_beta()
    fig_kl_curves()
    fig_kl_t()
    fig_discrete_landscape()
    fig_discrete_curves()
    fig_discrete_pareto()
    fig_discrete_group()
    anim_samples("region", ["grpo", "awm", "nft", "nft+kl0.1", "refl"], "discrete_samples", kind="region",
                 title="Discrete reward (large region)", legend_loc="center right")
    hack_figures()


OMEGA_SHOW = (("nft", ("nft+omraw", "nft", "nft+ompos", "nft+adaptive-ompos", "nft+omneg")),
              ("awm", ("awm", "awm+omclip", "awm+ompos", "awm+adaptive-ompos", "awm+omneg")))
# Runs whose samples leave the data: shown on a wider plane instead of the zoom window.
OMEGA_WIDE = {"nft+omneg": ((-4, 4), (-4, 4)), "awm+omneg": ((-4, 4), (-4, 4))}
# The row names of the Part I table; for DiffusionNFT each scalar is divided by beta.
OMEGA_LABELS = {"nft+omraw": "A", "nft": "clip(A, −1, 1) (default)", "nft+omsign": "sign(A)",
                "nft+ompos": "clip(A, 0, +∞)", "nft+omneg": "clip(A, −∞, 0)",
                "nft+adaptive": "clip(A, −1, 1), adaptive weights", "nft+adaptive-ompos": "clip(A, 0, +∞), adaptive weights",
                "awm": "A (default)", "awm+omclip": "clip(A, −1, 1)", "awm+omsign": "sign(A)",
                "awm+ompos": "clip(A, 0, +∞)", "awm+omneg": "clip(A, −∞, 0)",
                "awm+adaptive": "A, adaptive weights", "awm+adaptive-ompos": "clip(A, 0, +∞), adaptive weights"}


def omega_label(run):
    return f"{LABELS[run.partition('+')[0]]}: {OMEGA_LABELS[run]}"


# Part I curves: one row per method, the colour is the scalar and the line style the weight (solid 1/t^2, dashed
# adaptive).
OMEGA_CURVES = (("nft", ("nft+omraw", "nft", "nft+omsign", "nft+ompos", "nft+adaptive", "nft+adaptive-ompos")),
                ("awm", ("awm", "awm+omclip", "awm+omsign", "awm+ompos", "awm+adaptive", "awm+adaptive-ompos")))
OMEGA_COLORS = {"A": "#1f77b4", "clip": "#d62728", "sign": "#2ca02c", "pos": "#9467bd"}
OMEGA_SCALAR = {"nft+omraw": "A", "nft": "clip", "nft+omsign": "sign", "nft+ompos": "pos", "nft+adaptive": "clip",
                "nft+adaptive-ompos": "pos", "awm": "A", "awm+omclip": "clip", "awm+omsign": "sign",
                "awm+ompos": "pos", "awm+adaptive": "A", "awm+adaptive-ompos": "pos"}


def fig_omega_curves(name="abl_omega", K=16, mark=0.9):
    """Part I of Section 5.4: reward and KL(model || base) of every variant of the signed scalar and the weight,
    with the first evaluation at which the mean reward over seeds reaches `mark`."""
    d = load_group("abl_omega", [r for _, runs in OMEGA_CURVES for r in runs])
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    for a, (m, runs) in enumerate(OMEGA_CURVES):
        for run in runs:
            c, ls = OMEGA_COLORS[OMEGA_SCALAR[run]], "--" if "adaptive" in run else "-"
            lw = 2.6 if run == m else 1.6
            st, rw = np.asarray(d[run]["steps"]), d[run][f"reward_k{K}"]
            hit = np.where(rw.mean(0) >= mark)[0]
            label = OMEGA_LABELS[run] + (f",  {mark} at {int(st[hit[0]])}" if len(hit) else f",  never {mark}")
            _band(axs[a, 0], st, rw, c, label, ls, lw)
            _band(axs[a, 1], st, d[run][f"kl_ref_k{K}"], c, label, ls, lw)
            if len(hit):
                axs[a, 0].plot(st[hit[0]], rw.mean(0)[hit[0]], "o", c=c, ms=7, mec="k", mew=0.8, zorder=5)
        axs[a, 0].axhline(mark, c="0.4", ls=":", lw=1.2)
        axs[a, 0].text(2, mark + 0.008, f"reward {mark}", fontsize=9, color="0.3", va="bottom")
        axs[a, 1].set_yscale("symlog", linthresh=0.1)
        axs[a, 0].legend(fontsize=9.5, loc="lower right", title=f"{LABELS[m]}: $\\omega$, weight", title_fontsize=10)
        for b_, key in enumerate(("reward", "kl_ref")):
            ax = axs[a, b_]
            ax.set_title(f"{LABELS[m]}: {CURVE_TITLES[key]}", fontsize=12)
            ax.tick_params(labelsize=10)
            ax.grid(alpha=0.25)
            if a == 1:
                ax.set_xlabel("outer iteration", fontsize=11)
    save(fig, name)


def anim_omega_samples(name="omega_samples", K=16, half=(0.75, 0.5), bg=0.4):
    """Part I of Section 5.4: samples over training (seed 0, the fixed evaluation noises) of the variants of the
    signed scalar and the weight with the largest gaps in KL, against the data. The base model is shown on the whole
    plane with the zoom window; the trained models, which all gather at the high peak, inside that window. The reward
    background is faded (alpha bg) so that the data stay visible."""
    from matplotlib.patches import Rectangle
    data = data_ref()
    d = load_group("abl_omega", [r for _, runs in OMEGA_SHOW for r in runs])
    steps = d[OMEGA_SHOW[0][1][0]]["steps"]
    cx, cy = Reward("on").mu[0].tolist()
    win = ((cx - half[0], cx + half[0]), (cy - half[1] - 0.05, cy + half[1] - 0.05))
    # Two rows of three panels per method: base, first two runs / the wide run, the next two runs.
    fig, axs = plt.subplots(2 * len(OMEGA_SHOW), 3, figsize=(15, 4.3 * 2 * len(OMEGA_SHOW)), layout="constrained")
    frames = []
    for p in range(len(steps)):
        for a, (m, runs) in enumerate(OMEGA_SHOW):
            top, bot = axs[2 * a], axs[2 * a + 1]
            panels = list(zip([top[1], top[2], bot[1], bot[2], bot[0]], runs))
            ax = top[0]
            ax.cla()
            reward_contours(ax, alpha=bg)
            dots(ax, data, "0.3", s=1.0, alpha=0.45)
            dots(ax, d[runs[0]][f"k{K}"][0], "k", s=1.2, alpha=0.35, z=2)
            ax.add_patch(Rectangle((win[0][0], win[1][0]), win[0][1] - win[0][0], win[1][1] - win[1][0], fill=False,
                                   ec="k", lw=1.2, ls="--", zorder=4))
            plane(ax, "base model (dashed: the zoom window of the other panels)")
            for ax, run in panels:
                ax.cla()
                reward_contours(ax, alpha=bg)
                dots(ax, data, "0.25", s=1.5 if run in OMEGA_WIDE else 4, alpha=0.6)
                dots(ax, d[run][f"k{K}"][p], color_of(run), s=2.5 if run in OMEGA_WIDE else 3.5, alpha=0.8, z=2)
                r, kl, klf = (d[run][f"{k}_k{K}"][0, p] for k in ("reward", "kl_ref", "kl_ref_fwd"))
                if run in OMEGA_WIDE:
                    plane(ax, f"{omega_label(run)} (wider plane)\nreward {r:.2f},  off-manifold "
                              f"{d[run][f'off_k{K}'][0, p]:.2f}", lim=OMEGA_WIDE[run])
                else:
                    plane(ax, f"{omega_label(run)}\nreward {r:.2f},  KL(model||base) {kl:.1f},  "
                              f"KL(base||model) {klf:.1f}", lim=win)
            for ax in (*top, *bot):
                ax.title.set_fontsize(10.5)
        fig.suptitle(f"Part I: {K}-step samples of seed 0, iteration {int(steps[p])}   (data in dark grey; reward "
                     f"faded in the background)", fontsize=13)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name)


def main_figures():
    """Section 5.3: the curves and the samples of the main comparison."""
    for K in (16, 8):
        fig_curves(f"main_k{K}", MAIN_SHOW, f"rl_curves_k{K}", K=K)
    anim_samples("main_k16", list(MAIN_SHOW), "rl_samples_k16", title="RL fine-tuning, no velocity penalty")


def hack_figures():
    """Section 5.6: samples without a penalty, the terms that act within one iteration, and a penalty whose weight
    stops each method at about 1 nat with the two-moons reward. The narrower ranges of t go to Appendix E."""
    anim_samples("hack", list(MAIN_SHOW), "hack_samples", kind="hack", curve="off",
                 title="Off-manifold reward, no velocity penalty")
    fig_curves("hack", [r for r in HACK_TERMS if not r.endswith("t0.5")], "hack_terms", metrics=("reward", "off"))
    fig_curves("hack", list(HACK_MATCHED), "hack_matched", metrics=("reward", "off", "kl_ref"))


def pick_three(x_hat, R):
    """The rollout nearest the high peak, the one nearest the low peak, and the one with the lowest reward."""
    mu = Reward("on").mu
    return [int(((x_hat - mu[0]) ** 2).sum(-1).argmin()), int(((x_hat - mu[1]) ** 2).sum(-1).argmin()),
            int(R.argmin())]


def inner_loop(steps=300, n=64, lr=3e-4, t=0.3, K=16, seed=1):
    """E2: one outer iteration in slow motion. From the base model (theta = theta_old), one batch of n rollouts and
    one fixed query per rollout, every method takes `steps` optimizer steps on its decoupled loss. With few rollouts
    the network can move each prediction on its own, so x_z follows the per-sample force to its fixed point:
    x_old + g where self-regression balances a fixed displacement (DiffusionNFT, DiffusionOPSD), the rollout itself
    for AWM with A > 0 (and no fixed point for A < 0), the clip boundary for FlowGRPO, a peak of R for ReFL."""
    base, reward = load_base(), Reward("on")
    eps, eps_q = cpu_randn((n, DIM), 4343 + seed), cpu_randn((n, DIM), 5343 + seed)
    out = {}
    for m in MAIN:
        seed_all(seed)
        tr = METHODS[m](method_cfg(m, k_roll=K, groups=n // 16, lr=lr), base, reward)
        b = tr.rollout(eps, generator=torch.Generator().manual_seed(seed + 77))
        q = tr.query(b, t=t, eps=eps_q, k=int(round((1 - t) * K)))
        idx = pick_three(b.x_hat, b.R)
        rec = defaultdict(list)
        for s in range(steps + 1):
            q.extra = {}
            p, W_reg, W_rwd, omega = tr.points(q)
            if m == "awm":
                # AWM's own velocity penalty toward the old policy, lam |v_theta - v_old|^2 with lam = AWM_LAM, i.e.
                # a self-regression toward x_old. Without it the repelled rollouts (A < 0) have no fixed point and
                # this inner loop diverges, dragging the whole network with them.
                p.x_reg, W_reg = q.x_old, AWM_LAM * W_rwd
            F_reg, F_rwd = forces(p, W_reg, W_rwd, omega)
            rw = p.x_rwd if isinstance(p.x_rwd, tuple) else (p.x_rwd,)
            om = omega if isinstance(omega, tuple) else (omega,)
            nan = torch.full_like(p.x_z, float("nan"))
            if m == "awm":
                A = _col(om[0], p.x_z)
                fixed = (AWM_LAM * q.x_old + A * q.x_hat) / (AWM_LAM + A)
            elif p.x_reg is not None:
                fixed = p.x_reg + sum(_col(o, p.x_z) * (x - p.x_base) for x, o in zip(rw, om))
            else:
                fixed = nan
            for k, v in dict(x_z=p.x_z.detach(), x_reg=nan if p.x_reg is None else p.x_reg, x_base=p.x_base,
                             x_rwd=rw[0], x_rwd2=rw[1] if len(rw) > 1 else nan, F_reg=F_reg, F_rwd=F_rwd,
                             fixed=fixed, omega=_col(om[0], p.x_z)[:, 0]).items():
                rec[k].append(v[idx].detach().numpy())
            if s == steps:
                break
            loss = tr.loss(p, W_reg, W_rwd, omega)
            tr.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tr.policy.parameters(), 1.0)
            tr.opt.step()
        out[m] = {k: np.stack(v) for k, v in rec.items()}
        out[m].update(x_hat=b.x_hat[idx].numpy(), x_t=q.x_t[idx].numpy(), x_old=q.x_old[idx].numpy(),
                      A=b.A[idx].numpy(), R=b.R[idx].numpy())
        if m == "grpo":
            out[m]["x_r"] = q.x_r[idx].numpy()
    return out


FORCE_LEGEND = [
    plt.Line2D([], [], marker="*", ls="", c="k", ms=9, label="rollout $\\hat x$ (FlowGRPO: action $x_r$)"),
    plt.Line2D([], [], marker="x", ls="", c="0.45", label="noisy state $\\tilde x_t$"),
    plt.Line2D([], [], marker="o", ls="", c="k", label="prediction $\\tilde x_\\theta$ and its path"),
    plt.Line2D([], [], marker="o", ls="", mfc="none", mec=C_REG, ms=8, label="old prediction $\\tilde x_{\\mathrm{old}}$"),
    plt.Line2D([], [], marker="s", ls="", mfc="none", mec="k", label="base anchor $\\tilde x_{\\mathrm{base}}$"),
    plt.Line2D([], [], marker="D", ls="", c=C_RWD, mec="k", label="rewarded point $\\tilde x_{\\mathrm{rwd}}$"),
    plt.Line2D([], [], marker="P", ls="", c="#9467BD", label="fixed point $\\tilde x_{\\mathrm{reg}} + g$"),
    plt.Line2D([], [], c=C_POS, lw=2, label="reward force, $\\omega > 0$ (attract)"),
    plt.Line2D([], [], c=C_NEG, lw=2, label="reward force, $\\omega < 0$ (repel)"),
    plt.Line2D([], [], c=C_REG, lw=2, label="self-regression force"),
]
PICK_NAMES = ("nearest the high peak", "nearest the low peak", "lowest reward")
AWM_LAM = 2.0
INNER_LABELS = {**LABELS, "awm": f"AWM + penalty toward old (lambda = {AWM_LAM:g})"}


def _window(r, i):
    """A square window around everything that one rollout's panel shows."""
    star = r["x_r"][i] if "x_r" in r else r["x_hat"][i]
    pts = np.concatenate([r["x_z"][:, i], star[None], r["x_old"][i][None], r["fixed"][:, i]])
    pts = pts[np.isfinite(pts).all(1)]
    lo, hi = pts.min(0), pts.max(0)
    half = float(np.clip((hi - lo).max() / 2 + 0.12, 0.3, 1.6))
    c = (lo + hi) / 2
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def _draw_inner(ax, r, i, s, scale, lim, arrows_at=None):
    """One rollout of one method: the path of its prediction up to inner step s, the anchors at step s and the
    forces at step `arrows_at` (default s), drawn at the prediction of that step."""
    data = data_ref()
    ax.cla()
    reward_contours(ax)
    dots(ax, data, C_DATA, s=2.0, alpha=0.4)
    star = r["x_r"][i] if "x_r" in r else r["x_hat"][i]
    ax.scatter(*star, marker="*", s=130, c="k", edgecolors="white", linewidths=0.5, zorder=4)
    ax.scatter(*r["x_t"][i], marker="x", s=30, c="0.45", lw=1.2, zorder=4)
    ax.scatter(*r["x_old"][i], s=95, facecolors="none", edgecolors=C_REG, linewidths=1.5, zorder=5)
    if np.isfinite(r["x_base"][s, i]).all():
        ax.scatter(*r["x_base"][s, i], marker="s", s=50, facecolors="none", edgecolors="k", linewidths=1.0, zorder=6)
    for key in ("x_rwd", "x_rwd2"):
        if np.isfinite(r[key][s, i]).all():
            ax.scatter(*r[key][s, i], marker="D", s=42, c=C_RWD, edgecolors="k", linewidths=0.5, zorder=6)
    if np.isfinite(r["fixed"][s, i]).all():
        ax.scatter(*r["fixed"][s, i], marker="P", s=80, c="#9467BD", edgecolors="white", linewidths=0.5, zorder=6)
    path = r["x_z"][: s + 1, i]
    ax.plot(path[:, 0], path[:, 1], c="k", lw=1.1, zorder=6)
    a = s if arrows_at is None else arrows_at
    xa = r["x_z"][a, i]
    Fw, Fr = r["F_rwd"][a, i], r["F_reg"][a, i]
    if np.linalg.norm(Fw) > 0:
        arrow(ax, xa, xa + scale * Fw, C_POS if r["omega"][0, i] > 0 else C_NEG, lw=2.2, z=7)
    if np.linalg.norm(Fr) > 0:
        arrow(ax, xa, xa + scale * Fr, C_REG, lw=2.0, z=7)
    ax.scatter(*r["x_z"][s, i], s=45, c="k", zorder=8)
    plane(ax, lim=lim)


def forces_figures(steps=300, name="forces"):
    """E2: the slow-motion outer iteration of `inner_loop`: a still (rows: methods, columns: the three rollouts) with
    the forces at the first inner step and the whole path of the prediction, and an animation over the inner steps."""
    res = inner_loop(steps=steps)
    lims = {(m, i): _window(res[m], i) for m in MAIN for i in range(3)}
    scales = {}
    for m in MAIN:
        half = np.median([lims[(m, i)][0][1] - lims[(m, i)][0][0] for i in range(3)]) / 2
        scales[m] = 0.5 * half / max(np.linalg.norm(res[m]["F_rwd"][0], axis=-1).max(), 1e-12)

    def title(m, i):
        r = res[m]
        return f"{PICK_NAMES[i]}: A = {r['A'][i]:+.2f}, omega = {r['omega'][0, i]:+.3g}"

    fig, axs = plt.subplots(len(MAIN), 3, figsize=(10.5, 3.45 * len(MAIN)), layout="constrained")
    for a, m in enumerate(MAIN):
        for i in range(3):
            _draw_inner(axs[a, i], res[m], i, steps, scales[m], lims[(m, i)], arrows_at=0)
            axs[a, i].set_title(title(m, i), fontsize=8.5)
        axs[a, 0].set_ylabel(INNER_LABELS[m], fontsize=9.5)
    fig.legend(handles=FORCE_LEGEND, loc="outside lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f"One outer iteration in slow motion: forces at the first inner step (arrows) and the path of the "
                 f"prediction over {steps} inner steps", fontsize=11)
    save(fig, name)
    fig, axs = plt.subplots(3, len(MAIN), figsize=(3.4 * len(MAIN), 3.6 * 3 + 1.2), layout="constrained")
    frames = []
    for s in list(range(0, 40, 2)) + list(range(40, steps + 1, 8)):
        for a, m in enumerate(MAIN):
            for i in range(3):
                _draw_inner(axs[i, a], res[m], i, s, scales[m], lims[(m, i)])
                axs[i, a].set_title(f"{INNER_LABELS[m] if i == 0 else ''}\n{title(m, i)}", fontsize=7.5)
        if not frames:
            fig.legend(handles=FORCE_LEGEND, loc="outside lower center", ncol=5, fontsize=8, frameon=False)
        fig.suptitle(f"One outer iteration in slow motion: inner step {s}  (arrows: forces on the prediction, "
                     f"rescaled per method)", fontsize=11)
        frames.append(grab(fig))
    plt.close(fig)
    write(frames, name, fps=8, hold=16)
    return res


@torch.no_grad()
def update_field(ts=(0.8, 0.3), n=65536, K=16, name="update_field", seed=0):
    """E2: the mean of the update F_reg + F_rwd over many rollouts of the base model, binned by the position of
    the moved point, for every method at the start of training (theta = theta_old), at two query levels.
    FlowGRPO's per-sample force points along the sampling noise x_r - mu, so its mean needs 8 times more rollouts."""
    seed_all(seed)
    base, reward = load_base(), Reward("on")
    fig, axs = plt.subplots(len(ts), len(MAIN), figsize=(4.0 * len(MAIN), 3.2 * len(ts)), layout="constrained")
    for j, m in enumerate(MAIN):
        nm = 8 * n if m == "grpo" else n
        tr = METHODS[m](method_cfg(m, k_roll=K, groups=nm // 16), base, reward)
        b = tr.rollout(torch.randn(nm, DIM))
        for i, t in enumerate(ts):
            draw_field(axs[i, j], m, *mean_field(tr, b, t, K))
            plane(axs[i, j], f"{LABELS[m]}   ({'level r' if m == 'grpo' else f't = {t}'})")
    fig.suptitle("Mean update of the moved point at the start of training, binned by its position "
                 "(arrows rescaled per panel; dots: the moved points)", fontsize=11)
    save(fig, name)


@torch.no_grad()
def mean_field(tr, b, t, K, nb=(22, 17), min_count=8):
    q = tr.query(b, t=t, k=int(round((1 - t) * K)))
    p, W_reg, W_rwd, omega = tr.points(q)
    F = sum(forces(p, W_reg, W_rwd, omega)).numpy()
    xz = p.x_z.detach().numpy()
    ex = np.linspace(*XLIM, nb[0] + 1), np.linspace(*YLIM, nb[1] + 1)
    ix = np.clip(np.digitize(xz[:, 0], ex[0]) - 1, 0, nb[0] - 1)
    iy = np.clip(np.digitize(xz[:, 1], ex[1]) - 1, 0, nb[1] - 1)
    cnt, S = np.zeros(nb), np.zeros(nb + (2,))
    np.add.at(cnt, (ix, iy), 1)
    np.add.at(S, (ix, iy), F)
    ok = cnt >= min_count
    cx, cy = np.meshgrid((ex[0][:-1] + ex[0][1:]) / 2, (ex[1][:-1] + ex[1][1:]) / 2, indexing="ij")
    return xz, cx[ok], cy[ok], S[ok] / cnt[ok][:, None]


def draw_field(ax, m, xz, cx, cy, mean, length=0.28):
    reward_contours(ax)
    dots(ax, data_ref(), C_DATA, s=0.8, alpha=0.25)
    dots(ax, xz[:3000], color_of(m), s=0.8, alpha=0.25)
    s = length / max(np.quantile(np.linalg.norm(mean, axis=-1), 0.9), 1e-12)
    ax.quiver(cx, cy, s * mean[:, 0], s * mean[:, 1], angles="xy", scale_units="xy", scale=1, width=0.006,
              color="k", zorder=5)


@torch.no_grad()
def fig_thumb(m="nft", t=0.3, n=65536, K=16, name="thumb", seed=0, px=600):
    """The square thumbnail of the post on the home page: one panel of the update field (DiffusionNFT at t = 0.3),
    without axes, frame or title, on a transparent background, px x px pixels like the thumbnail of the first post."""
    seed_all(seed)
    base, reward = load_base(), Reward("on")
    tr = METHODS[m](method_cfg(m, k_roll=K, groups=n // 16), base, reward)
    fig = plt.figure(figsize=(px / 100, px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_field(ax, m, *mean_field(tr, tr.rollout(torch.randn(n, DIM)), t, K))
    im = ax.images[0]
    im.set_alpha(0.8 * np.clip(np.asarray(im.get_array()) / 0.3, 0, 1))
    cy, half = 0.1, 2.25
    ax.set(xlim=(-half, half), ylim=(cy - half, cy + half), aspect="equal")
    ax.axis("off")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=100, transparent=True)
    plt.close(fig)
    print(f"[fig] {OUT / name}.png", flush=True)


@torch.no_grad()
def fig_teaser(n=65536, K=16, t=0.8, name="teaser", seed=0):
    """The preview image of the page: the mean update at t = 0.8 for a group-advantage method (DiffusionNFT) and a
    reward-gradient method (DiffusionOPSD), and their samples after 150 iterations."""
    seed_all(seed)
    base, reward = load_base(), Reward("on")
    runs = ("nft", "opsd+tuned")
    main = load_group("main_k16", runs)
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6), layout="constrained")
    for ax, run in zip(axs[:2], runs):
        m = run.partition("+")[0]
        tr = METHODS[m](method_cfg(m, k_roll=K, groups=n // 16), base, reward)
        draw_field(ax, m, *mean_field(tr, tr.rollout(torch.randn(n, DIM)), t, K))
        plane(ax, f"{LABELS[m]}: mean update at t = {t}")
    for ax, run in zip(axs[2:], runs):
        reward_contours(ax)
        dots(ax, data_ref(), C_DATA, s=1.0, alpha=0.3)
        p = int(np.argmin(np.abs(main[run]["steps"] - 150)))
        dots(ax, main[run]["k16"][p], color_of(run), s=2.0, alpha=0.6, z=2)
        plane(ax, f"{run_label(run)}: samples after 150 iterations")
    save(fig, name)


# ====================================================================================================
# the interactive page: live/index.html reads live/data.js, written here
# ====================================================================================================
LIVE = ROOT.parent / "live"


def _b64(a, dtype=np.float32):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


@torch.no_grad()
def export_live(n_roll=1024, n_data=1500, n_cloud=800, K=16, sde_a=0.7):
    """Everything the page needs to run the five methods in the browser: the base network (the old and the
    reference policy at the start of an iteration), the rewards, held-out data, base rollouts (ODE endpoints and
    the stored SDE transitions of FlowGRPO), and the recorded training runs for the replay. A few base-network
    outputs are included so that live/test_core.mjs can check the JavaScript forward pass against PyTorch."""
    base = load_base()
    layers = [m for m in base.net if isinstance(m, nn.Linear)]
    net = dict(freqs=base.emb.freqs.tolist(),
               layers=[dict(n_in=l.in_features, n_out=l.out_features, W=_b64(l.weight), b=_b64(l.bias))
                       for l in layers])
    rc = RewardCfg()
    rewards = {k: dict(mu=Reward(k).mu.tolist(), a=[rc.a_hi, rc.a_lo], sigma=rc.sigma) for k in REWARD_PEAKS}
    rewards.update({k: dict(mu=Reward(k).mu.tolist(), radius=REWARD_REGIONS[k][1]) for k in REWARD_REGIONS})
    eps = cpu_randn((n_roll, DIM), 7001)
    ode = ode_sample(base, eps, K)
    _, path = sde_sample(base, eps, K, sde_a, torch.Generator().manual_seed(7002))
    ts = time_grid(K)
    coef = [[float(c) for c in sde_coeffs(ts[k], ts[k + 1], K, sde_a)] for k in range(K)]
    x_chk, t_chk = cpu_randn((8, DIM), 7003), torch.linspace(0.05, 0.95, 8)[:, None]
    # The decoupled forces of every method on the first 16 rollouts at theta = theta_old, for the JavaScript test.
    t_m, eps_m = 0.4, cpu_randn((16, DIM), 7004)
    forces_chk = {}
    raw = dict(**OPSD_R, opsd_step="raw", opsd_gamma="const")
    for key, m, kw in [(m, m, {}) for m in MAIN] + [("opsd_rawconst", "opsd", raw)]:
        tr = METHODS[m](RLCfg(method=m, k_roll=K, groups=1, sde_a=sde_a, **kw), base, Reward("on"))
        xh = path[-1, :16] if tr.sampler == "sde" else ode[:16]
        R = tr.reward(xh)
        b = Batch(xh, R, *tr.advantage(R), path[:, :16] if tr.sampler == "sde" else None)
        p, W_reg, W_rwd, omega = tr.points(tr.query(b, t=t_m, eps=eps_m, k=int(round((1 - t_m) * K))))
        forces_chk[key] = sum(forces(p, W_reg, W_rwd, omega)).tolist()
    replay = {}
    for key, group, label, kind, runs in (("main", "main_k16", "two-moons reward (main comparison)", "on", MAIN_SHOW),
                                          ("hack", "hack", "off-manifold reward", "hack", MAIN_SHOW),
                                          ("region", "region", "discrete reward (large region)", "region", MAIN_SHOW)):
        d = load_group(group, list(runs))
        clouds = np.stack([d[r]["k16"][:, :n_cloud] for r in runs])          # [method, frame, n, 2]
        replay[key] = dict(label=label, reward=kind, steps=d[runs[0]]["steps"].tolist(),
                           clouds=_b64(np.clip(clouds, -3.2, 3.2) * 1e4, np.int16), n=n_cloud,
                           labels={m: run_label(r) for m, r in zip(MAIN, runs)},
                           metrics={m: {k: np.round(d[r][f"{k}_k16"].mean(0), 4).tolist()
                                        for k in ("reward", "p_high", "kl_ref", "off")} for m, r in zip(MAIN, runs)})
    out = dict(
        net=net, rewards=rewards, K=K, sde_a=sde_a, ts=ts, sde=coef, xlim=XLIM, ylim=YLIM,
        data=np.round(torch.load(BDIR / "refs.pt")["A"][:n_data].numpy(), 4).tolist(),
        ode=_b64(ode), sde_path=_b64(path.permute(1, 0, 2)), n_roll=n_roll,     # sde_path: [rollout, K + 1, 2]
        methods=list(MAIN), labels={m: LABELS[m] for m in MAIN}, colors={m: COLORS[m] for m in MAIN},
        replay=replay,
        check=dict(x=x_chk.tolist(), t=t_chk[:, 0].tolist(), v=base(x_chk, t_chk).tolist(),
                   t_m=t_m, eps_m=eps_m.tolist(), forces=forces_chk),
    )
    LIVE.mkdir(parents=True, exist_ok=True)
    (LIVE / "data.js").write_text("window.LIVE = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"[live] {LIVE / 'data.js'} ({(LIVE / 'data.js').stat().st_size // 1024} kB)", flush=True)


# ====================================================================================================
# orchestration: jobs run as subprocesses of this file, several at a time
# ====================================================================================================
def job(group, method, tag="", seeds=(0, 1, 2), **kw):
    out = []
    for s in seeds:
        argv = ["--group", group, "--method", method, "--seed", str(s)] + (["--tag", tag] if tag else [])
        for k, v in kw.items():
            argv += ["--" + k.replace("_", "-"), str(v)]
        out.append(argv)
    return out


def show_spec(run):
    """(method, flags) of a run of MAIN_SHOW: the method's defaults, and OPSD_SETTINGS for DiffusionOPSD."""
    m = run.partition("+")[0]
    return m, (dict(OPSD_SETTINGS) if m == "opsd" else {})


def main_jobs():
    """E3: the five methods with their own stabilizers only (no velocity penalty), K = 16 and K = 8."""
    return [j for K in (16, 8) for run in MAIN_SHOW
            for j in job(f"main_k{K}", show_spec(run)[0], tag=run.partition("+")[2], k_roll=K, **show_spec(run)[1])]


# E4: one ingredient of the decomposition changed at a time (K = 16). Each entry: run name -> (method, flags).
OPSD_R = dict(kappa=0.2, eta=0.5)
# The settings of DiffusionOPSD in the experiments (Section 5.4): raw steps, a fixed normalizer, a weak
# self-regression and queries up to t = 0.8. Section 5.4 changes them one at a time.
OPSD_SETTINGS = dict(**OPSD_R, opsd_step="raw", opsd_gamma="const", beta=0.1)


def method_cfg(m, **kw):
    """The RLCfg of method m with the settings used in the experiments."""
    return RLCfg(method=m, **(OPSD_SETTINGS if m == "opsd" else {}), **kw)
KL_SWEEP = ("0", "0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1", "3")
BETAS = ("0.1", "0.25", "0.5", "1", "2")
KL_MATCH_GRID = {"grpo": ("0.02", "0.03", "0.05"), "awm": ("0.2", "0.3", "0.5", "0.7", "0.85", "0.92"), "nft": ("0.5", "0.7"),
                 "opsd+tuned": ("0.02", "0.03", "0.05"), "refl": ("0.03", "0.05", "0.1", "0.2")}
BETAS_SMALL = ("0.02", "0.05")
ABLATIONS = {
    "selfreg": {"nft": ("nft", {}), "nft+wreg0": ("nft", dict(w_reg="0")),
                "awm": ("awm", {}), "awm+wregold": ("awm", dict(w_reg="old"))},
    # Part II with a lagging old policy: more optimizer steps on one batch of rollouts, at a fixed budget of 1200
    # steps in total, so the only change is how far the model moves from the policy that drew the rollouts.
    "stale": {**{f"{m}+n{n}{tag}": (m, dict(n_inner=n, iters=1200 // n, eval_every=max(1, 1200 // n // 30), **kw))
                 for n in (16, 64) for m, tag, kw in (("nft", "", {}), ("nft", "-wreg0", dict(w_reg="0")),
                                                      ("awm", "", {}), ("awm", "-baseold", dict(base="old")),
                                                      ("awm", "-wregold", dict(w_reg="old")))},
              # The same budget spent on-policy, four steps per batch, as the reference point.
              **{f"{m}+n4{tag}": (m, dict(n_inner=4, iters=300, **kw))
                 for m, tag, kw in (("nft", "", {}), ("nft", "-wreg0", dict(w_reg="0")),
                                    ("awm", "", {}), ("awm", "-baseold", dict(base="old")),
                                    ("awm", "-wregold", dict(w_reg="old")))}},
    "base": {"awm": ("awm", {}), "awm+baseold": ("awm", dict(base="old")),
             "nft": ("nft", {}), "nft+basemoving": ("nft", dict(base="moving"))},
    "omega": {"nft": ("nft", {}), "nft+omraw": ("nft", dict(omega="raw")), "nft+omsign": ("nft", dict(omega="sign")),
              "nft+ompos": ("nft", dict(omega="pos")), "awm": ("awm", {}), "awm+omclip": ("awm", dict(omega="clip")),
              "awm+omsign": ("awm", dict(omega="sign")), "awm+ompos": ("awm", dict(omega="pos")),
              "nft+adaptive": ("nft", dict(weight_norm="adaptive")), "awm+adaptive": ("awm", dict(weight_norm="adaptive")),
              "nft+adaptive-ompos": ("nft", dict(weight_norm="adaptive", omega="pos")),
              "nft+omneg": ("nft", dict(omega="neg")), "awm+omneg": ("awm", dict(omega="neg")),
              "awm+adaptive-ompos": ("awm", dict(weight_norm="adaptive", omega="pos"))},
    "kl": {with_tag(run, f"kl{lam}"): (show_spec(run)[0], dict(**show_spec(run)[1], lam_kl=lam))
           for run in MAIN_SHOW for lam in ("0.01", "0.1", "1")},
    # Weights between those of "kl", to find for each method the one that stops it at about 1 nat (Section 5.7).
    "klmatch": {with_tag(run, f"kl{lam}"): (show_spec(run)[0], dict(**show_spec(run)[1], lam_kl=lam))
                for run, lams in KL_MATCH_GRID.items() for lam in lams},
    "grpo": {"grpo": ("grpo", {}), "grpo+clip0.05": ("grpo", dict(clip_eps=0.05)),
             "grpo+clip1": ("grpo", dict(clip_eps=1.0)), "grpo+a0.3": ("grpo", dict(sde_a=0.3)),
             "grpo+a1.0": ("grpo", dict(sde_a=1.0))},
    "group": {"nft+g4": ("nft", dict(group_size=4, groups=128)), "nft": ("nft", {}),
              "nft+g64": ("nft", dict(group_size=64, groups=8))},
    # Parts III and V of Section 5.4: DiffusionOPSD from its settings, one change at a time (normalized steps, the
    # adaptive normalizer, the number of steps, the query range), and the query range of ReFL.
    "opsd": {"opsd+tuned": ("opsd", dict(OPSD_SETTINGS)),
             "opsd+tuned-norm": ("opsd", {**OPSD_SETTINGS, "opsd_step": "norm"}),
             "opsd+tuned-adapt": ("opsd", {**OPSD_SETTINGS, "opsd_gamma": "adaptive"}),
             "opsd+tuned-normadapt": ("opsd", {**OPSD_SETTINGS, "opsd_step": "norm", "opsd_gamma": "adaptive"}),
             "opsd+tuned-m1": ("opsd", {**OPSD_SETTINGS, "m_tgt": 1}),
             "opsd+tuned-m4": ("opsd", {**OPSD_SETTINGS, "m_tgt": 4}),
             "opsd+tuned-t0.5": ("opsd", {**OPSD_SETTINGS, "t_small": 0.5}),
             "opsd+tuned-t0.8": ("opsd", {**OPSD_SETTINGS, "t_small": "0.8"}),
             "opsd+tuned-normadapt-t0.5": ("opsd", {**OPSD_SETTINGS, "opsd_step": "norm", "opsd_gamma": "adaptive",
                                                    "t_small": 0.5}),
             "refl": ("refl", {}),
             "refl+t0.8": ("refl", dict(t_small="0.8")),
             "refl+t0.5": ("refl", dict(t_small="0.5"))},
    # Section 5.5: the branch coefficient beta, with the weights of the derivation (W = beta^2 (...)), for
    # DiffusionNFT and for DiffusionOPSD from its settings (raw steps and a fixed normalizer, or normalized steps and
    # the adaptive normalizer); and DiffusionOPSD without self-regression and with other trust radii kappa.
    "beta": {**{f"nft+b{b}": ("nft", dict(beta=b)) for b in BETAS},
             **{f"opsd+tuned-b{b}": ("opsd", {**OPSD_SETTINGS, "beta": b}) for b in BETAS_SMALL + BETAS},
             **{f"opsd+tuned-normadapt-b{b}": ("opsd", {**OPSD_SETTINGS, "opsd_step": "norm", "opsd_gamma": "adaptive",
                                                         "beta": b}) for b in BETAS},
             "opsd+tuned-noreg": ("opsd", {**OPSD_SETTINGS, "w_reg": "0"}),
             "opsd+tuned-k0.6": ("opsd", {**OPSD_SETTINGS, "kappa": 0.6}),
             "opsd+tuned-k2": ("opsd", {**OPSD_SETTINGS, "kappa": 2.0})},
    # DiffusionNFT's weight as derived (beta^2) and as in the official code (beta): the same direction, so it matters
    # only next to another term, here the velocity penalty.
    "nftweight": {**{f"nft+kl0.1-b{b}-{w}": ("nft", dict(beta=b, lam_kl="0.1", nft_weight=w))
                     for b in BETAS for w in ("derivation", "code")},
                  "nft+b0.1-code": ("nft", dict(beta="0.1", nft_weight="code"))},
    # The weight of the velocity penalty for one method of each family.
    "klsweep": {**{(f"{m}+kl{lam}" if lam != "0" else m): (m, dict(lam_kl=lam))
                   for m in ("nft", "refl") for lam in KL_SWEEP},
                # ReFL draws t from the full range; the same sweep with the narrower range of its paper.
                **{(f"refl+t0.5+kl{lam}" if lam != "0" else "refl+t0.5"): ("refl", dict(t_small=0.5, lam_kl=lam))
                   for lam in KL_SWEEP}},
}


def ablation_jobs():
    jobs = []
    for name, runs in ABLATIONS.items():
        for run, (m, kw) in runs.items():
            tag = run.split("+", 1)[1] if "+" in run else ""
            jobs += job(f"abl_{name}", m, tag=tag, **kw)
    return jobs


# E5: the off-manifold reward, without and with a velocity penalty or self-regression.
HACK = {run: show_spec(run) for run in MAIN_SHOW}


# Section 5.7. The terms that act within one iteration at their tightest, and the query range of the reward-gradient
# methods, with the off-manifold reward and no penalty.
HACK_TERMS = {"grpo+clip0.05": ("grpo", dict(clip_eps=0.05)), "awm+wregold": ("awm", dict(w_reg="old")),
              "nft+b2": ("nft", dict(beta=2.0)), "opsd+tuned-b1": ("opsd", {**OPSD_SETTINGS, "beta": 1.0}),
              "opsd+tuned-t0.5": ("opsd", {**OPSD_SETTINGS, "t_small": 0.5}), "refl+t0.5": ("refl", dict(t_small=0.5))}
# For each method, the weight of ABLATIONS["kl"] or ["klmatch"] that stops it at about 1 nat with the two-moons reward.
MATCHED_LAMBDA = {"grpo": "0.05", "awm": "0.92", "nft": "0.7", "opsd+tuned": "0.03", "refl": "0.2"}
HACK_MATCHED = {with_tag(run, f"kl{lam}"): (show_spec(run)[0], dict(**show_spec(run)[1], lam_kl=lam))
                for run, lam in MATCHED_LAMBDA.items()}


HACK_SWEEP = {(f"{m}+kl{lam}" if lam != "0" else m): (m, dict(lam_kl=lam)) for m in ("nft", "refl") for lam in KL_SWEEP}


# E6: a discrete reward (1 inside a region of the upper moon, 0 elsewhere): the group-advantage methods, with ReFL
# as the control that receives no signal; and the group size for the small region, where most groups are all zeros.
DISCRETE = {"region": {**{run: show_spec(run) for run in MAIN_SHOW},
                       **{f"{m}+kl{lam}": (m, dict(lam_kl=lam)) for m in ("grpo", "awm", "nft") for lam in ("0.1", "0.3")}},
            "region-small": {**{m: (m, {}) for m in ("grpo", "awm", "nft")},
                             **{f"{m}+g{g}": (m, dict(group_size=g, groups=512 // g)) for m in ("grpo", "nft")
                                for g in (4, 64)}}}


DISCRETE_REWARD = {"region": "region", "region-small": "region-small"}


def discrete_jobs():
    jobs = []
    for key, runs in DISCRETE.items():
        for run, (m, kw) in runs.items():
            tag = run.split("+", 1)[1] if "+" in run else ""
            jobs += job(key.replace("-", "_"), m, tag=tag, reward=DISCRETE_REWARD[key], **kw)
    return jobs


def hack_jobs():
    jobs = []
    for group, runs in (("hack", {**HACK, **HACK_TERMS, **HACK_MATCHED}), ("hack_klsweep", HACK_SWEEP)):
        for run, (m, kw) in runs.items():
            tag = run.split("+", 1)[1] if "+" in run else ""
            jobs += job(group, m, tag=tag, reward="hack", **kw)
    return jobs


def _done(argv):
    return (run_dir(parse_cfg(argv)) / "final.json").exists()


def run_jobs(jobs, parallel=16, skip_done=True):
    todo = [j for j in jobs if not (skip_done and _done(j))]
    print(f"[jobs] {len(todo)} to run, {len(jobs) - len(todo)} done", flush=True)

    def launch(argv):
        d = run_dir(parse_cfg(argv))
        d.mkdir(parents=True, exist_ok=True)
        with (d / "stdout.log").open("w") as f:
            r = subprocess.run([sys.executable, "-u", str(ROOT / "rl.py"), "train"] + argv, stdout=f,
                               stderr=subprocess.STDOUT, cwd=ROOT)
        if r.returncode:
            print(f"[jobs] FAILED {' '.join(argv)} (see {d / 'stdout.log'})", flush=True)
        return r.returncode

    t0 = time.time()
    with ThreadPoolExecutor(parallel) as ex:
        codes = list(ex.map(launch, todo))
    print(f"[jobs] finished in {time.time() - t0:.0f}s, {sum(c != 0 for c in codes)} failed", flush=True)


def cli(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd, rest = argv[0], argv[1:]
    if cmd == "base":
        p = argparse.ArgumentParser()
        p.add_argument("--steps", type=int, default=BaseCfg.steps)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--skip-train", action="store_true")
        a = p.parse_args(rest)
        base = load_base() if a.skip_train else train_base(BaseCfg(steps=a.steps), a.threads)
        prepare_refs(base, threads=a.threads)
        print_base_table(evaluate_base(base))
    elif cmd == "train":
        train_rl(parse_cfg(rest))
    elif cmd == "gradcheck":
        print(json.dumps(gradient_check(), indent=2))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    cli()

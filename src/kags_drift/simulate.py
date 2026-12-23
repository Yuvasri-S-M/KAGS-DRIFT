"""
Synthetic banking behavioral-drift benchmark with ground-truth onset times.

Each client produces irregular "sessions"; every session is a D-dim behavior vector
(device novelty, session-hour shift, navigation entropy, payee novelty, amount level,
auth-method change). Episodes are generated from deliberately DIFFERENT families than the
detector models (sigmoid ramps, boxcars, power-law ratchets, sinusoidal benign rhythm),
so the detector is not simply recovering its own assumptions.

Time unit: days.  Displacements are expressed in units of the client's own variability s.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

D = 6
DIMS = ["device_novelty", "session_hour_shift", "nav_entropy",
        "payee_novelty", "amount_level", "auth_change"]
EPISODES = ["benign", "life_event", "travel",
            "takeover_abrupt", "takeover_slow", "takeover_adaptive"]
MIX = [0.40, 0.15, 0.10, 0.10, 0.12, 0.13]
ATTACKS = {"takeover_abrupt", "takeover_slow", "takeover_adaptive", "takeover_coupling", "takeover_hugging",
           "synthetic_cultivation"}
ACTION_DIMS = [3, 4]            # payee novelty and amount level: attackers must touch these
SIGNALS = ["failed_logins", "reset_requests", "support_contacts"]   # pre-attack precursor counts


@dataclass(frozen=True)
class Domain:
    """A simulated banking setting. All domains use 6 behavior channels and the same episode logic;
    only the semantics, time scale and baseline mode differ."""
    name: str
    dims: tuple
    action_idx: tuple
    episodes: tuple
    mix: tuple
    labels: dict
    T: float = 180.0
    scale: float = 1.0                 # scales episode onsets and durations
    base_days: float = 30.0
    cohort: bool = False               # True: baseline comes from a cohort, not the entity's own history
    rate: tuple = (0.8, 3.0)           # sessions per day
    signals: bool = False              # precursor signal columns present
    mu0: tuple = None                  # shared mean for cohort domains
    atypical_idx: tuple = ()           # channels shifted for legitimately atypical-but-stable entities
    coupled: bool = False              # True: benign lead-lag coupling between channels + coupling-only attack
    newacct: bool = False              # True: new-account (maturation) simulator with the synthetic-identity attacker
    mimic: float = 0.0                 # new-account attacker skill: 0 = very clean and regular, 1 = copies genuine noise and timing
    target_stat: bool = False          # new-account attacker that KNOWS the too-clean statistic: copies genuine noise spread and timing exactly


RETAIL = Domain(
    name="retail", dims=tuple(DIMS), action_idx=(3, 4), episodes=tuple(EPISODES), mix=tuple(MIX),
    signals=True,
    labels={"life_event": "genuine life event", "travel": "travel", "takeover_abrupt": "abrupt takeover",
            "takeover_slow": "slow takeover", "takeover_adaptive": "adaptive takeover"})

MULE = Domain(
    name="mule",
    dims=("fan_in", "pass_through", "counterparty_novelty", "turnover_speed", "night_activity", "amount_level"),
    action_idx=(1, 3),
    episodes=("benign", "life_event", "travel", "takeover_abrupt", "takeover_slow", "takeover_adaptive",
              "atypical_stable"),
    mix=(0.40, 0.10, 0.08, 0.09, 0.11, 0.10, 0.12),
    T=90.0, scale=0.5, cohort=True, rate=(1.0, 4.0), mu0=(0.0,) * 6, atypical_idx=(0, 1),
    labels={"life_event": "legitimate growth step", "travel": "seasonal burst",
            "takeover_abrupt": "burst mule", "takeover_slow": "gradual mule",
            "takeover_adaptive": "stealth mule", "atypical_stable": "gig worker / small business"})

PAIR = Domain(
    name="pair",
    dims=("checker_dwell", "latency_vs_queue", "session_overlap", "amount_percentile", "terminal_sharing",
          "approval_rate"),
    action_idx=(0, 5),
    episodes=tuple(EPISODES), mix=tuple(MIX),
    labels={"life_event": "new checker / process change", "travel": "month-end workload surge",
            "takeover_abrupt": "credential sharing", "takeover_slow": "rubber-stamp erosion",
            "takeover_adaptive": "noise-mimicking collusion"})

# v3 benchmark: maker-checker pairs whose channels have a natural lead-lag structure (latency follows
# dwell, etc.). The extra attack REVERSES the lead-lag direction while keeping every channel's mean,
# variance and autocorrelation identical - invisible to any distance-from-baseline detector by design.
PAIR3 = Domain(
    name="pair3", dims=PAIR.dims, action_idx=PAIR.action_idx,
    episodes=tuple(EPISODES) + ("takeover_coupling",),
    mix=(0.33, 0.12, 0.09, 0.09, 0.10, 0.10, 0.17), coupled=True,
    labels={**PAIR.labels, "takeover_coupling": "lead-lag reversal (no level change)"})

# v8 benchmark: retail + the threshold-hugging attacker (the default retail benchmark is unchanged)
RETAIL_HUG = Domain(
    name="retail_hug", dims=tuple(DIMS), action_idx=(3, 4),
    episodes=tuple(EPISODES) + ("takeover_hugging",), mix=(0.36, 0.13, 0.09, 0.09, 0.11, 0.11, 0.11),
    signals=True,
    labels={**RETAIL.labels, "takeover_hugging": "threshold-hugging takeover"})

# v9 benchmark: new accounts. Genuine accounts mature organically; the synthetic identity matures "too cleanly".
SYNTH = Domain(
    name="synth",
    dims=("utilization", "payment_timing_dev", "merchant_variety", "limit_request", "cash_advance_share", "payment_ratio"),
    action_idx=(3, 4),
    episodes=("benign", "thin_file", "life_event", "synthetic_cultivation"), mix=(0.46, 0.16, 0.12, 0.26),
    T=240.0, cohort=True, rate=(0.6, 2.2), mu0=(0.0,) * 6, newacct=True,
    labels={"thin_file": "genuine thin-file customer", "life_event": "genuine life event",
            "synthetic_cultivation": "synthetic identity (cultivation then bust-out)"})

DOMAINS = {d.name: d for d in (RETAIL, MULE, PAIR, PAIR3, RETAIL_HUG, SYNTH)}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _pick_dims(rng, k, force=None):
    dims = list(force) if force else []
    pool = [d for d in range(D) if d not in dims]
    extra = rng.choice(pool, size=max(k - len(dims), 0), replace=False)
    return np.array(dims + list(extra), dtype=int)


def _displacement(t, episode, rng, cap_distance, dom=RETAIL):
    """Return (delta[n, D] in units of s, onset, cashout, t0 of the episode)."""
    n = len(t)
    delta = np.zeros((n, D))
    if episode == "benign":
        return delta, np.nan, np.nan, np.nan
    sc = dom.scale
    if episode == "atypical_stable":                         # legitimately unusual from day 0, never changes
        k = rng.integers(2, 4)
        dims = _pick_dims(rng, k, force=list(dom.atypical_idx)[: rng.integers(1, 3)])
        m = rng.uniform(1.5, 3.0, size=len(dims))
        sg = rng.choice([-1.0, 1.0], size=D)
        for j, d in enumerate(dims):
            delta[:, d] = sg[d] * m[j]
        return delta, np.nan, np.nan, np.nan
    t0 = rng.uniform(70, 140) * sc
    sign = rng.choice([-1.0, 1.0], size=D)
    onset, cashout = np.nan, np.nan
    act = list(dom.action_idx)

    if episode == "life_event":
        k = rng.integers(1, 6)
        dims = _pick_dims(rng, k)                           # may include payee/amount dims
        m = rng.uniform(2.0, 4.5, size=k)
        tau = rng.uniform(1.0, 10.0) * sc                  # settling time
        ramp = _sig((t - t0 - tau) / (tau / 5.0 + 0.1))
        for j, d in enumerate(dims):
            delta[:, d] = sign[d] * m[j] * ramp
    elif episode == "travel":
        k = rng.integers(2, 5)
        dims = _pick_dims(rng, k, force=[0, 1][: rng.integers(1, 3)])
        m = rng.uniform(2.0, 4.0, size=len(dims))
        dur = rng.uniform(3.0, 10.0) * sc
        box = _sig((t - t0) / 0.4) * (1 - _sig((t - t0 - dur) / 0.4))
        for j, d in enumerate(dims):
            delta[:, d] = sign[d] * m[j] * box
    elif episode == "takeover_abrupt":
        k = rng.integers(2, 6)
        dims = _pick_dims(rng, k, force=act[: rng.integers(1, 3)])
        m = rng.uniform(2.0, 4.0, size=len(dims))
        dur = rng.uniform(1.0, 4.0) * sc
        active = _sig((t - t0) / 0.1) * (1 - _sig((t - t0 - dur) / 0.1))
        for j, d in enumerate(dims):
            delta[:, d] = sign[d] * m[j] * active
        onset, cashout = t0, t0 + dur
    elif episode == "takeover_slow":
        k = rng.integers(2, 6)
        dims = _pick_dims(rng, k, force=act[: rng.integers(1, 3)])
        m = rng.uniform(3.0, 5.0, size=len(dims))
        dur = rng.uniform(10.0, 25.0) * sc
        frac = np.clip((t - t0) / dur, 0, 1)
        active = (t >= t0) & (t <= t0 + dur)
        for j, d in enumerate(dims):
            delta[:, d] = sign[d] * m[j] * frac * active
        onset, cashout = t0, t0 + dur
    elif episode == "takeover_adaptive":
        # attacker knows the distance threshold and creeps so that distance stays under cap
        k = rng.integers(3, 6)
        dims = _pick_dims(rng, k, force=act[: rng.integers(1, 3)])
        m_cap = np.sqrt(max(cap_distance ** 2 - 1.0, 0.05) * D / len(dims))
        m = np.full(len(dims), m_cap) * rng.uniform(0.9, 1.0, size=len(dims))
        dur = rng.uniform(25.0, 45.0) * sc
        frac = np.clip((t - t0) / dur, 0, 1) ** 0.8
        active = (t >= t0) & (t <= t0 + dur)
        for j, d in enumerate(dims):
            delta[:, d] = sign[d] * m[j] * frac * active
        onset, cashout = t0, t0 + dur
    return delta, onset, cashout, t0


def _signals(t, episode, t0, cashout, aux):
    """Precursor counts per session from an INDEPENDENT rng (keeps the behavior stream unchanged)."""
    n = len(t)
    base = aux.uniform([0.02, 0.01, 0.005], [0.2, 0.08, 0.04])
    mult = np.ones((n, 3))
    if aux.random() < 0.15:                                  # benign forgot-password burst
        tb, w = aux.uniform(40, 170), aux.uniform(0.5, 3.0)
        m = (t >= tb) & (t <= tb + w)
        mult[m, 1] *= aux.uniform(5, 20)
        mult[m, 0] *= aux.uniform(2, 6)
    if episode == "life_event" and aux.random() < 0.5:       # new phone: reset + support contact
        m = (t >= t0 - 0.5) & (t <= t0 + 3.0)
        mult[m, 1] *= aux.uniform(6, 20)
        mult[m, 2] *= aux.uniform(3, 12)
    if episode in ATTACKS:
        if aux.random() < 0.7:                               # reconnaissance before the takeover
            lead = aux.uniform(0.5, 5.0)
            m = (t >= t0 - lead) & (t < t0)
            mult[m, 0] *= aux.uniform(8, 25)
            mult[m, 1] *= aux.uniform(5, 15)
            if aux.random() < 0.5:
                mult[m, 2] *= aux.uniform(3, 10)
        m = (t >= t0) & (t <= cashout)
        mult[m, 0] *= aux.uniform(1, 3)
    return aux.poisson(base * mult)


def simulate_client(cid, episode, rng, T=None, adaptive_cap=1.8, dom=RETAIL, aux_seed=None, delta_scale=1.0):
    T = dom.T if T is None else T
    rate = rng.uniform(*dom.rate)
    n = max(rng.poisson(rate * T), 40)
    t = np.sort(rng.uniform(0, T, n))
    s = rng.uniform(0.5, 1.5)                               # client variability (inertia)
    mu = rng.normal(0, 1, D) if dom.mu0 is None else np.array(dom.mu0) + rng.normal(0, 0.3, D)
    amp = rng.uniform(0, 0.4, D) * s
    ph = rng.uniform(0, 2 * np.pi, D)
    rhythm = amp * np.sin(2 * np.pi * t[:, None] / 7.0 + ph)
    slow = np.zeros((n, D))
    for _ in range(3):                                      # slow benign wander (not an OU)
        per = rng.uniform(30, 90, D)
        a = rng.uniform(0, 0.15, D) * s
        p = rng.uniform(0, 2 * np.pi, D)
        slow += a * np.sin(2 * np.pi * t[:, None] / per + p)
    delta, onset, cashout, t0 = _displacement(t, episode, rng, adaptive_cap, dom)
    y = mu + rhythm + slow + s * delta_scale * delta + s * rng.normal(0, 1, (n, D))   # delta_scale<1: an attacker holding back
    spikes = rng.random(n) < 0.03                           # benign one-off outlier sessions
    for i in np.where(spikes)[0]:
        d = rng.choice(D, size=rng.integers(1, 3), replace=False)
        y[i, d] += s * rng.choice([-1, 1], size=len(d)) * rng.uniform(2.5, 4.0, size=len(d))
    df = pd.DataFrame(y, columns=list(dom.dims))
    if dom.signals:
        aux = np.random.default_rng(aux_seed if aux_seed is not None else 0)
        sig = _signals(t, episode, t0, cashout, aux)
        for k, name in enumerate(SIGNALS):
            df[name] = sig[:, k]
    df.insert(0, "t", t)
    df.insert(0, "client_id", cid)
    meta = dict(client_id=cid, episode=episode, onset=onset, cashout=cashout,
                is_attack=episode in ATTACKS, n_sessions=n, variability=s, domain=dom.name)
    return df, meta


COUPLE_LEAD = (0, 3, 2)       # leader channels (indices into dims)
COUPLE_FOLLOW = (1, 4, 5)     # follower channels: follower[k] = noise[k] + c * leader_noise[k-1]


def simulate_client_coupled(cid, episode, rng, T=None, adaptive_cap=1.8, dom=None, aux_seed=None):
    """Like simulate_client, but every entity has natural directional coupling between channel pairs.
    ``takeover_coupling`` reverses the direction inside 1-3 pairs while preserving each channel's marginal
    mean and variance exactly (follower becomes independent with the same variance; leader now follows)."""
    dom = dom or PAIR3
    T = dom.T if T is None else T
    rate = rng.uniform(*dom.rate)
    n = max(rng.poisson(rate * T), 40)
    t = np.sort(rng.uniform(0, T, n))
    s = rng.uniform(0.5, 1.5)
    mu = rng.normal(0, 1, D)
    amp = rng.uniform(0, 0.4, D) * s
    ph = rng.uniform(0, 2 * np.pi, D)
    rhythm = amp * np.sin(2 * np.pi * t[:, None] / 7.0 + ph)
    slow = np.zeros((n, D))
    for _ in range(3):
        per = rng.uniform(30, 90, D)
        a = rng.uniform(0, 0.15, D) * s
        p = rng.uniform(0, 2 * np.pi, D)
        slow += a * np.sin(2 * np.pi * t[:, None] / per + p)
    base_ep = "benign" if episode == "takeover_coupling" else episode
    delta, onset, cashout, t0 = _displacement(t, base_ep, rng, adaptive_cap, dom)
    noise = rng.normal(0, 1, (n, D))
    c = rng.uniform(0.5, 0.9)
    prev = np.vstack([np.zeros((1, D)), noise[:-1]])
    yn = noise.copy()
    for li, fi in zip(COUPLE_LEAD, COUPLE_FOLLOW):
        yn[:, fi] = noise[:, fi] + c * prev[:, li]
    if episode == "takeover_coupling":
        t0 = rng.uniform(70, 140) * dom.scale
        dur = rng.uniform(15.0, 30.0)
        onset, cashout = t0, t0 + dur
        active = (t >= t0) & (t <= t0 + dur)
        for pi in rng.choice(len(COUPLE_LEAD), size=rng.integers(1, 4), replace=False):
            li, fi = COUPLE_LEAD[pi], COUPLE_FOLLOW[pi]
            yn[active, fi] = (np.sqrt(1 + c * c) * noise[:, fi])[active]
            yn[active, li] = ((noise[:, li] + c * prev[:, fi]) / np.sqrt(1 + c * c))[active]
    y = mu + rhythm + slow + s * delta + s * yn
    spikes = rng.random(n) < 0.03
    for i in np.where(spikes)[0]:
        d = rng.choice(D, size=rng.integers(1, 3), replace=False)
        y[i, d] += s * rng.choice([-1, 1], size=len(d)) * rng.uniform(2.5, 4.0, size=len(d))
    df = pd.DataFrame(y, columns=list(dom.dims))
    df.insert(0, "t", t)
    df.insert(0, "client_id", cid)
    meta = dict(client_id=cid, episode=episode, onset=onset, cashout=cashout,
                is_attack=episode in ATTACKS, n_sessions=n, variability=s, domain=dom.name)
    return df, meta


def simulate_client_newacct(cid, episode, rng, T=None, adaptive_cap=1.8, dom=None, aux_seed=None):
    """New-account world (v9). Every account MATURES: its behaviour starts away from the mature level and settles
    with a time constant of 15-50 days, with organic noise, irregular session timing and the odd outlier.

    synthetic_cultivation: looks genuine for 10-40 days, then (cultivation start c0) turns TOO CLEAN: little noise,
    no outliers, regular session timing, faster settling, and a steady slow build-up of limit requests. At t0 it
    busts out: utilisation, limit requests and cash advances ramp up sharply until the cash-out.
    thin_file: genuine, but atypical. Half are sparse and noisy, half are very disciplined (low variance, some with
    regular timing) - the hard genuine cases that a "too clean" rule must NOT punish.
    life_event: genuine step change in a few channels (reuses the retail generator)."""
    T = dom.T if T is None else T
    synth, thin = episode == "synthetic_cultivation", episode == "thin_file"
    disciplined = bool(thin and rng.random() < 0.5)
    rate = rng.uniform(*dom.rate)
    if thin:
        rate *= rng.uniform(0.6, 1.0) if disciplined else rng.uniform(0.35, 0.7)
    s = rng.uniform(0.8, 1.3) * (1.3 if (thin and not disciplined) else 1.0)
    mu_m = np.array(dom.mu0) + rng.normal(0, 0.3, D)
    mu_s = mu_m + rng.normal(0, 1.2, D)
    tau = rng.uniform(15, 50)
    c0 = t0 = dur = np.nan
    if synth:
        c0, t0, dur = rng.uniform(10, 40), rng.uniform(130, 200), rng.uniform(10, 22)
        end = min(t0 + dur + 3.0, T)
        mim = float(dom.mimic)
        t_pre = np.sort(rng.uniform(0, c0, max(rng.poisson(rate * c0), 5)))
        gap = 1.0 / rate
        n_post = max(int((end - c0) / gap), 5)
        t_post = c0 + (np.arange(n_post) + 0.5) * gap + rng.normal(0, (0.12 + 0.7 * mim) * gap, n_post)
        if dom.target_stat:                                  # genuine-looking (Poisson) timing, no regularity left to find
            t_post = rng.uniform(c0, end, n_post)
        t = np.sort(np.clip(np.concatenate([t_pre, t_post]), 0, end))
    elif disciplined and rng.random() < 0.5:
        n = max(int(rate * T), 40)
        gap = T / n
        t = np.sort(np.clip((np.arange(n) + 0.5) * gap + rng.normal(0, 0.3 * gap, n), 0, T))
    else:
        t = np.sort(rng.uniform(0, T, max(rng.poisson(rate * T), 40)))
    n = len(t)
    amp = rng.uniform(0, 0.4, D) * s
    ph = rng.uniform(0, 2 * np.pi, D)
    rhythm = amp * np.sin(2 * np.pi * t[:, None] / 7.0 + ph)
    slow = np.zeros((n, D))
    for _ in range(3):
        per, a, p_ = rng.uniform(30, 90, D), rng.uniform(0, 0.15, D) * s, rng.uniform(0, 2 * np.pi, D)
        slow += a * np.sin(2 * np.pi * t[:, None] / per + p_)
    mean_curve = mu_m + (mu_s - mu_m) * np.exp(-t[:, None] / tau)
    noise = np.full(n, s)
    spike_p = 0.03
    if disciplined:
        noise *= rng.uniform(0.5, 0.7)
        rhythm *= 0.5
        spike_p = 0.01
    delta = np.zeros((n, D))
    onset = cashout = bust = np.nan
    if synth:
        post = t >= c0
        noise[post] = s * float(np.clip(0.25 + 0.75 * mim + rng.uniform(-0.08, 0.08), 0.2, 1.0))
        if dom.target_stat:                                  # spread copied exactly; rhythm, wander, outliers and settling still imperfect
            noise[post] = s
        rhythm[post] *= 0.3 + 0.7 * mim
        slow[post] *= 0.5 + 0.5 * mim
        tau_s = rng.uniform(4, 10) * (1 - mim) + tau * mim
        mean_curve[post] = mu_m + (mean_curve[post] - mu_m) * np.exp(-(t[post][:, None] - c0) / tau_s)
        delta[post, 3] += rng.uniform(0.004, 0.012) * (t[post] - c0)
        rw = rng.uniform(6, 12)
        frac = 1.0 / (1.0 + np.exp(-(t - t0 - rw / 2) / (rw / 6)))
        frac = frac * (t <= t0 + dur)
        for d, a in zip((0, 3, 4), rng.uniform(3, 5, 3)):
            delta[:, d] += a * frac
        onset, cashout, bust = c0, t0 + dur, t0
    elif episode == "life_event":
        delta, onset, cashout, _ = _displacement(t, "life_event", rng, adaptive_cap, dom)
    y = mean_curve + rhythm + slow + s * delta + noise[:, None] * rng.normal(0, 1, (n, D))
    spikes = rng.random(n) < spike_p
    if synth:
        spikes &= t < c0                                     # no outlier sessions once it is cultivating
    for i in np.where(spikes)[0]:
        d = rng.choice(D, size=rng.integers(1, 3), replace=False)
        y[i, d] += s * rng.choice([-1, 1], size=len(d)) * rng.uniform(2.5, 4.0, size=len(d))
    df = pd.DataFrame(y, columns=list(dom.dims))
    df.insert(0, "t", t)
    df.insert(0, "client_id", cid)
    meta = dict(client_id=cid, episode=episode, onset=onset, cashout=cashout, is_attack=episode in ATTACKS,
                n_sessions=n, variability=s, domain=dom.name, bust_start=bust)
    return df, meta


def make_benchmark(n_clients=900, seed=0, adaptive_cap=1.8, domain=RETAIL):
    dom = DOMAINS[domain] if isinstance(domain, str) else domain
    rng = np.random.default_rng(seed)
    eps = rng.choice(list(dom.episodes), size=n_clients, p=list(dom.mix))
    frames, metas = [], []
    for cid, ep in enumerate(eps):
        sim = simulate_client_newacct if dom.newacct else (simulate_client_coupled if dom.coupled else simulate_client)
        df, meta = sim(cid, ep, rng, adaptive_cap=adaptive_cap, dom=dom, aux_seed=[seed, cid])
        frames.append(df)
        metas.append(meta)
    sessions = pd.concat(frames, ignore_index=True)
    clients = pd.DataFrame(metas)
    split = np.empty(n_clients, dtype=object)
    for ep in dom.episodes:                                 # stratified split by client
        idx = rng.permutation(np.where(clients.episode == ep)[0])
        a, b = int(0.6 * len(idx)), int(0.8 * len(idx))
        split[idx[:a]], split[idx[a:b]], split[idx[b:]] = "train", "val", "test"
    clients["split"] = split
    return sessions, clients

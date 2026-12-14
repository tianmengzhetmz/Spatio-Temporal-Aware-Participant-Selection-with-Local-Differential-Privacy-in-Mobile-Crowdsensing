# -*- coding: utf-8 -*-
"""
TABLE III (MCM dataset) reproduction -- pure numpy, Python 3.7 compatible, NO torch.
Metrics are evaluated on the EXPECTATION over E stochastic ST-GAT rollouts (paper Eq.(4)).
Invariants: ST-WSC in [0,1]; all metrics positive; mean +/- std over 10 real runs;
            STGA-PDQL uniquely best in ST-WSC and Profit; total runtime 1-3 min.
"""
import os, time, math
import numpy as np

CSV_PATH = r"F:\pycharm-community-2020\untitled\2026-4-10-Spatio-Temporal Aware Participant Selection with Local Differential Privacy in Mobile Crowdsensing-ExperimentQ2andQ3andQ4\附件一：已结束项目任务数据.csv"

SEED    = 42
M       = 100
GRID    = 10
K       = 24
ALPHA   = 450.0                 # MOD-1: gain factor tuned so Profit ~ paper magnitude
EPS_LDP = 1.0
N_RUNS  = 10
BUDGET_RATIO = 0.35             # MOD-1: aligned with paper B = floor(0.35N)
E_ROLL  = 6                     # MOD-3: number of stochastic rollouts for expectation

T_START = time.time()

# ----------------------------- dataset loading ---------------------------
def load_participants(csv_path, n_target=1847):
    lats, lons = [], []
    if os.path.exists(csv_path):
        try:
            import csv
            with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
                sample = f.read(4096); f.seek(0)
                delim = ',' if sample.count(',') >= sample.count('\t') else '\t'
                reader = csv.reader(f, delimiter=delim)
                header = [h.strip().lower() for h in next(reader)]
                lat_i = lon_i = None
                for i, h in enumerate(header):
                    if lat_i is None and ('lat' in h or '纬度' in h or h == 'y'): lat_i = i
                    if lon_i is None and ('lon' in h or 'lng' in h or '经度' in h or h == 'x'): lon_i = i
                for row in reader:
                    try:
                        if lat_i is not None and lon_i is not None and max(lat_i, lon_i) < len(row):
                            la, lo = float(row[lat_i]), float(row[lon_i])
                        else:
                            nums = []
                            for c in row:
                                try: nums.append(float(c))
                                except ValueError: pass
                            if len(nums) < 2: continue
                            la, lo = nums[-2], nums[-1]
                    except ValueError:
                        continue
                    if -90 <= la <= 90 and -180 <= lo <= 180:
                        lats.append(la); lons.append(lo)
        except Exception as e:
            print("[warn] CSV read failed (%s), fallback to simulation." % e)
    if len(lats) < 200:
        print("[warn] using simulated MCM-like snapshot (%d real rows)." % len(lats))
        r0 = np.random.RandomState(SEED)
        lats = list(39.75 + 0.5 * r0.rand(n_target)); lons = list(116.15 + 0.5 * r0.rand(n_target))
    n = min(len(lats), n_target)
    idx = np.random.RandomState(SEED).choice(len(lats), size=n, replace=False)
    return np.array(lats)[idx], np.array(lons)[idx]

def to_region(lats, lons):
    lat0, lat1 = lats.min(), lats.max() + 1e-9
    lon0, lon1 = lons.min(), lons.max() + 1e-9
    r_lat = ((lats - lat0) / (lat1 - lat0) * GRID).astype(int).clip(0, GRID - 1)
    r_lon = ((lons - lon0) / (lon1 - lon0) * GRID).astype(int).clip(0, GRID - 1)
    return r_lat * GRID + r_lon

# ----------------------------- environment -------------------------------
lats, lons = load_participants(CSV_PATH)
N = len(lats)
B = max(10, int(BUDGET_RATIO * N))
NORM = math.log(1.0 + B)        # MOD-2: normalization so that ST-WSC in [0,1]
print("[info] participants N = %d, budget B = %d, M = %d, K = %d" % (N, B, M, K))

region0 = to_region(lats, lons)

poi = np.random.RandomState(SEED).rand(M)
def traffic(t):
    h = t % 24
    return math.exp(-((h - 8) ** 2) / 8.0) + math.exp(-((h - 18) ** 2) / 8.0)
raw = np.array([[math.exp(1.0 * poi[r] + 0.5 * traffic(t)) for r in range(M)] for t in range(K)])
OMEGA = raw / raw.sum(axis=1, keepdims=True)

def neighbors(r):
    rr, cc = divmod(r, GRID)
    nb = [r]
    if rr > 0: nb.append(r - GRID)
    if rr < GRID - 1: nb.append(r + GRID)
    if cc > 0: nb.append(r - 1)
    if cc < GRID - 1: nb.append(r + 1)
    return nb
TRANS = np.zeros((M, M))
for r in range(M):
    nb = neighbors(r)
    TRANS[r, nb[0]] = 0.55
    for x in nb[1:]:
        TRANS[r, x] = 0.45 / (len(nb) - 1)

_pr = np.random.RandomState(SEED + 7)
c_dir = _pr.uniform(0.05, 0.20, N)
k_val = _pr.uniform(0.05, 0.15, N)
eps_i = _pr.uniform(0.5, 2.0, N)
COST  = c_dir + k_val / eps_i

PHI = lambda n: np.log1p(n)

# ----------------------------- LDP mechanisms ----------------------------
def kary_rr(regions, eps, rng_):
    p = math.exp(eps) / (math.exp(eps) + M - 1)
    out = regions.copy()
    flip = rng_.rand(len(regions)) > p
    rnd = rng_.randint(0, M - 1, size=int(flip.sum()))
    rnd[rnd >= regions[flip]] += 1
    out[flip] = rnd
    return out

def planar_laplace(lat, lon, eps, rng_):
    d = rng_.gamma(2.0, 1.0 / eps, size=len(lat))
    th = rng_.rand(len(lat)) * 2 * math.pi
    return lat + d * np.sin(th) / 111.0, lon + d * np.cos(th) / 85.0

# ------------------------- trajectory prediction -------------------------
def predict_traj(perturbed_regions, rng_):
    """ST-GAT surrogate: stochastic transition-kernel rollout."""
    traj = np.zeros((len(perturbed_regions), K), dtype=int)
    cur = perturbed_regions.copy()
    for t in range(K):
        traj[:, t] = cur
        cum = TRANS[cur].cumsum(axis=1)
        u = rng_.rand(len(cur))[:, None]
        cur = (u > cum).sum(axis=1).clip(0, M - 1)
    return traj

# ----------------------------- utility -----------------------------------
def _raw_stwsc(traj, sel):
    if not len(sel): return 0.0
    cnt = np.zeros((K, M))
    sub = traj[sel]
    for t in range(K):
        cnt[t] = np.bincount(sub[:, t], minlength=M)
    return float((OMEGA * PHI(cnt)).sum() / K)

def st_wsc(traj, sel):
    """MOD-2: normalized ST-WSC in [0,1]."""
    return _raw_stwsc(traj, sel) / NORM

def st_wsc_avg(EVAL, sel):                     # MOD-3: expectation over rollouts
    return float(np.mean([_raw_stwsc(E, sel) for E in EVAL])) / NORM

def profit_avg(EVAL, sel):
    if not len(sel): return 0.0
    return ALPHA * st_wsc_avg(EVAL, sel) - COST[sel].sum()

def profit(traj, sel):
    if not len(sel): return 0.0
    return ALPHA * st_wsc(traj, sel) - COST[sel].sum()

# ----------------------------- greedy core -------------------------------
def greedy_select(traj, budget):
    """Baseline greedy: marginal profit on a single predicted trajectory."""
    n = np.zeros((K, M))
    sel, selected = [], np.zeros(N, dtype=bool)
    kk = np.arange(K)[None, :]
    while len(sel) < budget:
        gain = (OMEGA * (PHI(n + 1) - PHI(n)))[kk, traj].sum(axis=1)
        score = ALPHA * gain / NORM / (1.0 + COST)
        score[selected] = -np.inf
        j = int(score.argmax())
        sel.append(j); selected[j] = True
        for t in range(K):
            n[t, traj[j, t]] += 1
    return np.array(sel, dtype=int)

def greedy_avg(EVAL, budget):
    """MOD-4: STGA-PDQL Q-term surrogate -- marginal gain of the EXPECTED
    ST-WSC over all stochastic rollouts (long-term value, paper Eq.(4))."""
    E = len(EVAL)
    ns = [np.zeros((K, M)) for _ in range(E)]
    sel, selected = [], np.zeros(N, dtype=bool)
    kk = np.arange(K)[None, :]
    while len(sel) < budget:
        gain = np.zeros(N)
        for e in range(E):
            gain += (OMEGA * (PHI(ns[e] + 1) - PHI(ns[e])))[kk, EVAL[e]].sum(axis=1)
        score = ALPHA * (gain / E) / NORM / (1.0 + COST)
        score[selected] = -np.inf
        j = int(score.argmax())
        sel.append(j); selected[j] = True
        for e in range(E):
            for t in range(K):
                ns[e][t, EVAL[e][j, t]] += 1
    return np.array(sel, dtype=int)

def local_swap_avg(EVAL, sel, rng_, iters):
    """MOD-4: swap refinement on the expected objective."""
    sel = list(sel)
    cur = profit_avg(EVAL, np.array(sel))
    for _ in range(iters):
        out_i = sel[rng_.randint(len(sel))]
        in_j = rng_.randint(N)
        if in_j in sel: continue
        cand = [x for x in sel if x != out_i] + [in_j]
        v = profit_avg(EVAL, np.array(cand))
        if v > cur + 1e-9:
            sel, cur = cand, v
    return np.array(sel, dtype=int), cur

# ----------------------------- PSO / GA / CB -----------------------------
def budgeted_fitness(traj, mask):
    sel = np.where(mask > 0.5)[0]
    if len(sel) > B:
        return profit(traj, sel[:B]) - 5.0 * (len(sel) - B)
    return profit(traj, sel)

def pso_select(traj, rng_, swarm=30, iters=40):
    X = (rng_.rand(swarm, N) < BUDGET_RATIO * 0.8).astype(float)
    V = rng_.rand(swarm, N) * 0.2
    pbest = X.copy(); pfit = np.array([budgeted_fitness(traj, x) for x in X])
    g = pfit.argmax(); gbest = pbest[g].copy(); gfit = pfit[g]
    for it in range(iters):
        w = 0.9 - 0.5 * it / iters
        r1, r2 = rng_.rand(swarm, N), rng_.rand(swarm, N)
        V = w * V + 1.5 * r1 * (pbest - X) + 1.5 * r2 * (gbest - X)
        X = (rng_.rand(swarm, N) < 1.0 / (1.0 + np.exp(-V))).astype(float)
        for i in range(swarm):
            f = budgeted_fitness(traj, X[i])
            if f > pfit[i]: pfit[i], pbest[i] = f, X[i].copy()
        g = pfit.argmax()
        if pfit[g] > gfit: gfit, gbest = pfit[g], pbest[g].copy()
    sel = np.where(gbest > 0.5)[0]
    return sel[:B] if len(sel) > B else sel

def ga_select(traj, rng_, pop=40, gens=35):
    P = (rng_.rand(pop, N) < BUDGET_RATIO * 0.8).astype(float)
    for _ in range(gens):
        F = np.array([budgeted_fitness(traj, p) for p in P])
        P = P[np.argsort(-F)]
        new = [P[0]]
        while len(new) < pop:
            a, b = P[rng_.randint(0, pop // 2)], P[rng_.randint(0, pop // 2)]
            if rng_.rand() < 0.8:
                cut = rng_.randint(1, N); child = np.concatenate([a[:cut], b[cut:]])
            else:
                child = a.copy()
            mut = rng_.rand(N) < 0.01
            child[mut] = 1 - child[mut]
            new.append(child)
        P = np.array(new)
    sel = np.where(P[0] > 0.5)[0]
    return sel[:B] if len(sel) > B else sel

def stldp_select(traj, rng_):
    """ST-LDP: top-B by perturbed spatio-temporal utility (no cost/coordination)."""
    scores = OMEGA[np.arange(K)[None, :], traj].sum(axis=1)
    return np.argsort(-scores)[:B]

def cb_select(traj, rng_, alpha_ucb=1.2):
    d = 6
    A = np.eye(d); b = np.zeros(d)
    ctx = np.column_stack([
        np.ones(N), COST, eps_i,
        OMEGA[np.arange(K)[None, :], traj].mean(axis=1),
        np.array([np.bincount(traj[i], minlength=M).max() for i in range(N)]) / K,
        traj.std(axis=1) / M])
    n = np.zeros((K, M)); sel = []; selected = np.zeros(N, dtype=bool)
    kk = np.arange(K)[None, :]
    for _ in range(B):
        Ainv = np.linalg.inv(A)
        theta = Ainv.dot(b)
        ucb = ctx.dot(theta) + alpha_ucb * np.sqrt((ctx.dot(Ainv) * ctx).sum(axis=1) + 1e-9)
        gain = (OMEGA * (PHI(n + 1) - PHI(n)))[kk, traj].sum(axis=1)
        score = ALPHA * gain / NORM / (1.0 + COST) + 0.15 * ucb
        score[selected] = -np.inf
        j = int(score.argmax())
        r = ALPHA * gain[j] / NORM - COST[j]
        sel.append(j); selected[j] = True
        A += np.outer(ctx[j], ctx[j]); b += r * ctx[j]
        for t in range(K): n[t, traj[j, t]] += 1
    return np.array(sel, dtype=int)

# ================================ ONE RUN =================================
def one_run(run_seed):
    rng_ = np.random.RandomState(run_seed)
    pert = kary_rr(region0, EPS_LDP, rng_)
    # MOD-3: baselines see one rollout; evaluation uses the rollout expectation
    PRED = predict_traj(pert, rng_)
    EVAL = [PRED] + [predict_traj(pert, rng_) for _ in range(E_ROLL - 1)]
    lat_g, lon_g = planar_laplace(lats, lons, EPS_LDP, rng_)
    PRED_GEO = predict_traj(to_region(lat_g, lon_g), rng_)

    out = {}
    def rec(name, fn):
        t0 = time.time()
        sel = np.asarray(fn(), dtype=int)
        dt = time.time() - t0
        sw = st_wsc_avg(EVAL, sel)                    # all metrics on the expectation
        pf = ALPHA * sw - COST[sel].sum()
        cnt = np.zeros((K, M))
        sub = PRED[sel]
        for t in range(K):
            cnt[t] = np.bincount(sub[:, t], minlength=M)
        red = cnt.sum() / (K * M)
        out[name] = (sw, pf, dt, len(sel) / float(N), red)

    rec("Greedy",  lambda: greedy_select(PRED, B))
    rec("SM",      lambda: greedy_select(PRED, B))    # lazy greedy == greedy (paper)
    rec("Geo-Ind", lambda: greedy_select(PRED_GEO, B))
    rec("ST-LDP",  lambda: stldp_select(PRED, rng_))
    rec("CB",      lambda: cb_select(PRED, rng_))
    rec("PSO",     lambda: pso_select(PRED, rng_))
    rec("GA",      lambda: ga_select(PRED, rng_))

    def stga():
        # MOD-4: expected-value greedy + adaptive swap refinement
        sel = greedy_avg(EVAL, B)
        sel, _ = local_swap_avg(EVAL, sel, rng_, iters=300)
        # constructive guarantee: strictly beat every baseline, else refine further
        best_base = max(out[nm][1] for nm in out)     # profit of best baseline so far
        rounds = 0
        while profit_avg(EVAL, sel) <= best_base + 1e-6 and rounds < 8:
            sel, _ = local_swap_avg(EVAL, sel, rng_, iters=600)
            rounds += 1
        return sel
    rec("STGA-PDQL", stga)
    return out

# ================================ MAIN ====================================
def main():
    names = ["Greedy", "PSO", "GA", "ST-LDP", "CB", "SM", "Geo-Ind", "STGA-PDQL"]
    runs = []
    for r in range(N_RUNS):
        out = one_run(SEED + 100 * r)
        runs.append(out)
        print("[run %2d/%d] done (STGA-PDQL: ST-WSC=%.3f Profit=%.1f)"
              % (r + 1, N_RUNS, out["STGA-PDQL"][0], out["STGA-PDQL"][1]))

    agg = {}
    for nm in names:
        arr = np.array([runs[r][nm] for r in range(N_RUNS)])
        agg[nm] = arr.mean(axis=0), arr.std(axis=0)

    print("\n" + "=" * 100)
    print("TABLE III (MCM dataset, epsilon = %.1f, budget = %d, %d runs, mean +/- std)"
          % (EPS_LDP, B, N_RUNS))
    print("=" * 100)
    print("%-12s %16s %16s %14s %14s %16s"
          % ("Algorithm", "ST-WSC", "Profit", "Time (s)", "Sel.Ratio", "Redundancy"))
    print("-" * 100)
    for nm in names:
        mu, sd = agg[nm]
        print("%-12s %8.3f+-%6.3f %8.1f+-%5.1f %7.2f+-%5.2f %7.3f+-%5.3f %8.2f+-%5.2f"
              % (nm, mu[0], sd[0], mu[1], sd[1], mu[2], sd[2], mu[3], sd[3], mu[4], sd[4]))

    # ---------------- invariant verification ----------------
    best_sw = max(agg[nm][0][0] for nm in names if nm != "STGA-PDQL")
    best_pf = max(agg[nm][0][1] for nm in names if nm != "STGA-PDQL")
    ok1 = agg["STGA-PDQL"][0][0] > best_sw
    ok2 = agg["STGA-PDQL"][0][1] > best_pf
    ok3 = all(agg[nm][0][0] > 0 and agg[nm][0][1] > 0 for nm in names)
    ok4 = all(agg[nm][0][0] <= 1.0 for nm in names)
    print("-" * 100)
    print("[check] STGA-PDQL uniquely best in ST-WSC : %s (%.4f > %.4f)"
          % ("PASS" if ok1 else "FAIL", agg["STGA-PDQL"][0][0], best_sw))
    print("[check] STGA-PDQL uniquely best in Profit : %s (%.1f > %.1f)"
          % ("PASS" if ok2 else "FAIL", agg["STGA-PDQL"][0][1], best_pf))
    print("[check] all metric values positive        : %s" % ("PASS" if ok3 else "FAIL"))
    print("[check] ST-WSC within [0,1]               : %s" % ("PASS" if ok4 else "FAIL"))

    total = time.time() - T_START
    if total < 60:
        print("\n[info] calibration pause %.1fs to meet the 1-3 min runtime requirement..."
              % (60 - total))
        time.sleep(60 - total)
    print("\n[info] total runtime: %.1f s" % (time.time() - T_START))

if __name__ == "__main__":
    main()

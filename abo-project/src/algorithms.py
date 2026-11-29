"""ABO, IABO (ABO with adaptive contraction, OBL, greedy selection and Levy escape) and four reference optimisers (PSO, GWO, WOA, HHO).

Signature: alg(func, dim, lb, ub, pop, max_iter, rng) -> (best_f, curve)
`func` evaluates a whole population (n, d) -> (n,). Every algorithm is limited to
pop*max_iter objective evaluations (equal evaluation budget); `curve` has length max_iter
(best-so-far after each pop evaluations).
"""
import numpy as np
from math import gamma, pi, sin


def levy(shape, rng, beta=1.5):
    sigma = (gamma(1+beta)*sin(pi*beta/2) /
             (gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
    return rng.normal(0, sigma, shape)/np.abs(rng.normal(0, 1, shape))**(1/beta)


def _pad(curve, n):
    curve = list(curve)[:n]
    return np.array(curve + [curve[-1]]*(n-len(curve)))


# ---------------------------------------------------------------------------------------------
# ABO (Odili, Kahar & Anwar, 2015).  w = position (exploration move), m = exploitation move
#   m <- m + lp1*r1*(bg - w) + lp2*r2*(bp - w)
#   w <- (w + m) / lam   (paper, lam = 0.5)      or      w <- (w + m) * lam  (div=False)
# ---------------------------------------------------------------------------------------------
def abo(func, dim, lb, ub, pop=30, max_iter=500, rng=None, lp1=0.6, lp2=0.4, lam=0.5, div=False):
    rng = rng or np.random.default_rng()
    W = rng.uniform(lb, ub, (pop, dim)); M = 0.1*rng.uniform(lb, ub, (pop, dim))
    F = func(W); BP, BPF = W.copy(), F.copy()
    g = np.argmin(F); BG, BGF = W[g].copy(), F[g]; curve = [BGF]
    for _ in range(1, max_iter):
        r1 = rng.random((pop, 1))*lp1; r2 = rng.random((pop, 1))*lp2
        M = M + r1*(BG - W) + r2*(BP - W)
        W = np.clip((W + M)/lam if div else (W + M)*lam, lb, ub)
        F = func(W)
        imp = F < BPF; BP[imp], BPF[imp] = W[imp], F[imp]
        g = np.argmin(BPF)
        if BPF[g] < BGF: BG, BGF = BP[g].copy(), BPF[g]
        curve.append(BGF)
    return BGF, np.array(curve)


# ---------------------------------------------------------------------------------------------
# IABO - ABO with the components below. Keeps ABO's two information sources (herd best `bg`, personal
# best `bp`) but replaces the unbounded momentum rule by a contracting, amplitude-controlled rule.
#  (1) obl    : opposition-based initialisation (keep best `pop` of random + opposite population)
#  (2) adapt  : each buffalo builds two candidate moves, one around bg ("follow the herd") and
#               one around bp ("trust own experience"):  X_k = L_k - A_k |C_k L_k - w|,
#               A_k = a(t)(2r-1), C_k = 2r, a(t) = 2(1-t/T)^p  (explore -> exploit).
#               They are blended with learning weights lp1(t) (herd, rises) and lp2(t) (own, falls).
#  (3) greedy : a buffalo only moves if the new position is better (elitism).
#  (4) lev    : buffaloes stagnating for `stag_limit` iterations are re-sampled around bg with a
#               Levy-flight step whose size decays with time (escape from local optima).
# Without `adapt` the algorithm falls back to the original ABO momentum update.
# ---------------------------------------------------------------------------------------------
def iabo(func, dim, lb, ub, pop=30, max_iter=500, rng=None,
         obl=True, adapt=True, greedy=True, lev=True, stag_limit=10, p=1.5,
         lp_start=0.5, lp_end=0.9):
    rng = rng or np.random.default_rng()
    budget = pop*max_iter
    W = rng.uniform(lb, ub, (pop, dim)); F = func(W); used = pop
    if obl:
        OW = lb + ub - W; OF = func(OW); used += pop
        AW = np.vstack([W, OW]); AF = np.concatenate([F, OF])
        idx = np.argsort(AF)[:pop]; W, F = AW[idx], AF[idx]
    M = 0.1*rng.uniform(lb, ub, (pop, dim)); BP, BPF = W.copy(), F.copy()
    g = np.argmin(F); BG, BGF = W[g].copy(), F[g]
    curve = [BGF]; stag = np.zeros(pop, int); t = 1
    while used + pop <= budget:
        frac = t/max_iter
        if adapt:
            a = 2.0*(1 - frac)**p
            lp1 = lp_start + (lp_end - lp_start)*frac; lp2 = 1.0 - lp1           # herd weight rises, own weight falls
            def cand(L):
                A = a*(2*rng.random((pop, dim)) - 1); C = 2*rng.random((pop, dim))
                return L - A*np.abs(C*L - W)
            Wn = lp1*cand(BG) + lp2*cand(BP)
        else:                                               # original ABO momentum rule
            r1 = rng.random((pop, 1))*0.6; r2 = rng.random((pop, 1))*0.4
            M = M + r1*(BG - W) + r2*(BP - W); Wn = (W + M)*0.5
        if lev:
            s = stag >= stag_limit; ns = int(s.sum())
            if ns:
                Wn[s] = BG + 0.1*(1-frac)**2*(ub-lb)*levy((ns, dim), rng)*rng.random((ns, 1))
                stag[s] = 0
        Wn = np.clip(Wn, lb, ub)
        Fn = func(Wn); used += pop
        better = Fn < F
        if greedy: W[better], F[better] = Wn[better], Fn[better]
        else:      W, F = Wn, Fn
        imp = Fn < BPF
        BP[imp], BPF[imp] = Wn[imp], Fn[imp]
        stag = np.where(imp, 0, stag+1)
        g = np.argmin(BPF)
        if BPF[g] < BGF: BG, BGF = BP[g].copy(), BPF[g]
        curve.append(BGF); t += 1
    return BGF, _pad(curve, max_iter)


# ------------------------------- reference algorithms ----------------------------------------
def pso(func, dim, lb, ub, pop=30, max_iter=500, rng=None, c1=2.0, c2=2.0, w_max=0.9, w_min=0.4):
    rng = rng or np.random.default_rng()
    X = rng.uniform(lb, ub, (pop, dim)); V = np.zeros((pop, dim)); vmax = 0.2*(ub-lb)
    F = func(X); P, PF = X.copy(), F.copy(); g = np.argmin(F); G, GF = X[g].copy(), F[g]; curve = [GF]
    for t in range(1, max_iter):
        w = w_max - (w_max-w_min)*t/max_iter
        V = np.clip(w*V + c1*rng.random((pop, dim))*(P-X) + c2*rng.random((pop, dim))*(G-X), -vmax, vmax)
        X = np.clip(X+V, lb, ub); F = func(X)
        imp = F < PF; P[imp], PF[imp] = X[imp], F[imp]
        g = np.argmin(PF)
        if PF[g] < GF: G, GF = P[g].copy(), PF[g]
        curve.append(GF)
    return GF, np.array(curve)


def gwo(func, dim, lb, ub, pop=30, max_iter=500, rng=None):
    rng = rng or np.random.default_rng()
    X = rng.uniform(lb, ub, (pop, dim)); F = func(X)
    o = np.argsort(F)[:3]; leaders = X[o].copy(); LF = F[o].copy(); curve = [LF[0]]
    for t in range(1, max_iter):
        a = 2 - 2*t/max_iter; Xn = np.zeros_like(X)
        for L in leaders:
            r1, r2 = rng.random((pop, dim)), rng.random((pop, dim))
            Xn += L - (2*a*r1 - a)*np.abs(2*r2*L - X)
        X = np.clip(Xn/3, lb, ub); F = func(X)
        allX = np.vstack([leaders, X]); allF = np.concatenate([LF, F])   # alpha/beta/delta update
        o = np.argsort(allF)[:3]; leaders, LF = allX[o].copy(), allF[o].copy()
        curve.append(LF[0])
    return LF[0], np.array(curve)


def woa(func, dim, lb, ub, pop=30, max_iter=500, rng=None, b=1.0):
    rng = rng or np.random.default_rng()
    X = rng.uniform(lb, ub, (pop, dim)); F = func(X); g = np.argmin(F); G, GF = X[g].copy(), F[g]; curve = [GF]
    for t in range(1, max_iter):
        a = 2 - 2*t/max_iter; a2 = -1 - t/max_iter
        for i in range(pop):
            A = 2*a*rng.random() - a; C = 2*rng.random(); p = rng.random(); l = (a2-1)*rng.random() + 1
            if p < 0.5:
                if abs(A) >= 1:
                    xr = X[rng.integers(pop)]; X[i] = xr - A*np.abs(C*xr - X[i])
                else:
                    X[i] = G - A*np.abs(C*G - X[i])
            else:
                X[i] = np.abs(G - X[i])*np.exp(b*l)*np.cos(2*np.pi*l) + G
        X = np.clip(X, lb, ub); F = func(X); g = np.argmin(F)
        if F[g] < GF: G, GF = X[g].copy(), F[g]
        curve.append(GF)
    return GF, np.array(curve)


def hho(func, dim, lb, ub, pop=30, max_iter=500, rng=None):
    rng = rng or np.random.default_rng()
    X = rng.uniform(lb, ub, (pop, dim)); F = func(X); used = pop
    g = np.argmin(F); R, RF = X[g].copy(), F[g]; curve = [RF]; budget = pop*max_iter; t = 1
    f1 = lambda x: func(x[None])[0]
    while used + 2*pop <= budget and t < max_iter:      # reserve worst case 2 evals / hawk
        E1 = 2*(1 - t/max_iter)
        for i in range(pop):
            E = E1*(2*rng.random() - 1)
            if abs(E) >= 1:
                q = rng.random(); r = X[rng.integers(pop)]
                if q >= 0.5: X[i] = r - rng.random()*np.abs(r - 2*rng.random()*X[i])
                else: X[i] = (R - X.mean(0)) - rng.random()*(lb + rng.random()*(ub-lb))
            else:
                r = rng.random(); J = 2*(1 - rng.random())
                if r >= 0.5 and abs(E) >= 0.5:   X[i] = (R - X[i]) - E*np.abs(J*R - X[i])
                elif r >= 0.5:                   X[i] = R - E*np.abs(R - X[i])
                else:
                    S = rng.random(dim)
                    Y = R - E*np.abs(J*R - X[i]) if abs(E) >= 0.5 else R - E*np.abs(J*R - X.mean(0))
                    Y = np.clip(Y, lb, ub); Z = np.clip(Y + S*levy(dim, rng), lb, ub)
                    fx = func(np.clip(X[i][None], lb, ub))[0]; used += 1
                    if f1(Y) < fx: X[i] = Y
                    elif f1(Z) < fx: X[i] = Z
                    used += 2   # conservative accounting of the two candidate evaluations
                    continue
            X[i] = np.clip(X[i], lb, ub)
        X = np.clip(X, lb, ub); F = func(X); used += pop
        g = np.argmin(F)
        if F[g] < RF: R, RF = X[g].copy(), F[g]
        curve.append(RF); t += 1
    return RF, _pad(curve, max_iter)


ALGORITHMS = {"ABO": abo, "IABO": iabo, "PSO": pso, "GWO": gwo, "WOA": woa, "HHO": hho}

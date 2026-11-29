"""Classic benchmark functions F1-F13 (Yao, Liu & Lin, 1999), vectorised: f(X) with X of shape (n, d)
returns n values. All are minimisation problems. Optional shift moves the optimum away from the origin."""
import numpy as np

def f1(X):  return np.sum(X**2, 1)
def f2(X):  A = np.abs(X); return A.sum(1) + A.prod(1)
def f3(X):  return np.sum(np.cumsum(X, 1)**2, 1)
def f4(X):  return np.max(np.abs(X), 1)
def f5(X):  return np.sum(100*(X[:, 1:]-X[:, :-1]**2)**2 + (X[:, :-1]-1)**2, 1)
def f6(X):  return np.sum(np.floor(X+0.5)**2, 1)
def f7(X):
    i = np.arange(1, X.shape[1]+1)
    return np.sum(i*X**4, 1) + np.random.rand(X.shape[0])
def f8(X):  return np.sum(-X*np.sin(np.sqrt(np.abs(X))), 1)
def f9(X):  return np.sum(X**2 - 10*np.cos(2*np.pi*X) + 10, 1)
def f10(X):
    d = X.shape[1]
    return (-20*np.exp(-0.2*np.sqrt(np.sum(X**2, 1)/d))
            - np.exp(np.sum(np.cos(2*np.pi*X), 1)/d) + 20 + np.e)
def f11(X):
    i = np.arange(1, X.shape[1]+1)
    return np.sum(X**2, 1)/4000 - np.prod(np.cos(X/np.sqrt(i)), 1) + 1

def _u(X, a, k, m):
    return k*((X-a)**m)*(X > a) + k*((-X-a)**m)*(X < -a)
def f12(X):
    d = X.shape[1]; Y = 1 + (X+1)/4
    return (np.pi/d)*(10*np.sin(np.pi*Y[:, 0])**2
            + np.sum((Y[:, :-1]-1)**2*(1+10*np.sin(np.pi*Y[:, 1:])**2), 1)
            + (Y[:, -1]-1)**2) + np.sum(_u(X, 10, 100, 4), 1)
def f13(X):
    return 0.1*(np.sin(3*np.pi*X[:, 0])**2
            + np.sum((X[:, :-1]-1)**2*(1+np.sin(3*np.pi*X[:, 1:])**2), 1)
            + (X[:, -1]-1)**2*(1+np.sin(2*np.pi*X[:, -1])**2)) + np.sum(_u(X, 5, 100, 4), 1)

# name: (function, lower, upper, known optimum value in D=30 ('F8' -> -418.9829*D), type)
BENCHMARKS = {
    "F1": (f1, -100, 100, 0.0, "UM"),  "F2": (f2, -10, 10, 0.0, "UM"),
    "F3": (f3, -100, 100, 0.0, "UM"),  "F4": (f4, -100, 100, 0.0, "UM"),
    "F5": (f5, -30, 30, 0.0, "UM"),    "F6": (f6, -100, 100, 0.0, "UM"),
    "F7": (f7, -1.28, 1.28, 0.0, "UM"), "F8": (f8, -500, 500, -418.9829*30, "MM"),
    "F9": (f9, -5.12, 5.12, 0.0, "MM"), "F10": (f10, -32, 32, 0.0, "MM"),
    "F11": (f11, -600, 600, 0.0, "MM"), "F12": (f12, -50, 50, 0.0, "MM"),
    "F13": (f13, -50, 50, 0.0, "MM"),
}

def make_problem(name, dim, shifted=False, seed=0):
    """Return (callable on (n,d) arrays, lb, ub). Shifted: f(x - o), o random inside the bounds."""
    f, lb, ub, _, _ = BENCHMARKS[name]
    if not shifted:
        return f, lb, ub
    o = 0.3*np.random.default_rng(seed).uniform(lb, ub, dim)
    return (lambda X: f(X - o)), lb, ub

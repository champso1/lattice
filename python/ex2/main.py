import numpy as np
import random
from matplotlib import pyplot as plt
from numba import njit


N = 20
a = 1.0/2.0
eps = 1.4
N_cor = 50
N_cf = 100000
num_bootstrap = 100
n_plot_points = int(4/a)

@njit
def rand(min_val, max_val):
    """
    returns a random (floating-point) number between min_val and max_val
    """
    return min_val + (max_val-min_val)*random.random()

@njit
def S(j,x):
    """
    returns the value of S for the path x at index j
    """
    jp = (j+1)%N
    jm = (j-1)%N
    return a*x[j]**2.0/2.0 + x[j]*(x[j]-x[jp]-x[jm])/a

@njit
def update(x):
    """
    updates a path x, where x has a size (N) (number of lattice sites)
    """
    for j in range(N):
        old_x = x[j]
        old_Sj = S(j,x)
        x[j] += rand(-eps,eps)
        dS = S(j,x) - old_Sj
        if dS>0 and np.exp(-dS)<rand(0, 1):
            x[j] = old_x

@njit
def compute_G(x,n):
    """
    computes the propagator G_n as in Eq.37
    """
    g = 0
    for j in range(N):
        g += x[j]*x[(j+n)%N]
    return g/N

@njit
def compute_G2(x,n):
    """
    computes the propagator G_n as in Eq.39
    """
    g = 0
    for j in range(N):
        g += x[j]**3*x[(j+n)%N]**3
    return g/N 

@njit
def MCaverage(Gfunc):
    """
    performs the entire metropolis algorithm, returning the value of G for all configurations
    """
    x = np.zeros(N, dtype=np.float32)

    # "warm up" the configurations by running 5*N_cor without doing anything else
    # this is done in an attempt to reduce the "arbitrariness" of the initial condition
    for _ in range(5*N_cor):
        update(x)

    # this is our ensemble of estimates of G for each path.
    # it therefore has the shape (N_cf,N)
    G = np.zeros((N_cf,N), dtype=np.float32)
    
    # for each configuration, we perform the full simulation,
    # which involves updating the path as many times as necessary to reduce correlation between states,
    # then compute our propagator given the current state of the path
    for alpha in range(N_cf):
        for _ in range(N_cor):
            update(x)
            
        for n in range(N):
            G[alpha][n] = Gfunc(x,n)

    return G

@njit
def bootstrap(G):
    """
    performs a bootstrap sampling of G obtained from the metropolis algorithm
    returns a new ensemble of G's (again of shape (N_cf,N))
    that are randomly sampled from our original estimates
    """
    G_bootstrap = []
    for i in range(N_cf):
        alpha = random.randint(1,N_cf)-1
        G_bootstrap.append(G[alpha])
    return G_bootstrap

def simulate(Gfunc, name, plot_title, yrange):
    G = MCaverage(Gfunc)
    G_avg = np.mean(G, axis=0)
    dE = np.log(np.abs(G_avg[:-1] / G_avg[1:]))/a

    dE_bt = np.zeros((num_bootstrap,N-1), np.float32)
    for i in range(num_bootstrap):
        G_bt = G[np.random.randint(0, N_cf, size=N_cf)]
        G_avg_bt = np.mean(G_bt, axis=0)
        dE_bt[i] = np.log(np.abs(G_avg_bt[:-1] / G_avg_bt[1:]))/a 
    dE_errors = np.std(dE_bt, axis=0)

    X = np.arange(1, n_plot_points-1)*a
    y = dE[1:n_plot_points-1]
    yerr = dE_errors[1:n_plot_points-1]

    fig,ax = plt.subplots()
    ax.errorbar(X, y, yerr=yerr, fmt='o', capsize=4)
    ax.set_xlim(0,3.5)
    ax.set_ylim(yrange)
    ax.set_title(plot_title)
    ax.set_ylabel(r"$\Delta E(t)$")
    ax.set_xlabel("$x$")
    ax.axhline(1,0,3.5)
    fig.savefig(f"{name}.pdf")

if __name__ == "__main__":
    simulate(compute_G, "G-x", "With G as in Eq.37 (x^1)", (0.75, 1.25))
    simulate(compute_G2, "G-x3", "With G as in Eq.39 (x^3)", (0,2))

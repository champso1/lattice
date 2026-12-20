import numpy as np
import random
from matplotlib import pyplot as plt
from numba import njit


N = 100
a = 1.0/8.0
eps = 1.4
w0 = 1.
c = 2.05
m = 1.
N_cor = 50
N_cf = 50000
num_bootstrap = 100
binsize = 100

@njit
def rand(min_val, max_val):
    """
    returns a random (floating-point) number between min_val and max_val
    """
    return min_val + (max_val-min_val)*random.random()

@njit
def S(j,x):
    """
    returns only the part of s related to x_j
    """
    jp = (j+1)%N
    jm = (j-1)%N
    return a*x[j]**2.0/2.0 + x[j]*(x[j]-x[jp]-x[jm])/a

@njit
def S2(j,x):
    """
    returns only the part of s related to x_j
    using a better discretization for derivative
    """
    jp2 = (j+2)%N
    jp1 = (j+1)%N
    jm1 = (j-1)%N
    jm2 = (j-2)%N
    return ((30.0 + 12.0*a**2.)*x[j]**2.0 + x[j]*(2.0*x[jp2] - 32.0*x[jp1] - 32.0*x[jm1] + 2.0*x[jm2]))/(24.0*a)

@njit
def S3(j, x):
    """
    returns only the part of s related to x_j
    using the change of variable in Eq.63 to remove ghost term
    """
    jp = (j+1)%N
    jm = (j-1)%N
    return m*x[j]*(-24.*x[jm] + (24. + 12.*a**2*w0**2 + a**4*w0**4)*x[j] - 24.*x[jp])/(24.*a)

@njit
def S4(j, x):
    """
    returns only the part of s related to x_j
    using the change of variable in Eq.68
    """
    jp = (j+1)%N
    jm = (j-1)%N
    return (m*x[j]*(-96.*x[jm] + 4.*(24. + a**2*w0**2*(12. + a*w0*(-6.*c + a*w0)))*x[j] + a**2*c*m*w0**3*(48. + a**2*w0**2*(16. + 3*a*c*w0))*x[j]**3 + 16.*a**4*c**2*m**2*w0**6*x[j]**5 - 96.*x[jp]))/(96.*a)


@njit
def update(x, Sfunc):
    """
    updates a path x, where x has a size (N) (number of lattice sites)
    """
    for j in range(N):
        old_x = x[j]
        old_Sj = Sfunc(j,x)
        x[j] += rand(-eps,eps)
        dS = Sfunc(j,x) - old_Sj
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
def MCaverage(Gfunc, Sfunc):
    """
    performs the entire metropolis algorithm, returning the value of G for all configurations
    """
    x = np.zeros(N, dtype=np.float32)

    # "warm up" the configurations by running 5*N_cor without doing anything else
    # this is done in an attempt to reduce the "arbitrariness" of the initial condition
    for _ in range(5*N_cor):
        update(x, Sfunc)

    # this is our ensemble of estimates of G for each path.
    # it therefore has the shape (N_cf,N)
    G = np.zeros((N_cf,N), dtype=np.float32)
    
    # for each configuration, we perform the full simulation,
    # which involves updating the path as many times as necessary to reduce correlation between states,
    # then compute our propagator given the current state of the path
    for alpha in range(N_cf):
        for _ in range(N_cor):
            update(x, Sfunc)
            
        for n in range(N):
            G[alpha][n] = Gfunc(x,n)

    return G

@njit
def bin_G(G):
    num_bins = int(len(G)/binsize)
    G_binned = np.zeros((num_bins, N), dtype=np.float32)
    for i in range(num_bins):
        G_avg = np.zeros(N, dtype=np.float32)
        for j in range(binsize):
            G_avg += G[i*binsize+j]
        G_binned[i] = G_avg/binsize
    return G_binned

@njit
def bootstrap(G):
    """
    performs a bootstrap sampling of G obtained from the metropolis algorithm
    returns a new ensemble of G's (again of shape (N_cf,N))
    that are randomly sampled from our original estimates
    """
    G_size = len(G)
    G_bootstrap = []
    for i in range(G_size):
        alpha = random.randint(1,G_size)-1
        G_bootstrap.append(G[alpha])
    return G_bootstrap

def simulate(Gfunc, Sfunc, name, plot_title, yrange, hlines):
    G = MCaverage(Gfunc, Sfunc)
    G_binned = bin_G(G)
    print(f"number of total bins: {len(G_binned)}")
    
    G_avg = np.mean(G_binned, axis=0)
    dE = np.log(np.abs(G_avg[:-1] / G_avg[1:]))/a

    dE_bt = np.zeros((num_bootstrap,N-1), np.float32)
    for i in range(num_bootstrap):
        G_bt = G_binned[np.random.randint(0, len(G_binned), size=len(G_binned))]
        G_avg_bt = np.mean(G_bt, axis=0)
        dE_bt[i] = np.log(np.abs(G_avg_bt[:-1] / G_avg_bt[1:]))/a 
    dE_errors = np.std(dE_bt, axis=0)

    X = np.arange(1,N)*a
    y = dE[:N-1]
    yerr = dE_errors[:N-1]

    fig,ax = plt.subplots()
    ax.errorbar(X, y, yerr=yerr, fmt='o', capsize=4)
    ax.set_xlim(0,1)
    ax.set_ylim(yrange)
    ax.set_title(plot_title)
    ax.set_ylabel(r"$\Delta E(t)$")
    ax.set_xlabel("$x$")
    for hline in hlines:
        ax.axhline(hline,0,3.5)
    fig.savefig(f"{name}.pdf")

if __name__ == "__main__":
    hlines_default = [-1,1]
    # simulate(compute_G, S, "Gx-S", "With G as in Eq.37 (x^1), original S", (0,2), hlines_default)
    # simulate(compute_G, S2, "Gx-S2", "With G as in Eq.37 (x^1), improved S", (0,2), hlines_default)
    # simulate(compute_G, S3, "Gx-S3", "With G as in Eq.37 (x^1), improved S (no ghost)", (0,2), hlines_default)
    simulate(compute_G, S4, "Gx-S4", "With G as in Eq.37 (x^1), improved S (anharmonic oscillator)", (1.7,2.2), [1.933])

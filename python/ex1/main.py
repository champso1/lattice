import numpy as np
from numpy.polynomial.legendre import leggauss
from functools import partial
import vegas
from matplotlib import pyplot as plt


PI = np.pi
N = 8
a = 0.5
CALLS1 = 2000
CALLS2 = 10000
E0 = 0.5
T = 4.0
m = 1.0
A = (m/(2.0*PI*a))**(N/2.0)
expfac = np.exp(-E0*T)
xvals = [[-5.0,5.0]]*(N-1)
num_calced_points = 50
num_exact_points = 100
int_min = -5.0
int_max = 5.0

def integrand(x, x0):
    def summation_integrand(xi,xf):
        U = m/(2.0*a)*(xf-xi)**2.0
        V = a*(xi**4.)/2.0
        return U+V

    res = 0.0
    for j in range(N):
        if j==0:
            res += summation_integrand(x0, x[0])
        elif j==(N-1):
            res += summation_integrand(x[N-2], x0)
        else:
            res += summation_integrand(x[j-1], x[j])

    return A*np.exp(-res)


def me_exact(x):
    wf = np.exp(-x*x/2.0)/(PI**0.25)
    return (wf**2.0)*expfac

def wf_exact(x):
    return np.exp(-x*x/2.0)/(PI**0.25)

def get_gauleg_points():
    Xi_raw,Wi_raw = leggauss(num_calced_points)
    Xi = np.array([int_min + (int_max-int_min)*(_xi+1)/2.0 for _xi in Xi_raw])
    Wi = np.array([int_min + (int_max-int_min)*(_wi+1)/2.0 for _wi in Wi_raw])
    return (Xi,Wi)

X_exact = np.linspace(int_min, int_max, num_exact_points)
y_exact_wf = wf_exact(X_exact)
y_exact_me = me_exact(X_exact)

integ = vegas.Integrator(xvals)
X_calced = np.linspace(int_min, int_max, num_calced_points)
y_calced_me = []
for x in X_calced:
    integration_func = partial(integrand, x0=x)
    integ(integration_func, nitn=10, neval=CALLS1)
    res = integ(integration_func, nitn=10, neval=CALLS2)
    y_calced_me.append(res.mean)

y_calced_me = np.array(y_calced_me)

integrated = 0
Xi,Wi = get_gauleg_points()
for i in range(num_calced_points):
    integrated += Wi[i]*np.interp(Xi[i], X_calced, y_calced_me)

energy_calced = -(1.0/T)*np.log(integrated)
y_calced_wf = np.sqrt(y_calced_me/integrated)

print(f"found energy    E={energy_calced}")
print(f"expected energy E={E0}")

fig,ax = plt.subplots()
ax.set_ylim(0.0, 0.1)
ax.set_xlim(0.0, 2.0)
ax.plot(X_exact, y_exact_me, color='purple', label='exact')
ax.scatter(X_calced, y_calced_me, color='green', label='calced')
ax.set_xlabel('$x$')
ax.set_ylabel(r'$\left\langle x \left\vert e^{-HT} \right\vert x \right\rangle$')
ax.legend(loc='upper right')
fig.savefig("matrixelement.pdf")

fig,ax = plt.subplots()
ax.set_ylim(0.0, 1.0)
ax.set_xlim(0.0, 2.0)
ax.plot(X_exact, y_exact_wf, color='purple', label='exact')
ax.scatter(X_calced, y_calced_wf, color='green', label='calced')
ax.set_xlabel('$x$')
ax.set_ylabel(r'$\langle x \vert E_0 \rangle$')
ax.legend(loc='upper right')
fig.savefig("wf.pdf")

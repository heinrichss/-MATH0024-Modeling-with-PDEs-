import numpy as np
import matplotlib.pyplot as plt

# Improving plots visibility
plt.rcParams.update({
    "mathtext.fontset": "cm",
    "figure.autolayout": True,
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
})

def ForwardEuler(u_0, dt, lam, T):
    numSteps = int(T / dt)
    u = np.zeros(numSteps + 1)
    t = np.zeros(numSteps + 1)

    u[0] = u_0
    for n in range(numSteps):
        t[n + 1] = t[n] + dt
        u[n + 1] = u[n] + dt * lam * u[n]

    return t, u


def plot(t, u, dt, lam):
    t_exact = np.linspace(0, t[-1], 1000)
    u_exact = np.exp(lam * t_exact)

    plt.plot(t, u, lw=2.5, marker='^', ms=2, color='navy', label=fr'Forward Euler ($\Delta t = {dt: }$)')
    plt.plot(t_exact, u_exact, lw=2.5, color='orange', label='Exact solution')

    plt.xlabel(r'$t$')
    plt.ylabel(r'$u(t)$')
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":

    lam = -5
    u_0 = 1
    T = 10

    dt_stable = 0.1
    dt_limit = 0.4
    dt_unstable = 1.0

    # Stable case
    t, u = ForwardEuler(u_0, dt_stable, lam, T)
    plot(t, u, dt_stable, lam)

    # Stability limit
    t, u = ForwardEuler(u_0, dt_limit, lam, T)
    plot(t, u, dt_limit, lam)

    # Unstable case
    t, u = ForwardEuler(u_0, dt_unstable, lam, T)
    plot(t, u, dt_unstable, lam)


import numpy as np
import matplotlib.pyplot as plt

COLOR_TIME = "#1f9e89"
COLOR_EFF  = "#7b3294"

class Params():
    def __init__(self, lam, u_0, T, dt):
        self.lam = lam
        self.u_0 = u_0
        self.T = T
        self.dt = dt
        self.numSteps = int(self.T / self.dt)

class SolverForwardEuler: 
    def __init__(self, params: Params):
        self.p = params
        self.u = np.zeros(params.numSteps + 1)
        self.t = np.zeros(params.numSteps + 1)
    
    def solve(self):
        self.u[0] = self.p.u_0
        for n in range(self.p.numSteps):
            self.t[n + 1] = self.t[n] + self.p.dt
            self.u[n + 1] = self.u[n] + self.p.dt * self.p.lam * self.u[n]

        return self.t, self.u

def plot(t, u, params):
    t_exact = np.linspace(0, t[-1], 1000)
    u_exact = np.exp(params.lam * t_exact)

    plt.plot(t, u, lw=2.5, marker='^', ms=2, color=COLOR_TIME, label=fr'Forward Euler ($\Delta t = {params.dt: }$)')
    plt.plot(t_exact, u_exact, lw=2.5, color=COLOR_EFF, label='Exact solution')

    plt.xlabel(r'$t$')
    plt.ylabel(r'$u(t)$')
    plt.legend()
    plt.grid(True)
    plt.show()

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "figure.autolayout": True,
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
})

if __name__ == "__main__":
   
    stable_params = Params(-5, 1, 4, 0.1)
    limit_params = Params(-5, 1, 4, 0.4)
    unstable_params = Params(-5, 1, 4, 1.0)
    
    stable = SolverForwardEuler(stable_params)
    limit = SolverForwardEuler(limit_params)
    unstable = SolverForwardEuler(unstable_params)

    t_stable, u_stable = stable.solve(stable_params)
    t_limit, u_limit = limit.solve(limit_params)
    t_unstable, u_unstable = unstable.solve(unstable_params)

    plot(t_stable, u_stable, stable_params)
    plot(t_limit, u_limit, limit_params)
    plot(t_unstable, u_unstable, unstable_params)


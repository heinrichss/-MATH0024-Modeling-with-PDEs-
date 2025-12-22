import numpy as np 
import matplotlib.pyplot as plt

COLOR_1 = "#1f9e89"
COLOR_2 = "#7b3294"
COLOR_3 = "#5f7fa2"

class Params:
    def __init__(self, dx, X, dt, T, c):
        self.dx = dx
        self.X = X
        self.dt = dt
        self.T = T
        self.c = c

class UpwindSolver:
    def __init__(self, params: Params):
        self.p = params
        self.u = np.zeros((int(self.p.T / self.p.dt)+ 1, int(self.p.X / self.p.dx) + 1))
        
    def initial_condition(self):
        x_max = int(2 / self.p.dx)
        for i in range(x_max):
            self.u[0][i] = np.sin(2 * np.pi * i * self.p.dx)
        return self.u
    
    def upWind(self):
        num_points = int(self.p.X / self.p.dx)
        numSteps = int(self.p.T / self.p.dt)

        self.u = np.zeros((numSteps + 1, num_points + 1))
        self.initial_condition()

        a = self.p.c * self.p.dt / self.p.dx

        for t in range(1, numSteps):
            for i in range(1, num_points):
                self.u[t][i] = self.u[t-1][i] - a * (self.u[t-1][i] - self.u[t-1][i-1])
        return self.u

def plot(solutions, params, times_to_plot):

    plt.figure(figsize=(8, 5))
    colors_num = [COLOR_1, COLOR_2]

    for k, (u, param) in enumerate(zip(solutions, params)):

        num_points = u.shape[1]
        x = np.linspace(0, param.X, num_points)
        color = colors_num[k]

        for t in times_to_plot:
            n = int(t / param.dt)

            x_exact = np.linspace(0, param.X, 1000)
            x_shift = x_exact - t
            u_exact = np.where((x_shift >= 0) & (x_shift <= 2)
                               ,np.sin(2 * np.pi * x_shift),0.0)

            plt.plot(x, u[n, :], color=color, lw=2.5, label=fr'approx $h={param.dx},\, t={t}$')

    plt.plot(x_exact, u_exact, ls="--", lw=2.5, label='exact', color=COLOR_3)

    plt.xlabel(r'$x$')
    plt.ylabel(r'$u(x,t)$')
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

    param1 = Params(dx=0.1, X=5, dt=0.75/10, T=2, c=1)
    param2 = Params(dx=0.25, X=5, dt=0.75/4, T=2, c=1)

    solver1 = UpwindSolver(param1)
    solver2 = UpwindSolver(param2)

    u1 = solver1.upWind()
    u2 = solver2.upWind()

    solutions = [u1,u2]
    params = [param1, param2]

    plot(solutions, params, times_to_plot=[1.0])

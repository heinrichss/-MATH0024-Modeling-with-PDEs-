import numpy as np 
import matplotlib.pyplot as plt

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
        self.u = np.zeros((int(self.p.T / self.p.dt) + 1, int(self.p.X / self.p.dx) + 1))
        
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

def plot(u, param, times_to_plot):
    num_points = u.shape[1]
    x = np.linspace(0, param.X, num_points)

    plt.figure(figsize=(8, 5))

    for t in times_to_plot:
        n = int(t / param.dt)
        plt.plot(x, u[n, :], label=f"$t \\approx {n * param.dt:.2f}$", lw=2.5, color='green')

    plt.xlabel(r'$x$')
    plt.ylabel(r'$u(x,t)$')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":

    param1 = Params(dx=0.1, X=5, dt=0.75/10, T=2, c=1)
    param2 = Params(dx=0.25, X=5, dt=0.75/4, T=2, c=1)

    solver1 = UpwindSolver(param1)
    solver2 = UpwindSolver(param2)

    u1 = solver1.upWind()
    u2 = solver2.upWind()

    plot(u1, param1, times_to_plot=[1.0])


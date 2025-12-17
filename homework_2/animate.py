import upwind
import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt

def animate_solution(u, dx, dt, X):
    num_steps, num_points = u.shape
    x = np.linspace(0, X, num_points)

    fig, ax = plt.subplots(figsize=(8, 4))
    line, = ax.plot(x, u[0, :], lw=2)

    ax.set_xlim(0, X)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x,t)$")
    title = ax.set_title("")

    def update(n):
        line.set_ydata(u[n, :])
        title.set_text(f"Time t = {n*dt:.2f}")
        return line, title

    anim = FuncAnimation(
        fig,
        update,
        frames=num_steps,
        interval=40,
        blit=True
    )

    plt.show()

if __name__=="__main__":
    h = 1/10
    dt = 0.75 * h
    X = 5
    T = 2
    c = 1

    u = upwind.upWind(h, X, dt, T, c)
    animate_solution(u, h, dt, X)

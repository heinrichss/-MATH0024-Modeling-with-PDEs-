import numpy as np
import matplotlib.pyplot as plt

def compute_ea_ed(nu, c, h):
    dt = nu * h / c
    theta = np.linspace(0, np.pi, 2000)
    gamma = 1 - nu * (1 - np.exp(-1j * theta))
    ea = np.abs(gamma)

    xi = theta / h
    omega = -np.angle(gamma) / dt
    ed = np.empty_like(xi)
    ed[0] = 1.0
    ed[1:] = (omega[1:] / xi[1:]) / c
    return theta, ea, ed

for h in [1/10, 1/4]:
    theta, ea, ed = compute_ea_ed(nu=0.75, c=1.0, h=h)

    plt.figure()
    plt.plot(theta, ea)
    plt.xlabel(r'$\theta=\xi h$'); plt.ylabel(r'$|\gamma|$')
    plt.title(f'Dissipation (h={h})')
    plt.grid(True); plt.ylim(0, 1.05)

    plt.figure()
    plt.plot(theta, ed)
    plt.xlabel(r'$\theta=\xi h$'); plt.ylabel(r'$(\omega/\xi)/c$')
    plt.title(f'Dispersion (h={h})')
    plt.grid(True); plt.ylim(0, 1.5)

plt.show()


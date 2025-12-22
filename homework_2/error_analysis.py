import numpy as np
import matplotlib.pyplot as plt

COLOR_1 = "#1f9e89"
COLOR_2 = "#5f7fa2"  

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "figure.autolayout": True,
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
})

def compute_ea_ed_xi(nu, c, h, N=2000):
    dt = nu * h / c
    xi = np.linspace(0.0, np.pi / h, N)

    gamma = (1 - nu) + nu * np.exp(-1j * xi * h)
    ea = np.abs(gamma)

    omega = -np.angle(gamma) / dt
    ed = np.ones_like(xi)
    ed[1:] = (omega[1:] / xi[1:]) / c 

    return xi, ea, ed


def plot_dissipation_dispersion():
    nu = 0.75
    c = 1.0

    h_fine = 0.1
    h_coarse = 0.25

    xi_f, ea_f, ed_f = compute_ea_ed_xi(nu, c, h_fine)
    xi_c, ea_c, ed_c = compute_ea_ed_xi(nu, c, h_coarse)

    plt.figure(figsize=(8, 5))
    plt.plot(xi_f, ea_f, lw=2.5, color=COLOR_1, label=r'$h=0.1$')
    plt.plot(xi_c, ea_c, lw=2.5, color=COLOR_2, label=r'$h=0.25$')

    plt.xlabel(r'$\xi$')
    plt.ylabel(r'$e_a(\xi)$')
    plt.ylim(0.48, 1.02)
    plt.grid(True)
    plt.legend()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(xi_f, ed_f, lw=2.5, color=COLOR_1, label=r'$h=0.1$')
    plt.plot(xi_c, ed_c, lw=2.5, color=COLOR_2, label=r'$h=0.25$')

    plt.xlabel(r'$\xi$')
    plt.ylabel(r'$e_d(\xi)$')
    plt.ylim(0.98, 1.35)
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    plot_dissipation_dispersion()


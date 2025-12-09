import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
        "mathtext.fontset": "cm",
        "figure.autolayout": True,
        "font.size": 14,
        "axes.labelsize": 24,
        "axes.titlesize": 24,
        "legend.fontsize": 14,
    })
colors = {
    "1": "#264653",
    "2": "#e76f51",
    "3": "#2a9d8f",
}
# paramètre k
k = 1.0   # tu peux changer la valeur (k > 0)

# domaine en x
x = np.linspace(-5, 5, 2000)

# définition de phi(x) = i/(2k) * exp(i k |x|)
phi = 1j/(2*k) * np.exp(1j * k * np.abs(x))

# parties réelle et imaginaire
phi_real = np.real(phi)
phi_imag = np.imag(phi)

plt.figure(figsize=(8,4))
plt.plot(x, phi_real, label=r'$\Re \phi(x)$', linewidth=3, color=colors["3"])
plt.plot(x, phi_imag, label=r'$\Im \phi(x)$', linestyle='--', linewidth=3, color=colors["2"])


plt.xlabel(r'$x$')
plt.ylabel(r'$\phi(x)$')
plt.legend(loc='upper left')
plt.grid(True, ls='--')

plt.tight_layout()
plt.show()

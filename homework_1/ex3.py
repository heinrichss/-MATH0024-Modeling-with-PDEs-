import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "figure.autolayout": True,
    "font.size": 14,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
})
colors = {
    "1": "#264653",
    "2": "#e76f51",
    "3": "#2a9d8f",
}


#PLOTTING THE ACTUAL FUNCTION
def f(x):
    return np.where((x > 0) & (x < 3), x**2,
           np.where((x > -1) & (x < 0), x,
           0))

x = np.linspace(-2, 4, 1000)
y = f(x)

plt.figure(figsize=(8,4))
plt.plot(x, y, label="f(x)", color=colors["1"], ls='--', zorder=0)

#PLOTTING THE DERIVATIVE IN THE SENSE OF A DISTRIBUTION
f_prime = np.piecewise(
    x,
    [(-1 < x) & (x < 0), (0 < x) & (x < 3)],
    [1, lambda x: 2 * x, 0]
)

plt.plot(x, f_prime, lw=3.5, label='Continuous part', color=colors["3"])
arrow_style = dict(width=0.03, head_width=0.15, head_length=0.3, color=colors["2"], zorder=10)

# delta_{-1}
plt.arrow(-1, 0, 0, -1, **arrow_style)
plt.text(-1.5, -2, r"$-\delta$", color=colors["2"], fontsize=18)

# delta_{3}
plt.arrow(3, 0, 0, -9, **arrow_style)
plt.text(3.3, -9.5, r"$-9\delta$", color=colors["2"], fontsize=18)

plt.xlim(-2, 4)
plt.ylim(-10, 10)
plt.xlabel(r"$x$", labelpad=10)
plt.ylabel(r"$\partial T_f / \partial x$")

plt.legend(loc='upper left')
plt.tight_layout()
plt.grid(True, which='both', ls='--', zorder=1)
plt.show()



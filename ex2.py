import pandas as pd
import math 
import numpy as np
import matplotlib.pyplot as plt

def rightFiniteDif(func, x0, h):
    return (func(x0 + h) - func(x0))/h

def leftFiniteDif(func, x0, h):
    return (func(x0) - func(x0 - h))/h

def centeredFiniteDif(func, x0, h):
    return (func(x0+h) - func(x0 - h))/ (2*h)

def approx(method, H, funct, x0):
    count = 0
    du_approx = np.zeros_like(H)
    errors = np.zeros_like(H)

    for h in H:
        du_approx[count] = method(f, x0, h)
        errors[count] = abs(du_approx[count] - math.cos(x0)) # hardcoding the derivative
        count += 1
    return du_approx, errors

#linear plot of the errors for different approximation methods
def linearPlot(res_left, res_right, res_centerd, H):
    fig_linear = plt.figure()

    plt.plot(H, res_left[1], label="Left", linewidth=2.5, color=colors["orange"])
    plt.plot(H, res_right[1], label="Right", linewidth=2.5, color=colors["turquoise"])
    plt.plot(H, res_centerd[1], label="Centered", linewidth=2.5, color=colors["black"])


    plt.xlabel(r'$\mathrm{h}$')
    plt.ylabel(r'$\mathrm{error}$')
    plt.legend(loc = 'upper center', ncol = 2, fontsize='small')
    plt.grid(True, which="both", ls="--")
    plt.savefig("ex2_linear_plot.png")

#log plot of the errors for different approximation methods
def logPlot(res_left, res_right, res_centerd, H):
    fig_log = plt.figure()

    plt.loglog(H, res_left[1], label="Left", linewidth=2.5, base=10, color=colors["orange"])
    plt.loglog(H, res_right[1], label="Right", linewidth=2.5, base=10, color=colors["turquoise"])
    plt.loglog(H, res_centerd[1], label="Centered", linewidth=2.5, base = 10, color=colors["black"])

    plt.xlabel(r'$\log(\mathrm{h})$')
    plt.ylabel(r'$\log(\mathrm{error})$')
    plt.grid(True, which="both", ls="--")
    plt.legend(loc = 'upper center', ncol = 2, fontsize='small')
    plt.savefig("ex2_log_plot.png")

# create a latex tabular
def dataToTab(H, res_left, res_right, res_centered, numElements):
    indices = np.linspace(0, len(H) - 1, numElements, dtype=int)
    print(indices)

    h_small = H[indices]
    print(h_small)
    res_left_small = res_left[1][indices]
    res_right_small = res_right[1][indices]
    res_centered_small = res_centered[1][indices]

    data = {
        "h": h_small,
        "LFD": res_left_small,
        "RFD": res_right_small,
        "CFD": res_centered_small
    }
    df = pd.DataFrame(data)
    df = df.T
    print(df.to_latex(index=True, float_format="%.1e"))

def logSlope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)
#---------------------------------------------------------------------

#Declaration on the parameters
H = np.logspace(-13, 0, 200)
f = np.sin
x0 = 1

#solving the finite difference problem
res_right = approx(rightFiniteDif, H, f, x0)
res_left = approx(leftFiniteDif, H, f, x0)
res_centered = approx(centeredFiniteDif, H, f, x0)

#Improving plots lisibility
plt.rcParams.update({
    "mathtext.fontset": "cm",
    "figure.autolayout": True,
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
})

colors = {
    "black": "#264653",
    "orange": "#e76f51",
    "turquoise": "#2a9d8f",
}


#---------------------------------------------------------------------
#REMOVE THE # TO EXECUTE ANY TASK

#PLOTS
linearPlot(res_left, res_right, res_centered, H) 
logPlot(res_left, res_right, res_centered, H) 
plt.show()


#CONVERT DATA TO LATEX TABLE
#dataToTab(H, res_left, res_right, res_centered, 10)

#PRINT THE ORDER OF THE ERRORS

#solving the finite difference problem in the linear region (no numerical errors)
H = np.logspace(-4, 0, 1000)
res_right = approx(rightFiniteDif, H, f, x0)
res_left = approx(leftFiniteDif, H, f, x0)
res_centered = approx(centeredFiniteDif, H, f, x0)

print("order of the errors for the left approx : ", logSlope(H, res_left[1])[0])
print("order of the errors for the right approx : ", logSlope(H, res_right[1])[0])
print("order of the errors for the centered approx : ", logSlope(H, res_centered[1])[0])
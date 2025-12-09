#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1D finite element solver (P1 elements, uniform mesh) for:
    -kappa * u'' + b * u' = 0 on (0, 1)
    u(0) = 0, u(1) = 1

Weak form (with Dirichlet BCs imposed strongly on both ends):
    Find u in V_0 + g s.t.
        ∫ κ u' v' dx + ∫ b u' v dx = 0   for all v in V_0,
    where V_0 = {v in H^1(0,1) : v(0)=v(1)=0}, and g satisfies the BCs.

Assembled global matrices on a uniform mesh (N elements, h=1/N):
  Diffusion (per element):   κ/h * [[ 1, -1], [-1,  1]]
  Convection (per element):   b   * [[-1/2, -1/2], [1/2, 1/2]]

For the interior system (unknowns at nodes 1..N-1), the resulting tridiagonal matrix is
  A = (κ/h) * tridiag([-1, 2, -1]) + (b/2) * tridiag([+1, 0, -1]),
and the only nonzero RHS entry (from u(1)=1) is on the last row:
  rhs[-1] = κ/h + b/2.

Note: standard Galerkin with P1 on coarse meshes will show spurious oscillations
when the element Péclet number Pe_e = |b| h / (2 κ) > 1.
"""
import numpy as np
import matplotlib.pyplot as plt


def exact_solution(x, kappa, b):
    """Exact solution u(x) for all x in [0,1]."""
    if abs(b) < 1e-14:
        return x  # limit as b -> 0  (Pe -> 0)
    Pe = b / kappa
    return (np.exp(Pe * x) - 1.0) / (np.exp(Pe) - 1.0)


def fem_conv_diff_1d(kappa, b, N):
    """
    Solve -kappa u'' + b u' = 0 on (0,1) with u(0)=0, u(1)=1
    using linear FEM on a uniform mesh with N elements.

    Returns:
        x  : nodal coordinates, shape (N+1,)
        u  : nodal solution including Dirichlet nodes, shape (N+1,)
        A  : assembled interior matrix (N-1 x N-1)
        rhs: interior right-hand side, shape (N-1,)
    """
    if N < 2:
        raise ValueError("Use N >= 2 elements.")
    h  = 1.0 / N
    nx = N + 1

    # Build the interior (1..N-1) tridiagonal system
    nint = nx - 2
    diag  = np.full(nint, 2.0 * kappa / h)          # diffusion diagonal
    off   = np.full(nint - 1, -kappa / h)           # diffusion off-diagonals
    # Add convection contribution: lower +b/2, diag 0, upper -b/2
    diag += 0.0
    lower = off + 0.0     # start from diffusion off-diagonals
    upper = off + 0.0

    # For convection, only add to the *global* off-diagonals:
    # Lower diagonal (i,i-1): + b/2; Upper diagonal (i,i+1): - b/2
    lower += + (b / 2.0) * 0.0  # we'll add them separately to avoid confusion
    upper += - (b / 2.0) * 0.0

    # Build tridiagonal A explicitly (dense for simplicity; small 1D problems)
    A = np.zeros((nint, nint))
    # diffusion part
    for i in range(nint):
        A[i, i] += 2.0 * kappa / h
        if i > 0:
            A[i, i-1] += -kappa / h
        if i < nint - 1:
            A[i, i+1] += -kappa / h
    # convection part
    for i in range(nint):
        if i > 0:
            A[i, i-1] += + b / 2.0
        if i < nint - 1:
            A[i, i+1] += - b / 2.0

    # RHS comes only from the known Dirichlet value at x=1 (u_N = 1)
    rhs = np.zeros(nint)
    rhs[-1] = kappa / h + b / 2.0

    # Solve interior system
    u_int = np.linalg.solve(A, rhs)

    # Build full vector including Dirichlet values
    u = np.zeros(nx)
    u[-1] = 1.0
    u[1:-1] = u_int

    # Mesh coordinates
    x = np.linspace(0.0, 1.0, nx)
    return x, u, A, rhs


def demo():
    # Problem parameters
    kappas = [1.0]         # you can try others
    Pe_list = [-10, -2, -1, 0, 1, 2, 10]   # Pe = b/kappa
    N = 40               # number of elements (try small N to see oscillations)

    xfine = np.linspace(0, 1, 800)

    plt.figure(figsize=(8, 5))
    for Pe in Pe_list:
        kappa = kappas[0]
        b = Pe * kappa
        x, u, _, _ = fem_conv_diff_1d(kappa, b, N)
        ue = exact_solution(xfine, kappa, b)

        plt.plot(xfine, ue)

    plt.xlabel("x", fontsize=15)
    plt.ylabel("u(x)", fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2, fontsize=9)
    plt.show()


if __name__ == "__main__":
    demo()


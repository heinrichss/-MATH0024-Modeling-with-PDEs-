import enum
import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt
from scipy.differentiate import derivative

plt.rcParams.update({
        "mathtext.fontset": "cm",
        "figure.autolayout": True,
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 18,
        "legend.fontsize": 14,
    })

#Class for the 4 scenarios plotted with varying order of the shape functions
#and varying values of the independant term f
class GlobalScenario(enum.Enum):
    Linear_simple = enum.auto()
    Linear_complex = enum.auto()
    Quadratic_simple = enum.auto()
    Quadratic_complex = enum.auto()

#subclasses of GlobalScenario (do not pay attention)
class FunctionType(enum.Enum):
    Linear = enum.auto()
    Quadratic = enum.auto()
class IndependantFunction(enum.Enum):
    Simple = enum.auto()
    Complex = enum.auto()

#Class for the two possible boundary conditions
class BoundaryCondition(enum.Enum):
    HomogeneousDirichlet = enum.auto()
    NonHomogeneousDirichlet = enum.auto()

#Class for the solver 
class Solver(enum.Enum):
    LU = enum.auto()
    Sparse = enum.auto()

#Class defining an element by it's properties (number of nodes, coordinates,...)
#with various functions to obtain the FEM matrices at the elementary level.
class Element:
    def __init__(self, node_ids, xnodes, scenario: FunctionType):
        self.node_ids = node_ids                
        self.globalCoord = np.asarray([xnodes[i] for i in node_ids], float)
        self.scenario = scenario
        self.J = h / 2

    # N = shape function expressed in local coordinates (relative to the element)
    # Kij is computed in natural coordinates 
    # by simply introducing the Jacobian (dx/dxi)

    def N(self, xi):
        if self.scenario == FunctionType.Linear:
            return np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])      
        if self.scenario == FunctionType.Quadratic:
            N1 = xi * (xi - 1.0) / 2.0
            N2 = 1.0 - xi**2
            N3 = xi * (xi + 1.0) / 2.0
            return np.array([N1, N2, N3])
        else:
            raise ValueError(f"Invalid FunctionType in Element.N: {self.scenario}")

    # cfr. report to see how the Kij elements
    # are computed using the local coordinates
    def localK(self):
        if self.scenario == FunctionType.Linear:
            return (1.0/h) * np.array([[1.0, -1.0],
                                       [-1.0, 1.0]], float)
        if self.scenario == FunctionType.Quadratic:
            return (1.0/(3.0*h)) * np.array([[ 7.0, -8.0,  1.0],
                                             [-8.0, 16.0, -8.0],
                                             [ 1.0, -8.0,  7.0]], float)

    # cfr. report to see how the fi elements 
    # are computed using the local coordinates
    def localF(self, f):
        localNumNodes = len(self.node_ids)
        xmid = (self.globalCoord[localNumNodes - 1] + self.globalCoord[0]) / 2

        def XiToX(xi):  
            return xmid + self.J*xi

        fe = np.zeros(localNumNodes)
        for i in range(localNumNodes):
            integrand = lambda xi: self.N(xi)[i] * f(XiToX(xi)) * self.J
            fe[i] = quad(integrand, -1.0, 1.0)[0]
        return fe


def createDomain(scenario: FunctionType):
    numElements = int((domain[1] - domain[0]) / h)
    
    if scenario == FunctionType.Linear:
        xnodes = np.linspace(domain[0], domain[1], numElements + 1)
        elements = []

        for e in range(numElements):
            elem = Element((e, e + 1), xnodes, scenario)
            elements.append(elem)

    elif scenario == FunctionType.Quadratic:
        xnodes = np.linspace(domain[0], domain[1], 2 * numElements + 1) 
        elements = []

        for e in range(numElements):
            elem = Element((2 * e, 2 * e + 1, 2 * e + 2), xnodes, scenario)
            elements.append(elem)
    else :
        raise ValueError(f"Invalid FunctionType in createDomain: {scenario}")
    return xnodes, elements


def globalK(xnodes, elements):
    numNodes = len(xnodes) 
    K = np.zeros((numNodes, numNodes))

    for e in elements:
        K_local = e.localK()
        ids = e.node_ids
        nodesPerElement = len(ids)
        
        for i in range(nodesPerElement):
            for j in range(nodesPerElement):
                id1 = ids[i]
                id2 = ids[j]
                K[id1, id2] += K_local[i, j]
    return K


def globalF(xnodes, elements, independentTerm):
    numNodes = len(xnodes)
    F = np.zeros(numNodes)

    for e in elements:
        F_local = e.localF(independentTerm)
        ids = e.node_ids
        nodesPerElement = len(ids)

        for i in range(nodesPerElement):
            F[ids[i]] += F_local[i]
    return F

def ApplyBoundaryConditons(K, F, scenarioBC, displacements):
    if scenarioBC == BoundaryCondition.HomogeneousDirichlet:
        K_RR = K[1:-1, 1:-1]
        F_R = F[1:-1]

    # FEM: CH2 slide 38
    elif scenarioBC == BoundaryCondition.NonHomogeneousDirichlet:
        u0, u1 = float(displacements[0]), float(displacements[1])
        K_RR = K[1:-1, 1:-1]               
        F_R = F[1:-1] - K[1:-1, 0]*u0 - K[1:-1, -1]*u1
        return K_RR, F_R
    else:
        raise ValueError(f"Invalid BoundaryCondition in ApplyBoundaryConditons: {scenarioBC}")
    return K_RR, F_R

def reconstruct_u_full(u_int, numNodes, displacements):
    u = np.zeros(numNodes)
    u[0], u[-1] = displacements[0], displacements[1]
    u[1:-1] = u_int
    return u

def solveFEM(scenario, scenarioBC, scenarioSolver, indFct, displacements):
    if indFct == IndependantFunction.Simple:
        def independentTerm(x):
            return 2.0

        def u_exact(x):
            x = np.asarray(x)
            return x * (1.0 - x)

    elif indFct == IndependantFunction.Complex:
        def u_exact(x):
            x = np.asarray(x)
            return 8*x**5 - 20*x**4 + 18*x**3 - 7*x**2 + x

        def independentTerm(x):
            x = np.asarray(x)
            return -160*x**3 + 240*x**2 - 108*x + 14

    xnodes, elements = createDomain(scenario)
    numNodes = len(xnodes)

    K = globalK(xnodes, elements)
    F = globalF(xnodes, elements, independentTerm)

    K, F = ApplyBoundaryConditons(K, F, scenarioBC, displacements)
    
    if scenarioSolver == Solver.LU:
        u = np.linalg.solve(K, F)
    elif scenarioSolver == Solver.Sparse:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve

        K_sparse = csr_matrix(K)
        u = spsolve(K_sparse, F)

    if(scenarioBC == BoundaryCondition.HomogeneousDirichlet):
        u_recovered = np.concatenate(([0.0], u, [0.0]))
 
    elif(scenarioBC == BoundaryCondition.NonHomogeneousDirichlet):
        u_recovered = reconstruct_u_full(u, numNodes, displacements)

    e = error(elements, u_recovered, u_exact)
    return u_recovered, xnodes, elements, e, u_exact

def AssembleFemSol(elements, u_full, pts_par_element):
    X, U = [], []
    for e in elements:
        ids = e.node_ids
        xis = np.linspace(-1.0, 1.0, pts_par_element)
        x0, xf = e.globalCoord[0], e.globalCoord[-1]
         
        xmid = 0.5 * (x0 + xf)
        for xi in xis:
            x = xmid + e.J * xi
            uh = np.dot(e.N(xi), u_full[list(ids)])
            X.append(x); U.append(uh)
    return np.array(X), np.array(U)

def plot_fem(xnodes, elements, u_full):
    xFem, uFem = AssembleFemSol(elements, u_full, pts_par_element=25)
    
    plt.plot(xFem, uFem, label="u approx (FEM)", linewidth=2)
    plt.plot(xnodes, u_full, "o", label="nodes", markersize=5)

def plot_exact(xnodes, u_exact):
    xExact = np.linspace(xnodes[0], xnodes[-1], 800)
    plt.plot(xExact, u_exact(xExact), label="u exact"
             , linestyle="--", linewidth=3)


def error(elements, u_full, u_exact):
    xFem, uFem = AssembleFemSol(elements, u_full, pts_par_element=25)

    #Copilot helped me for the following bloc of code (4 lines onl)
    #avoid redondance at element interface
    xFemUnique, inv = np.unique(xFem, return_inverse=True) 
    sums = np.bincount(inv, weights=uFem)
    counts = np.bincount(inv)
    uFemUnique = sums / counts

    x = xFemUnique
    uH = uFemUnique
    duH = np.gradient(uH, x)
    uEx = u_exact(x)
    duEx = np.gradient(uEx, x)

    integrand_vals = (uEx - uH)**2 + (duEx - duH)**2

    integral = np.trapezoid(integrand_vals, x)
    error = np.sqrt(integral)
    return error

def showResults(N_elem, problem, scenarioBC, scenarioSolver):
    global domain, h #not ideal 
    domain = np.array([0.0, 1.0]) 
    h = (domain[1] - domain[0]) / N_elem

    if problem == GlobalScenario.Linear_simple:
        scenario = FunctionType.Linear
        indFct = IndependantFunction.Simple

    if problem == GlobalScenario.Linear_complex:
        scenario = FunctionType.Linear
        indFct = IndependantFunction.Complex

    if problem == GlobalScenario.Quadratic_simple:
        scenario = FunctionType.Quadratic
        indFct = IndependantFunction.Simple
 
    if problem == GlobalScenario.Quadratic_complex:
        scenario = FunctionType.Quadratic
        indFct = IndependantFunction.Complex
 
    # SOLVING THE PROBLEM
    u_fem, xnodes_fem, elements_fem, error, u_exact= solveFEM(scenario,
                     scenarioBC, scenarioSolver, indFct, displacements)

    # GENERAL REMARK:
    # The plot of the exact solution is based it's definition (line 164 or 169)
    # If non homogeneous B.C. are used, one must change the value of both the 
    # IndependentTerm and u_exact for the plot to be coherent. 

    # PLOTTING THE RESULTS
    plt.figure()
    plot_fem(xnodes_fem, elements_fem, u_fem)
    plot_exact(xnodes_fem, u_exact)
    plt.xlabel(r'$\mathrm{x}$')
    plt.ylabel(r'$\mathrm{u(x)}$')
    plt.legend(ncol = 2, fontsize='small')
    plt.grid(True, which="both", ls="--")
    plt.show()

    print("error :", error)


# USER SECTION LIES UNDERNEATH    
# -------------------------------------------------
if __name__ == "__main__":

   N_elem = 4
   problem1 = GlobalScenario.Linear_simple 
   problem2 = GlobalScenario.Linear_complex
   problem3 = GlobalScenario.Quadratic_simple 
   problem4 = GlobalScenario.Quadratic_complex 

   # GENERAL REMARK:
   # The plot of the exact solution is based it's definition (line 164 or 169)
   # If non homogeneous B.C. are used, one must change the value of both the 
   # IndependentTerm and u_exact for the plot to be coherent. 

   scenarioBC = BoundaryCondition.HomogeneousDirichlet
   displacements = np.array([0, 0]) # won't be used if BC are homogeneous
   scenarioSolver = Solver.LU

   showResults(N_elem, problem1, scenarioBC, scenarioSolver)
   showResults(N_elem, problem2, scenarioBC, scenarioSolver)
   showResults(N_elem, problem3, scenarioBC, scenarioSolver)
   showResults(N_elem, problem4, scenarioBC, scenarioSolver)

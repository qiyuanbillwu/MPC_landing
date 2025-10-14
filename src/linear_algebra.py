from utils import a
import numpy as np
from scipy.linalg import solve_banded

def to_banded(M, l, u):
        """
        Convert a square matrix M to banded form for use with scipy.linalg.solve_banded.
        Args:
            M: Square matrix to convert
            l: Number of lower diagonals
            u: Number of upper diagonals
        Returns:
            M_banded: Banded matrix (shape: (l+u+1, M.shape[1]))
        """
        M_banded = np.zeros((l+u+1, M.shape[1]))
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                band_row = u + i - j
                if 0 <= band_row < l+u+1:
                    M_banded[band_row, j] = M[i, j]
        return M_banded

def create_Em(T):
    s = 4
    Em = np.zeros((s, 2*s))
    for i in range(s):
        Em[i,:] = a(i, T)

    return Em

def create_F0():
    return create_Em(0)

def create_F():
    s = 4
    F = np.zeros((2*s, 2*s))
    for i in range(2*s-1):
        F[i+1,:] = -a(i, 0)

    return F

def create_E(T):
    s = 4
    E = np.zeros((2*s, 2*s))

    E[0,:] = a(0, T)
    for i in range(2*s-1):
        E[i+1,:] = a(i, T)

    return E

def create_b(waypoints):
    n = len(waypoints) - 1  # number of segments
    s = 4
    b = np.zeros((2*n*s, 3))
    b[0,:] = waypoints[0]  # Start point of the first segment
    b[-4,:] = waypoints[-1]  # End point of the last segment
    for i in range(n-1):
        b[s*(2*i+1),:] = waypoints[i+1]  # Intermediate waypoints
    return b

def create_b_with_bc(waypoints, v0, a0, j0, vf, af, jf):
    n = len(waypoints) - 1  # number of segments
    s = 4
    b = np.zeros((2*n*s, 3))
    b[0,:] = waypoints[0]  # Start point of the first segment
    b[-4,:] = waypoints[-1]  # End point of the last segment
    for i in range(n-1):
        b[s*(2*i+1),:] = waypoints[i+1]  # Intermediate waypoints

    # Boundary conditions
    b[1,:] = v0
    b[2,:] = a0
    b[3,:] = j0
    b[-3,:] = vf
    b[-2,:] = af
    b[-1,:] = jf

    return b

def solve_c(M, b, l = 5, u = 3):
    """
    Solve the linear system M * x = b using a banded solver.
    Args:
        M: Coefficient matrix (banded form)
        b: Right-hand side vector
    Returns:
        x: Solution vector
    """

    # Convert M to banded form if necessary
    M_banded = to_banded(M, l, u)
    c = solve_banded((l, u), M_banded, b)

    return c

def create_M(times):
    n = len(times) # number of segments
    s = 4
    # Create a block-diagonal matrix M for the constraints
    M = np.zeros((2*n*s, 2*n*s))
    M[:s, :2*s] = create_F0()
    F = create_F()
    for i in range(n-1):
        T = times[i]
        M[s*(2*i+1):s*(2*i+3), s*(2*i):s*(2*i+2)] = create_E(T)
        M[s*(2*i+1):s*(2*i+3), s*(2*i+2):s*(2*i+4)] = F
    M[s*(2*n-1):, s*(2*n-2):] = create_Em(times[-1])
    
    return M

if __name__ == "__main__":
    # testing for receding horizon polynomial planning
    M = create_M([2.0])
    print(M)

    b = create_b_with_bc(np.array([[0,0,0],[1,1,1]]), np.array([0,0,0]), np.array([0,0,0]), np.array([0,0,0]), np.array([1,1,1]), np.array([0,0,0]), np.array([0,0,0]))
    # print(b)

    c = solve_c(M, b)
    # print(c)
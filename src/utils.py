import numpy as np

def a(n, t):
    """
    Returns the row vector for the nth derivative of a 7th order polynomial at time t.
    Used for minimum snap (7th order) trajectory generation.
    Coefficients: [t^0, t^1, ..., t^7]
    n: derivative order (0=pos, 1=vel, 2=acc, 3=jerk, 4=snap)
    """
    if t < 0:
        raise ValueError("t must be non-negative")
    if n == 0: # position
        return np.array([[1, t, t**2, t**3, t**4, t**5, t**6, t**7]])
    elif n == 1: # velocity
        return np.array([[0, 1, 2*t, 3*t**2, 4*t**3, 5*t**4, 6*t**5, 7*t**6]])
    elif n == 2: # acceleration
        return np.array([[0, 0, 2, 6*t, 12*t**2, 20*t**3, 30*t**4, 42*t**5]])
    elif n == 3: # jerk
        return np.array([[0, 0, 0, 6, 24*t, 60*t**2, 120*t**3, 210*t**4]])
    elif n == 4: # snap
        return np.array([[0, 0, 0, 0, 24, 120*t, 360*t**2, 840*t**3]])
    elif n == 5: # crackle
        return np.array([[0, 0, 0, 0, 0, 120, 720*t, 2520*t**2]])
    elif n == 6: # pop
        return np.array([[0, 0, 0, 0, 0, 0, 720, 5040*t]])
    elif n == 7: # fizz
        return np.array([[0, 0, 0, 0, 0, 0, 0, 5040]])
    else:
        raise ValueError("n must be between 0 and 7 inclusive")

def save_coeffs(c):
    # save coefficients to a file
    np.savetxt("data/coeffs.txt", c)

def get_state(c, t):
    """
    Get the state (position, velocity, acceleration, jerk) at time t given coefficients c.
    c: coefficients for x, y, z (shape: (8, 3))
    t: time
    Returns: position, velocity, acceleration, jerk (each shape: (3,))
    """
    pos = a(0, t) @ c
    vel = a(1, t) @ c
    acc = a(2, t) @ c
    jerk = a(3, t) @ c
    return pos.flatten(), vel.flatten(), acc.flatten(), jerk.flatten()
# receding horizon polynomial planner
# no dynamics considered
# predict the future state of the moving platform assuming constant velocity 

import numpy as np
from linear_algebra import *
from utils import *
import matplotlib.pyplot as plt

# define initial conditions 
x0 = np.array([100, -5, 5])  # initial position
v0 = np.array([0, 0, 0])    # initial velocity
a0 = np.array([0, 0, 0])    # initial acceleration
j0 = np.array([0, 0, 0])    # initial jerk

# define moving platform kinematics
def xp(t):
    return np.array([2 * t, np.sin(0.5 * t), 0])
    # return np.array([2 * t, 0, 0])

def vp(t):
    return np.array([2, 0.5 * np.cos(0.5 * t), 0])
    # return np.array([2, 0, 0])

def ap(t):
    return np.array([0, 0, 0])

def jp(t):
    return np.array([0, 0, 0])

# define receding horizon parameters
Th = 2.0  # time horizon
tr = 0.2  # replan time

# define landing phases
PHASE_APPROACH = 0
PHASE_PRECISION = 1
PHASE_LANDING = 2
PHASE_LANDED = 3

# landing phase parameters
approach_distance = 2.0  # switch to precision when within this distance
approach_velocity = 0.5  # switch to precision when relative velocity below this
precision_distance = 0.4  # switch to landing when within this distance
precision_velocity = 0.2  # switch to landing when relative velocity below this
landing_distance = 0.05  # consider landed when within this distance
landing_velocity = 0.05  # consider landed when relative velocity below this
approach_height_offset = 1.0  # hover this high above platform during approach
precision_height_offset = 0.3  # hover this high above platform during precision

current_phase = PHASE_APPROACH

# functions to predict future states
def x_pred(t, Th):
    return xp(t) + vp(t)*Th

# start the simulation
t = 0

M = create_M([Th])
b = create_b_with_bc(np.array([x0,x_pred(t, Th)]), v0, a0, j0, vp(t+Th), ap(t+Th), jp(t+Th))
c = solve_c(M, b)

np.savetxt("data/coeffs.txt", c)

t = t + tr

T_MAX = 50
while t < T_MAX and current_phase != PHASE_LANDED:

    # get current state
    xt, vt, at, jt = get_state(c, tr)
    
    # calculate relative position and velocity
    xe = np.linalg.norm(xt - xp(t))
    ve = np.linalg.norm(vt - vp(t))
    
    print(f"t={t:.1f}, Phase={current_phase}, Distance={xe:.3f}, Rel_Vel={ve:.3f}, Height={xt[2]:.3f}")

    # Phase transition logic
    if current_phase == PHASE_APPROACH:
        if xe < approach_distance and ve < approach_velocity:
            current_phase = PHASE_PRECISION
            Th = 1.0  # shorter horizon for precision phase
            print(f"Switching to PRECISION phase at t={t:.1f}")
    
    elif current_phase == PHASE_PRECISION:
        if xe < precision_distance and ve < precision_velocity:
            current_phase = PHASE_LANDING
            Th = 0.5  # even shorter horizon for landing phase
            print(f"Switching to LANDING phase at t={t:.1f}")
    
    elif current_phase == PHASE_LANDING:
        if xe < landing_distance and ve < landing_velocity:
            current_phase = PHASE_LANDED
            print(f"LANDING SUCCESSFUL at t={t:.1f}!")
            break

    # Predict future state based on current phase
    if current_phase == PHASE_APPROACH:
        # Approach phase: aim for position above platform
        xpf = x_pred(t, Th)
        xpf[2] = xp(t + Th)[2] + approach_height_offset
        vpf = vp(t + Th)
        apf = ap(t + Th)
        jpf = jp(t + Th)
        
    elif current_phase == PHASE_PRECISION:
        # Precision phase: closer approach with tighter control
        xpf = x_pred(t, Th)
        xpf[2] = xp(t + Th)[2] + precision_height_offset
        vpf = vp(t + Th)
        apf = ap(t + Th)
        jpf = jp(t + Th)
        
    elif current_phase == PHASE_LANDING:
        # Landing phase: aim directly for the platform surface
        xpf = x_pred(t, Th)
        xpf[2] = xp(t + Th)[2]  # Target the platform surface (z=0)
        vpf = vp(t + Th)
        apf = ap(t + Th)
        jpf = jp(t + Th)

    # compute trajectory to reach predicted position 
    M = create_M([Th])
    b = create_b_with_bc(np.array([xt,xpf]), vt, at, jt, vpf, apf, jpf)
    c = solve_c(M, b)

    with open("data/coeffs.txt", "ab") as f:  # 'ab' = append in binary mode
        np.savetxt(f, c)

    # update time
    t = t + tr

# plot the 3D trajectory
plt.figure(1)

# plot the platform trajectory
t_vals = np.linspace(0, T_MAX, int(T_MAX/0.1) + 1)
x_vals = np.array([xp(t) for t in t_vals])
# print(x_vals[:,0])
ax = plt.axes(projection='3d')
ax.plot3D(x_vals[:,0], x_vals[:,1], x_vals[:,2], 'b')

# plot the polynomial trajectory
coeffs = np.loadtxt("data/coeffs.txt")
# print(coeffs)
# check if number of segments is correct
num_segments = coeffs.shape[0] // 8
if num_segments != int(T_MAX / tr):
    print("Warning: number of segments in coeffs does not match expected number based on T_MAX and tr")
    
# alternate between segment colors based on phase
phase_colors = ['red', 'orange', 'blue', 'green']  # approach, precision, landing, landed
phase_labels = ['Approach', 'Precision', 'Landing', 'Landed']

# Track phases for coloring (simplified assumption)
for i in range(num_segments):
    c_seg = coeffs[i*8:(i+1)*8, :]
    t_seg = np.linspace(0, tr, 100)  # 100 points for smooth trajectory
    traj = np.array([get_state(c_seg, t)[0] for t in t_seg])
    
    # Determine phase based on time (rough approximation)
    segment_time = i * tr
    if segment_time < 15:  # rough estimate for approach phase
        color = phase_colors[0]
        label = phase_labels[0] if i == 0 else ""
    elif segment_time < 25:  # rough estimate for precision phase
        color = phase_colors[1] 
        label = phase_labels[1] if i == int(15/tr) else ""
    elif segment_time < 35:  # rough estimate for landing phase
        color = phase_colors[2]
        label = phase_labels[2] if i == int(25/tr) else ""
    else:
        color = phase_colors[3]
        label = phase_labels[3] if i == int(35/tr) else ""
    
    ax.plot3D(traj[:,0], traj[:,1], traj[:,2], color=color, label=label)

ax.set_ylim(-5, 5)
ax.legend()
ax.set_title('Three-Phase Landing Trajectory')

# Set equal aspect ratio
ax.set_box_aspect([1,1,1])

# plot z coordinate over time
t_vals = np.linspace(0, t, 1000)
z_vals = []
for t in t_vals:
    # find which segment this time belongs to
    seg_idx = min(int(t / tr), num_segments - 1)
    c_seg = coeffs[seg_idx*8:(seg_idx+1)*8, :]
    z_t = get_state(c_seg, t - seg_idx * tr)[0][2]
    z_vals.append(z_t)
plt.figure(2)
plt.plot(t_vals, z_vals)
plt.xlabel('Time (s)')
plt.ylabel('Z position (m)')
plt.title('Z Position Over Time')


plt.show()




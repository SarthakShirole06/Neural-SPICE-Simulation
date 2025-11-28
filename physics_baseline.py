import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

# ==========================================
# PHYSICS SIMULATION (GROUND TRUTH)
# ==========================================
# This script uses numerical integration (SciPy) to solve the circuit equations.
# It serves as the "Baseline" to verify if our AI is accurate.

# Circuit Parameters
L = 1.0      # Inductance (Henry)
R0 = 0.1     # Base Resistance (Ohms)
alpha = 0.5  # Non-linearity factor (Diode/Heating effect)
C = 1.0      # Capacitance (Farad)
V0 = 1.0     # Source Voltage (Volts)

# ==========================================
# DEFINING THE ODE SYSTEM
# ==========================================
# Kirchhoff's Voltage Law: V_source = V_L + V_R + V_C
# Rearranged: di/dt = (V_source - V_R - V_C) / L

def circuit_dynamics(y, t):
    q, i = y  # State vector: [Charge, Current]
    
    # Input Voltage (AC Source)
    V_source = V0 * np.sin(2 * np.pi * t)
    
    # Non-Linear Resistance Model
    # Resistance increases with current (V = IR + alpha*I^3)
    V_R = R0 * i + alpha * (i**3)
    
    # Capacitor Voltage
    V_C = q / C
    
    # System Derivatives
    dq_dt = i
    di_dt = (V_source - V_R - V_C) / L
    
    return [dq_dt, di_dt]

# ==========================================
# SOLVING NUMERICALLY
# ==========================================
print("Solving differential equation using Runge-Kutta (odeint)...")

# Time range: 0 to 10 seconds
t = np.linspace(0, 10, 500)
y0 = [0.0, 0.0] # Initial conditions (Charge=0, Current=0)

# Solve
solution = odeint(circuit_dynamics, y0, t)
q_true = solution[:, 0]
i_true = solution[:, 1]

# ==========================================
# VISUALIZATION
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(t, i_true, label='Current (i)', color='blue', linewidth=2)
plt.plot(t, q_true, label='Charge (q)', color='orange', linestyle='--')
plt.title(f"Ground Truth Simulation (Non-Linear RLC)\nSolving: L(di/dt) + {R0}i + {alpha}i^3 + q/C = V_source")
plt.xlabel("Time (s)")
plt.ylabel("Magnitude")
plt.grid(True, alpha=0.3)
plt.legend()

filename = "circuit_ground_truth.png"
plt.savefig(filename)
print(f"Simulation complete. Baseline graph saved as '{filename}'.")
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# ==========================================
# 1. DEFINE ARCHITECTURE (Same as Training)
# ==========================================
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, t):
        return self.net(t)

# Load Model
model = PINN()
try:
    model.load_state_dict(torch.load("pinn_model.pth"))
    model.eval()
    print("Model loaded successfully.")
except:
    print("Error: Model not found. Run train.py first!")
    exit()

# ==========================================
# 2. GENERATE GROUND TRUTH (PHYSICS)
# ==========================================
L, R0, alpha, C, V0 = 1.0, 0.1, 0.5, 1.0, 1.0

def circuit_ode(y, t):
    q, i = y
    V_source = V0 * np.sin(2 * np.pi * t)
    V_R = R0 * i + alpha * (i**3)
    V_C = q / C
    
    dq_dt = i
    di_dt = (V_source - V_R - V_C) / L
    return [dq_dt, di_dt]

t_numpy = np.linspace(0, 10, 200)
solution = odeint(circuit_ode, [0.0, 0.0], t_numpy)
q_true = solution[:, 0]
i_true = solution[:, 1]

# ==========================================
# 3. AI PREDICTION
# ==========================================
t_tensor = torch.tensor(t_numpy, dtype=torch.float32).view(-1, 1).requires_grad_(True)
q_pred = model(t_tensor)
i_pred = torch.autograd.grad(q_pred, t_tensor, torch.ones_like(q_pred), create_graph=False)[0]

q_ai = q_pred.detach().numpy().flatten()
i_ai = i_pred.detach().numpy().flatten()

# ==========================================
# 4. ERROR ANALYSIS (The "Better" Part)
# ==========================================
# Calculate absolute error
error_q = np.abs(q_true - q_ai)
error_i = np.abs(i_true - i_ai)

print("-" * 30)
print(f"Max Charge Error:  {np.max(error_q):.5f} Coulombs")
print(f"Max Current Error: {np.max(error_i):.5f} Amps")
print("-" * 30)

# ==========================================
# 5. PROFESSIONAL VISUALIZATION
# ==========================================
fig = plt.figure(figsize=(14, 8))

# Plot 1: Charge Comparison
ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(t_numpy, q_true, 'k-', linewidth=2, label='Physics')
ax1.plot(t_numpy, q_ai, 'r--', linewidth=2, label='AI (PINN)')
ax1.set_title("Charge q(t)")
ax1.set_ylabel("Coulombs")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Current Comparison
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(t_numpy, i_true, 'k-', linewidth=2, label='Physics')
ax2.plot(t_numpy, i_ai, 'b--', linewidth=2, label='AI (PINN)')
ax2.set_title("Current i(t)")
ax2.set_ylabel("Amperes")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: The Error Residual (New!)
ax3 = fig.add_subplot(2, 1, 2)
ax3.plot(t_numpy, error_i, 'g-', linewidth=1.5, label='Error |True - Pred|')
ax3.set_title("Prediction Error (Current)")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Abs Error (Amps)")
ax3.fill_between(t_numpy, error_i, color='green', alpha=0.1) # Make it look fancy
ax3.grid(True, alpha=0.3)
ax3.legend()

plt.suptitle("Neural-SPICE Analysis: PINN vs Numerical Solver", fontsize=16)
plt.tight_layout()
plt.savefig("validation_plot.png")
print("Analysis complete. Saved 'validation_plot.png'")
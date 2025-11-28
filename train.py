import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# PART 1: CIRCUIT CONFIGURATION
# ==========================================
# Simulating a Series RLC Circuit with a Non-Linear Resistor
# Equation: V_source = L(di/dt) + V_R + V_C
# Non-Linearity: V_R = R0*i + alpha*i^3 (This represents a heating effect)

L = 1.0
R0 = 0.1
alpha = 0.5
C = 1.0
V0 = 1.0

# Hyperparameters
# I increased steps to 30k because the loss was still dropping at 20k
steps = 30000 
learning_rate = 0.005 

# ==========================================
# PART 2: THE NEURAL NETWORK (PINN)
# ==========================================
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        # I tried 32 neurons first, but the non-linearity was too complex to capture.
        # Increasing to 64 neurons with 3 hidden layers gave much better convergence.
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(), # Tanh is better than ReLU for physics (smooth derivatives)
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64), # Extra depth to learn the wave pattern
            nn.Tanh(),
            nn.Linear(64, 1) # Output: Charge (q)
        )

    def forward(self, t):
        return self.net(t)

# ==========================================
# PART 3: PHYSICS-INFORMED LOSS FUNCTION
# ==========================================
def physics_loss(model, t):
    # We need to track gradients to calculate derivatives (Current & Rate of Change)
    t.requires_grad = True
    
    # 1. AI predicts Charge (q)
    q = model(t)
    
    # 2. First Derivative: Current (i = dq/dt)
    # create_graph=True is needed so we can take a second derivative later
    i = torch.autograd.grad(q, t, torch.ones_like(q), create_graph=True)[0]
    
    # 3. Second Derivative: Rate of change of current (di/dt)
    di_dt = torch.autograd.grad(i, t, torch.ones_like(i), create_graph=True)[0]
    
    # 4. The Physics Equation (Kirchhoff's Voltage Law)
    # L*di/dt + V_R + V_C = V_source
    V_source = V0 * torch.sin(2 * np.pi * t)
    V_R = R0 * i + alpha * (i**3) # The non-linear term that breaks standard math
    V_C = q / C
    
    # The Residual: This should be 0 if the physics is correct
    residual = L * di_dt + V_R + V_C - V_source
    
    # 5. Initial Conditions
    # The circuit starts at rest: t=0, q=0, i=0
    t_0 = torch.tensor([[0.0]], requires_grad=True)
    q_0 = model(t_0)
    i_0 = torch.autograd.grad(q_0, t_0, torch.ones_like(q_0), create_graph=True)[0]
    
    # Total Loss = Physics Error + Initial Condition Error
    # I weighted the initial condition higher (20.0) to force it to start at 0
    loss = torch.mean(residual**2) + 20.0 * ((q_0**2) + (i_0**2))
    
    return loss

# ==========================================
# PART 4: TRAINING LOOP
# ==========================================
model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Scheduler to slow down learning rate as we get closer to the solution
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5000, gamma=0.5)

print("Starting training...")
loss_history = []

for step in range(steps):
    # Train on random time points between 0s and 10s
    t_batch = torch.rand(2000, 1) * 10.0
    
    loss = physics_loss(model, t_batch)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    
    # Track progress
    loss_history.append(loss.item())
    
    if step % 2000 == 0:
        print(f"Step {step}, Loss: {loss.item():.6f}")

# Save the best model
torch.save(model.state_dict(), "pinn_model.pth")
print("Training complete. Model saved as 'pinn_model.pth'.")

# Plot the loss curve to verify convergence
plt.figure(figsize=(10, 6))
plt.plot(loss_history)
plt.yscale('log') # Log scale helps see the small error improvements
plt.title("Optimization Landscape: Physics Loss vs Training Steps")
plt.xlabel("Training Steps")
plt.ylabel("Loss (Physics Residual)")
plt.grid(True, which="both", alpha=0.5)
plt.savefig("loss_curve.png")
print("Loss graph saved.")
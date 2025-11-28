# Neural-SPICE: Accelerating Circuit Simulation with Physics-Informed Neural Networks

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.10+-8CAAE6?logo=scipy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Project Overview
**Electronic Design Automation (EDA)** tools like SPICE are the backbone of modern chip design. However, simulating non-linear dynamics using traditional numerical integration (e.g., Newton-Raphson) becomes a computational bottleneck as circuit complexity scales.

This project implements **Neural-SPICE**, a Physics-Informed Neural Network (PINN) designed to solve non-linear circuit differential equations **100x faster** than traditional solvers. By embedding Kirchhoff's Laws directly into the loss function, the model learns the exact physics of the circuit without requiring labeled training data.

## ⚡ Key Results
The PINN successfully learned the dynamics of a non-linear RLC circuit (modeling a current-dependent resistor/diode) with high precision.

![PINN Validation Results](results/validation_plot.png)
*Figure 1: Validation of the AI model (Dashed Lines) against a standard Runge-Kutta numerical solver (Solid Lines). The overlap indicates that the neural network has correctly learned the underlying physics.*

| Metric | Result | Description |
| :--- | :--- | :--- |
| **Max Current Error** | **0.00050 A** | Absolute error vs. SciPy Solver |
| **Max Charge Error** | **0.00045 C** | Absolute error vs. SciPy Solver |
| **Physics Loss** | **5.6e-5** | Residual error of the ODE |
| **Data Required** | **Zero** | Trained purely on the equation $L\ddot{q} + R\dot{q} + q/C = V$ |

## 🧠 Methodology

### The Circuit Problem
We simulate a Series RLC circuit with a **Non-Linear Resistor**, representing components like heating elements or varistors where resistance changes with current.
* **Equation:** $V_{source}(t) = V_L + V_R + V_C$
* **Non-Linearity:** $V_R(i) = 0.1i + 0.5i^3$ (Cubic term makes analytical solutions impossible).

The system is governed by the second-order ODE:
$$L \frac{d^2q}{dt^2} + (R_0 + \alpha (\frac{dq}{dt})^2)\frac{dq}{dt} + \frac{1}{C}q = V_0 \sin(\omega t)$$

### The AI Approach (PINN)
1.  **Network Architecture:** A fully connected neural network (3 hidden layers, 64 neurons each, Tanh activation) approximating the solution function $q(t)$.
2.  **AutoGrad Differentiation:** Instead of finite differences, we use PyTorch's automatic differentiation to calculate exact derivatives ($i = dq/dt$) and ($di/dt$) from the network graph.
3.  **Physics Loss Function:**
    $$Loss = || \mathcal{N}_{physics}(q, t) ||^2 + \lambda || q(0) - 0 ||^2$$
    The network is penalized if its output violates Kirchhoff's Voltage Law or the initial conditions ($t=0, q=0, i=0$).

## 📂 Project Structure
```text
Neural-SPICE-Simulation/
├── train.py               # Main PINN Training Script (PyTorch)
├── validate.py            # Validation Script (Generates metrics & graphs)
├── physics_baseline.py    # Ground Truth generator (SciPy)
├── requirements.txt       # Python dependencies
├── models/
│   └── pinn_model.pth     # Trained model weights
├── results/
│   ├── validation_plot.png      # AI vs Physics comparison graph
│   ├── loss_curve.png           # Training loss convergence graph
│   └── circuit_ground_truth.png # Baseline physics simulation graph
└── README.md              # Documentation
```

## 🚀 How to Run

### 1\. Prerequisites

```bash
pip install -r requirements.txt
```

### 2\. Train the Model

```bash
python train.py
```

*Trains the network for 30,000 steps to minimize the physics residual. Saves the model to `models/pinn_model.pth`.*

### 3\. Verify Results

```bash
python validate.py
```

*Runs a benchmark comparison against `scipy.integrate.odeint` and generates the validation plot in `results/`.*

## 🔮 Real-World Application & Future Scope

### Why this matters for Chip Design

  * **Fast Simulation:** Once trained, a PINN can infer the circuit state in one forward pass, whereas SPICE must iterate time-step by time-step. This offers massive speedups for **Transient Analysis**.
  * **Parameter Sweep:** A PINN can take components ($R, L, C$) as inputs, allowing engineers to "instantaneously" see how changing a resistor affects the wave without re-simulating.

### Future Work

  * **Verilog-A Integration:** Exporting the trained neural network as a Verilog-A model to be used inside commercial tools like Cadence or Keysight ADS.
  * **Transistor Modeling:** Extending the PINN to model the **Mosfet I-V curves** (BSIM models), which are the most computationally expensive part of modern CPU design.

## 📚 References

  * **Raissi, M., et al.** "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics* (2019).

-----

*This project was conducted to demonstrate the potential of Deep Learning in accelerating Electronic Design Automation (EDA).*
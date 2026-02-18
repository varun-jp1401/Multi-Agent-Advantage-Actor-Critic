# Multi-Agent Advantage Actor-Critic for Traffic Signal Control

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.19+-green.svg)](https://eclipse.dev/sumo/)

**Optimization of Dynamic Traffic Signals Using Multi-Agent Reinforcement Learning**

*Authors: Apoorv Tiwari, Arnav Jain, Varun John Paul, Yeruva Jaswitha Sharon*  
*Institution: CHRIST University, Bangalore*  
*Supervisor: Dr. Shiju George*  
*Course: CSEAM632P - Deep Learning*

---

## 🎯 **Project Overview**

This project implements **Multi-Agent Advantage Actor-Critic (MA2C)** for decentralized traffic signal control. Our approach achieves **94.6% improvement** over conventional fixed-time control and **72.2% improvement** over vehicle actuated control (VAC).

### **Key Results**

| Method | Avg Waiting Time | Improvement |
|--------|------------------|-------------|
| Fixed-Time | 87.97s | Baseline |
| VAC | 17.07s | 80.6% ✓ |
| **MA2C (Ours)** | **4.75s** | **94.6%** 🏆 |

---

## ✨ **Features**

- ✅ **Lane-level multi-agent formulation** for fine-grained control
- ✅ **Shared actor-critic networks** for parameter efficiency (~35K params)
- ✅ **Generalization ability** - model trained on 2×2 works on 3×3 grids
- ✅ **Complete training pipeline** with 9 checkpoints
- ✅ **Publication-ready visualizations** and results
- ✅ **SUMO integration** for realistic traffic simulation

---

## 🚀 **Quick Start**

### **1. Clone Repository**
```bash
git clone https://github.com/varun-jp1401/Multi-Agent-Advantage-Actor-Critic.git
cd Multi-Agent-Advantage-Actor-Critic
```

### **2. Install Dependencies**
```bash
# Install Python packages
pip install torch numpy matplotlib pandas scipy

# Install SUMO (Ubuntu/Linux)
sudo apt-get install sumo sumo-tools sumo-doc

# Or download from: https://eclipse.dev/sumo/
```

### **3. Set Environment Variable**
```bash
# Linux/Mac
export SUMO_HOME="/usr/share/sumo"

# Windows (PowerShell)
$env:SUMO_HOME="C:\Program Files (x86)\Eclipse\Sumo"
```

### **4. Run Demo**
```bash
# Visualize trained model on 2×2 grid
python visualize_ma2c.py

# Or see 3×3 grid (tests generalization!)
python generate_3x3_network.py
python visualize_ma2c_3x3_headless.py
```

---

## 📊 **Architecture**

### **State Space (8D per lane)**
- Queue length [0-50 vehicles]
- Waiting time [0-300s]
- Occupancy [0-100%]
- Time since last green [0-120s]
- Current phase (one-hot, 4D)

### **Action Space (4 discrete)**
- Phase 0: North-South Green (30s)
- Phase 1: North-South Yellow (3s)
- Phase 2: East-West Green (30s)
- Phase 3: East-West Yellow (3s)

### **Reward Function**
```
r = -(1.0 × waiting_time + 0.5 × queue_length)
```

### **Network Architecture**
```
Actor:  8 → [128, 128] → 4 (softmax)
Critic: 8 → [128, 128] → 1 (value)
Total Parameters: ~35,000
```

---

## 🗂️ **Project Structure**

```
MA2C/
├── config/
│   └── sar_config_FROZEN.json          # Frozen state/action/reward
├── data/
│   └── networks/
│       ├── grid_2x2/                    # Training network
│       └── grid_3x3/                    # Test generalization
├── experiments/
│   ├── checkpoint_2/                    # Network generation
│   ├── checkpoint_3/                    # SAR freeze
│   ├── checkpoint_4/                    # Baseline evaluation
│   ├── checkpoint_5/                    # Architecture setup
│   ├── checkpoint_6/                    # MA2C training
│   ├── checkpoint_7/                    # Evaluation & comparison
│   ├── checkpoint_8/                    # Training analysis
│   └── checkpoint_9/                    # Documentation
├── results/
│   └── checkpoints/
│       ├── checkpoint_4/                # Baseline results
│       ├── checkpoint_6/                # Training results
│       │   └── best_model.pt            # Trained model
│       ├── checkpoint_7/                # Comparison plots
│       ├── checkpoint_8/                # Training plots
│       └── checkpoint_9/                # Paper materials
├── src/
│   ├── sar_modules/                     # State/action/reward
│   └── ma2c_architecture/               # Network code
├── visualize_ma2c.py                    # Visualize on 2×2
├── visualize_ma2c_3x3.py               # Visualize on 3×3
├── generate_3x3_network.py             # Create 3×3 network
└── README.md
```

---

## 📖 **Complete Workflow**

### **Checkpoint 1: Setup** ✓
Environment setup and dependencies.

### **Checkpoint 2: Network Generation**
```bash
python experiments/checkpoint_2/checkpoint_2_generate_network.py
```
Creates 2×2 grid with 4 signalized intersections.

### **Checkpoint 3: SAR Freeze**
```bash
python experiments/checkpoint_3/checkpoint_3_freeze_sar.py
```
Freezes state/action/reward definitions (cannot change after this!).

### **Checkpoint 4: Baseline Evaluation**
```bash
python experiments/checkpoint_4/checkpoint_4_baselines.py
```
Evaluates Fixed-Time and VAC controllers.

### **Checkpoint 5: Architecture**
```bash
python experiments/checkpoint_5/checkpoint_5_architecture.py
```
Builds MA2C neural networks.

### **Checkpoint 6: Training** 🎯
```bash
python experiments/checkpoint_6/checkpoint_6_training.py --episodes 100
```
Trains MA2C model (uses GPU if available).

### **Checkpoint 7: Evaluation**
```bash
python experiments/checkpoint_7/checkpoint_7_evaluation.py
```
Compares MA2C vs baselines, generates plots.

### **Checkpoint 8: Analysis**
```bash
python experiments/checkpoint_8/checkpoint_8_analysis.py
```
Analyzes training curves and convergence.

### **Checkpoint 9: Documentation**
```bash
python experiments/checkpoint_9/checkpoint_9_documentation.py
```
Generates paper materials (abstract, methodology, results).

---

## 📈 **Results**

### **Performance Comparison**
![Performance Comparison](results/checkpoints/checkpoint_7/waiting_time_comparison.png)

### **Training Progression**
![Training Curves](results/checkpoints/checkpoint_8/training_curves.png)

### **Key Metrics**
- **Training Time**: ~40 minutes (100 episodes, RTX GPU)
- **Final Waiting Time**: 4.75s ± 0.57s
- **Queue Length**: 3.0 ± 0.2 vehicles
- **Convergence**: Clear improvement trend, stable in final episodes

---

## 🎬 **Visualization**

### **Watch Your Trained Model**
```bash
# 2×2 grid (training network)
python visualize_ma2c.py

# 3×3 grid (tests generalization!)
python generate_3x3_network.py
python visualize_ma2c_3x3.py
```

### **Headless Mode** (no GUI, always works)
```bash
python visualize_ma2c_3x3_headless.py
```

---

## 🔬 **Technical Details**

### **MDP Formulation**
- **State Space**: 8D per lane × 16 lanes = 128D global
- **Action Space**: 4 discrete actions per intersection
- **Discount Factor**: γ = 0.99
- **Time Step**: 5 seconds
- **Episode Length**: 3600 seconds (1 hour)

### **Training Details**
- **Algorithm**: Advantage Actor-Critic with GAE
- **Actor Learning Rate**: 3e-4
- **Critic Learning Rate**: 1e-3
- **Entropy Coefficient**: 0.01
- **Optimizer**: Adam
- **Episodes**: 100

### **Network Details**
- **Topology**: 2×2 urban grid
- **Intersections**: 4 signalized
- **Lanes**: 16 (2 per approach)
- **Block Length**: 200m
- **Speed Limit**: 50 km/h

---

## 📝 **Requirements**

### **Python Packages**
```
torch>=2.0.0
numpy>=1.21.0
matplotlib>=3.5.0
scipy>=1.8.0
pandas>=1.4.0
```

### **Software**
- Python 3.8+
- SUMO 1.19+
- CUDA (optional, for GPU training)

### **Installation**
```bash
pip install -r requirements.txt
```

---

## 🎓 **Citation**

If you use this code in your research, please cite:

```bibtex
@project{ma2c_traffic_2026,
  title={Optimization of Dynamic Traffic Signals Using Multi-Agent Actor-Critic},
  author={Tiwari, Apoorv and Jain, Arnav and Paul, Varun John and Sharon, Yeruva Jaswitha},
  institution={CHRIST University},
  year={2026},
  supervisor={Dr. Shiju George}
}
```

---

## 🤝 **Contributing**

We welcome contributions! Please feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---


---

## 🙏 **Acknowledgments**

- **SUMO**: Eclipse SUMO traffic simulation platform
- **PyTorch**: Deep learning framework



*Last Updated: February 2026*
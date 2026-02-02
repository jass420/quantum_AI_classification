# Quantum vs Classical Kernel Comparison

Compares quantum kernel performance against classical kernels (Linear, RBF, Polynomial) on a 2D classification task.

## Requirements

**Python 3.10+** with the following packages:

```bash
numpy
pandas
scikit-learn
matplotlib
qiskit>=2.0
qiskit-ibm-runtime
```

## Installation

```bash
# Create and activate virtual environment (recommended)
python3 -m venv myenv
source myenv/bin/activate

# Install packages
pip install numpy pandas scikit-learn matplotlib qiskit qiskit-ibm-runtime
```

## How to Run

```bash
# Activate virtual environment (if using one)
source myenv/bin/activate

# Run the comparison
python3 quantum_vs_classical.py
```

**Runtime:** ~1 minute (classical: <1s, quantum: ~30-60s)

## What It Does

1. Generates a 2D "Moons" dataset (100 samples, 2 classes)
2. Trains SVM with classical kernels (Linear, RBF, Polynomial)
3. Computes quantum kernel using quantum circuits
4. Trains SVM with quantum kernel
5. Compares accuracy and speed

## Expected Results

```
Classical RBF:     93.3% accuracy,  0.002s
Quantum Kernel:    83.3% accuracy, ~36.8s

Conclusion: Classical is faster and more accurate for this problem!
```

## Key Takeaway

Quantum kernels are currently:
- ❌ Slower (~17,000x)
- ❌ Less accurate (for simple problems)
- ✅ Educational and research-focused

**Use classical kernels for real ML tasks!**

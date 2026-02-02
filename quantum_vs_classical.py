"""
Direct comparison: Quantum Kernel vs Classical Kernels
on a realistic dataset with noise
"""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from qiskit.circuit import QuantumCircuit, Parameter, ParameterVector
from qiskit.circuit.library import UnitaryOverlap
from qiskit.primitives import StatevectorSampler
import time

print("="*70)
print("QUANTUM KERNEL vs CLASSICAL KERNELS - REALISTIC COMPARISON".center(70))
print("="*70)

# Create a moderately difficult dataset
print("\n📊 Creating dataset: Moons with moderate noise...")
X, y = make_moons(n_samples=100, noise=0.2, random_state=42)

# Normalize
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"✓ Dataset ready: {len(X_train)} train, {len(X_test)} test samples")
print(f"✓ Features: {X.shape[1]}, Classes: {len(np.unique(y))}")

# ============================================================================
# CLASSICAL KERNELS
# ============================================================================

print("\n" + "─"*70)
print("🖥️  CLASSICAL KERNELS".center(70))
print("─"*70)

classical_kernels = {
    'Linear': 'linear',
    'RBF (Gaussian)': 'rbf',
    'Polynomial (deg=2)': 'poly'
}

classical_results = {}

for name, kernel in classical_kernels.items():
    start = time.time()

    if kernel == 'poly':
        clf = SVC(kernel=kernel, degree=2)
    else:
        clf = SVC(kernel=kernel)

    clf.fit(X_train, y_train)
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)

    elapsed = time.time() - start

    classical_results[name] = {
        'train': train_acc,
        'test': test_acc,
        'time': elapsed
    }

    print(f"{name:<20} Train: {train_acc:.1%}  Test: {test_acc:.1%}  Time: {elapsed:.3f}s")

# ============================================================================
# QUANTUM KERNEL
# ============================================================================

print("\n" + "─"*70)
print("⚛️  QUANTUM KERNEL (Simulated)".center(70))
print("─"*70)

print("Building quantum feature map...")

# Simple quantum feature map for 2 features (2D data)
# We need 1 qubit per feature for simple encoding
num_qubits = 2
fm = QuantumCircuit(num_qubits)
feature_params = ParameterVector("x", num_qubits)  # 2 features

# Encode features - simple angle encoding
for i in range(num_qubits):
    fm.ry(feature_params[i], i)

# Add entanglement
fm.cx(0, 1)

print("✓ Feature map created")
print(f"  - Qubits: {num_qubits}")
print(f"  - Gates: {fm.size()}")
print(f"  - Depth: {fm.depth()}")

# Compute quantum kernel matrix
print("\n🔄 Computing quantum kernel matrix (this takes a while)...")

num_shots = 1000  # Reduced for speed
sampler = StatevectorSampler()

start = time.time()

# Training kernel matrix
train_size = len(X_train)
kernel_matrix = np.zeros((train_size, train_size))

total_circuits = train_size * (train_size + 1) // 2
circuit_count = 0

print(f"   Computing {total_circuits} quantum circuits...")

for i in range(train_size):
    for j in range(i, train_size):
        circuit_count += 1
        if circuit_count % 100 == 0:
            print(f"   Progress: {circuit_count}/{total_circuits} circuits...")

        # Encode data
        unitary1 = fm.assign_parameters(list(X_train[i]))
        unitary2 = fm.assign_parameters(list(X_train[j]))

        # Create overlap circuit
        overlap_circ = UnitaryOverlap(unitary1, unitary2)
        overlap_circ.measure_all()

        # Run quantum circuit
        counts = sampler.run([overlap_circ], shots=num_shots).result()[0].data.meas.get_int_counts()

        # Extract kernel value
        kernel_value = counts.get(0, 0.0) / num_shots
        kernel_matrix[i, j] = kernel_value
        kernel_matrix[j, i] = kernel_value

    kernel_matrix[i, i] = 1.0

print("✓ Training kernel matrix computed")

# Test kernel matrix
test_size = len(X_test)
test_matrix = np.zeros((test_size, train_size))

print(f"   Computing {test_size * train_size} test circuits...")

for i in range(test_size):
    for j in range(train_size):
        unitary1 = fm.assign_parameters(list(X_test[i]))
        unitary2 = fm.assign_parameters(list(X_train[j]))

        overlap_circ = UnitaryOverlap(unitary1, unitary2)
        overlap_circ.measure_all()

        counts = sampler.run([overlap_circ], shots=num_shots).result()[0].data.meas.get_int_counts()
        test_matrix[i, j] = counts.get(0, 0.0) / num_shots

print("✓ Test kernel matrix computed")

# Train SVM with quantum kernel
qml_svc = SVC(kernel='precomputed')
qml_svc.fit(kernel_matrix, y_train)

train_acc = qml_svc.score(kernel_matrix, y_train)
test_acc = qml_svc.score(test_matrix, y_test)

elapsed = time.time() - start

print(f"\nQuantum Kernel       Train: {train_acc:.1%}  Test: {test_acc:.1%}  Time: {elapsed:.1f}s")

# ============================================================================
# COMPARISON
# ============================================================================

print("\n" + "="*70)
print("📊 FINAL COMPARISON".center(70))
print("="*70)

print(f"\n{'Method':<25} {'Train Acc':<12} {'Test Acc':<12} {'Time':<12} {'Speed'}")
print("─"*70)

# Classical results
for name, results in classical_results.items():
    print(f"{name:<25} {results['train']:.1%}        {results['test']:.1%}        "
          f"{results['time']:.3f}s      1x")

# Quantum result
speedup = elapsed / classical_results['RBF (Gaussian)']['time']
print(f"{'Quantum Kernel':<25} {train_acc:.1%}        {test_acc:.1%}        "
      f"{elapsed:.1f}s       {speedup:.0f}x slower")

print("\n" + "="*70)
print("💡 KEY TAKEAWAYS".center(70))
print("="*70)

best_classical = max(r['test'] for r in classical_results.values())

print(f"""
1. Performance:
   - Best Classical: {best_classical:.1%}
   - Quantum:        {test_acc:.1%}
   - Difference:     {test_acc - best_classical:+.1%}

2. Speed:
   - Quantum is ~{speedup:.0f}x slower than classical
   - Why? Each kernel value needs a quantum circuit run
   - {total_circuits + test_size * train_size} total circuits executed!

3. Why Similar Performance?
   - Simple 2D problem doesn't need quantum advantage
   - Classical RBF kernel already works well
   - Quantum helps most on high-dim structured data

4. Real Hardware Impact:
   - This used perfect simulation (no noise)
   - Real quantum hardware would add:
     * Noise: -5% to -15% accuracy loss
     * Queue time: Hours to days wait
     * Limited shots: More statistical error

5. When Quantum Might Help:
   - High-dimensional data (>20 features)
   - Structured problems (graphs, molecules)
   - When fault-tolerant quantum computers exist

✅ Conclusion: For this problem, classical kernels are better!
""")

print("="*70)
print("Experiment complete!")
print("="*70)

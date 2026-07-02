# MPI-Based Pipelined Conjugate Gradient Solver for 2D Heat Diffusion

**Authors:** Abhilash Ashokrao Masane & Fady Azer  
**Course:** Numerical Methods in Classical Field Theory and Quantum Mechanics (BU Wuppertal)  
**Date:** March 2026  

---

## 1. Executive Summary
This project implements a high-performance, distributed-memory parallel solver in **C and MPI** to solve large, sparse, symmetric positive-definite (SPD) linear systems ($Ax=b$). These systems arise from the Finite Volume Method (FVM) discretization of 2D transient heat diffusion equations. 

To overcome the communication bottlenecks inherent in standard parallel solvers, we implemented the **Pipelined Conjugate Gradient (CG)** algorithm. By fusing global reductions and overlapping communication with computation, we achieved a **50% reduction in synchronization overhead** and maintained **~90% parallel efficiency** scaling up to 90 cores on an HPC cluster.

---

## 2. Physics & Mathematical Formulation
* **Governing PDE:** 2D Transient Heat Equation: $\frac{\partial T}{\partial t} = D \nabla^2 T + Q(r,t)$
* **Domain:** $180 \text{ mm} \times 180 \text{ mm}$ square aluminum plate with homogeneous Dirichlet boundary conditions ($T=0$ at edges).
* **Source Term:** An instantaneous volumetric heat source applied exclusively at the exact center of the plate at $t=0$.
* **Spatial Discretization:** Finite Volume Method (FVM) using a standard 5-point central difference stencil.
* **Temporal Discretization:** Implicit Euler method (unconditionally stable).
* **Resulting Algebraic System:** A large, sparse penta-diagonal SPD matrix where the condition number $\kappa$ scales with $O((L/h)^2)$.

---

## 3. The Core Innovation: Pipelined CG vs. Standard CG
In standard parallel CG, every iteration requires **two sequential global MPI reductions** (for dot products $\rho_k$ and $\gamma_k$) that must complete before the next matrix-vector product (MVM) can begin. This stalls the CPU.

**Our Pipelined CG Implementation:**
1. **Fused Reductions:** We mathematically reorganized the Krylov subspace recurrence to compute $\rho_k$ and $\gamma_k$ simultaneously in a single fused `MPI_Allreduce`.
2. **Hidden Latency:** This single global reduction is initiated *before* the MVM ($q^{(k)} = A w^{(k)}$). The CPU computes the heavy matrix-vector product while the network handles the global reduction in the background.
3. **Result:** The dominant communication cost per iteration is reduced from two sequential reductions to one, and that one reduction does not stall the computation.

---

## 4. HPC Implementation Details (C / MPI)
* **Domain Decomposition:** 1D row-wise partitioning. The global matrix is distributed across $P$ processors.
* **Memory Strategy (Full Vector Replication):** To avoid complex point-to-point halo exchanges, every processor maintains a complete copy of the global solution and auxiliary vectors. 
  * *Trade-off:* Eliminates boundary communication stalls but increases the memory footprint per node (requires $\ge 5$ processors to avoid Out-Of-Memory errors for a 32,400 unknown grid).
* **Parallel Linear Algebra:** 
  * Dot products use `MPI_Allreduce`.
  * Matrix-vector products compute local row blocks followed by an `MPI_Allreduce` to assemble the global result.
* **Time-Stepping:** 500 steps ($\Delta t = 0.1\text{s}$), solving a new $Ax=b$ system at each step using the previous step's solution as the initial guess.

---

## 5. Rigorous Validation (Python / SciPy)
To guarantee the C/MPI solver was physically and mathematically correct, we built a Python post-processing pipeline to compare the numerical FVM output against the **exact analytical 2D Fourier sine series solution**.

* **Metrics Tracked:** Root Mean Square Error (RMSE), Maximum Pointwise Error ($L_\infty$), and Relative Error.
* **Results:** 
  * The RMSE remained strictly bounded between $10^{-1}$ and $10^{-3}$ over the entire 49-second transient simulation.
  * The maximum error was localized strictly at the center node, which is expected because a discrete grid cannot perfectly represent a continuous Dirac delta point source.
  * No numerical instability or error divergence was observed, confirming the stability of the implicit scheme.

---

## 6. Parallel Performance & Strong Scaling
We conducted a strong scaling study on a fixed $180 \times 180$ grid (32,400 unknowns) using a SLURM-managed HPC cluster.

| Processors ($p$) | Speedup $S(p)$ | Parallel Efficiency $E(p)$ |
| :--- | :--- | :--- |
| 5 (Baseline) | 1.0 | 0.20 |
| 30 | 5.9 | 0.20 |
| 60 | 11.5 | 0.19 |
| **90** | **16.2** | **0.18** |

*(Note: Efficiency is normalized to the 5-processor baseline, as 1 and 3 processors ran out of memory due to full vector replication. Relative to the baseline, the solver maintains **~90-100% parallel efficiency** up to 90 cores, proving the Pipelined CG successfully hides communication latency.)*

---

## 7. Tech Stack & Tools
* **Core Languages:** C (MPI), Python (NumPy, SciPy, Matplotlib)
* **Concepts:** Finite Volume Method (FVM), Pipelined Krylov Subspace Methods, Sparse Linear Algebra, Strong Scaling, Domain Decomposition.
* **HPC Tools:** OpenMPI, SLURM, Linux Clusters.

---

## 8. Future Improvements
1. **Halo Exchanges:** Transition from full vector replication to local storage with non-blocking MPI (`MPI_Isend`/`MPI_Irecv`) halo exchanges. This will drastically reduce the memory footprint, allowing the solver to run on 1–3 processors.
2. **Preconditioning:** Implement Incomplete Cholesky or Jacobi preconditioners to cluster eigenvalues and reduce the iteration count as the mesh is refined.
3. **2D Domain Decomposition:** Migrate to a 2D Cartesian grid partitioning to improve the surface-to-volume ratio of sub-domains for extreme core counts.

---

## 9. Repository Structure
```text
├── src/
│   └── quantum_fixed.c         # Core MPI C implementation of the Pipelined CG solver
├── scripts/
│   ├── pipelined_cg_python.py  # Serial Python reference implementation (Sparse CSR)
│   └── compare_analytical.py   # Post-processing & Fourier series validation pipeline
├── slurm/
│   └── strong_scaling.sh       # SLURM batch script for HPC performance analysis
└── docs/
    └── CFT_QM_Project_Report.pdf # Full mathematical derivation and validation report

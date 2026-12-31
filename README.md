# FLO: Federated Learning Optimizer

A population-based metaheuristic that integrates **federated learning (FL)**
principles into the design of collaborative search mechanisms for global
optimization.

FLO organizes candidate solutions into multiple **clients**, each maintaining a
subpopulation that evolves locally through adaptive search strategies. A central
**server** coordinates the exchange and aggregation of information between
clients, enabling locally discovered solutions to contribute to global search
guidance.

Implemented in **MATLAB**. Evaluated on the **IEEE CEC 2017** and **IEEE CEC 2022**
benchmark suites and on six engineering design problems.

---

## Author

| | |
|---|---|
| **Name** | Bahaa El-din Helmy |
| **Affiliation** | Faculty of Computers and Artificial Intelligence, Beni-Suef University, Beni-Suef, Egypt |
| **Email** | bahaa_helmy@fcis.bsu.edu.eg |
| **ORCID** | [0000-0002-1254-0456](https://orcid.org/0000-0002-1254-0456) |

---

## Key mechanisms

FLO combines three complementary mechanisms:

| Mechanism | Role |
|---|---|
| **Dynamic client partitioning** | Organizes the population into clients whose count adapts to stagnation (`K(t)` from Eq. 5–8 of the paper). |
| **FedProx-inspired proximal regularization** | Penalizes local updates that deviate from the global best (`Φ(v) = f(v) + (μ/2)‖v − g‖²`). |
| **Elite migration + diversity management** | Every 30 iterations, elites are archived and 12% of the population migrates toward the archive. |
| **Server aggregation** | Weighted convex blend toward `global_best`, with a coefficient `α(t)` that grows over iterations. |
| **Adaptive schedule** | Participation rate and local epochs increase under stagnation and relax otherwise (every 50 iterations). |

---

## Repository layout


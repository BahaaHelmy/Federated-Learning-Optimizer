# FLO: Federated Learning Optimizer

> **A federated-learning-inspired metaheuristic for global optimization**

[![MATLAB](https://img.shields.io/badge/MATLAB-R2019b%2B-orange.svg)](https://www.mathworks.com/products/matlab.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1254--0456-green.svg)](https://orcid.org/0000-0002-1254-0456)

---

## 📖 Overview

**FLO (Federated Learning Optimizer)** is a population-based metaheuristic that adapts core principles of **Federated Learning (FL)** — client sampling, local epochs, the FedProx proximal term, and heterogeneous-client aggregation — into a collaborative search framework for global optimization.

FLO formulates optimization as a distributed search architecture:

- A **central server** coordinates global information exchange and aggregation.
- Multiple **dynamically partitioned clients** each maintain an independent subpopulation that evolves locally through adaptive search strategies.
- The algorithm alternates between **local training phases** and **server aggregation phases**, mirroring the FL round structure.

The proposed framework incorporates three complementary mechanisms:

| Mechanism | Purpose |
|---|---|
| **Dynamic client partitioning** | Reorganizes the population in response to stagnation to enhance search adaptability. |
| **FedProx-inspired proximal regularization** | Balances local exploration and global guidance by controlling deviations from the global best. |
| **Elite migration + diversity management** | Facilitates knowledge exchange across clients and mitigates premature convergence. |

---

## 👤 Author

| | |
|---|---|
| **Name** | Bahaa El-din Helmy |
| **Affiliation** | Faculty of Computers and Artificial Intelligence, Beni-Suef University, Beni-Suef, Egypt |
| **Email** | bahaa_helmy@fcis.bsu.edu.eg |
| **ORCID** | [0000-0002-1254-0456](https://orcid.org/0000-0002-1254-0456) |

---

## ✨ Key Features

- ✅ **Clean, self-contained MATLAB implementation** — no toolboxes required
- ✅ **Federated-learning-inspired architecture** — server/client organization
- ✅ **Adaptive parameter schedule** — participation rate and local epochs respond to stagnation
- ✅ **FedProx proximal regularization** — controls drift from the global best
- ✅ **Elite migration + diversity injection** — mitigates premature convergence
- ✅ **Reproducible** — all runs seeded via `rng(params.seed)`
- ✅ **CEC2017 and CEC2022 ready** — official benchmark wrappers supported
- ✅ **Full history tracking** — convergence, trajectories, fitness, positions, diversity

---

## 📂 Repository Structure

```
Federated-Learning-Optimizer-FLO-/
├── src/
│   ├── FLO.m                       # The optimizer
│   ├── cec17_func.m                # CEC2017 wrapper
│   └── cec22_test_func.m           # CEC2022 wrapper
├── examples/
│   ├── main_FLO_simple.m           # 4 classic benchmarks
│   └── main_FLO_CEC2022_show.m     # CEC2022 F1..F12, shows figures
├── benchmarks/
│   ├── cec2017/                    # Official CEC2017 suite
│   └── cec2022/                    # Official CEC2022 suite
├── results/                        # Output folder
├── LICENSE
├── CITATION.cff
└── README.md
```

---

## ⚙️ Requirements

| Requirement | Version | Notes |
|---|---|---|
| **MATLAB** | R2019b or newer | Uses `exportgraphics` |
| **CEC2017 suite** | Official release | Only for CEC2017 experiments |
| **CEC2022 suite** | Official release | Only for CEC2022 experiments |
| **Toolboxes** | None | `FLO.m` is self-contained |

---

## 🚀 Quick Start

### 1️⃣ Clone and add to path

```matlab
git clone https://github.com/BahaaHelmy/Federated-Learning-Optimizer-FLO-.git
cd Federated-Learning-Optimizer-FLO-
addpath(genpath('src'));
addpath(genpath('examples'));
```

### 2️⃣ Run the simple test (4 classic benchmarks)

```matlab
main_FLO_simple
```

Runs FLO on **Sphere**, **Schwefel 2.22**, **Infinity norm**, and **Rosenbrock**, prints a summary table, and shows convergence + diversity figures.

### 3️⃣ Run the CEC2022 driver

```matlab
main_FLO_CEC2022_show
```

Runs FLO on CEC2022 functions and displays one convergence figure per function.

### 4️⃣ Call `FLO` directly

```matlab
% =====================================================
% Author : Bahaa El-din Helmy
% Affil. : Faculty of Computers and Artificial Intelligence,
%          Beni-Suef University, Beni-Suef, Egypt
% Email  : bahaa_helmy@fcis.bsu.edu.eg
% ORCID  : 0000-0002-1254-0456
% =====================================================

clear; clc; close all;

% ---------- Configuration ----------
SearchAgents_no = 30;
fobj            = @cec22_test_func;
lb              = -100;
ub              =  100;
dim             = 20;
Max_iteration   = 1000;

% FLO hyperparameters (passed as `params`)
params = struct( ...
    'participation_rate', 0.60, ...
    'local_epochs',       3,    ...
    'mu_prox',            0.01, ...
    'seed',               1,    ...
    'verbose',            false);

colorFLO = [0.9373, 0.3098, 0.3098];

% ---------- Loop over CEC2022 functions ----------
for func_num = [1]

    % Function label mapping
    if func_num > 1
        tlt = strcat('F', num2str(func_num-1));
    else
        tlt = strcat('F', num2str(func_num));
    end

    fprintf('Processing %s...\n', tlt);

    lb_v = ones(1, dim) .* lb;
    ub_v = ones(1, dim) .* ub;

    % ---------- Run FLO ----------
    tic;
    [Best_score, Best_position, Conv_Fit] = ...
        FLO(SearchAgents_no, Max_iteration, lb_v, ub_v, dim, fobj, func_num, params);
    t_elapsed = toc;

    fprintf('  FLO | %s | Best = %.8e | Time = %.2f s\n', ...
            tlt, Best_score, t_elapsed);

    Conv_Fit = Conv_Fit(:);

    % ---------- Figure ----------
    figure('Color', 'w', 'Position', [100 100 1000 600]);
    hold on;

    semilogy(Conv_Fit, ...
        '-', ...
        'Color',           colorFLO, ...
        'LineWidth',       3, ...
        'MarkerSize',      8, ...
        'MarkerFaceColor', colorFLO, ...
        'MarkerIndices',   1:50:length(Conv_Fit));

    grid on;
    box on;

    xlabel('Iterations', ...
        'FontSize', 18, ...
        'FontWeight', 'bold');

    ylabel('Best Fitness Value', ...
        'FontSize', 18, ...
        'FontWeight', 'bold');

    tit = sprintf('CEC22 - %s', tlt);
    title(tit, ...
        'FontSize', 20, ...
        'FontWeight', 'bold');

    set(gca, ...
        'FontSize', 16, ...
        'FontWeight', 'bold', ...
        'LineWidth', 1.5);

    lgd = legend({'FLO'}, ...
        'Orientation', 'horizontal', ...
        'NumColumns', 9, ...
        'FontSize', 14, ...
        'FontWeight', 'bold', ...
        'Location', 'southoutside');

    ax = gca;
    ax.Position = [0.08 0.20 0.88 0.72];

    hold off;

end

fprintf('\nDone.');
```

---

## 📚 API Reference

### Function signature

```matlab
[best_fitness, best_solution, convergence_curve, Trajectories, ...
 fitness_history, position_history, Div] = ...
    FLO(PopSize, maxiter, lb, ub, dim, objf, funindex, params)
```

### Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `PopSize` | scalar | `200` | Population size `N` |
| `maxiter` | scalar | `1000` | Iteration budget `T` |
| `lb`, `ub` | `1 × dim` | `-100`, `+100` | Search bounds |
| `dim` | scalar | `10` | Problem dimension `D` |
| `objf` | function handle | `@cec2022_f1` | Objective; **expects a column vector** |
| `funindex` | scalar | `1` | CEC function index passed to `objf` |
| `params` | struct | — | Hyperparameters (see below) |

### `params` fields

| Field | Default | Range | Meaning |
|---|---|---|---|
| `participation_rate` | `0.60` | `0.50 – 0.95` | Fraction of virtual clients sampled per round |
| `local_epochs` | `3` | `2 – 6` | Local refinement passes per client |
| `mu_prox` | `0.01` | `0 – 1` | FedProx proximal coefficient `μ` |
| `seed` | `1` | any integer | Random seed for reproducibility |
| `verbose` | `false` | `true/false` | Print per-iteration progress |

### Outputs

| Name | Size | Description |
|---|---|---|
| `best_fitness` | scalar | Best objective value `F*` |
| `best_solution` | `1 × dim` | Best position `x*` |
| `convergence_curve` | `1 × maxiter` | Best fitness per iteration |
| `Trajectories` | `PopSize × maxiter` | First coordinate of each individual |
| `fitness_history` | `PopSize × maxiter` | **Negated** fitness (DE_new convention) |
| `position_history` | `PopSize × dim × maxiter` | Full population history |
| `Div` | `1 × maxiter` | Mean-absolute-deviation diversity |

---

## 🔬 Algorithm Overview

### FL → FLO mapping

| FL concept | FLO adaptation |
|---|---|
| Client | Subpopulation partition |
| Server | Central coordinator |
| Local training | Local refinement epochs |
| Global model | `global_best` solution |
| FedProx term | `Φ(v) = f(v) + (μ/2)‖v − g‖²` |
| Client weight | `w_c = max(δ, f̄_c − min f_c)` |
| Aggregation | `(1 − α·w̃_c)·x + α·w̃_c·g` |

### Main loop

1. **Dynamic client partitioning** — `K(t)` adapts with stagnation
2. **Client sampling** — active subset of clients per round
3. **Local training** — Lévy-flight exploration / DE exploitation + FedProx penalty
4. **Server aggregation** — weighted convex blend toward `global_best`
5. **Elite migration** — every 30 iterations
6. **Dynamic parameter adaptation** — every 50 iterations
7. **History storage** — convergence, trajectories, diversity

---

## 🧪 Experimental Setup

| Setting | Value |
|---|---|
| Population size | `N = 30` |
| Maximum iterations | `T = 1000` |
| Independent runs | `20` |
| CEC2017 dimension | `30` |
| CEC2022 dimension | `20` |
| Engineering problems | `D = 2, 3, 4, 7` |
| FLO participation rate | `0.60` (adaptive 0.50–0.95) |
| FLO local epochs | `3` (adaptive 2–6) |
| FLO proximal coefficient | `μ = 0.01` |

### Competing algorithms

| Family | Algorithms |
|---|---|
| Swarm intelligence | MFO, WOA, TSA, GSO |
| Physics-inspired | SCA, RSA |
| Recent / hybrid | STOA, RUN |

---

## 📊 Example Results

| Function | Best fitness | Time (s) |
|---|---|---|
| Sphere (`dim=20`) | ~1e-12 | ~2 |
| Schwefel 2.22 (`dim=20`) | ~1e-6 | ~2 |
| Rosenbrock (`dim=20`) | ~1e-2 | ~2 |

### Reported benchmarks (from the paper)

- **CEC2017 (29 functions, 20 runs):** FLO achieves the best Friedman mean rank (**1.87**), followed by STOA (3.09), MFO (3.52), SCA (4.54), WOA (4.74), TSA (5.84), GSO (6.41), RSA (7.08), RUN (7.91).
- **Wilcoxon signed-rank tests** confirm the significance of FLO's advantage over each competitor across the benchmark suite.
- **CEC2022** and **six engineering design problems** further demonstrate FLO's practical applicability.

---

## 🔁 Reproducibility

- All runs are seeded via `rng(params.seed)`.
- For multi-run experiments, vary `params.seed` per run (`seed_base + run − 1`).
- Report the seed(s) in the manuscript.
- Results are reproducible on the same MATLAB version; minor numerical differences may occur across MATLAB releases due to changes in the random number generator.

---

## 📝 Citation

If you use FLO in your work, please cite:

```bibtex
@article{helmy2026flo,
  author    = {Helmy, Bahaa El-din and Oliva, Diego and P\'erez-Cisneros, Marco and Sosa-G\'omez, Guillermo and Shipriaa, Noha},
  title     = {Federated Learning Optimizer: A Federated Learning-Inspired Metaheuristic for Global Optimization},
  journal   = {Algorithms},
  year      = {2026},
  publisher = {MDPI},
  note      = {Code available at https://github.com/BahaaHelmy/Federated-Learning-Optimizer-FLO-}
}
```

A `CITATION.cff` file is included for GitHub's "Cite this repository" button.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- **IEEE CEC 2017** and **IEEE CEC 2022** benchmark suites (official releases).
- The **DE_new output convention** used for `fitness_history`, `position_history`, `Trajectories`, and `Div`.
- The research community whose open benchmarking practices make work like this possible.

---

## 📬 Contact

For questions, suggestions, or collaborations:

**Bahaa El-din Helmy**  
📧 bahaa_helmy@fcis.bsu.edu.eg  
🏛️ Faculty of Computers and Artificial Intelligence, Beni-Suef University  
🆔 [ORCID 0000-0002-1254-0456](https://orcid.org/0000-0002-1254-0456)

---

<p align="center">
  <strong>⭐ If you find FLO useful, please consider starring the repository! ⭐</strong>
</p>

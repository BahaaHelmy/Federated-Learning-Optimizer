<img width="667" height="303" alt="image" src="https://github.com/user-attachments/assets/f436d5ca-5245-4a73-992b-a4999c8833e0" /># FLO: Federated Learning Optimizer

> **A federated-learning-inspired metaheuristic for global optimization**

[![MATLAB](https://img.shields.io/badge/MATLAB-R2019b%2B-orange.svg)](https://www.mathworks.com/products/matlab.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1254--0456-green.svg)](https://orcid.org/0000-0002-1254-0456)

---

## 📖 Overview

**FLO (Federated Learning Optimizer)** is a population-based metaheuristic that adapts core principles of **Federated Learning (FL)** - client sampling, local epochs, the FedProx proximal term, and heterogeneous-client aggregation - into a collaborative search framework for global optimization.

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

- ✅ **Clean, self-contained MATLAB implementation** - no toolboxes required
- ✅ **Federated-learning-inspired architecture** - server/client organization
- ✅ **Adaptive parameter schedule** - participation rate and local epochs respond to stagnation
- ✅ **FedProx proximal regularization** - controls drift from the global best
- ✅ **Elite migration + diversity injection** - mitigates premature convergence
- ✅ **Reproducible** - all runs seeded via `rng(params.seed)`
- ✅ **CEC2017 and CEC2022 ready** - official benchmark wrappers supported
- ✅ **Full history tracking** - convergence, trajectories, fitness, positions, diversity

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

### 2️⃣ Call `FLO` directly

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
![FLO-CVG-CEC22-F1](src/FLO-CVG-CEC22-F1.png)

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

## 📄 License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) for details.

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

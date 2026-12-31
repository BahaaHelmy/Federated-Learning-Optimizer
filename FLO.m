% =====================================================
% FLO: Federated Learning Inspired Optimizer
% Strong FL concepts: Client Sampling, Local Epochs, FedProx, Heterogeneous Clients
%
% Author : Bahaa El-din Helmy
% Affil. : Faculty of Computers and Artificial Intelligence, Beni-Suef University, Beni-Suef, Egypt
% Email  : bahaa_helmy@fcis.bsu.edu.eg
% ORCID  : 0000-0002-1254-0456
%
% Usage:
%   [best_fitness, best_solution, convergence_curve, Trajectories, ...
%    fitness_history, position_history, Div] = ...
%       FedPopOpt_dynamic(PopSize, maxiter, lb, ub, dim, objf, funindex, params)
%
% Inputs:
%   PopSize  - population size (default 200)
%   maxiter  - maximum iterations (default 1000)
%   lb, ub   - lower/upper bounds, 1 x dim (default -100, +100)
%   dim      - problem dimension (default 10)
%   objf     - objective function handle, expects a COLUMN vector (default @cec2022_f1)
%   funindex - CEC function index passed to objf (default 1)
%   params   - struct with fields:
%                participation_rate (default 0.6)
%                local_epochs       (default 3)
%                mu_prox            (default 0.01)  % FedProx proximal coeff
%                seed               (default 1)
%                verbose            (default true)
%
% Outputs:
%   best_fitness       - best objective value found
%   best_solution      - best position vector (1 x dim)
%   convergence_curve  - 1 x maxiter, best fitness per iteration
%   Trajectories       - PopSize x maxiter, first coordinate of each individual
%   fitness_history    - PopSize x maxiter, NEGATED fitness (DE_new convention)
%   position_history   - PopSize x dim x maxiter, full population history
%   Div                - 1 x maxiter, mean-absolute-deviation diversity
%
% =====================================================

function [best_fitness, best_solution, convergence_curve, Trajectories, fitness_history, position_history, Div] = FLO(PopSize, maxiter, lb, ub, dim, objf, funindex,params)

    if nargin < 7, funindex = 1; end
    if nargin < 6, objf = @cec2022_f1; end
    if nargin < 5, dim = 10; end
    if nargin < 4, ub = 100 * ones(1,dim); end
    if nargin < 3, lb = -100 * ones(1,dim); end
    if nargin < 2, maxiter = 1000; end
    if nargin < 1, PopSize = 200; end

    % FL-inspired parameters
    num_clients_base = max(6, round(PopSize / 18));
    min_clients = 4;
    max_clients = min(25, round(PopSize / 7));
    
 
    
    participation_rate = params.participation_rate;
    local_epochs = params.local_epochs;
    mu_prox = params.mu_prox;

    % Proximal coefficient (FedProx)

    % Initialize population
    pop = repmat(lb, PopSize, 1) + rand(PopSize, dim) .* repmat(ub - lb, PopSize, 1);
    fitness = zeros(PopSize, 1);
    
    for i = 1:PopSize
        fitness(i) = feval(objf, pop(i,:)', funindex);
    end

    [best_fitness, best_idx] = min(fitness);
    global_best = pop(best_idx, :);
    global_archive = pop(1:min(20, ceil(PopSize*0.12)), :);

    convergence_curve = zeros(1, maxiter);
    convergence_curve(1) = best_fitness;
    prev_best = best_fitness;
    stagnation = 0;
    
    % Initialize history arrays (matching DE_new format)
    fitness_history = zeros(PopSize, maxiter);
    position_history = zeros(PopSize, dim, maxiter);
    Trajectories = zeros(PopSize, maxiter);
    Div = zeros(1, maxiter);
    
    % Store initial state
    fitness_history(:,1) = -fitness;  % Negative as in DE_new
    position_history(:,:,1) = pop;
    Trajectories(:,1) = pop(:,1);  % Track first dimension trajectory

    for t = 1:maxiter
        % Dynamic FL parameters
        if mod(t, 50) == 0 || t == 1
            imp = (prev_best - best_fitness) / (abs(prev_best) + 1e-12);
            prev_best = best_fitness;
            
            if imp < 8e-6
                stagnation = stagnation + 1;
                participation_rate = min(0.95, participation_rate + 0.08);
                local_epochs = min(6, local_epochs + 1);
            else
                stagnation = max(0, stagnation - 1);
                participation_rate = max(0.5, participation_rate - 0.05);
                local_epochs = max(2, local_epochs - 1);
            end
        end
        
        num_clients = max(min_clients, min(max_clients, num_clients_base + round(stagnation/2)));
        client_size = floor(PopSize / num_clients);
        
        % Sample active clients
        active_clients = randperm(num_clients, max(min_clients, round(num_clients * participation_rate)));
        
        % ===================== Local Training Phase =====================
        client_weights = zeros(num_clients, 1);
        
        for c = active_clients
            start_idx = (c-1)*client_size + 1;
            end_idx = min(c*client_size, PopSize);
            cp = pop(start_idx:end_idx, :);
            cf = fitness(start_idx:end_idx);
            
            client_expl_rate = 0.4 * (1 - t/maxiter) * (1 + 0.3*randn());
            client_expl_rate = max(0.1, min(0.6, client_expl_rate));
            
            for epoch = 1:local_epochs
                for i = 1:size(cp,1)
                    if rand() < client_expl_rate
                        levy = 0.015 * randn(1,dim) ./ (abs(randn(1,dim)).^1.5 + 1e-8);
                        trial = cp(i,:) + levy .* (ub - lb) * (1 - t/maxiter);
                    else
                        F = 0.6 + 0.4*rand();
                        mutant = cp(i,:) + F * (global_best - cp(i,:)) + ...
                                 0.4*F * (cp(randi(size(cp,1)),:) - cp(randi(size(cp,1)),:));
                        trial = mutant;
                    end
                    
                    prox_penalty = mu_prox * sum((trial - global_best).^2);
                    trial = max(lb, min(ub, trial));
                    trial_fit = feval(objf, trial', funindex) + prox_penalty;
                    
                    if trial_fit - prox_penalty < cf(i)
                        cp(i,:) = trial;
                        cf(i) = trial_fit - prox_penalty;
                        
                        if cf(i) < best_fitness
                            best_fitness = cf(i);
                            global_best = cp(i,:);
                        end
                    end
                end
            end
            
            pop(start_idx:end_idx, :) = cp;
            fitness(start_idx:end_idx) = cf;
            client_weights(c) = max(1e-8, mean(fitness(start_idx:end_idx)) - min(fitness(start_idx:end_idx)));
        end

        % ===================== Server Aggregation Phase =====================
        total_weight = sum(client_weights(active_clients));
        if total_weight > 0
            weights = client_weights(active_clients) / total_weight;
        else
            weights = ones(length(active_clients),1) / length(active_clients);
        end
        
        global_weight = 0.25 + 0.6 * (t/maxiter)^1.1;
        
        idx = 1;
        new_pop = pop;
        for c = 1:num_clients
            start_idx = (c-1)*client_size + 1;
            end_idx = min(c*client_size, PopSize);
            w = 0;
            if ismember(c, active_clients)
                w = weights(find(active_clients==c));
            end
            
            for i = start_idx:end_idx
                if rand() < global_weight
                    new_pop(i,:) = (1 - global_weight*w) * pop(i,:) + global_weight*w * global_best;
                end
            end
        end
        pop = new_pop;

        % Elite migration + diversity injection
        if mod(t, 30) == 0
            [~, sorted_idx] = sort(fitness);
            archive_size = min(20, ceil(PopSize*0.1));
            global_archive = [global_archive; pop(sorted_idx(1:archive_size), :)];
            [~, uidx] = unique(round(global_archive*1e5),'rows','stable');
            global_archive = global_archive(uidx(1:min(end,20)),:);
            
            for i = 1:PopSize
                if rand() < 0.12
                    pop(i,:) = 0.6*pop(i,:) + 0.4*global_archive(randi(size(global_archive,1)),:);
                end
            end
        end

        % Re-evaluate
        for i = 1:PopSize
            fitness(i) = feval(objf, pop(i,:)', funindex);
        end
        
        [curr_best, best_idx] = min(fitness);
        if curr_best < best_fitness
            best_fitness = curr_best;
            global_best = pop(best_idx,:);
        end
        
        convergence_curve(t) = best_fitness;
        
        % ===================== STORE HISTORY (matching DE_new format) =====================
        fitness_history(:,t) = -fitness;  % Negative as in DE_new
        
        % Store position history
        position_history(:,:,t) = pop;
        
        % Store trajectory (first dimension of each individual)
        Trajectories(:,t) = pop(:,1);
        
        % Calculate population diversity (matching DE_new method)
        % Normalize particle position values
        pTemp = pop;
        pTemp2 = pop;
        for j = 1:dim
            for i = 1:PopSize
                pTemp2(i,j) = pTemp(i,j) + abs(min(pTemp(:,j)));
            end
            if max(pTemp2(:,j)) > 0
                pTemp2(:,j) = pTemp2(:,j) / max(pTemp2(:,j));
            else
                pTemp2(:,j) = 0;
            end
        end
        
        % Population diversity as a whole
        temp_div = [];
        for j = 1:dim
            temp_div(j) = mean(abs(pTemp2(:,j) - mean(pTemp2(:,j))));
        end
        Div(t) = sum(temp_div) / PopSize;

        if mod(t, 70) == 0 || t == maxiter
            fprintf('Iter %4d | Fun %2d | Clients %2d | PartRate %.2f | LocalEp %d | Best: %.8e\n', ...
                t, funindex, num_clients, participation_rate, local_epochs, best_fitness);
        end
    end

    best_solution = global_best;
end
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
Max_iteration   = 10000;

% FLO hyperparameters (passed as `params`)
params = struct( ...
    'participation_rate', 0.60, ...
    'local_epochs',       3,    ...
    'mu_prox',            0.01, ...
    'seed',               1,    ...
    'verbose',            false);

% FLO colour (same as 'FLO' entry in the original script)
colorFLO = [0.9373, 0.3098, 0.3098];   % #ef4f4f

% ---------- Loop over CEC2017 functions ----------
for func_num = [1]

    % Function label mapping (same as original)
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

    % Ensure Conv_Fit is a column vector
    Conv_Fit = Conv_Fit(:);

    % ---------- Figure (same format as original) ----------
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

    tit = sprintf('CEC17 - %s', tlt);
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

    % No exportgraphics / no close — figure stays open on screen
end

fprintf('\nDone.');
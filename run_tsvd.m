% run_tsvd.m
% 2D X-ray tomography: naive inversion vs Truncated SVD (TSVD), with the
% truncation index k chosen by the L-curve (Menger curvature) and compared
% against Morozov's discrepancy principle and the oracle (minimum true error).
%
% HOW TO RUN: Open MATLAB in the repository root (containing pics/ and the
% XR01/XR02 scripts) and type: run_tsvd
% If data/RadonMatrix.mat or data/sinograms.mat are missing, this script
% builds them automatically. The first run computes and caches the SVD in
% cache/svdA.mat (takes a few minutes); subsequent runs take ~15 seconds.
%
% Requirements: MATLAB + Image Processing Toolbox.
% Base code & data adapted from: Siltanen & Mueller, RICAM 2022 tomography
% codes (https://github.com/ssiltane/RICAM2022tomography).

clear; close all; clc;

%% ------------------------------------------------------------ Auto-build data
% Ensure a fresh clone runs in one command without shifting the experiment RNG.
rebuilt = false;
if ~isfolder('data'), mkdir('data'); end
if ~isfile(fullfile('data','RadonMatrix.mat'))
    disp('data/RadonMatrix.mat not found. Running XR01_matrix_comp...');
    XR01_matrix_comp;
    rebuilt = true;
end
if ~isfile(fullfile('data','sinograms.mat'))
    disp('data/sinograms.mat not found. Running XR02_data_comp...');
    XR02_data_comp;
    rebuilt = true;
end
if rebuilt
    clear; close all;
end

%% ------------------------------------------------------------ Settings
noise_levels  = [0.001 0.01 0.05];    % relative Gaussian noise ||e|| / ||b_clean||
demo_level    = 2;                    % index for single-level figures (2 -> 1% noise)
use_inv_crime = false;                % false: rotated-phantom modeling mismatch (m)
curv_step     = 10;                   % sliding window h for Menger curvature
svd_tol       = 1e-10;                % numerical rank threshold: s_i > svd_tol * s_1
run_backslash = true;                 % compute naive least-squares baseline x = A\b

figdir   = fullfile(pwd,'figures');
cachedir = fullfile(pwd,'cache');
if ~isfolder(figdir),   mkdir(figdir);   end
if ~isfolder(cachedir), mkdir(cachedir); end

%% ------------------------------------------------------------ Load data
load(fullfile('data','RadonMatrix.mat'),'A','N');            % A: 3700 x 16384 sparse, N = 128
load(fullfile('data','sinograms.mat'),'m_IC','m','groundtruth');
x_true = groundtruth(:);
if use_inv_crime
    b_clean = m_IC(:);                % inverse-crime data: b_clean = A * x_true
else
    b_clean = m(:);                   % modeling-mismatch data: rotated phantom via radon()
end
rel_mismatch = norm(m(:) - m_IC(:)) / norm(m_IC(:));
fprintf('Relative modeling mismatch ||m - m_IC|| / ||m_IC||: %.4f (%.2f%%)\n', ...
    rel_mismatch, 100*rel_mismatch);

%% ------------------------------------------------------------ SVD of A (cached)
svd_file = fullfile(cachedir,'svdA.mat');
if isfile(svd_file)
    load(svd_file,'U','s','V');
else
    disp('Computing economy SVD of A (cached to cache/svdA.mat for future runs)...');
    [U,S,V] = svd(full(A),'econ');
    s = diag(S); clear S;
    save(svd_file,'U','s','V','-v7.3');
end

r  = sum(s > svd_tol*s(1));           % numerical rank of A
Ur = U(:,1:r);  sr = s(1:r);  Vr = V(:,1:r);
vg = Vr'*x_true;                      % projection of x_true onto right singular vectors
fprintf('Numerical rank of A: %d of %d measurements (%d unknowns)\n', ...
    r, size(A,1), size(A,2));

%% ------------------------------------------------------------ Experiments
% Fixed seed placed immediately before noise draws for exact reproducibility
% regardless of whether data/sinograms.mat was freshly generated or cached.
rng(1);

nq = numel(noise_levels);
k_or     = zeros(nq,1);  err_or   = zeros(nq,1);   % oracle (minimum true relative error)
k_L      = zeros(nq,1);  err_L    = zeros(nq,1);   % L-curve corner (Menger curvature)
k_d      = zeros(nq,1);  err_d    = zeros(nq,1);   % Morozov discrepancy principle
err_full = zeros(nq,1);                            % untruncated TSVD (k = r)
err_base = nan(nq,1);                              % naive backslash baseline (x = A\b)
errs   = cell(nq,1);  resids = cell(nq,1);  xnorms = cell(nq,1);
betas  = cell(nq,1);  coefs  = cell(nq,1);
x_naive_demo = [];

for q = 1:nq
    % Add Gaussian noise with exact relative L2 norm ||e|| / ||b_clean|| = noise_levels(q)
    e = randn(size(b_clean));
    e = noise_levels(q) * norm(b_clean) * e / norm(e);
    b = b_clean + e;
    delta = norm(e);                  % discrepancy threshold = Gaussian noise norm

    % Vectorized TSVD quantities for all k = 1..r simultaneously
    beta  = Ur'*b;                    % u_i^T b
    coef  = beta ./ sr;               % (u_i^T b) / sigma_i
    xnorm = sqrt(cumsum(coef.^2));    % ||x_k||_2
    resid = sqrt(max(norm(b)^2 - cumsum(beta.^2), realmin));   % ||A x_k - b||_2
    err   = sqrt(max(xnorm.^2 - 2*cumsum(coef.*vg) + norm(x_true)^2, 0)) / norm(x_true);

    % Parameter-choice rules
    [err_or(q), k_or(q)] = min(err);
    k_L(q) = lcurve_corner(resid, xnorm, curv_step);
    kk = find(resid <= delta, 1);
    if isempty(kk), kk = r; end
    k_d(q) = kk;

    err_L(q)    = err(k_L(q));
    err_d(q)    = err(k_d(q));
    err_full(q) = err(r);

    % Naive least-squares baseline x = A\b at each noise level
    if run_backslash
        try
            warning('off','all');
            x_bs = A\b;
            warning('on','all');
            err_base(q) = norm(x_bs - x_true) / norm(x_true);
            if q == demo_level, x_naive_demo = x_bs; end
        catch
            warning('on','all');
            fprintf('A\\b failed at %.1f%% noise.\n', 100*noise_levels(q));
        end
    end

    errs{q} = err;  resids{q} = resid;  xnorms{q} = xnorm;
    betas{q} = beta;  coefs{q} = coef;
end

%% ------------------------------------------------------------ Results table
T = table(100*noise_levels(:), err_base, err_full, k_or, err_or, k_L, err_L, k_d, err_d, ...
    'VariableNames', {'noise_percent','err_base','err_no_truncation', ...
                      'k_oracle','err_oracle','k_Lcurve','err_Lcurve', ...
                      'k_discrepancy','err_discrepancy'});
disp(T);
writetable(T,'results_table.csv');

if isempty(x_naive_demo)
    x_naive_demo = Vr * coefs{demo_level};
    err_naive_demo = err_full(demo_level);
    naive_tag = 'Untruncated TSVD';
else
    err_naive_demo = err_base(demo_level);
    naive_tag = 'Naive A\b';
end

recon_q = @(q, k) reshape(Vr(:,1:k) * coefs{q}(1:k), N, N);
recon   = @(k) recon_q(demo_level, k);
lab     = sprintf('%.3g%% noise', 100*noise_levels(demo_level));

%% ------------------------------------------------------------ Figures
% Fig 1: Singular values and Discrete Picard plot (demo noise level)
figure(1); clf; set(gcf,'Color','w','Position',[100 100 680 460]);
semilogy(1:r, sr, 'r', 'LineWidth', 2); hold on;
semilogy(1:r, abs(betas{demo_level}), '.', 'Color', [0 0.45 0.74], 'MarkerSize', 6);
grid on;
xlabel('index i'); ylabel('magnitude'); xlim([1 r]);
legend('singular values \sigma_i', '|u_i^T b|', 'Location', 'northeast');
title(['Singular values of A and data coefficients (', lab, ')']);
set(gca,'FontSize',12);
save_fig(gcf, fullfile(figdir,'fig1_singular_values.png'));

% Fig 2: Row 1 = 1% noise baseline; Row 2 = 5% noise rule comparison
high_level = nq;   % index 3 -> 5% noise
figure(2); clf; set(gcf,'Color','w','Position',[100 100 980 620]);
subplot(2,3,1); imshow(groundtruth, [0 1]);
title('Ground truth', 'Interpreter', 'none');
subplot(2,3,2); imshow(reshape(x_naive_demo, N, N), []);
title(sprintf('%s (1%%), err %.2e', naive_tag, err_naive_demo), 'Interpreter', 'none');
subplot(2,3,3); imshow(recon_q(demo_level, k_or(demo_level)), [0 1]);
title(sprintf('TSVD k=%d (1%% oracle), err %.3f', k_or(demo_level), err_or(demo_level)), 'Interpreter', 'none');
subplot(2,3,4); imshow(recon_q(high_level, k_L(high_level)), [0 1]);
title(sprintf('TSVD k=%d (5%% L-curve), err %.3f', k_L(high_level), err_L(high_level)), 'Interpreter', 'none');
subplot(2,3,5); imshow(recon_q(high_level, k_d(high_level)), [0 1]);
title(sprintf('TSVD k=%d (5%% discrepancy), err %.3f', k_d(high_level), err_d(high_level)), 'Interpreter', 'none');
subplot(2,3,6); imshow(recon_q(high_level, k_or(high_level)), [0 1]);
title(sprintf('TSVD k=%d (5%% oracle), err %.3f', k_or(high_level), err_or(high_level)), 'Interpreter', 'none');
save_fig(gcf, fullfile(figdir,'fig2_naive_vs_tsvd.png'));

% Fig 3: L-curves across all three noise levels with rule markers
figure(3); clf; set(gcf,'Color','w','Position',[80 120 1150 380]);
for q = 1:nq
    subplot(1,nq,q);
    loglog(resids{q}, xnorms{q}, 'b-', 'LineWidth', 1.5); hold on; grid on;
    loglog(resids{q}(k_L(q)),  xnorms{q}(k_L(q)),  'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
    loglog(resids{q}(k_or(q)), xnorms{q}(k_or(q)), 'gs', 'MarkerSize', 8, 'MarkerFaceColor', 'g');
    loglog(resids{q}(k_d(q)),  xnorms{q}(k_d(q)),  'm^', 'MarkerSize', 8, 'MarkerFaceColor', 'm');
    xlabel('residual norm ||A x_k - b||_2');
    ylabel('solution norm ||x_k||_2');
    title(sprintf('%.3g%% noise', 100*noise_levels(q)));
    if q == 1
        legend('L-curve', 'L-curve corner', 'oracle k', 'discrepancy', 'Location', 'northeast');
    end
    set(gca,'FontSize',11);
end
save_fig(gcf, fullfile(figdir,'fig3_lcurves.png'));

% Fig 4: Relative reconstruction error vs. k (linear x-axis) with all 3 rules
figure(4); clf; set(gcf,'Color','w','Position',[140 120 740 480]);
cols = [0 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.4940 0.1840 0.5560];
h_line = gobjects(1,nq);
for q = 1:nq
    h_line(q) = semilogy(1:r, errs{q}, 'Color', cols(q,:), 'LineWidth', 1.6); hold on;
end
for q = 1:nq
    plot(k_L(q),  err_L(q),  'o', 'Color', cols(q,:), 'MarkerFaceColor', cols(q,:), 'MarkerSize', 8);
    plot(k_or(q), err_or(q), 's', 'Color', cols(q,:), 'MarkerFaceColor', cols(q,:), 'MarkerSize', 8);
    plot(k_d(q),  err_d(q),  '^', 'Color', cols(q,:), 'MarkerFaceColor', cols(q,:), 'MarkerSize', 8);
end
% Legend proxy handles for marker shapes
h_mk(1) = plot(NaN, NaN, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 7);
h_mk(2) = plot(NaN, NaN, 'ks', 'MarkerFaceColor', 'k', 'MarkerSize', 7);
h_mk(3) = plot(NaN, NaN, 'k^', 'MarkerFaceColor', 'k', 'MarkerSize', 7);
grid on;
xlabel('truncation index k');
ylabel('relative error ||x_k - x_{true}||_2 / ||x_{true}||_2');
leg_noise = arrayfun(@(p) sprintf('%.3g%% noise', 100*p), noise_levels, 'UniformOutput', false);
legend([h_line, h_mk], [leg_noise, {'L-curve corner', 'oracle k', 'discrepancy'}], ...
    'Location', 'northwest', 'NumColumns', 2);
title('Reconstruction error versus truncation index k');
xlim([1 r]); ylim([0.15 1.5]);
set(gca,'FontSize',12);
save_fig(gcf, fullfile(figdir,'fig4_error_vs_k.png'));

% Fig 5: TSVD reconstructions across k at demo noise level (includes Discrepancy & L-curve)
figure(5); clf; set(gcf,'Color','w','Position',[160 120 960 620]);
ks   = [10, 100, 500, 1000, k_d(demo_level), k_L(demo_level)];
tags = {'', '', '', '', ' (D)', ' (L)'};
for j = 1:numel(ks)
    subplot(2,3,j); imshow(recon(ks(j)), [0 1]);
    title(sprintf('k=%d%s, err %.3f', ks(j), tags{j}, errs{demo_level}(ks(j))), 'Interpreter', 'none');
end
save_fig(gcf, fullfile(figdir,'fig5_tsvd_versus_k.png'));

disp('Done. Figures saved in figures/ and metrics saved in results_table.csv.');

%% ------------------------------------------------------------ Local functions
function kc = lcurve_corner(resid, xnorm, h)
% L-curve corner = index maximizing unsigned Menger curvature of the discrete
% curve p_k = (ln ||A x_k - b||_2, ln ||x_k||_2) using triples (k-h, k, k+h)
% over k in [1+h, r-h].
lr = log(resid(:));
lx = log(xnorm(:));
n  = numel(lr);
i  = ((1+h):(n-h))';
p0 = [lr(i-h), lx(i-h)];
p1 = [lr(i),   lx(i)];
p2 = [lr(i+h), lx(i+h)];
a  = sqrt(sum((p1-p0).^2, 2));
b  = sqrt(sum((p2-p1).^2, 2));
c  = sqrt(sum((p2-p0).^2, 2));
area2 = abs((p1(:,1)-p0(:,1)).*(p2(:,2)-p0(:,2)) - (p1(:,2)-p0(:,2)).*(p2(:,1)-p0(:,1)));
curv  = 2*area2 ./ (a.*b.*c + eps);
[~,j] = max(curv);
kc = i(j);
end

function save_fig(fig_handle, filepath)
% Force light theme and high-contrast black text for white-paper PDF export.
try theme(fig_handle, 'light'); catch, end
set(fig_handle, 'Color', 'w');
axs = findall(fig_handle, 'Type', 'axes');
for a = axs(:)'
    set(a, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
    set(a.Title, 'Color', 'k');
    set(a.XLabel, 'Color', 'k');
    set(a.YLabel, 'Color', 'k');
end
legs = findall(fig_handle, 'Type', 'legend');
for l = legs(:)'
    set(l, 'Color', 'w', 'TextColor', 'k', 'EdgeColor', 'k');
end
drawnow;
if exist('exportgraphics','file')
    exportgraphics(fig_handle, filepath, 'Resolution', 300, 'BackgroundColor', 'white');
else
    saveas(fig_handle, filepath);
end
end
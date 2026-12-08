% run_tsvd.m
% 2D X-ray tomography: naive inversion vs Truncated SVD (TSVD), with the
% truncation index k chosen by the L-curve and compared to two other rules.
%
% HOW TO RUN: put this file in the repo folder (the one that contains the
% folders data/ and pics/), open MATLAB in that folder, and type: run_tsvd
% It needs data/RadonMatrix.mat and data/sinograms.mat (both are in the repo).
% The first run computes an SVD (a few minutes) and caches it in cache/.
%
% Base code and data: Siltanen & Mueller, RICAM 2022 tomography codes
% (https://github.com/ssiltane/RICAM2022tomography).

% WHAT THIS SCRIPT DOES (in order)
%  1. Loads the X-ray matrix A and a test image (a Play-Doh phantom).
%  2. Simulates scanner data b = A*x_true + noise, at 3 noise levels.
%  3. Tries the "naive" inversion x = A\b (the noise explodes).
%  4. Computes the SVD of A and builds the TSVD solution x_k for every k.
%  5. Chooses k in 3 ways: L-curve corner, discrepancy principle, and the
%     "oracle" (the k with the smallest true error; needs the true image).
%  6. Saves a results table (results_table.csv) and 5 figures (figures/).
%
% NOTATION: A = X-ray matrix, b = measured data, x = image (as a column
% vector), A = U*S*V' is the SVD, s_i the singular values, and
% x_k = sum_{i=1..k} (u_i'*b / s_i) * v_i is the TSVD solution that keeps
% only the first k terms.

clear; close all; clc;
rng(1);                               % fixed seed -> same noise every run

%% ------------------------------------------------------------ Settings
% Change these to run other experiments. Everything else follows from them.
noise_levels  = [0.001 0.01 0.05];    % relative noise level ||e|| / ||b||
demo_level    = 2;                    % which level (index) is used for the image figures
use_inv_crime = true;                 % true: data = A*x (ideal); false: data with modelling error
curv_step     = 10;                   % step h used when estimating L-curve curvature
svd_tol       = 1e-10;                % singular values < svd_tol*s(1) are treated as zero
run_backslash = true;                 % compute the "naive" x = A\b explicitly

figdir   = fullfile(pwd,'figures');   % full paths, so saving works from any MATLAB setup
cachedir = fullfile(pwd,'cache');
if ~isfolder(figdir),   mkdir(figdir);   end
if ~isfolder(cachedir), mkdir(cachedir); end

%% ------------------------------------------------------------ Load data
load data/RadonMatrix A N              % A: 3700 x 16384 sparse X-ray matrix, N = 128
load data/sinograms m_IC m groundtruth % noise-free data and the true image
x_true = groundtruth(:);
if use_inv_crime
    b_clean = m_IC(:);                 % data generated with the same A we invert
else
    b_clean = m(:);                    % data from MATLAB radon() on a rotated image
end

%% ------------------------------------------------------------ SVD of A (cached)
% The SVD splits A into "building blocks" ordered from strong (large s_i)
% to weak (tiny s_i). The weak blocks are what amplify noise. Computing the
% SVD is slow, so the result is saved in cache/ and reused on later runs.
if isfile(fullfile(cachedir,'svdA.mat'))
    load(fullfile(cachedir,'svdA.mat'),'U','s','V');
else
    disp('Computing the SVD of A. This can take a few minutes...')
    [U,S,V] = svd(full(A),'econ');
    s = diag(S); clear S
    save(fullfile(cachedir,'svdA.mat'),'U','s','V','-v7.3');
end
% Numerical rank r = number of singular values that are not essentially zero.
% TSVD can only use k <= r terms, so k ranges over 1..r.
r  = sum(s > svd_tol*s(1));            % numerical rank of A
Ur = U(:,1:r);  sr = s(1:r);  Vr = V(:,1:r);
vg = Vr'*x_true;                       % true image in the V basis (used for the error curve)
disp(['Numerical rank of A: ', num2str(r), ' of ', num2str(size(A,2)), ' unknowns'])

%% ------------------------------------------------------------ Experiments
% For each noise level: add noise, build x_k for ALL k at once (using
% cumulative sums instead of a slow loop), then pick k three different ways.
% Quantities stored for every k:
%   resid(k) = ||A*x_k - b||   how well x_k fits the data  (L-curve x-axis)
%   xnorm(k) = ||x_k||         size of the solution        (L-curve y-axis)
%   err(k)   = ||x_k - x_true|| / ||x_true||   true relative error
nq = numel(noise_levels);
k_or = zeros(nq,1);  err_or = zeros(nq,1);   % oracle k (smallest true error)
k_L  = zeros(nq,1);  err_L  = zeros(nq,1);   % L-curve corner
k_d  = zeros(nq,1);  err_d  = zeros(nq,1);   % discrepancy principle
err_full = zeros(nq,1);                      % k = r, i.e. no truncation at all
errs = cell(nq,1); resids = cell(nq,1); xnorms = cell(nq,1);
betas = cell(nq,1); coefs = cell(nq,1);

for q = 1:nq
    % Add Gaussian noise with prescribed relative size
    e = randn(size(b_clean));
    e = noise_levels(q)*norm(b_clean)*e/norm(e);
    b = b_clean + e;
    delta = norm(e);                           % noise norm (known because we made the noise)

    % TSVD solution x_k = sum_{i<=k} (u_i'*b / s_i) v_i, for ALL k at once
    beta  = Ur'*b;                             % u_i' * b
    coef  = beta./sr;                          % u_i' * b / s_i
    xnorm = sqrt(cumsum(coef.^2));             % ||x_k||
    resid = sqrt(max(norm(b)^2 - cumsum(beta.^2), realmin));   % ||A x_k - b||
    err   = sqrt(max(xnorm.^2 - 2*cumsum(coef.*vg) + norm(x_true)^2, 0))/norm(x_true);

    % Three ways to pick k:
    %  (a) oracle: smallest true error. Needs the true image, so it is only
    %      a yardstick to judge the other two, not usable on real data.
    %  (b) L-curve: the "corner" of the plot of log(resid) against log(xnorm).
    %  (c) discrepancy principle: the first k whose residual is no bigger than
    %      the noise norm delta (stop fitting once we only fit noise).
    [err_or(q), k_or(q)] = min(err);                          % oracle (needs the true image)
    k_L(q) = lcurve_corner(resid, xnorm, curv_step);          % L-curve corner
    kk = find(resid <= delta, 1);                             % discrepancy principle
    if isempty(kk), kk = r; end
    k_d(q) = kk;
    err_L(q) = err(k_L(q));  err_d(q) = err(k_d(q));  err_full(q) = err(r);

    errs{q} = err; resids{q} = resid; xnorms{q} = xnorm; betas{q} = beta; coefs{q} = coef;
    if q == demo_level, b_demo = b; end
end

%% ------------------------------------------------------------ Results table
T = table(100*noise_levels(:), k_or, err_or, k_L, err_L, k_d, err_d, err_full, ...
    'VariableNames', {'noise_percent','k_oracle','err_oracle','k_Lcurve','err_Lcurve', ...
                      'k_discrepancy','err_discrepancy','err_no_truncation'});
disp(T)
writetable(T,'results_table.csv');

%% ------------------------------------------------------------ Naive inversion x = A\b
x_naive = [];
if run_backslash
    try
        warning('off','all');
        x_naive = A\b_demo;                    % least-squares solution from MATLAB backslash
        warning('on','all');
    catch
        warning('on','all');
        disp('A\b failed; showing the untruncated TSVD (k = rank) instead.')
    end
end
if isempty(x_naive)
    x_naive = Vr*coefs{demo_level};
end
err_naive = norm(x_naive - x_true)/norm(x_true);
disp(['Naive A\b, relative error at ', num2str(100*noise_levels(demo_level)), '% noise: ', num2str(err_naive)])

recon = @(k) reshape(Vr(:,1:k)*coefs{demo_level}(1:k), N, N);   % TSVD image for the demo noise level
lab   = [num2str(100*noise_levels(demo_level)), '% noise'];

%% ------------------------------------------------------------ Figures
% Every figure is shown on screen and also saved as a PNG in figures/.
% Fig 1: singular values and Picard plot.
% Red = strength of each building block (singular values). Blue dots = the
% data coefficients |u_i'*b|, which level off at the noise level. Where the red
% line falls below the dots, dividing by s_i blows the noise up.
figure(1); clf
semilogy(sr,'r','LineWidth',2); hold on
semilogy(abs(betas{demo_level}),'.','Color',[0 0.45 0.74],'MarkerSize',6)
xlabel('index i'); ylabel('magnitude'); xlim([1 r])
legend('singular values \sigma_i','|u_i^T b|','Location','northeast')
title(['Singular values of A and data coefficients (', lab, ')'])
set(gca,'FontSize',12); saveas(gcf,fullfile(figdir,'fig1_singular_values.png'))

% Fig 2: ground truth, naive inversion, TSVD (L-curve k), TSVD (oracle k).
% Shows that the naive solution is static while TSVD recovers the image.
figure(2); clf
subplot(2,2,1); imshow(groundtruth,[0 1]); title('Ground truth','Interpreter','none')
subplot(2,2,2); imshow(reshape(x_naive,N,N),[]);
title(sprintf('Naive A\\b, error %.2g', err_naive),'Interpreter','none')
subplot(2,2,3); imshow(recon(k_L(demo_level)),[0 1]);
title(sprintf('TSVD k=%d (L-curve), err %.3f', k_L(demo_level), err_L(demo_level)),'Interpreter','none')
subplot(2,2,4); imshow(recon(k_or(demo_level)),[0 1]);
title(sprintf('TSVD k=%d (best), err %.3f', k_or(demo_level), err_or(demo_level)),'Interpreter','none')
saveas(gcf,fullfile(figdir,'fig2_naive_vs_tsvd.png'))

% Fig 3: L-curves for every noise level, with the three choices of k marked.
% If the red dot (L-curve) is close to the green square (best k), the L-curve works.
figure(3); clf
for q = 1:nq
    subplot(1,nq,q)
    loglog(resids{q},xnorms{q},'b-','LineWidth',1.5); hold on
    loglog(resids{q}(k_L(q)), xnorms{q}(k_L(q)), 'ro','MarkerSize',9,'MarkerFaceColor','r')
    loglog(resids{q}(k_or(q)),xnorms{q}(k_or(q)),'gs','MarkerSize',9,'MarkerFaceColor','g')
    loglog(resids{q}(k_d(q)), xnorms{q}(k_d(q)), 'm^','MarkerSize',9,'MarkerFaceColor','m')
    xlabel('residual norm ||A x_k - b||'); ylabel('solution norm ||x_k||')
    title([num2str(100*noise_levels(q)), '% noise'])
    if q == 1, legend('L-curve','L-curve corner','best k','discrepancy','Location','northeast'); end
    set(gca,'FontSize',11)
end
saveas(gcf,fullfile(figdir,'fig3_lcurves.png'))

% Fig 4: true relative error as a function of k.
% The lowest point of each curve is the best k; the error shoots up when k is
% close to the rank, because tiny singular values let the noise back in.
figure(4); clf
cols = lines(nq);
for q = 1:nq
    loglog(1:r, errs{q}, 'Color', cols(q,:), 'LineWidth', 1.5); hold on
end
for q = 1:nq
    plot(k_L(q), err_L(q), 'o', 'Color', cols(q,:), 'MarkerFaceColor', cols(q,:), 'MarkerSize', 8)
end
xlabel('truncation index k'); ylabel('relative error ||x_k - x_{true}|| / ||x_{true}||')
leg = arrayfun(@(p) [num2str(100*p), '% noise'], noise_levels, 'UniformOutput', false);
legend([leg, {'dots = L-curve choice'}], 'Location', 'northwest')
title('Reconstruction error versus k'); set(gca,'FontSize',12)
xlim([1 r]); ylim([0.15 1.5])   % zoom in; the error shoots up (off the plot) when k is close to the rank
saveas(gcf,fullfile(figdir,'fig4_error_vs_k.png'))

% Fig 5: what the image looks like for different k (demo noise level).
% Small k gives a blurry image; large k gives sharper detail but more noise.
figure(5); clf
ks = [10 100 500 1000 2000 k_L(demo_level)];
for j = 1:numel(ks)
    subplot(2,3,j); imshow(recon(ks(j)),[0 1])
    tag = ''; if j == numel(ks), tag = ' (L)'; end
    title(sprintf('k=%d%s, err %.3f', ks(j), tag, errs{demo_level}(ks(j))),'Interpreter','none')
end
saveas(gcf,fullfile(figdir,'fig5_tsvd_versus_k.png'))

disp('Done. Figures are in figures/, the table is results_table.csv')

%% ------------------------------------------------------------ Local function
function kc = lcurve_corner(resid, xnorm, h)
% L-curve corner = point of maximum curvature of the curve
% (log ||A x_k - b||, log ||x_k||). The curvature at index k is the Menger
% curvature of the three points k-h, k, k+h.
lr = log(resid(:));  lx = log(xnorm(:));
n  = numel(lr);
i  = ((1+h):(n-h))';
p0 = [lr(i-h) lx(i-h)];
p1 = [lr(i)   lx(i)];
p2 = [lr(i+h) lx(i+h)];
a  = sqrt(sum((p1-p0).^2,2));
b  = sqrt(sum((p2-p1).^2,2));
c  = sqrt(sum((p2-p0).^2,2));
area2 = abs((p1(:,1)-p0(:,1)).*(p2(:,2)-p0(:,2)) - (p1(:,2)-p0(:,2)).*(p2(:,1)-p0(:,1)));
curv  = 2*area2./(a.*b.*c + eps);
[~,j] = max(curv);
kc = i(j);
end

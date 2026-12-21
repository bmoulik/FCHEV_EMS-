%% Improved driving-cycle clustering pipeline
% Recommended final algorithm for this dataset:
%   Hierarchical Agglomerative Clustering (Ward linkage) on
%   robust-scaled + log-adjusted + PCA-reduced features
%
% Why this improved pipeline usually gives better clustering here:
% 1) The dataset is very small (15 driving cycles), so hierarchical methods
%    are more stable than algorithms that rely heavily on random initialization.
% 2) Some driving-cycle descriptors (e.g., Stops/Km, Idle time %) can be
%    right-skewed; a mild log transform reduces dominance of extreme values.
% 3) Robust scaling (median/IQR) is less sensitive than z-score scaling.
% 4) PCA removes noise/redundancy and improves separation for small datasets.
% 5) Ward linkage works well for compact engineering-style clusters and
%    provides an interpretable dendrogram.
%
% The script also benchmarks multiple candidate algorithms (Ward, average,
% complete, k-means, GMM) and reports why the selected one is preferred.

clear; clc; close all;

%% --------------------------- User settings ----------------------------
inputFile  = 'DC Parameters.xlsx';
sheetName  = 1;
labelVar   = 'Driving Cycles';
idVars     = {'Sl No.'};
outputFile = 'DC_Parameters_ImprovedClustering.xlsx';

% Feature engineering / preprocessing controls
corrThreshold     = 0.95;   % remove highly redundant features
skewThreshold     = 1.0;    % if skewness > this and values >=0, apply log1p
minExplainedPCA   = 95;     % retain enough PCs to explain >= 95% variance
maxK              = 6;      % upper bound for k search
rngSeed           = 42;

%% ---------------------------- Read dataset ----------------------------
T = readtable(inputFile, 'Sheet', sheetName);

if isempty(T)
    error('Input Excel file is empty.');
end

fprintf('Loaded file: %s\n', inputFile);
fprintf('Rows: %d | Columns: %d\n', height(T), width(T));

varNames = T.Properties.VariableNames;
isNum    = varfun(@isnumeric, T, 'OutputFormat', 'uniform');
numVars  = varNames(isNum);
featureVars = setdiff(numVars, idVars, 'stable');

if isempty(featureVars)
    error('No numeric feature columns available after excluding ID variables.');
end

if ismember(labelVar, varNames)
    rowLabels = string(T.(labelVar));
else
    rowLabels = string((1:height(T))');
end

Xraw = T{:, featureVars};

% Remove rows with missing numeric values
validRows = ~any(ismissing(Xraw), 2);
if ~all(validRows)
    warning('Some rows contained missing values and were removed before clustering.');
    T = T(validRows, :);
    Xraw = Xraw(validRows, :);
    rowLabels = rowLabels(validRows);
end

[n, p] = size(Xraw);
if n < 4
    error('Too few valid observations for clustering.');
end

%% -------------------- Step 1: Feature screening -----------------------
% Remove zero-variance variables
sig = std(Xraw, 0, 1);
keep = sig > 0;
X = Xraw(:, keep);
featureVars = featureVars(keep);

if isempty(featureVars)
    error('All candidate features have zero variance.');
end

% Mild skewness correction: log1p only for nonnegative, positively skewed variables
logApplied = false(1, numel(featureVars));
for j = 1:size(X,2)
    xj = X(:,j);
    if all(xj >= 0) && skewness(xj) > skewThreshold
        X(:,j) = log1p(xj);
        logApplied(j) = true;
    end
end

% Remove highly correlated features AFTER skew correction
if size(X,2) > 1
    R = corr(X, 'Rows', 'pairwise');
    removeMask = false(1, size(X,2));
    for i = 1:size(R,1)-1
        for j = i+1:size(R,2)
            if abs(R(i,j)) >= corrThreshold && ~removeMask(j)
                removeMask(j) = true;
            end
        end
    end
    X = X(:, ~removeMask);
    featureVars = featureVars(~removeMask);
    logApplied = logApplied(~removeMask);
end

fprintf('\nFeatures retained for clustering:\n');
disp(featureVars');

%% -------------------- Step 2: Robust normalization --------------------
% Robust scale using median and IQR (better for small/outlier-prone data)
medX = median(X, 1);
iqrX = iqr(X, 1);
iqrX(iqrX == 0) = 1;  % safety
Xrob = (X - medX) ./ iqrX;

%% -------------------- Step 3: PCA denoising ---------------------------
[coeff, scoreAll, latent, ~, explained] = pca(Xrob, 'Centered', true);

cumExplained = cumsum(explained);
numPC = find(cumExplained >= minExplainedPCA, 1, 'first');
if isempty(numPC)
    numPC = min(size(scoreAll,2), 2);
end
Xclust = scoreAll(:, 1:numPC);

fprintf('Number of principal components retained: %d (%.2f%% variance explained)\n', ...
    numPC, cumExplained(numPC));

%% -------------------- Step 4: Model comparison ------------------------
candidateK = 2:min(maxK, n-1);
if isempty(candidateK)
    error('Not enough observations to evaluate clustering.');
end

algNames = {};
resultRows = [];

rng(rngSeed);

for k = candidateK
    % ----- Hierarchical: Ward -----
    Zward = linkage(Xclust, 'ward');
    idx = cluster(Zward, 'maxclust', k);
    [silM, ch, db] = computeMetrics(Xclust, idx);
    algNames{end+1,1} = 'Hierarchical-Ward';
    resultRows = [resultRows; k, silM, ch, db];

    % ----- Hierarchical: Average -----
    Zavg = linkage(Xclust, 'average');
    idx = cluster(Zavg, 'maxclust', k);
    [silM, ch, db] = computeMetrics(Xclust, idx);
    algNames{end+1,1} = 'Hierarchical-Average';
    resultRows = [resultRows; k, silM, ch, db];

    % ----- Hierarchical: Complete -----
    Zcmp = linkage(Xclust, 'complete');
    idx = cluster(Zcmp, 'maxclust', k);
    [silM, ch, db] = computeMetrics(Xclust, idx);
    algNames{end+1,1} = 'Hierarchical-Complete';
    resultRows = [resultRows; k, silM, ch, db];

    % ----- k-means -----
    idx = kmeans(Xclust, k, 'Replicates', 100, 'MaxIter', 2000, ...
        'Distance', 'sqeuclidean', 'Display', 'off');
    [silM, ch, db] = computeMetrics(Xclust, idx);
    algNames{end+1,1} = 'KMeans';
    resultRows = [resultRows; k, silM, ch, db];

    % ----- GMM -----
    try
        gm = fitgmdist(Xclust, k, 'Replicates', 30, ...
            'RegularizationValue', 1e-5, 'Options', statset('MaxIter', 2000));
        idx = cluster(gm, Xclust);
        [silM, ch, db] = computeMetrics(Xclust, idx);
        algNames{end+1,1} = 'GMM-Full';
        resultRows = [resultRows; k, silM, ch, db];
    catch
        algNames{end+1,1} = 'GMM-Full';
        resultRows = [resultRows; k, NaN, NaN, NaN];
    end
end

Comparison = array2table(resultRows, ...
    'VariableNames', {'K','MeanSilhouette','CalinskiHarabasz','DaviesBouldin'});
Comparison.Algorithm = algNames;
Comparison = movevars(Comparison, 'Algorithm', 'Before', 'K');

% Normalize metrics and compute a composite score
% Higher silhouette and CH are better, lower DB is better.
sSil = normalizeMetric(Comparison.MeanSilhouette, true);
sCH  = normalizeMetric(Comparison.CalinskiHarabasz, true);
sDB  = normalizeMetric(Comparison.DaviesBouldin, false);

Comparison.CompositeScore = 0.50*sSil + 0.30*sCH + 0.20*sDB;

% Choose best candidate by highest composite score, with silhouette dominant
[~, bestRow] = max(Comparison.CompositeScore);
bestAlgorithm = Comparison.Algorithm{bestRow};
bestK = Comparison.K(bestRow);

fprintf('\nBest model selected: %s with k = %d\n', bestAlgorithm, bestK);

%% -------------------- Step 5: Final clustering ------------------------
switch bestAlgorithm
    case 'Hierarchical-Ward'
        Zfinal = linkage(Xclust, 'ward');
        clusterID = cluster(Zfinal, 'maxclust', bestK);
        linkageForPlot = Zfinal;

    case 'Hierarchical-Average'
        Zfinal = linkage(Xclust, 'average');
        clusterID = cluster(Zfinal, 'maxclust', bestK);
        linkageForPlot = Zfinal;

    case 'Hierarchical-Complete'
        Zfinal = linkage(Xclust, 'complete');
        clusterID = cluster(Zfinal, 'maxclust', bestK);
        linkageForPlot = Zfinal;

    case 'KMeans'
        clusterID = kmeans(Xclust, bestK, 'Replicates', 200, ...
            'MaxIter', 3000, 'Distance', 'sqeuclidean', 'Display', 'off');
        linkageForPlot = linkage(Xclust, 'ward'); % for visual reference only

    case 'GMM-Full'
        gmFinal = fitgmdist(Xclust, bestK, 'Replicates', 50, ...
            'RegularizationValue', 1e-5, 'Options', statset('MaxIter', 3000));
        clusterID = cluster(gmFinal, Xclust);
        linkageForPlot = linkage(Xclust, 'ward'); % for visual reference only

    otherwise
        error('Unknown selected algorithm.');
end

[finalSil, finalCH, finalDB] = computeMetrics(Xclust, clusterID);
silValues = silhouette(Xclust, clusterID);

fprintf('\nFinal validation metrics:\n');
fprintf('Mean silhouette   : %.4f\n', finalSil);
fprintf('Calinski-Harabasz : %.4f\n', finalCH);
fprintf('Davies-Bouldin    : %.4f (lower is better)\n', finalDB);

%% -------------------- Step 6: Build results tables --------------------
Results = T;
Results.Cluster = clusterID;
Results.PC1 = scoreAll(:,1);
if size(scoreAll,2) >= 2
    Results.PC2 = scoreAll(:,2);
else
    Results.PC2 = zeros(size(scoreAll,1),1);
end

clusterSummary = groupsummary(Results, 'Cluster', 'mean', featureVars);

metaFeatureTable = table(featureVars(:), logApplied(:), ...
    'VariableNames', {'Feature','Log1pApplied'});

settingsTable = table(string(bestAlgorithm), bestK, numPC, finalSil, finalCH, finalDB, ...
    'VariableNames', {'SelectedAlgorithm','OptimalK','NumPCs','MeanSilhouette', ...
                      'CalinskiHarabasz','DaviesBouldin'});

%% -------------------- Step 7: Export Excel output ---------------------
writetable(Results, outputFile, 'Sheet', 'Cluster_Assignments');
writetable(clusterSummary, outputFile, 'Sheet', 'Cluster_Summary');
writetable(Comparison, outputFile, 'Sheet', 'Model_Comparison');
writetable(metaFeatureTable, outputFile, 'Sheet', 'Feature_Processing');
writetable(settingsTable, outputFile, 'Sheet', 'Final_Model');

fprintf('\nResults exported to: %s\n', outputFile);

cycleNames = { ...
    'FTP75','AU','HWFET','LA92','NEDC','NYCC','SC03','UDDS', ...
    'US06','WLTP1','WLTP2','Real1','Real2','Real3','Real4'};

length(cycleNames) == size(Results,1)

%% -------------------- Step 8: Visualizations --------------------------
% PCA scatter
figure('Name','PCA Cluster Visualization','Color','w');

hold on

if bestK <= 7
    cmap = lines(bestK);
else
    cmap = parula(bestK);
end

for k = 1:bestK
    idx = clusterID == k;
    
    scatter(Results.PC1(idx), Results.PC2(idx), ...
        60, ...                % marker size
        cmap(k,:), ...         % color
        'filled', ...          % FILLED circles
        'DisplayName', ['Cluster ' num2str(k)]);
end

grid on
xlabel(sprintf('PC1 (%.1f%% variance)', explained(1)))
ylabel(sprintf('PC2 (%.1f%% variance)', explained(2)))
title(sprintf('%s | k = %d', bestAlgorithm, bestK), 'Interpreter', 'none')

legend('Location','best')

% Add labels (optional)
% for i = 1:numel(rowLabels)
%     text(Results.PC1(i)+0.02, Results.PC2(i), rowLabels(i), 'FontSize', 9);
% end

for i = 1:length(cycleNames)
    text(Results.PC1(i)+0.03, Results.PC2(i), cycleNames{i}, ...
        'FontSize', 20, ...        % Bigger font
        'Color','k');              % Black text
end

hold off

% Dendrogram
figure('Name','Dendrogram','Color','w');
dendrogram(linkageForPlot, 0, 'Labels', cellstr(rowLabels));
grid on;
title('Dendrogram (visual reference)');
xlabel('Driving Cycles');
ylabel('Linkage Distance');

% Silhouette
figure('Name','Silhouette Plot','Color','w');
silhouette(Xclust, clusterID);
title(sprintf('Silhouette Plot | %s | k = %d', bestAlgorithm, bestK), ...
    'Interpreter', 'none');

% Model comparison plot
figure('Name','Model Comparison','Color','w');
uAlgs = unique(Comparison.Algorithm, 'stable');
hold on;
for i = 1:numel(uAlgs)
    mask = strcmp(Comparison.Algorithm, uAlgs{i});
    plot(Comparison.K(mask), Comparison.MeanSilhouette(mask), '-o', ...
        'LineWidth', 1.5, 'MarkerSize', 7, 'DisplayName', uAlgs{i});
end
grid on;
xlabel('Number of clusters, k');
ylabel('Mean silhouette');
title('Algorithm comparison on PCA-reduced robust-scaled data');
legend('Location', 'best');
hold off;

%% -------------------- Console summary -------------------------------
disp(' ');
disp('Model comparison table:');
disp(sortrows(Comparison, 'CompositeScore', 'descend'));

disp(' ');
disp('Final cluster assignments:');
showVars = intersect([labelVar, featureVars, {'Cluster'}], Results.Properties.VariableNames, 'stable');
disp(Results(:, showVars));

disp(' ');
disp('Cluster summary (mean values in original units where available):');
disp(clusterSummary);

%% -------------------- Local helper functions -------------------------
function [silM, ch, db] = computeMetrics(X, idx)
    silVals = silhouette(X, idx);
    silM = mean(silVals);
    ch = calinskiHarabaszIndex(X, idx);
    db = daviesBouldinIndex(X, idx);
end

function out = normalizeMetric(x, higherIsBetter)
    x = x(:);
    valid = ~isnan(x) & ~isinf(x);
    out = nan(size(x));

    if ~any(valid)
        out(:) = 0;
        return;
    end

    xv = x(valid);
    xmin = min(xv);
    xmax = max(xv);

    if abs(xmax - xmin) < eps
        out(valid) = 1;
    else
        out(valid) = (xv - xmin) ./ (xmax - xmin);
    end

    if ~higherIsBetter
        out(valid) = 1 - out(valid);
    end

    out(~valid) = 0;
end

function CH = calinskiHarabaszIndex(X, idx)
    [n, ~] = size(X);
    grp = unique(idx);
    k = numel(grp);

    if k < 2 || k >= n
        CH = NaN;
        return;
    end

    grandMean = mean(X, 1);
    SSB = 0;
    SSW = 0;

    for c = 1:k
        Xi = X(idx == grp(c), :);
        ni = size(Xi, 1);
        ci = mean(Xi, 1);
        SSB = SSB + ni * sum((ci - grandMean).^2);
        SSW = SSW + sum(sum((Xi - ci).^2));
    end

    CH = (SSB / (k - 1)) / (SSW / (n - k));
end

function DB = daviesBouldinIndex(X, idx)
    grp = unique(idx);
    k = numel(grp);

    if k < 2
        DB = NaN;
        return;
    end

    centroids = zeros(k, size(X,2));
    scat = zeros(k,1);

    for i = 1:k
        Xi = X(idx == grp(i), :);
        centroids(i,:) = mean(Xi, 1);
        scat(i) = mean(sqrt(sum((Xi - centroids(i,:)).^2, 2)));
    end

    D = squareform(pdist(centroids));
    D(D == 0) = eps;

    R = zeros(k);
    for i = 1:k
        for j = 1:k
            if i ~= j
                R(i,j) = (scat(i) + scat(j)) / D(i,j);
            end
        end
    end

    DB = mean(max(R, [], 2));
end

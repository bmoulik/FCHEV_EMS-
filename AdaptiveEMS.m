%% cluster_adaptive_EMS_3clusters_with_Pdem.m
clear; close all; clc;
cd(fileparts(mfilename('fullpath')));

%% ================= USER SETTINGS =================
clusterExcelFile = 'DC_Parameters_ImprovedClustering.xlsx';
clusterSheet     = 'Cluster_Assignments';

labelVar   = 'Driving Cycles';
clusterVar = 'Cluster';

maxClustersToPlot = 3;

%% ================= VEHICLE PARAMETERS =================
m = 1400;
Cr = 0.012;
rho = 1.225;
CdA = 0.65;
g = 9.81;

E_batt_kWh = 6;
E_batt_Wh  = E_batt_kWh * 1000;

SOC0   = 0.6;
SOCmin = 0.2;
SOCmax = 0.9;

P_batt_max  = 60e3;
eta_batt_ch  = 0.95;
eta_batt_dis = 0.95;

Pfc_max    = 15e3;
Pfc_opt    = 10e3;
eta_fc_max = 0.55;
k_eta      = 1e-9;

P_aux     = 500;
regen_eta = 0.6;
LHV_H2    = 120e6;

%% ================= READ CLUSTER EXCEL =================
clusterTable = readtable(clusterExcelFile, ...
    'Sheet', clusterSheet, ...
    'VariableNamingRule','preserve');

cycleNames = string(clusterTable.(labelVar));
clusterIDs = clusterTable.(clusterVar);

disp('Loaded cluster assignments:');
disp(clusterTable(:, {labelVar, clusterVar}));

%% ================= RESULT STORAGE =================
summaryCycle     = {};
summaryCluster   = [];
summaryAvgPdem   = [];
summaryH2        = [];
summarySOCdev    = [];
summarywH2       = [];
summarywSOC      = [];
summarySOCtarget = [];

results = struct();

%% ================= MAIN EMS LOOP =================
for c = 1:numel(cycleNames)

    cycle_name = strtrim(cycleNames(c));
    cluster_id = clusterIDs(c);

    fprintf('\n=== Processing %s | Cluster %d ===\n', cycle_name, cluster_id);

    [w_H2, w_SOC, SOC_target, clusterDesc] = getClusterWeights(cluster_id);

    fprintf('Cluster type: %s\n', clusterDesc);
    fprintf('w_H2 = %.2e | w_SOC = %.2f | SOC_target = %.2f\n', ...
        w_H2, w_SOC, SOC_target);

    %% -------- Load drive cycle --------
    try
        [t, v] = load_drive_cycle(char(cycle_name));
    catch ME
        warning('Skipping %s: %s', cycle_name, ME.message);
        continue;
    end

    t = t(:);
    v = v(:);

    if length(t) ~= length(v)
        Nmin = min(length(t), length(v));
        t = t(1:Nmin);
        v = v(1:Nmin);
    end

    N = numel(t);
    if N < 3
        warning('Skipping %s: drive cycle too short.', cycle_name);
        continue;
    end

    if max(v) > 50
        v = v / 3.6;
    end

    dt_vec = diff(t);

    if any(dt_vec <= 0)
        warning('Skipping %s: time vector not strictly increasing.', cycle_name);
        continue;
    end

    dt_full = [dt_vec; dt_vec(end)];

    %% ================= VEHICLE LONGITUDINAL MODEL =================
    a = zeros(N,1);
    a(2:end) = diff(v) ./ dt_vec;

    F_inertia = m .* a;
    F_roll    = m * g * Cr .* ones(N,1);
    F_aero    = 0.5 * rho * CdA .* (v.^2);

    F_total = F_inertia + F_roll + F_aero;
    P_trac  = F_total .* v;

    P_trac_pos = max(0, P_trac);
    P_trac_neg = min(0, P_trac);

    P_regen = P_trac_neg * regen_eta;
    P_dem   = P_trac_pos + P_aux;

    avg_Pdem_kW = mean(P_dem) / 1000;

    eta_fc = @(P) max(0.05, eta_fc_max - k_eta*(P - Pfc_opt).^2);

    %% ================= OPTIMAL A/B EMS =================
    P_fc_opt   = zeros(N,1);
    P_batt_opt = zeros(N,1);
    SOC_opt    = zeros(N,1);
    SOC_opt(1) = SOC0;

    activeStrategy = zeros(N,1);

    for i = 1:N-1

        Pd       = P_dem(i);
        Pb_regen = P_regen(i);
        dt_i     = dt_full(i);

        %% ---------- Strategy A: fuel-saving ----------
        SOC_A = SOC_opt(i);
        SOC_lowA = 0.35;

        if SOC_A > SOC_target
            fc_share_A = 0.2;
        elseif SOC_A < SOC_lowA
            fc_share_A = 0.9;
        else
            soc_factor_A = (SOC_A - SOC_lowA) / (SOC_target - SOC_lowA);
            fc_share_A = 0.9 - 0.7 * soc_factor_A;
        end

        Pf_A      = min(Pfc_max, fc_share_A * Pd);
        Pb_trac_A = Pd - Pf_A;
        Pb_A      = Pb_trac_A + Pb_regen;
        Pb_A      = min(max(Pb_A, -P_batt_max), P_batt_max);

        if Pb_A >= 0
            dE_Wh_A = -Pb_A * dt_i / 3600 / eta_batt_dis;
        else
            dE_Wh_A = -Pb_A * dt_i / 3600 * eta_batt_ch;
        end

        E_now_A = SOC_A * E_batt_Wh + dE_Wh_A;
        SOC_next_A = min(max(E_now_A / E_batt_Wh, SOCmin), SOCmax);

        eff_A = eta_fc(Pf_A + eps);
        dH2_A = max(Pf_A,0) * dt_i / (eff_A * LHV_H2);

        J_A = w_H2 * dH2_A + w_SOC * (SOC_target - SOC_next_A)^2;

        %% ---------- Strategy B: charge-sustaining ----------
        SOC_B = SOC_opt(i);

        K_soc     = 2.0;
        fc_base_B = 0.6;

        fc_share_B = fc_base_B + K_soc * (SOC_target - SOC_B);
        fc_share_B = min(max(fc_share_B, 0), 1);

        Pf_B      = min(Pfc_max, fc_share_B * Pd);
        Pb_trac_B = Pd - Pf_B;
        Pb_B      = Pb_trac_B + Pb_regen;
        Pb_B      = min(max(Pb_B, -P_batt_max), P_batt_max);

        if Pb_B >= 0
            dE_Wh_B = -Pb_B * dt_i / 3600 / eta_batt_dis;
        else
            dE_Wh_B = -Pb_B * dt_i / 3600 * eta_batt_ch;
        end

        E_now_B = SOC_B * E_batt_Wh + dE_Wh_B;
        SOC_next_B = min(max(E_now_B / E_batt_Wh, SOCmin), SOCmax);

        eff_B = eta_fc(Pf_B + eps);
        dH2_B = max(Pf_B,0) * dt_i / (eff_B * LHV_H2);

        J_B = w_H2 * dH2_B + w_SOC * (SOC_target - SOC_next_B)^2;

        %% ---------- Select lower-cost candidate ----------
        if J_A <= J_B
            P_fc_opt(i)   = Pf_A;
            P_batt_opt(i) = Pb_A;
            SOC_opt(i+1)  = SOC_next_A;
            activeStrategy(i) = 1;
        else
            P_fc_opt(i)   = Pf_B;
            P_batt_opt(i) = Pb_B;
            SOC_opt(i+1)  = SOC_next_B;
            activeStrategy(i) = 2;
        end
    end

    P_fc_opt(end)   = P_fc_opt(end-1);
    P_batt_opt(end) = P_batt_opt(end-1);
    SOC_opt(end)    = SOC_opt(end-1);
    activeStrategy(end) = activeStrategy(end-1);

    %% ================= PERFORMANCE METRICS =================
    eff_vec_opt = eta_fc(P_fc_opt + eps);
    h2_rate_kg_s = P_fc_opt ./ (eff_vec_opt * LHV_H2);

    H2_total_g = trapz(t, h2_rate_kg_s) * 1000;
    H2_cum_g   = cumtrapz(t, h2_rate_kg_s) * 1000;

    SOC_dev_rms = sqrt(mean((SOC_opt - SOC_target).^2));

    %% ================= STORE RESULTS =================
    safeName = matlab.lang.makeValidName(cycle_name);

    results.(safeName).Cycle = cycle_name;
    results.(safeName).Cluster = cluster_id;
    results.(safeName).ClusterDescription = clusterDesc;
    results.(safeName).w_H2 = w_H2;
    results.(safeName).w_SOC = w_SOC;
    results.(safeName).SOC_target = SOC_target;
    results.(safeName).Avg_Pdem_kW = avg_Pdem_kW;
    results.(safeName).H2_total_g = H2_total_g;
    results.(safeName).SOC_dev_rms = SOC_dev_rms;
    results.(safeName).SOC_opt = SOC_opt;
    results.(safeName).P_fc_opt = P_fc_opt;
    results.(safeName).P_batt_opt = P_batt_opt;
    results.(safeName).activeStrategy = activeStrategy;
    results.(safeName).H2_cum_g = H2_cum_g;

    summaryCycle{end+1,1} = char(cycle_name);
    summaryCluster(end+1,1) = cluster_id;
    summaryAvgPdem(end+1,1) = avg_Pdem_kW;
    summaryH2(end+1,1) = H2_total_g;
    summarySOCdev(end+1,1) = SOC_dev_rms;
    summarywH2(end+1,1) = w_H2;
    summarywSOC(end+1,1) = w_SOC;
    summarySOCtarget(end+1,1) = SOC_target;

    fprintf('Avg Pdem = %.3f kW | H2 = %.3f g | SOC RMS deviation = %.5f\n', ...
        avg_Pdem_kW, H2_total_g, SOC_dev_rms);
end

%% ================= SUMMARY TABLE =================
SummaryTable = table(summaryCycle, summaryCluster, summaryAvgPdem, ...
    summaryH2, summarySOCdev, summarywH2, summarywSOC, summarySOCtarget, ...
    'VariableNames', {'Cycle','Cluster','Avg_Pdem_kW','H2_total_g', ...
                      'SOC_RMS_Deviation','w_H2','w_SOC','SOC_target'});

disp(' ');
disp('Cycle-wise optimized EMS summary:');
disp(SummaryTable);

writetable(SummaryTable, 'Cluster_Adaptive_EMS_3Cluster_Summary_With_Pdem.xlsx');

%% ================= CLUSTER-WISE AVERAGING =================
avgH2 = nan(maxClustersToPlot,1);
avgSOCdev = nan(maxClustersToPlot,1);
avgPdemCluster = nan(maxClustersToPlot,1);
clusterwH2 = nan(maxClustersToPlot,1);
clusterwSOC = nan(maxClustersToPlot,1);

for k = 1:maxClustersToPlot

    idx = SummaryTable.Cluster == k;

    if any(idx)
        avgH2(k) = mean(SummaryTable.H2_total_g(idx));
        avgSOCdev(k) = mean(SummaryTable.SOC_RMS_Deviation(idx));
        avgPdemCluster(k) = mean(SummaryTable.Avg_Pdem_kW(idx));
        clusterwH2(k) = mean(SummaryTable.w_H2(idx));
        clusterwSOC(k) = mean(SummaryTable.w_SOC(idx));
    else
        [clusterwH2(k), clusterwSOC(k), ~, ~] = getClusterWeights(k);
    end
end

H2_norm = avgH2 ./ max(avgH2, [], 'omitnan');
SOCdev_norm = avgSOCdev ./ max(avgSOCdev, [], 'omitnan');
Pdem_norm = avgPdemCluster ./ max(avgPdemCluster, [], 'omitnan');

wH2_norm = clusterwH2 ./ max(clusterwH2, [], 'omitnan');
wSOC_norm = clusterwSOC ./ max(clusterwSOC, [], 'omitnan');

%% ================= RADAR + BAR SUBPLOTS =================
figure('Name','3-Cluster Radar and Weight Bar Charts with Pdem', ...
       'NumberTitle','off','Position',[100 80 1250 900]);

tiledlayout(3, 2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

for k = 1:maxClustersToPlot

    %% ---------- Left: Radar chart ----------
    nexttile;

    theta = linspace(0, 2*pi, 4);

    if isnan(H2_norm(k)) || isnan(SOCdev_norm(k)) || isnan(Pdem_norm(k))
        radarVals = [0 0 0 0];
        polarplot(theta, radarVals, '-o', 'LineWidth', 1.5);
        title(sprintf('Cluster %d: No simulated cycle', k));
    else
        radarVals = [H2_norm(k), SOCdev_norm(k), Pdem_norm(k), H2_norm(k)];
        polarplot(theta, radarVals, '-o', 'LineWidth', 1.8);
        title(sprintf('Cluster %d: Radar | Avg P_{dem}=%.2f kW', ...
            k, avgPdemCluster(k)));
    end

    rlim([0 1]);
    thetaticks([0 120 240]);
    thetaticklabels({'H_2','SOC Dev.','Avg P_{dem}'});
    grid on;

    %% ---------- Right: Weight bar chart ----------
    nexttile;

    barData = [wH2_norm(k), wSOC_norm(k)];
    bar(categorical({'w_{H2}','w_{SOC}'}), barData);

    ylim([0 1.2]);
    grid on;
    ylabel('Normalized Weight');
    title(sprintf('Cluster %d: Objective Weights', k));

    text(1, barData(1)+0.05, sprintf('%.1e', clusterwH2(k)), ...
        'HorizontalAlignment','center','FontSize',8);

    text(2, barData(2)+0.05, sprintf('%.1f', clusterwSOC(k)), ...
        'HorizontalAlignment','center','FontSize',8);
end

sgtitle('3-Cluster Adaptive EMS: H_2, SOC Deviation, Avg Power Demand and Weight Selection', ...
    'FontSize', 14, 'FontWeight','bold');

fprintf('\nAll simulations completed successfully.\n');

%% =====================================================================
%% LOCAL FUNCTIONS
%% =====================================================================

% function [w_H2, w_SOC, SOC_target, desc] = getClusterWeights(cluster_id)
% 
%     switch cluster_id
% 
%         case 1
%             desc = 'Urban / stop-go';
%             w_H2 = 4e5;
%             w_SOC = 3;
%             SOC_target = 0.58;
% 
%         case 2
%             desc = 'Mixed / moderate';
%             w_H2 = 3e5;
%             w_SOC = 5;
%             SOC_target = 0.60;
% 
%         case 3
%             desc = 'Highway / aggressive';
%             w_H2 = 2e5;
%             w_SOC = 8;
%             SOC_target = 0.62;
% 
%         otherwise
%             desc = 'Default balanced';
%             w_H2 = 3e5;
%             w_SOC = 5;
%             SOC_target = 0.60;
%     end
% end

function [w_H2, w_SOC, SOC_target, desc] = getClusterWeights(cluster_id)

    switch cluster_id

        case 1
            % =================================================
            % Urban / stop-go / high regen
            % Prioritize fuel economy heavily
            % =================================================
            desc = 'Urban / stop-go';

            w_H2      = 8e5;
            w_SOC     = 1.5;
            SOC_target = 0.55;

        case 2
            % =================================================
            % Mixed / moderate
            % Balanced optimization
            % =================================================
            desc = 'Mixed / moderate';

            w_H2      = 4e5;
            w_SOC     = 4;
            SOC_target = 0.60;

        case 3
            % =================================================
            % Highway / aggressive / sustained load
            % Prioritize charge sustainment
            % =================================================
            desc = 'Highway / aggressive';

            w_H2      = 8e4;
            w_SOC     = 15;
            SOC_target = 0.68;

        otherwise

            desc = 'Default balanced';

            w_H2      = 4e5;
            w_SOC     = 4;
            SOC_target = 0.60;
    end
end

function [t, v] = load_drive_cycle(baseName)

    matname = [baseName '.mat'];
    csvname = [baseName '.csv'];

    if exist(matname,'file')
        S = load(matname);
        fn = fieldnames(S);

        for k = 1:numel(fn)
            if isa(S.(fn{k}), 'timeseries')
                ts = S.(fn{k});
                t = ts.Time;
                v = ts.Data;
                return;
            end
        end

        for k = 1:numel(fn)
            D = S.(fn{k});
            if isnumeric(D) && size(D,2) >= 2
                t = D(:,1);
                v = D(:,2);
                return;
            end
        end

        if isfield(S,'time') && isfield(S,'speed')
            t = S.time;
            v = S.speed;
            return;
        elseif isfield(S,'t') && isfield(S,'v')
            t = S.t;
            v = S.v;
            return;
        else
            error('Cannot detect time/speed format in %s', matname);
        end

    elseif exist(csvname,'file')
        D = readmatrix(csvname);

        if size(D,2) < 2
            error('CSV %s must have at least two columns.', csvname);
        end

        t = D(:,1);
        v = D(:,2);

    else
        error('No file %s or %s found.', matname, csvname);
    end
end
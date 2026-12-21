clear; close all; clc;
cd(fileparts(mfilename('fullpath')));   % ensure script folder is current folder

%% -------- User / vehicle / model parameters (tune as needed) ----------
cycles = {'AU','HWFET','UDDS'};   

% Vehicle & drivetrain
m = 1400;                % vehicle mass [kg]
Cr = 0.012;              % rolling resistance coeff (unitless)
rho = 1.225;             % air density [kg/m^3]
CdA = 0.65;              % combined drag coeff * frontal area [m^2]
g = 9.81;                % gravity [m/s^2]
eta_drivetrain = 0.9;    % drivetrain efficiency (account friction/losses)

% Battery (energy units in Wh)
E_batt_kWh = 6;                      % usable battery capacity [kWh]
E_batt_Wh  = E_batt_kWh * 1000;      % usable battery capacity [Wh]
SOC0   = 0.6;                        % initial SOC
SOCmin = 0.2; SOCmax = 0.9;          % SOC bounds (fraction)
P_batt_max  = 60e3;                  % battery max charge/discharge power [W]
eta_batt_ch  = 0.95;                 % battery charge efficiency
eta_batt_dis = 0.95;                 % battery discharge efficiency

% Fuel cell
Pfc_max    = 15e3;       % max FC power [W]
Pfc_opt    = 10e3;       % FC thresold power [W]
eta_fc_max = 0.55;       % peak FC efficiency (fraction)
k_eta      = 1e-9;       % quadratic coefficient for simple efficiency map

% Auxiliary & regen
P_aux     = 500;         % auxiliary power (W)
regen_eta = 0.6;         % regen fraction for braking energy recovered

% Hydrogen properties (for consumption calc)
LHV_H2 = 120e6;          % lower heating value of H2 [J/kg]

% Prepare results container
results = struct();

%% ---------------- Loop over cycles -----------------------------------
for c = 1:numel(cycles)
    cycle_name = cycles{c};
    fprintf('\n=== Processing cycle: %s ===\n', cycle_name);

    % Attempt to load cycle (robust loader function below)
    try
        [t, v] = load_drive_cycle(cycle_name);   % t in seconds, v in m/s
    catch ME
        fprintf('  Warning: could not load cycle "%s": %s\n', cycle_name, ME.message);
        continue;  % skip to next cycle
    end

    % Basic checks & ensure column vectors
    t = t(:); v = v(:);
    if length(t) ~= length(v)
        Nmin = min(length(t), length(v));
        fprintf('  Note: time and speed lengths differ (%d vs %d). Trimming to %d samples.\n', ...
                length(t), length(v), Nmin);
        t = t(1:Nmin); v = v(1:Nmin);
    end
    N = numel(t);
    if N < 3, error('Drive cycle too short after loading.'); end

    % Convert v from km/h to m/s if necessary (detect > 50)
    if max(v) > 50
        v = v / 3.6;
        fprintf('  Converted speed from km/h to m/s.\n');
    end

    % Compute dt vector (supports non-uniform sampling)
    dt_vec = diff(t);
    if any(dt_vec <= 0), error('Time vector must be strictly increasing.'); end
    dt_mean = mean(dt_vec); 

    % Compute acceleration robustly: element-wise division with dt_vec
    a = zeros(N,1);
    a(2:end) = diff(v) ./ dt_vec;   % a(1)=0 assumed

    % Traction force & required power at wheels (W)
    F_inertia = m .* a;
    F_roll    = m*g*Cr .* ones(N,1);
    F_aero    = 0.5 * rho * CdA .* (v.^2);
    F_total   = F_inertia + F_roll + F_aero;
    P_trac    = F_total .* v;           % wheel power (W), negative during braking

    % ---------------- Regen & electrical demand ------------------------
    % Split traction power into positive (drive) and negative (braking) parts
    P_trac_pos = max(0, P_trac);          % driving power
    P_trac_neg = min(0, P_trac);          % braking power (<= 0)

    % Apply regen efficiency only to braking part
    P_regen = P_trac_neg * regen_eta;     % still <= 0 (negative charging power)

    % Electrical demand that FC+BAT must supply for traction + auxiliaries
    P_dem = P_trac_pos + P_aux;           % always >= 0

    % ---------------- Prepare arrays for base 3 strategies -------------
    P_fc   = zeros(N,3);
    P_batt = zeros(N,3);
    SOC    = zeros(N,3);
    SOC(1,:) = SOC0;

    % full dt array for energy updates
    dt_full = [dt_vec; dt_vec(end)];

    % FC efficiency map handle (used later also in optimal strategy)
    eta_fc = @(P) max(0.05, eta_fc_max - k_eta*(P - Pfc_opt).^2); % element-wise

    %% ---------- Supervisory Optimal Strategy (A/B switching) -----------
    % Strategy A: fuel-saving 
    % Strategy B: charge-sustaining 
    

    P_fc_opt   = zeros(N,1);
    P_batt_opt = zeros(N,1);
    SOC_opt    = zeros(N,1);
    SOC_opt(1) = SOC0;
    activeStrategy = zeros(N,1);   % 1 = Strategy A, 2 = Strategy B

    % Weights for "optimal" decision (tune these)
    w_H2       = 1;        % weight on hydrogen consumption
    w_SOC      = 5;        % weight on SOC deviation (charge sustainment)
    SOC_target = 0.6;

    for i = 1:N-1
        Pd       = P_dem(i);      % positive traction + aux demand
        Pb_regen = P_regen(i);    % <= 0 during braking, 0 otherwise
        dt_i     = dt_full(i);

        %% --- Candidate Strategy A: fuel-saving / battery-favoring ---
        SOC_A   = SOC_opt(i);
        SOC_lowA = 0.35;

        % FC share rule for Strategy A
        if SOC_A > SOC_target
            % SOC high -> use battery more, FC less
            fc_share_A = 0.2;         % FC ~20% of Pd
        elseif SOC_A < SOC_lowA
            % SOC low -> protect battery
            fc_share_A = 0.9;         % FC ~90% of Pd
        else
            % interpolate between 0.9 and 0.2
            soc_factor_A = (SOC_A - SOC_lowA) / (SOC_target - SOC_lowA); % 0..1
            fc_share_A   = 0.9 - 0.7 * soc_factor_A;
        end

        % FC and battery powers (A)
        Pf_A      = min(Pfc_max, fc_share_A * Pd);
        Pb_trac_A = Pd - Pf_A;
        Pb_A      = Pb_trac_A + Pb_regen;        % include regen
        Pb_A      = min(max(Pb_A, -P_batt_max), P_batt_max);

        % SOC update (A)
        if Pb_A >= 0
            dE_Wh_A = - Pb_A * dt_i / 3600 / eta_batt_dis;
        else
            dE_Wh_A = - Pb_A * dt_i / 3600 * eta_batt_ch;
        end
        E_now_Wh_A = SOC_A * E_batt_Wh + dE_Wh_A;
        SOC_next_A = min(max(E_now_Wh_A / E_batt_Wh, SOCmin), SOCmax);

        % Approx incremental H2 consumption for A
        eff_A = eta_fc(Pf_A + eps);
        dH2_A = max(Pf_A,0) * dt_i / (eff_A * LHV_H2);   % [kg]

        % Stage cost for A
        J_A = w_H2 * dH2_A + w_SOC * (SOC_target - SOC_next_A)^2;


        %% --- Candidate Strategy B: charge-sustaining / FC-favoring ---
        SOC_B     = SOC_opt(i);
        K_soc     = 2.0;      % proportional gain on SOC error
        fc_base_B = 0.6;      % base FC share

        % Simple SOC feedback for Strategy B
        fc_share_B = fc_base_B + K_soc * (SOC_target - SOC_B);
        fc_share_B = min(max(fc_share_B, 0.0), 1.0);   % clamp 0..1

        % FC and battery powers (B)
        Pf_B      = min(Pfc_max, fc_share_B * Pd);
        Pb_trac_B = Pd - Pf_B;
        Pb_B      = Pb_trac_B + Pb_regen;
        Pb_B      = min(max(Pb_B, -P_batt_max), P_batt_max);

        % SOC update (B)
        if Pb_B >= 0
            dE_Wh_B = - Pb_B * dt_i / 3600 / eta_batt_dis;
        else
            dE_Wh_B = - Pb_B * dt_i / 3600 * eta_batt_ch;
        end
        E_now_Wh_B = SOC_B * E_batt_Wh + dE_Wh_B;
        SOC_next_B = min(max(E_now_Wh_B / E_batt_Wh, SOCmin), SOCmax);

        % Approx incremental H2 consumption for B
        eff_B = eta_fc(Pf_B + eps);
        dH2_B = max(Pf_B,0) * dt_i / (eff_B * LHV_H2);   % [kg]

        % Stage cost for B
        J_B = w_H2 * dH2_B + w_SOC * (SOC_target - SOC_next_B)^2;

        %% --- Choose better candidate (local "optimal" decision) ---
        if J_A <= J_B
            % Use Strategy A at this time step
            P_fc_opt(i)   = Pf_A;
            P_batt_opt(i) = Pb_A;
            SOC_opt(i+1)  = SOC_next_A;
            activeStrategy(i) = 1;
        else
            % Use Strategy B at this time step
            P_fc_opt(i)   = Pf_B;
            P_batt_opt(i) = Pb_B;
            SOC_opt(i+1)  = SOC_next_B;
            activeStrategy(i) = 2;
        end
    end

    % Copy last sample for plotting consistency (optimal strategy)
    P_fc_opt(end)   = P_fc_opt(end-1);
    P_batt_opt(end) = P_batt_opt(end-1);
    SOC_opt(end)    = SOC_opt(end-1);

    %% ---------- Compute H2 consumption and energies -------------------
    % H2_mass_kg and E_fc_kWh will have 4 entries:
    % [S1, S2, S3, Optimal]
    H2_mass_kg = zeros(1,4);
    E_fc_kWh   = zeros(1,4);

    % S1-S3
    for s = 1:3
        eff_vec       = eta_fc(P_fc(:,s) + eps);
        h2_rate_kg_s  = P_fc(:,s) ./ (eff_vec * LHV_H2);   % kg/s
        H2_mass_kg(s) = trapz(t, h2_rate_kg_s);           % integrate kg over time
        E_fc_J        = trapz(t, P_fc(:,s));              % J
        E_fc_kWh(s)   = E_fc_J / 3.6e6;
    end

    % Optimal strategy (index 4)
    eff_vec_opt      = eta_fc(P_fc_opt + eps);
    h2_rate_opt_kg_s = P_fc_opt ./ (eff_vec_opt * LHV_H2);
    H2_mass_kg(4)    = trapz(t, h2_rate_opt_kg_s);
    E_fc_J_opt       = trapz(t, P_fc_opt);
    E_fc_kWh(4)      = E_fc_J_opt / 3.6e6;

    % Cumulative hydrogen consumption for optimal strategy [g]
    H2_cum_opt_g = cumtrapz(t, h2_rate_opt_kg_s) * 1000;  % [g]

    %% ---------- Store results ----------------------------------------
    results.(cycle_name).t              = t;
    results.(cycle_name).v              = v;
    results.(cycle_name).P_dem          = P_dem;
    results.(cycle_name).P_regen        = P_regen;
    results.(cycle_name).P_fc           = P_fc;
    results.(cycle_name).P_batt         = P_batt;
    results.(cycle_name).SOC            = SOC;
    results.(cycle_name).P_fc_opt       = P_fc_opt;
    results.(cycle_name).P_batt_opt     = P_batt_opt;
    results.(cycle_name).SOC_opt        = SOC_opt;
    results.(cycle_name).activeStrategy = activeStrategy;
    results.(cycle_name).H2_mass_kg     = H2_mass_kg;      % [S1 S2 S3 Opt]
    results.(cycle_name).E_fc_kWh       = E_fc_kWh;        % [S1 S2 S3 Opt]
    results.(cycle_name).H2_cum_opt_g   = H2_cum_opt_g;    % cumulative g (Opt)

    %% ---------- Print summary ----------------------------------------
    fprintf('  %s results: FC energy (kWh) = [S1: %.3f, S2: %.3f, S3: %.3f, Opt: %.3f]\n', ...
            cycle_name, E_fc_kWh(1), E_fc_kWh(2), E_fc_kWh(3), E_fc_kWh(4));
    fprintf('  %s results: H2 mass (g)     = [S1: %.1f, S2: %.1f, S3: %.1f, Opt: %.1f]\n', ...
            cycle_name, H2_mass_kg(1)*1000, H2_mass_kg(2)*1000, ...
            H2_mass_kg(3)*1000, H2_mass_kg(4)*1000);

    %% ---------- Plot quick figures per cycle -------------------------
    time_min = (t - t(1))/60;

    % --- Original 3 strategy power plots ---
    % figure('Name',['Power Split - ' cycle_name],'NumberTitle','off','Position',[100 100 1000 700]);
    % subplot(4,1,1);
    % plot(time_min, P_dem/1000,'k','DisplayName','Demand'); hold on;
    % plot(time_min, P_fc(:,1)/1000,'r','DisplayName','FC S1');
    % plot(time_min, P_batt(:,1)/1000,'b','DisplayName','BAT S1');
    % ylabel('Power (kW)'); xlabel('Time (min)');
    % title([cycle_name ' - Strategy 1 (FC-dominant)']);
    % legend('location','best'); grid on;
    % 
    % subplot(4,1,2);
    % plot(time_min, P_dem/1000,'k'); hold on;
    % plot(time_min, P_fc(:,2)/1000,'r'); plot(time_min, P_batt(:,2)/1000,'b');
    % ylabel('Power (kW)'); xlabel('Time (min)');
    % title([cycle_name ' - Strategy 2 (Dynamic)']);
    % legend('Demand','FC','BAT'); grid on;
    % 
    % subplot(4,1,3);
    % plot(time_min, P_dem/1000,'k'); hold on;
    % plot(time_min, P_fc(:,3)/1000,'r'); plot(time_min, P_batt(:,3)/1000,'b');
    % ylabel('Power (kW)'); xlabel('Time (min)');
    % title([cycle_name ' - Strategy 3 (FC sweet-spot)']);
    % legend('Demand','FC','BAT'); grid on;
    % 
    % subplot(4,1,4);
    % plot(t/60, v*3.6);
    % title([cycle_name ' - Driving Cycle']);
    % xlabel('Time (min)'); ylabel('Speed (km/h)'); grid on;
    % 
    % % --- SOC trajectories S1-S3 ---
    % figure('Name',['SOC - ' cycle_name],'NumberTitle','off');
    % plot(time_min, SOC(:,1),'r','LineWidth',1.2); hold on;
    % plot(time_min, SOC(:,2),'b','LineWidth',1.2);
    % plot(time_min, SOC(:,3),'g','LineWidth',1.2);
    % yline(SOCmin,'--k','SOC_{min}');
    % yline(SOCmax,'--k','SOC_{max}');
    % xlabel('Time (min)'); ylabel('SOC');
    % title([cycle_name ' - SOC trajectories (S1,S2,S3)']);
    % legend('S1','S2','S3','Location','best'); grid on;

    % --- Optimal A/B switching strategy plots ---
    figure('Name',['Optimal A/B Strategy - ' cycle_name], ...
           'NumberTitle','off','Position',[150 100 1000 850]);

    % 1) Power split (Optimal)
    subplot(5,1,1);
    plot(time_min, P_dem/1000,'k','DisplayName','Demand'); hold on;
    plot(time_min, P_fc_opt/1000,'r','DisplayName','FC_{opt}');
    plot(time_min, P_batt_opt/1000,'b','DisplayName','BAT_{opt}');
    ylabel('Power (kW)');
    title([cycle_name ' - Optimal Strategy (A/B switching)']);
    legend('Location','best'); grid on;

    % 2) SOC (Optimal)
    subplot(5,1,2);
    plot(time_min, SOC_opt,'m','LineWidth',1.2); hold on;
    yline(SOCmin,'--k','SOC_{min}');
    yline(SOCmax,'--k','SOC_{max}');
    ylabel('SOC');
    title('SOC (Optimal)'); grid on;

    % 3) Active strategy (A or B)
    subplot(5,1,3);
    stairs(time_min, activeStrategy,'LineWidth',1.2);
    ylim([0.5 2.5]);
    yticks([1 2]); yticklabels({'A','B'});
    ylabel('Active Strategy');
    title('Strategy selection over time'); grid on;

    % 4) Cumulative H2 consumption (g)
    subplot(5,1,4);
    plot(time_min, H2_cum_opt_g,'LineWidth',1.2);
    ylabel('H_2 (g)');
    title('Cumulative hydrogen consumption (Optimal)'); grid on;

    % 5) Driving cycle speed
    subplot(5,1,5);
    plot(t/60, v*3.6);
    xlabel('Time (min)'); ylabel('Speed (km/h)');
    title('Driving Cycle'); grid on;

end

fprintf('\nAll cycles processed. results struct contains per-cycle outputs.\n');

%% ---------------- Helper: Robust Drive Cycle Loader --------------------
function [t, v] = load_drive_cycle(baseName)
% load_drive_cycle - tries to load baseName.mat or baseName.csv robustly and
% returns t (s) and v (m/s). Supports timeseries, numeric two-column, or
% separate variables inside .mat.

    matname = [baseName '.mat'];
    csvname = [baseName '.csv'];

    if exist(matname,'file')
        S  = load(matname);
        fn = fieldnames(S);
        % search for timeseries object fields
        for k = 1:numel(fn)
            if isa(S.(fn{k}),'timeseries')
                ts = S.(fn{k});
                t  = ts.Time; v = ts.Data;
                return;
            end
        end
        % if first field is numeric Nx2 matrix
        for k = 1:numel(fn)
            D = S.(fn{k});
            if isnumeric(D) && size(D,2) >= 2
                t = D(:,1); v = D(:,2); return;
            end
        end
        % if separate variables named time/speed exist
        if isfield(S,'time') && isfield(S,'speed')
            t = S.time; v = S.speed; return;
        elseif isfield(S,'t') && isfield(S,'v')
            t = S.t; v = S.v; return;
        else
            error('Cannot detect time/speed format in %s', matname);
        end

    elseif exist(csvname,'file')
        D = readmatrix(csvname);
        if size(D,2) < 2
            error('CSV %s must have at least two columns (time,speed)', csvname);
        end
        t = D(:,1); v = D(:,2); return;
    else
        error('No file %s or %s found in current folder', matname, csvname);
    end
end

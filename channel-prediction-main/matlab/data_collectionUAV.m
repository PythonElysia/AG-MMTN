clear; clc; close all;
c = 3e8;                  % 光速
sample_rate = 0.005;      % 5ms采样周期
simulate_time = 500;      % 500s总时长
N = 100000;               % 时间步
num_ue = 50;              
num_UAV_total = 50;       
num_active_UAV = 3;       % 3个活跃UAV
fc = 30e9;                % 30GHz毫米波
lambda = c/fc;
ref_power = 28;           % 28dBm发射功率
max_comm_distance = 1000; % 最大通信距离1000m
% 局部突变强化
switch_interval = 50;     % 50ms切换一次
noise_rate = 0.08;        % 8%突发干扰
pow_jump = 10;            % 功率跳变±10dB
csi_jump = 0.5;           % CSI幅值跳变±50%
interference_power = 15;  % 强干扰15dBm
% 全局趋势复杂化
UAV_cycle = [4000, 6000, 5000, 7000, 8000]; % 多周期
UAV_height = 120 + 80*rand(1, num_UAV_total); % 120-200m高度
UAV_radius = 200 + 300*rand(1, num_UAV_total); % 200-500m半径
UAV_speed_var = 0.5;      % 速度波动±0.5m/s
theta_uav_init = 2*pi*(0:num_UAV_total-1)/num_UAV_total; 
time_seq = (0:N-1)*sample_rate;

%初始化结构体（与原卫星代码格式一致）
userStruct = struct('pow', [], 'angle', []);
results = repmat(userStruct, num_ue, 1);

%初始化UE位置
ue_radius = 150 + 400*rand(1, num_ue);
theta_ue = 2*pi*rand(1, num_ue);
ue_pos = [ue_radius.*cos(theta_ue); ue_radius.*sin(theta_ue); 1.5*ones(1, num_ue)]';

%逐UE生成数据
for ue_idx = 1:num_ue
    ue_pos_fixed = ue_pos(ue_idx, :);
    
    % 初始化特征数组
    pow_dBm = zeros(N, 1);
    elevation_rad = zeros(1, N);  % 改为行向量 (1×N)
    
    % 初始活跃UAV
    active_UAVs = randi(num_UAV_total, 1, num_active_UAV);
    % 每个UAV分配绕飞周期
    UAV_cycle_idx = randi(length(UAV_cycle), 1, num_UAV_total);
    
    fprintf('生成UE%d数据（%d个时间步）...\n', ue_idx, N);
    for n = 1:N
        %复杂全局趋势：UAV变周期+变速+变高度绕飞
        theta_uav = zeros(1, num_UAV_total);
        for uav_idx = 1:num_UAV_total
            cycle = UAV_cycle(UAV_cycle_idx(uav_idx));
            speed = 3 + UAV_speed_var*randn(1);
            speed = max(2, min(4, speed)); % 2-4m/s
            theta_uav(uav_idx) = theta_uav_init(uav_idx) + 2*pi*n*speed/cycle;
        end
        % 变高度运动
        UAV_height_t = UAV_height + 5*sin(2*pi*n/2000);
        UAV_pos_t = [UAV_radius.*cos(theta_uav); UAV_radius.*sin(theta_uav); UAV_height_t]';
        
        %频繁UAV切换
        if mod(n, switch_interval) == 0 && n > 0
            switch_idx = randi(num_active_UAV);
            new_UAV = randi(num_UAV_total);
            while ismember(new_UAV, active_UAVs)
                new_UAV = randi(num_UAV_total);
            end
            active_UAVs(switch_idx) = new_UAV;
        end
        
        %计算活跃UAV特征
        uav_pow = zeros(num_active_UAV, 1);
        uav_elev = zeros(num_active_UAV, 1);
        
        for a = 1:num_active_UAV
            uav_idx = active_UAVs(a);
            pos_diff = UAV_pos_t(uav_idx, :) - ue_pos_fixed;
            d = norm(pos_diff);
            
            if d <= max_comm_distance && d > 0
                % 路径损耗
                PL = 20*log10(4*pi*d/lambda) + 5*randn(1);
                
                % 突发强干扰
                if rand() < noise_rate
                    PL = PL - interference_power*randn(1);
                end
                
                % 切换时功率跳变
                if mod(n, switch_interval) == 0
                    PL = PL + randn(1)*pow_jump;
                end
                
                % 接收功率
                rx_pow_mw = 10^((ref_power - PL)/10);
                uav_pow(a) = rx_pow_mw;
                
                % 仰角（切换时跳变）
                vertical_dist = UAV_pos_t(uav_idx, 3) - ue_pos_fixed(3);
                elev_rad = asin(vertical_dist/d);
                elev_rad = max(20*pi/180, min(90*pi/180, elev_rad));
                if mod(n, switch_interval) == 0
                    elev_rad = elev_rad + randn(1)*0.3;
                    elev_rad = max(20*pi/180, min(90*pi/180, elev_rad));
                end
                uav_elev(a) = elev_rad;
            else
                uav_pow(a) = 0;
                uav_elev(a) = 0;
            end
        end
        
        %特征融合
        valid_idx = uav_pow > 0;
        if sum(valid_idx) > 0
            weights = uav_pow(valid_idx) / sum(uav_pow(valid_idx));
            pow_dBm(n) = 10*log10(sum(uav_pow(valid_idx)) + 1e-12);
            elevation_rad(n) = sum(weights .* uav_elev(valid_idx));  % 行向量赋值
        else
            pow_dBm(n) = -120;
            elevation_rad(n) = 0.785;
        end
    end
    
    % 赋值到results（与原卫星代码格式完全一致）
    results(ue_idx).pow = pow_dBm;        % 列向量 (N×1)
    results(ue_idx).angle = elevation_rad; % 行向量 (1×N) - 改回来了！
    
    fprintf('UE%d数据生成完成！\n', ue_idx);
end

%保存为results.mat
save('results_uav.mat', 'results');

% 数据验证
file_info = dir('results_uav.mat');
fprintf('文件：results_uav.mat | 大小：%.2f MB\n', file_info.bytes/1024/1024);

% 验证格式
fprintf('\n格式验证：\n');
fprintf('results(1).pow 形状：%d×%d\n', size(results(1).pow));
fprintf('results(1).angle 形状：%d×%d\n', size(results(1).angle));
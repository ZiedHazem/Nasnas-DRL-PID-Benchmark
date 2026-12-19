function S = nasnas_style()
% Fixed colour, line and name for every controller (used by all figures).
S.names  = {'PID','DDPG','TD3','SAC','PPO','MATD3'};
S.labels = {'PID','DDPG','TD3','SAC','PPO','MATD3'};
S.color  = {[0.85 0.00 0.00], ...   % PID   - red
            [0.00 0.30 0.85], ...   % DDPG  - blue
            [1.00 0.55 0.00], ...   % TD3   - orange
            [0.10 0.60 0.10], ...   % SAC   - green
            [0.55 0.20 0.70], ...   % PPO   - purple
            [0.00 0.75 0.80]};      % MATD3 - cyan
S.width  = [2.0 1.2 1.2 1.2 1.2 1.2];
S.ref    = struct('color',[0 0 0],'style','--','width',1.6);
S.font   = 9;
end

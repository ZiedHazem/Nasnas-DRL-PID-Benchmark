% Regenerates Figures 2-12 of the manuscript from the exported simulation data (folder 'data').
% Runs in MATLAB (R2018b or later) and GNU Octave (7 or later).
outdir = 'figures'; if ~exist(outdir,'dir'), mkdir(outdir); end
plot_openloop_figure(fullfile('data','openloop.mat'), fullfile(outdir,'Figure2_openloop.png'));
plot_reference_figure(fullfile('data','references.mat'), fullfile(outdir,'Figure3_trajectories.png'));
names = {'straight','lawnmower','spiral','figure8','helix'};
for k = 1:5
  plot_trajectory_figure(fullfile('data',['traj_' names{k} '.mat']), fullfile(outdir,sprintf('Figure%d_%s.png',k+3,names{k})));
end
plot_learning_figure(fullfile('data','learning.mat'), fullfile(outdir,'Figure9_learning_curves.png'));
plot_summary_figure(fullfile('data','summary.mat'), fullfile(outdir,'Figure10_summary.png'));
plot_extra_figure(fullfile('data','extra.mat'), fullfile(outdir,'Figure11_extra_experiments.png'));
plot_profile_figure(fullfile('data','profile.mat'), fullfile(outdir,'Figure12_controller_profile.png'));
disp('All figures written to the figures folder.');

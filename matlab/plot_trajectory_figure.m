function plot_trajectory_figure(matfile, outfile)
% Figures 4-8: (a) 3D path, (b) top view, (c) altitude error, (d) heading error.
% One shared legend: red = PID, blue = DDPG, orange = TD3, green = SAC, purple = PPO, cyan = MATD3.
S = nasnas_style(); D = load(matfile); R = D.ref;
f = figure('visible','off','Units','centimeters','Position',[0 0 18 15.5],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 15.5]);
pos = {[0.10 0.50 0.37 0.34], [0.58 0.50 0.38 0.34], [0.08 0.08 0.38 0.30], [0.58 0.08 0.38 0.30]};
for k = 1:4
  ax{k} = axes('Position', pos{k}); hold(ax{k},'on'); grid(ax{k},'on'); box(ax{k},'on'); set(ax{k},'FontSize',S.font);
end
zl = [min(R.alt) - 30, max(R.alt) + 30];
ds = @(v) v(1:5:end);                       % 2D panels: every 5th sample (0.05 s)
d3 = @(v) v(1:50:end);                      % 3D panel: every 50th sample (0.5 s, ~11 m); avoids renderer artefacts on very short 3D segments
hRef = plot3(ax{1}, d3(R.east), d3(R.north), d3(R.alt), S.ref.style, 'Color', S.ref.color, 'LineWidth', S.ref.width);
plot(ax{2}, ds(R.east), ds(R.north), S.ref.style, 'Color', S.ref.color, 'LineWidth', S.ref.width);
order = [2 3 4 5 6 1];                      % draw PID last so it sits on top
for i = order
  c = D.(S.names{i}); st = {'Color', S.color{i}, 'LineWidth', S.width(i)};
  a3 = c.alt; a3(a3 < zl(1) | a3 > zl(2)) = NaN;
  h = plot3(ax{1}, [d3(c.east(:)); c.east(end)], [d3(c.north(:)); c.north(end)], [d3(a3(:)); a3(end)], st{:});
  plot(ax{2}, ds(c.east), ds(c.north), st{:});
  plot(ax{3}, ds(c.t), ds(c.alt_err), st{:});
  plot(ax{4}, ds(c.t), ds(c.hdg_err), st{:});
  lab = S.labels{i};
  hh(i) = h; ll{i} = lab;
end
H = [hRef hh]; L = [{'Reference'} ll];
view(ax{1}, -35, 25); zlim(ax{1}, zl);
xlabel(ax{1},'East (m)'); ylabel(ax{1},'North (m)'); zlabel(ax{1},'Altitude (m)'); title(ax{1},'(a) 3D trajectory');
axis(ax{2},'equal'); xlabel(ax{2},'East (m)'); ylabel(ax{2},'North (m)'); title(ax{2},'(b) Ground track (top view)');
tmax = max(R.t);
xlim(ax{3},[0 tmax]); ylim(ax{3},[-25 25]); xlabel(ax{3},'Time (s)'); ylabel(ax{3},'Altitude error (m)'); title(ax{3},'(c) Altitude error');
xlim(ax{4},[0 tmax]); ylim(ax{4},[-30 30]); xlabel(ax{4},'Time (s)'); ylabel(ax{4},'Heading error (deg)'); title(ax{4},'(d) Heading error (wrapped)');
set(ax{1}, 'XTick', nice_ticks(get(ax{1},'XLim'),3), 'YTick', nice_ticks(get(ax{1},'YLim'),3));
set(ax{2}, 'XTick', nice_ticks(get(ax{2},'XLim')), 'YTick', nice_ticks(get(ax{2},'YLim')));
shared_legend(f, ax{1}, H, L, 4, 0.905);
save_figure(f, outfile); close(f);
end

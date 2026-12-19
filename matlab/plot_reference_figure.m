function plot_reference_figure(matfile, outfile)
% Figure 3: the five reference trajectories (start = green circle, end = red square).
R = load(matfile);
names = {'straight','lawnmower','spiral','figure8','helix'};
titles = {'(a) Straight line + 30° turn','(b) Lawnmower survey','(c) Spiral search','(d) Figure-eight','(e) Helical climb'};
f = figure('visible','off','Units','centimeters','Position',[0 0 18 12],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 12]);
pos = {[0.08 0.53 0.21 0.25],[0.415 0.53 0.21 0.25],[0.75 0.53 0.21 0.25],[0.245 0.09 0.21 0.25],[0.58 0.09 0.21 0.25]};
for k = 1:5
  r = R.(names{k}); ax = axes('Position', pos{k}); hold(ax,'on'); grid(ax,'on'); box(ax,'on'); set(ax,'FontSize',7.5);
  n = numel(r.east); j = unique([1:50:n n]);  % every 0.5 s (~11 m): avoids renderer artefacts on very short 3D segments
  h = plot3(ax, r.east(j), r.north(j), r.alt(j), 'k-', 'LineWidth', 1.5);
  hs = plot3(ax, r.east(1), r.north(1), r.alt(1), 'o', 'MarkerFaceColor', [0.1 0.6 0.1], 'MarkerEdgeColor', 'k', 'MarkerSize', 6);
  he = plot3(ax, r.east(end), r.north(end), r.alt(end), 's', 'MarkerFaceColor', [0.85 0 0], 'MarkerEdgeColor', 'k', 'MarkerSize', 6);
  view(ax, -35, 25); zlim(ax, [60 200]);
  set(ax,'XTick',nice_ticks(get(ax,'XLim'),3),'YTick',nice_ticks(get(ax,'YLim'),3),'ZTick',60:40:200);
  xlabel(ax,'East (m)','FontSize',7); ylabel(ax,'North (m)','FontSize',7); zlabel(ax,'Alt. (m)','FontSize',7);
  title(ax, sprintf('%s\n%.0f s, max bank %.0f°', titles{k}, r.duration, r.maxbank), 'FontSize', 8);
  if k == 1, H = [h hs he]; A = ax; end
end
shared_legend(f, A, H, {'Reference path','Start point','End point'}, 3, 0.93);
save_figure(f, outfile); close(f);
end

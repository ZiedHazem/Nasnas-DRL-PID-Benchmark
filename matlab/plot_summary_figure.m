function plot_summary_figure(matfile, outfile)
% Figure 10: cross-trajectory comparison (bars = mean over 5 seeds, whiskers = +-1 SD), one shared legend.
S = nasnas_style(); D = load(matfile);
traj = {'Straight','Lawnm.','Spiral','Fig.-8','Helix'};
f = figure('visible','off','Units','centimeters','Position',[0 0 18 21],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 21]);
fields = {'rmse','hdg','coup','','param','wind'};
titles = {'(a) 3D position RMSE (nominal)','(b) RMS heading error (nominal)','(c) Coupling rejection (nominal)', ...
          '(d) Agent steps to 90% of own final return','(e) RMSE increase, parametric uncertainty','(f) RMSE increase, wind disturbance'};
ylabs = {'RMSE (m)','Heading error (deg)','Coupling rejection (%)','Agent steps (\times10^3)','Increase (%)','Increase (%, log scale)'};
base = [0.1 1 0 0 0 1];                  % bar base: bottom of each log axis, zero otherwise
xs = [0.08 0.58]; ys = [0.65 0.355 0.06];
for p = 1:6
  ax = axes('Position', [xs(2-mod(p,2)) ys(ceil(p/2)) 0.38 0.22]); hold(ax,'on'); grid(ax,'on'); box(ax,'on'); set(ax,'FontSize',8);
  if any(p == [1 2 6]), set(ax,'YScale','log'); end
  if p == 4
    for i = 2:numel(S.names)
      c = D.(S.names{i}).conv;
      draw_bars(ax, i-1, c(1), 0.6, S.color{i}, 0);
      draw_errbars(ax, i-1, c(1), c(2));
    end
    set(ax,'XTick',1:5,'XTickLabel',S.names(2:end)); xlim(ax,[0.4 5.6]);
  else
    n = numel(S.names); w = 0.8/n;
    for i = 1:n
      M = D.(S.names{i}).(fields{p}); xo = (1:5) + (i - (n+1)/2)*w;
      h = draw_bars(ax, xo, M(:,1), w, S.color{i}, base(p));
      draw_errbars(ax, xo, M(:,1), M(:,2));
      if p == 1, H(i) = h; end
    end
    set(ax,'XTick',1:5,'XTickLabel',traj); xlim(ax,[0.5 5.5]);
    if p == 1, ylim(ax,[0.1 1e3]); end
    if p == 2, ylim(ax,[1 1e3]); end
    if p == 6, ylim(ax,[1 1e4]); end
    if any(p == [3 5]), plot(ax, [0.5 5.5], [0 0], 'k-', 'LineWidth', 0.6, 'HandleVisibility','off'); end
    if p == 3, ylim(ax,[0 100]); end
    if p == 1, A = ax; end
  end
  title(ax, titles{p}, 'FontSize', 8.5); ylabel(ax, ylabs{p});
end
shared_legend(f, A, H, S.labels, 6, 0.955);
save_figure(f, outfile); close(f);
end

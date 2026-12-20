function plot_extra_figure(matfile, outfile)
% Figure 11: extended training budgets of TD3 and PPO, and the single-agent TD3 with the MATD3
% observations, reward and capacity (TD3-M). Line = mean of 5 seeds, band = +-1 SD.
S = nasnas_style(); D = load(matfile);
brown = [0.55 0.35 0.15];
P = {{'TD3_200k','TD3_1M'}, {'PPO_200k','PPO_2M'}, {'TD3_200k','MATD3','TD3M'}};
C = {{S.color{3}, [0.70 0.30 0.00]}, {S.color{5}, [0.30 0.05 0.45]}, {S.color{3}, S.color{6}, brown}};
St = {{'--','-'}, {'--','-'}, {'-','-','-'}};
N = {{'TD3 (200k steps)','TD3 (1M steps)'}, {'PPO (200k steps)','PPO (2M steps)'}, {'TD3','MATD3','TD3-M'}};
T = {'TD3','PPO','MATD3 vs. TD3-M'};
Loc = {'southeast','southeast','northwest'};
f = figure('visible','off','Units','centimeters','Position',[0 0 18 13],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 13]);
lt = 'abcdef';
for j = 1:3
  for k = 1:2
    ax = axes('Position',[0.075+0.33*(j-1) 0.58-0.48*(k-1) 0.24 0.33]);
    hold(ax,'on'); grid(ax,'on'); box(ax,'on'); set(ax,'FontSize',S.font);
    if k == 2, set(ax,'YScale','log'); end
    H = [];
    for i = 1:numel(P{j})
      c = D.(P{j}{i}); x = c.steps(:)';
      if k == 1, Y = c.ret; else, Y = c.rmse; end
      m = mean(Y,2)'; s = std(Y,0,2)'; lo = m - s; if k == 2, lo = max(lo, 0.5*m); end
      fill(ax, [x fliplr(x)], [lo fliplr(m + s)], C{j}{i}, 'EdgeColor','none','FaceAlpha',0.15, 'HandleVisibility','off');
      H(end+1) = plot(ax, x, m, 'Color', C{j}{i}, 'LineStyle', St{j}{i}, 'LineWidth', 1.5);
    end
    xlabel(ax,'Agent steps (\times10^3)');
    if k == 1, ylabel(ax,'Evaluation return'); else, ylabel(ax,'3D RMSE (m)'); end
    title(ax, sprintf('(%s) %s', lt(j+3*(k-1)), T{j}));
    if k == 1
      lg = legend(ax, H, N{j}, 'Location',Loc{j},'FontSize',S.font-2,'Box','off'); set(lg,'Color','none');
    end
  end
end
save_figure(f, outfile); close(f);
end

function plot_learning_figure(matfile, outfile)
% Figure 9: evaluation return and 3D RMSE versus agent steps (line = mean of 5 seeds, band = +-1 SD).
S = nasnas_style(); D = load(matfile);
f = figure('visible','off','Units','centimeters','Position',[0 0 18 8.5],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 8.5]);
ax = {axes('Position',[0.08 0.14 0.38 0.62]), axes('Position',[0.58 0.14 0.38 0.62])}; H = []; L = {};
for k = 1:2, hold(ax{k},'on'); grid(ax{k},'on'); box(ax{k},'on'); set(ax{k},'FontSize',S.font); end
set(ax{2},'YScale','log');
for i = 2:numel(S.names)
  c = D.(S.names{i}); x = c.steps(:)';
  for k = 1:2
    if k == 1, Y = c.ret; else, Y = c.rmse; end
    m = mean(Y,2)'; s = std(Y,0,2)'; lo = m - s; if k == 2, lo = max(lo, 0.5*m); end
    fill(ax{k}, [x fliplr(x)], [lo fliplr(m + s)], S.color{i}, 'EdgeColor','none','FaceAlpha',0.15, 'HandleVisibility','off');
    h = plot(ax{k}, x, m, 'Color', S.color{i}, 'LineWidth', 1.6);
  end
  H(end+1) = h; L{end+1} = S.labels{i};
end
xlabel(ax{1},'Agent steps (\times10^3)'); ylabel(ax{1},'Mean evaluation return'); title(ax{1},'(a) Evaluation return (normalized reward)');
xlabel(ax{2},'Agent steps (\times10^3)'); ylabel(ax{2},'3D position RMSE (m)'); title(ax{2},'(b) Evaluation 3D RMSE');
shared_legend(f, ax{1}, H, L, 5, 0.89);
save_figure(f, outfile); close(f);
end

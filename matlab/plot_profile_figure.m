function plot_profile_figure(matfile, outfile)
% Figure 12: multi-criteria profile of the controllers. Cell colour = rank of the controller on the criterion
% (1 = best, green; 8 = worst, red); cell text = measured value. Grey = criterion not applicable.
S = nasnas_style(); D = load(matfile);
V = D.values; R = D.ranks; NR = D.not_reached;
lab = cellstr(D.labels); crit = cellstr(D.criteria);
[nc, nk] = size(V);                      % controllers x criteria
f = figure('visible','off','Units','centimeters','Position',[0 0 18 14],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 14]);
ax = axes('Position',[0.27 0.03 0.71 0.78]); hold(ax,'on');
cmap = [0.10 0.60 0.25; 0.45 0.75 0.30; 0.75 0.87 0.40; 0.97 0.92 0.45; 0.99 0.75 0.40; 0.96 0.55 0.33; 0.88 0.33 0.25; 0.75 0.15 0.15];
fmt = {'%.2f','%.0f','%.1f','%.1f','%.0f','%.0f','%.0f','%.1f','%.2f','%.2f','%.2f','%.3f'};
for k = 1:nk
  for c = 1:nc
    x = c; y = k;
    if R(c,k) == 0
      col = [0.88 0.88 0.88]; txt = '–';
    else
      col = cmap(R(c,k),:);
      if NR(c,k), txt = 'n.r.'; else, txt = sprintf(fmt{k}, V(c,k)); end
    end
    patch(ax, x + [-0.5 0.5 0.5 -0.5], y + [-0.5 -0.5 0.5 0.5], col, 'EdgeColor','w','LineWidth',1.5);
    text(ax, x, y, txt, 'HorizontalAlignment','center','VerticalAlignment','middle','FontSize',S.font-2);
  end
end
set(ax,'YDir','reverse','XLim',[0.5 nc+0.5],'YLim',[0.5 nk+0.5],'XTick',1:nc,'YTick',1:nk, ...
    'XTickLabel',repmat({''},1,nc),'YTickLabel',crit,'FontSize',S.font-1,'TickLength',[0 0],'XAxisLocation','top');
for c = 1:nc
  parts = strsplit(lab{c}, '|');
  text(ax, c, 0.38, parts, 'HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',S.font-1);
end
box(ax,'off');
% colour key
kx = axes('Position',[0.38 0.93 0.50 0.025]); hold(kx,'on');
for r = 1:8
  patch(kx, r + [-0.5 0.5 0.5 -0.5], [0 0 1 1], cmap(r,:), 'EdgeColor','w');
  text(kx, r, 0.5, sprintf('%d', r), 'HorizontalAlignment','center','FontSize',S.font-2);
end
set(kx,'XLim',[0.5 8.5],'YLim',[0 1],'Visible','off');
text(kx, 0.4, 0.5, 'Rank: best', 'HorizontalAlignment','right','FontSize',S.font-2);
text(kx, 8.6, 0.5, 'worst', 'HorizontalAlignment','left','FontSize',S.font-2);
save_figure(f, outfile); close(f);
end

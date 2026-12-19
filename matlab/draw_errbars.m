function draw_errbars(ax, x, y, e)
% Vertical +-e error bars with caps (works identically in MATLAB and Octave).
x = x(:); y = y(:); e = e(:); c = 0.06;
for k = 1:numel(x)
  if isnan(y(k)) || e(k) <= 0, continue; end
  lo = y(k) - e(k);
  if strcmp(get(ax,'YScale'),'log'), lo = max(lo, y(k)*0.2); end
  line(ax, [x(k) x(k)], [lo y(k)+e(k)], 'Color','k','LineWidth',0.8,'HandleVisibility','off');
  line(ax, [x(k)-c x(k)+c], [y(k)+e(k) y(k)+e(k)], 'Color','k','LineWidth',0.8,'HandleVisibility','off');
  line(ax, [x(k)-c x(k)+c], [lo lo], 'Color','k','LineWidth',0.8,'HandleVisibility','off');
end
end

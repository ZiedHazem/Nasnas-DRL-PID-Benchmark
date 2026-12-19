function lg = shared_legend(f, ax, handles, labels, ncol, ypos)
% One legend for the whole figure, centred across the top band.
lg = legend(ax, handles, labels, 'Orientation', 'horizontal', 'FontSize', 8.5, 'Box', 'on');
try, set(lg, 'NumColumns', ncol); catch, end
drawnow; p = get(lg, 'Position');
set(lg, 'Position', [0.5 - p(3)/2, ypos, p(3), p(4)]);
end

function h = draw_bars(ax, x, y, w, col, base)
% Bars drawn as filled rectangles from 'base' up to y (identical in MATLAB and Octave, safe on log axes).
x = x(:)'; y = y(:)'; ok = ~isnan(y);
X = [x-w/2; x+w/2; x+w/2; x-w/2]; Y = [base*ones(1,numel(x)); base*ones(1,numel(x)); y; y];
h = patch(ax, X(:,ok), Y(:,ok), col, 'EdgeColor', 'none');
end

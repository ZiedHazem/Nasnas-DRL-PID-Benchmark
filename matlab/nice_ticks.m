function t = nice_ticks(lim, nmax)
% At most about nmax (default 5) round tick values across the axis limits.
if nargin < 2, nmax = 5; end
span = diff(lim); st = 10^floor(log10(span/nmax)); m = [1 2 2.5 5 10 20];
st = st * m(find(span ./ (st*m) <= nmax, 1));
t = ceil(lim(1)/st)*st : st : lim(2); t(abs(t) < st*1e-6) = 0; t = t + 0;
end

function save_figure(f, outfile)
% 300-dpi PNG. In Octave, render through SVG for clean anti-aliased lines.
if exist('OCTAVE_VERSION','builtin')
  print(f, outfile, '-dpng', '-r300', '-svgconvert');
else
  exportgraphics(f, outfile, 'Resolution', 300);
end
end

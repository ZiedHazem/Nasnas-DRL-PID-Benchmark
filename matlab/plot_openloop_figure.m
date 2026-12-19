function plot_openloop_figure(matfile, outfile)
% Figure 2: open-loop response of the 6-DOF model from trimmed level flight to
% elevator, aileron and rudder doublets (grey bands mark the inputs).
D = load(matfile);
C = {[0.00 0.30 0.85], [1.00 0.55 0.00], [0.10 0.60 0.10]};   % blue, orange, green
f = figure('visible','off','Units','centimeters','Position',[0 0 18 23],'Color','w');
set(f,'PaperUnits','centimeters','PaperPosition',[0 0 18 23]);
xs = [0.09 0.435 0.765]; ys = [0.745 0.435 0.065]; w = 0.205; h = 0.19;
ttl = {'(a) Aircraft position','(b) Body-axis velocities','(c) Euler angles', ...
       '(d) Body-axis angular rates','(e) Control surface deflections','(f) True airspeed', ...
       '(g) Aerodynamic angles','(h) Throttle command','(i) 3D flight path'};
t = D.t;
for k = 1:9
  pos = [xs(mod(k-1,3)+1) ys(ceil(k/3)) w h]; if k == 9, pos = [0.755 0.06 0.165 0.20]; end
  ax = axes('Position', pos); hold(ax,'on'); box(ax,'on'); grid(ax,'on'); set(ax,'FontSize',8);
  if k < 9                                    % grey bands marking the doublets, drawn first so the curves sit on top
    for b = 1:3
      x0 = D.doublets(b,1); x1 = D.doublets(b,2);
      patch(ax, [x0 x1 x1 x0], [-1e4 -1e4 1e4 1e4], [0.88 0.88 0.88], 'EdgeColor','none','HandleVisibility','off');
    end
  end
  switch k
    case 1
      h1 = plot(ax, t, D.north, 'Color', C{1}, 'LineWidth', 1.4);
      h2 = plot(ax, t, D.east,  'Color', C{2}, 'LineWidth', 1.4);
      ylabel(ax, 'Horizontal position (m)'); ylim(ax, [-100 1600]);
      ax2 = axes('Position', get(ax,'Position'), 'Color', 'none', 'YAxisLocation', 'right', 'XTick', [], 'FontSize', 8, 'YColor', C{3});
      hold(ax2,'on'); h3 = plot(ax2, t, D.alt, 'Color', C{3}, 'LineWidth', 1.4);
      ylim(ax2, [80 125]); xlim(ax2, [0 40]); ylabel(ax2, 'Altitude (m)');
      h3b = plot(ax, NaN, NaN, 'Color', C{3}, 'LineWidth', 1.4);     % legend entry for the right-axis curve
      legend(ax, [h1 h2 h3b], {'x_E (North)','y_E (East)','h = -z_E (right axis)'}, 'Location','northwest','FontSize',6.5);
    case 2
      H = [plot(ax,t,D.u,'Color',C{1},'LineWidth',1.4), plot(ax,t,D.v,'Color',C{2},'LineWidth',1.4), plot(ax,t,D.w,'Color',C{3},'LineWidth',1.4)];
      ylabel(ax,'Velocity (m/s)'); ylim(ax,[-5 40]); legend(ax,H,{'u','v','w'},'Location','east','FontSize',7);
    case 3
      H = [plot(ax,t,D.phi,'Color',C{1},'LineWidth',1.4), plot(ax,t,D.theta,'Color',C{2},'LineWidth',1.4), plot(ax,t,D.psi,'Color',C{3},'LineWidth',1.4)];
      ylabel(ax,'Angle (deg)'); ylim(ax,[-12 35]); legend(ax,H,{'\phi','\theta','\psi'},'Location','northeast','FontSize',7);
    case 4
      H = [plot(ax,t,D.p,'Color',C{1},'LineWidth',1.4), plot(ax,t,D.q,'Color',C{2},'LineWidth',1.4), plot(ax,t,D.r,'Color',C{3},'LineWidth',1.4)];
      ylabel(ax,'Angular rate (deg/s)'); ylim(ax,[-40 40]); legend(ax,H,{'p','q','r'},'Location','southeast','FontSize',7);
    case 5
      H = [plot(ax,t,D.de,'Color',C{2},'LineWidth',1.4), plot(ax,t,D.da,'Color',C{1},'LineWidth',1.4), plot(ax,t,D.dr,'Color',C{3},'LineWidth',1.4)];
      ylabel(ax,'Deflection (deg)'); ylim(ax,[-4.5 4.5]); legend(ax,H,{'\delta_e','\delta_a','\delta_r'},'Location','southeast','FontSize',7);
    case 6
      H = [plot(ax,t,D.Va,'Color',C{1},'LineWidth',1.4), plot(ax,[0 40],[D.Vcr D.Vcr],'k--','LineWidth',1.1)];
      ylabel(ax,'Airspeed (m/s)'); ylim(ax,[34 40]); legend(ax,H,{'V_A', sprintf('V_{cr} = %.2f m/s', D.Vcr)},'Location','northwest','FontSize',7);
    case 7
      H = [plot(ax,t,D.alpha,'Color',C{1},'LineWidth',1.4), plot(ax,t,D.beta,'Color',C{2},'LineWidth',1.4)];
      ylabel(ax,'Angle (deg)'); ylim(ax,[-5 7]); legend(ax,H,{'\alpha','\beta'},'Location','southeast','FontSize',7);
    case 8
      H = plot(ax,t,D.dT,'k-','LineWidth',1.6);
      ylabel(ax,'Throttle (%)'); ylim(ax,[0 100]); legend(ax,H,{'\delta_T (trim)'},'Location','northeast','FontSize',7);
    case 9
      draw_city(ax, D.buildings);
      n = numel(D.north); j = unique([1:100:n n]);          % every 1 s (36 m) for the 3D line; the path is smooth at this scale
      H = [plot3(ax, D.north(j), D.east(j), zeros(size(j)), '--', 'Color', [0.35 0.55 0.9], 'LineWidth', 1.0), ...
           plot3(ax, D.north(j), D.east(j), D.alt(j), '-', 'Color', C{1}, 'LineWidth', 1.8), ...
           plot3(ax, D.north(1), D.east(1), D.alt(1), 'o', 'MarkerFaceColor', [0.1 0.6 0.1], 'MarkerEdgeColor', 'k', 'MarkerSize', 6), ...
           plot3(ax, D.north(end), D.east(end), D.alt(end), 's', 'MarkerFaceColor', [0.85 0 0], 'MarkerEdgeColor', 'k', 'MarkerSize', 6)];
      view(ax, -35, 22); xlim(ax,[0 1500]); ylim(ax,[-150 200]); zlim(ax,[0 160]);
      set(ax,'XTick',0:500:1500,'YTick',-100:100:200,'ZTick',0:40:120);
      xlabel(ax,'North (m)'); ylabel(ax,'East (m)'); zlabel(ax,'Altitude (m)');
      lg = legend(ax, H, {'Ground track','Flight path','Start','End'}, 'Location','north','FontSize',6.5); try, set(lg,'NumColumns',2); catch, end
      drawnow; lp = get(lg,'Position'); set(lg,'Position',[0.84 - lp(3)/2, 0.325, lp(3), lp(4)]);
  end
  if k < 9
    xlim(ax,[0 40]); set(ax,'XTick',0:10:40); xlabel(ax,'Time (s)');
    yl = get(ax,'YLim'); lab = {'\delta_e','\delta_a','\delta_r'};
    for b = 1:3
      text(ax, mean(D.doublets(b,:)), yl(2), lab{b}, 'HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',7,'Color',[0.35 0.35 0.35]);
    end
  end
  title(ax, ttl{k}, 'FontSize', 9);
  if k < 9, set(get(ax,'Title'),'Units','normalized','Position',[0.5 1.09 0]); end
end
save_figure(f, outfile); close(f);
end

function draw_city(ax, B)
% Generic box buildings (illustrative only): columns = north, east, length, width, height.
for i = 1:size(B,1)
  x = B(i,1) + [0 1 1 0]*B(i,3); y = B(i,2) + [0 0 1 1]*B(i,4); hz = B(i,5);
  V = [x' y' zeros(4,1); x' y' hz*ones(4,1)];
  F = [1 2 3 4; 5 6 7 8; 1 2 6 5; 2 3 7 6; 3 4 8 7; 4 1 5 8];
  patch(ax, 'Vertices', V, 'Faces', F, 'FaceColor', [0.72 0.72 0.75], 'EdgeColor', [0.45 0.45 0.48], 'LineWidth', 0.3, 'HandleVisibility','off');
end
end

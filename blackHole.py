"""
Three simultaneous systems:
  1. Gravitational lensing  — null geodesics (photon paths) bent by spacetime curvature
  2. Accretion disk         — particle orbits with angular momentum + radiation drag
  3. Geodesic paths         — timelike geodesics showing spacetime warping

Physics:
  Schwarzschild metric, rs = 2GM/c² (set G=c=M=1 → rs = 2)
  Photon paths via effective potential: V_eff = (1 - rs/r)(L²/r²)
  Orbit equation: d²u/dφ² + u = 3rs/2 * u²   (u = 1/r, null geodesic)
  Accretion drag: dL/dt = -k * L (radiation reaction)
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# ── CONSTANTS ─────────────────────────────────────────────────
RS          = 2.0        # Schwarzschild radius (G=c=M=1)
ISCO        = 3.0 * RS   # Innermost stable circular orbit
N_PHOTONS   = 80
N_PARTICLES = 260
N_GEODESICS = 12
DRAG_COEFF  = 0.0018
DT          = 0.04

# ── FIGURE SETUP ──────────────────────────────────────────────
fig = plt.figure(figsize=(14, 8), facecolor='#04040a')
fig.suptitle(
    "Schwarzschild Black Hole  ·  Sandra Chang",
    color='#c9a84c', fontsize=11, fontfamily='monospace', y=0.97
)

ax_lens = fig.add_axes((0.02, 0.08, 0.30, 0.82), facecolor='#04040a')
ax_main = fig.add_axes((0.34, 0.08, 0.38, 0.82), facecolor='#04040a')
ax_geo  = fig.add_axes((0.74, 0.08, 0.24, 0.82), facecolor='#04040a')

for ax in [ax_lens, ax_main, ax_geo]:
    ax.set_aspect('equal')
    ax.set_facecolor('#04040a')
    for spine in ax.spines.values():
        spine.set_color('#1a1a2e')
    ax.tick_params(colors='#2a2a4a', labelsize=7)
    ax.xaxis.label.set_color('#4a4a7a')
    ax.yaxis.label.set_color('#4a4a7a')

ax_lens.set_title('Gravitational Lensing',  color='#7a7aaa', fontsize=9, fontfamily='monospace', pad=6)
ax_main.set_title('Accretion Disk',         color='#7a7aaa', fontsize=9, fontfamily='monospace', pad=6)
ax_geo.set_title('Spacetime Geodesics',     color='#7a7aaa', fontsize=9, fontfamily='monospace', pad=6)

R_VIEW = 18
ax_lens.set_xlim(-R_VIEW, R_VIEW); ax_lens.set_ylim(-R_VIEW, R_VIEW)
ax_main.set_xlim(-R_VIEW, R_VIEW); ax_main.set_ylim(-R_VIEW, R_VIEW)
ax_geo.set_xlim(-12, 12);          ax_geo.set_ylim(-12, 12)

# ── COLORMAP ──────────────────────────────────────────────────
accretion_cmap = LinearSegmentedColormap.from_list('accretion', [
    '#000000', '#1a0000', '#4a0800', '#c94a00', '#e8820a', '#f0c040', '#fffde0'
])

# ── STATIC: BLACK HOLE ────────────────────────────────────────
def draw_blackhole(ax):
    ax.add_patch(patches.Circle((0, 0), RS,       color='#000000',  zorder=10))
    ax.add_patch(patches.Circle((0, 0), 1.5 * RS, color='none',
                                 ec='#c9a84c', lw=0.6, ls='--', alpha=0.4, zorder=9))
    ax.add_patch(patches.Circle((0, 0), ISCO,     color='none',
                                 ec='#4a9eba', lw=0.5, ls=':', alpha=0.3, zorder=9))
    for r, a in [(RS * 1.2, 0.12), (RS * 1.6, 0.07), (RS * 2.0, 0.04)]:
        ax.add_patch(patches.Circle((0, 0), r, color='#c9a84c', alpha=a, zorder=8))
    ax.text(0, -RS * 1.3, 'rs', color='#c9a84c', fontsize=7,
            ha='center', va='top', fontfamily='monospace', zorder=11)
    ax.text(1.5 * RS + 0.3, 0.2, 'photon\nsphere', color='#c9a84c',
            fontsize=6, alpha=0.5, fontfamily='monospace', zorder=11)

for ax in [ax_lens, ax_main, ax_geo]:
    draw_blackhole(ax)

# ── 1. GRAVITATIONAL LENSING ──────────────────────────────────
def integrate_photon(b, n_steps=800):
    if abs(b) < 1e-3:
        return np.array([0.0]), np.array([0.0])

    r_start = 30.0
    phi0 = np.arcsin(np.clip(b / r_start, -1.0, 1.0))
    u0   = 1.0 / r_start
    disc = 1.0 / b**2 - u0**2 + RS * u0**3
    du0  = -np.sqrt(max(disc, 0.0))

    dphi = np.pi / n_steps
    us   = [u0]
    dus  = [du0]
    phis = [phi0]

    def f(u_):
        return -u_ + 1.5 * RS * u_**2

    for _ in range(n_steps * 2):
        u   = us[-1]
        du  = dus[-1]
        phi = phis[-1]

        k1u  = du
        k1du = f(u)
        k2u  = du + k1du * dphi / 2
        k2du = f(u + k1u * dphi / 2)
        k3u  = du + k2du * dphi / 2
        k3du = f(u + k2u * dphi / 2)
        k4u  = du + k3du * dphi
        k4du = f(u + k3u * dphi)

        new_u  = u  + (dphi / 6) * (k1u  + 2*k2u  + 2*k3u  + k4u)
        new_du = du + (dphi / 6) * (k1du + 2*k2du + 2*k3du + k4du)

        if new_u > 1.0 / RS or new_u < 0:
            break

        us.append(new_u)
        dus.append(new_du)
        phis.append(phi + dphi)

    rs_arr = np.array([1.0 / u if u > 1e-6 else 9999.0 for u in us])
    xs = rs_arr * np.cos(phis[:len(rs_arr)])
    ys = rs_arr * np.sin(phis[:len(rs_arr)])
    return xs, ys

b_crit   = np.sqrt(27.0) * RS / 2.0
b_values = np.linspace(-R_VIEW * 0.9, R_VIEW * 0.9, N_PHOTONS)

lens_lines = []
for b in b_values:
    xs, ys = integrate_photon(b)
    captured = abs(b) <= b_crit * 1.05
    col   = '#c9a84c' if captured else '#4a9eba'
    alpha = 0.9      if captured else 0.5
    line, = ax_lens.plot([], [], '-', color=col, lw=0.7, alpha=alpha, zorder=5)
    lens_lines.append((line, xs, ys, len(xs)))

ax_lens.text(-R_VIEW+0.5, R_VIEW-1.2, f'b_crit = {b_crit:.2f}',
             color='#c9a84c', fontsize=7, fontfamily='monospace', alpha=0.6)
ax_lens.text(-R_VIEW+0.5, R_VIEW-2.2, 'Blue = deflected',
             color='#4a9eba', fontsize=7, fontfamily='monospace', alpha=0.6)
ax_lens.text(-R_VIEW+0.5, R_VIEW-3.2, 'Gold = captured',
             color='#c9a84c', fontsize=7, fontfamily='monospace', alpha=0.6)

# ── 2. ACCRETION DISK ─────────────────────────────────────────
class AccretionParticle:
    def __init__(self, r_init=None):
        if r_init is None:
            r_init = np.random.uniform(ISCO * 0.6, R_VIEW * 0.85)
        self.r       = r_init
        self.phi     = np.random.uniform(0, 2 * np.pi)
        denom        = max(self.r**3 - RS * self.r**2 / 2, 0.01)
        self.omega   = 1.0 / np.sqrt(denom)
        self.L       = self.r**2 * self.omega
        self.alive   = True
        self.age     = np.random.uniform(0, 100)
        self.ecc     = np.random.uniform(0, 0.15)
        self.trail_x = []
        self.trail_y = []

    def step(self, dt):
        self.age += dt
        self.L   -= DRAG_COEFF * self.L * dt
        r_target  = self.L**2
        if r_target < ISCO * 0.3:
            self.alive = False
            return
        self.r    += (r_target - self.r) * 0.008
        denom      = max(self.r**3 - RS * self.r**2 / 2, 0.01)
        self.omega = 1.0 / np.sqrt(denom)
        self.phi  += self.omega * dt * (1 + self.ecc * np.cos(self.phi * 3))
        self.trail_x.append(self.r * np.cos(self.phi))
        self.trail_y.append(self.r * np.sin(self.phi))
        if len(self.trail_x) > 40:
            self.trail_x.pop(0)
            self.trail_y.pop(0)

    def color(self):
        t = np.clip(1 - (self.r - ISCO * 0.3) / (R_VIEW * 0.6), 0, 1)
        return accretion_cmap(t)

    def size(self):
        t = np.clip(1 - (self.r - ISCO * 0.3) / (R_VIEW * 0.6), 0, 1)
        return 3 + t * 12

particles    = [AccretionParticle() for _ in range(N_PARTICLES)]
part_scatter = ax_main.scatter([], [], s=[], c=[], zorder=6, alpha=0.85)
trail_lines  = [ax_main.plot([], [], '-', lw=0.5, alpha=0.2,
                              color='#c94a00', zorder=4)[0]
                for _ in range(N_PARTICLES)]

for r_d, alpha_d in [(6,0.04),(5,0.06),(4,0.08),(3,0.05),(2.2,0.04)]:
    ax_main.add_patch(patches.Ellipse((0,0), r_d*2, r_d*0.55,
                                       color='#c94a00', alpha=alpha_d, zorder=3))

jet_y = np.linspace(RS, R_VIEW * 0.9, 30)
ax_main.fill_betweenx( jet_y, -0.3*np.exp(-jet_y/8), 0.3*np.exp(-jet_y/8),
                       alpha=0.15, color='#7ab8f7', zorder=4)
ax_main.fill_betweenx(-jet_y, -0.3*np.exp(-jet_y/8), 0.3*np.exp(-jet_y/8),
                       alpha=0.15, color='#7ab8f7', zorder=4)
ax_main.text(0.5,  R_VIEW*0.88, 'Jet', color='#7ab8f7', fontsize=7,
             ha='center', fontfamily='monospace', alpha=0.5)
ax_main.text(0.5, -R_VIEW*0.93, 'Jet', color='#7ab8f7', fontsize=7,
             ha='center', fontfamily='monospace', alpha=0.5)

# ── 3. TIMELIKE GEODESICS ─────────────────────────────────────
def integrate_geodesic(r0, L, E, n_steps=1200):
    dt_tau = 0.06
    r      = float(r0)
    phi    = 0.0
    V      = -RS / (2*r) + L**2 / (2*r**2) - RS * L**2 / (2*r**3)
    dr     = -np.sqrt(max(E**2 - 1 - 2*V, 0.0))

    xs = [r * np.cos(phi)]
    ys = [r * np.sin(phi)]

    def d2r(r_):
        if r_ < RS * 1.01:
            return 0.0
        return -RS / (2*r_**2) + L**2 / r_**3 - 1.5 * RS * L**2 / r_**4

    def dphi_dt(r_):
        return L / max(r_**2, 0.01)

    for _ in range(n_steps):
        k1r  = dr
        k1dr = d2r(r)
        k2r  = dr + k1dr * dt_tau / 2
        k2dr = d2r(r + k1r * dt_tau / 2)
        k3r  = dr + k2dr * dt_tau / 2
        k3dr = d2r(r + k2r * dt_tau / 2)
        k4r  = dr + k3dr * dt_tau
        k4dr = d2r(r + k3r * dt_tau)

        r   += (dt_tau / 6) * (k1r  + 2*k2r  + 2*k3r  + k4r)
        dr  += (dt_tau / 6) * (k1dr + 2*k2dr + 2*k3dr + k4dr)
        phi += dphi_dt(r) * dt_tau

        if r < RS * 1.02 or r > 12:
            break

        xs.append(r * np.cos(phi))
        ys.append(r * np.sin(phi))

    return np.array(xs), np.array(ys)

geo_paths = []
for i, (L_g, r0_g) in enumerate(zip(
        np.linspace(2.0, 5.5, N_GEODESICS),
        np.linspace(9.0, 10.0, N_GEODESICS))):
    xs_g, ys_g = integrate_geodesic(r0_g, L_g, E=1.02)
    t   = i / N_GEODESICS
    col = (0.29*(1-t) + 0.79*t, 0.61*(1-t) + 0.51*t, 0.73*(1-t) + 0.30*t)
    line_g, = ax_geo.plot(xs_g, ys_g, '-', color=col, lw=0.8, alpha=0.7, zorder=5)
    geo_paths.append((line_g, xs_g, ys_g))

geo_markers = [ax_geo.plot([], [], 'o', color='#e8e2d5', ms=3, zorder=7)[0]
               for _ in geo_paths]

ax_geo.text(-11, 10.5, 'L = 2.0 → 5.5',   color='#7a7aaa', fontsize=7,
            fontfamily='monospace', alpha=0.7)
ax_geo.text(-11,  9.2, 'E = 1.02 (bound)', color='#7a7aaa', fontsize=7,
            fontfamily='monospace', alpha=0.7)

fig.text(0.5, 0.01,
         f'rs = {RS}  ·  ISCO = {ISCO:.1f}  ·  Photon sphere = {1.5*RS:.1f}  ·  G = c = M = 1',
         ha='center', color='#3a3a5a', fontsize=8, fontfamily='monospace')

# ── ANIMATION ─────────────────────────────────────────────────
frame_count = [0]

def animate(_):
    f = frame_count[0]
    frame_count[0] += 1

    # Panel 1: reveal photon paths progressively
    reveal = min(f * 3, N_PHOTONS)
    for i, (line, xs, ys, n) in enumerate(lens_lines):
        if i < reveal:
            n_show = min(n, max(0, int((f - i // 3) * 12)))
            if n_show > 0:
                line.set_data(xs[:n_show], ys[:n_show])

    # Panel 2: step accretion particles
    respawn_count = 0
    for i, p in enumerate(particles):
        if p.alive:
            p.step(DT)
        elif respawn_count < 3:
            particles[i] = AccretionParticle(
                r_init=np.random.uniform(R_VIEW * 0.6, R_VIEW * 0.85)
            )
            respawn_count += 1

    live = [p for p in particles if p.alive and len(p.trail_x) > 0]
    if live:
        xs_p  = np.array([p.trail_x[-1] for p in live])
        ys_p  = np.array([p.trail_y[-1] for p in live])
        cols  = [p.color() for p in live]
        sizes = np.array([p.size() for p in live])
        part_scatter.set_offsets(np.c_[xs_p, ys_p])
        part_scatter.set_sizes(sizes)
        part_scatter.set_facecolor(cols)

    for i, p in enumerate(particles):
        if p.alive and len(p.trail_x) > 1:
            trail_lines[i].set_data(p.trail_x, p.trail_y)
            trail_lines[i].set_color(p.color())
            trail_lines[i].set_alpha(0.15)
        else:
            trail_lines[i].set_data([], [])

    # Panel 3: move markers along geodesics
    for i, (_, xs_g, ys_g) in enumerate(geo_paths):
        n_pts = len(xs_g)
        if n_pts > 0:
            idx = int((f * (0.4 + i * 0.05)) % n_pts)
            geo_markers[i].set_data([xs_g[idx]], [ys_g[idx]])

    return ([line for line, *_ in lens_lines] +
            [part_scatter] + trail_lines + geo_markers)

anim = animation.FuncAnimation(
    fig, animate, frames=600, interval=30, blit=True
)

plt.tight_layout(rect=(0, 0.03, 1, 0.95))
plt.show()
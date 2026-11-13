"""Matplotlib renderer for :class:`fsi_sim.env.CylinderFSIEnv` (ground frame)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#008300"

# diverging: low pressure blue, neutral grey midpoint, high pressure red
PRESSURE_CMAP = LinearSegmentedColormap.from_list(
    "pressure", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f2aaa6", "#e34948", "#8a1c1c"])

HALO = [patheffects.withStroke(linewidth=3.0, foreground="white")]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.8)


class Renderer:
    def __init__(self, view=None, p_lim=1.5, grid=(132, 96), force_scale=1.2,
                 figsize=(11.0, 5.6), dpi=90, cbar_bounds=(0.70, 1.03, 0.29, 0.024)):
        self.view = view or (-8.0, 8.0, -5.5, 5.5)
        self.p_lim, self.grid, self.force_scale = p_lim, grid, force_scale
        self.cbar_bounds = cbar_bounds
        self.norm = Normalize(-p_lim, p_lim)
        self.fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=SURFACE)
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.75, 1.0], height_ratios=[1.0, 1.0],
                                   left=0.05, right=0.985, top=0.9, bottom=0.1,
                                   wspace=0.16, hspace=0.42)
        self.ax = self.fig.add_subplot(gs[:, 0])
        self.ax_p = self.fig.add_subplot(gs[0, 1])
        self.ax_f = self.fig.add_subplot(gs[1, 1])
        self.cbar = None
        x0, x1, y0, y1 = self.view
        self.X, self.Y = np.meshgrid(np.linspace(x0, x1, grid[0]), np.linspace(y0, y1, grid[1]))

    # ------------------------------------------------------------------ panels
    def _flow_panel(self, env):
        ax, sim, a = self.ax, env.sim, env.sim.p.a
        ax.clear()
        _style(ax)
        shift = env.u_inf * env.time                       # fluid frame -> ground frame
        body = env.pos_ground
        zeta = (self.X + 1j * self.Y) - body
        r = np.abs(zeta)
        inside = r < a
        # cells under the body take the value at the nearest wall point, so the
        # image has no hole around the (coarsely gridded) body outline
        on_wall = a * zeta / np.maximum(r, 1e-9)
        u, p = sim.field(np.where(inside, on_wall, zeta).reshape(1, -1))
        u = (u.reshape(self.X.shape) + env.u_inf)
        p = p.reshape(self.X.shape)
        x0, x1, y0, y1 = self.view
        im = ax.imshow(p, extent=(x0, x1, y0, y1), origin="lower", cmap=PRESSURE_CMAP,
                       norm=self.norm, interpolation="bilinear", zorder=0)
        ur = np.where(inside, 0.0, u.real)
        vr = np.where(inside, 0.0, u.imag)
        ax.streamplot(self.X, self.Y, ur, vr, density=(1.25, 0.9), color=INK_2,
                      linewidth=0.55, arrowsize=0.6, zorder=1)

        # trail and target
        trail = np.array(env.history["pos_ground"][-150:])
        ax.plot(trail.real, trail.imag, color=INK, lw=1.2, alpha=0.55, zorder=3)
        ax.plot([env.target.real], [env.target.imag], marker="+", ms=13, mew=2.2, color=INK,
                linestyle="none", zorder=4, path_effects=HALO)

        # vortices: light fill = counter-clockwise, dark fill = clockwise
        zv, g = sim.z[0] + shift, sim.gamma[0]
        live = g != 0
        size = 45 + 30 * np.abs(g)
        for sign, face, edge in ((1, "white", INK), (-1, INK, "white")):
            m = live & (np.sign(g) == sign)
            ax.scatter(zv[m].real, zv[m].imag, s=size[m], facecolor=face, edgecolor=edge,
                       linewidth=1.4, zorder=5)

        # body, heading mark, pressure sensors
        ax.add_patch(Circle((body.real, body.imag), a, facecolor=INK_2, edgecolor="white",
                            linewidth=1.2, zorder=6))
        nose = body + a * np.exp(1j * env.psi)
        ax.plot([body.real, nose.real], [body.imag, nose.imag], color="white", lw=2, zorder=7)
        sens = body + 1.18 * a * np.exp(1j * (env.sensor_angles + env.psi))
        ax.scatter(sens.real, sens.imag, c=env.sensor_pressure(), cmap=PRESSURE_CMAP,
                   norm=self.norm, s=34, edgecolor=INK, linewidth=0.8, zorder=8)

        # force arrows
        for force, color in ((sim.F_hydro[0], INK), (sim.F_ext[0], GREEN)):
            v = force * self.force_scale
            if abs(v) > 1e-3:
                ax.annotate("", xy=(body.real + v.real, body.imag + v.imag),
                            xytext=(body.real, body.imag), zorder=9,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                                            mutation_scale=13, path_effects=HALO))

        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        stream = "stream flows in +x" if abs(env.u_inf) > 0 else "no background stream"
        ax.set_xlabel(f"x  (ground frame, {stream})", color=INK_2, fontsize=9)
        ax.set_ylabel("y", color=INK_2, fontsize=9)
        ax.set_title(f"{env.flow} flow, {env.task} task      t = {env.time:5.1f}",
                     loc="left", color=INK, fontsize=11)
        handles = [
            Line2D([], [], marker="o", ls="none", mfc="white", mec=INK, ms=8,
                   label="vortex, counter-clockwise"),
            Line2D([], [], marker="o", ls="none", mfc=INK, mec="white", ms=8,
                   label="vortex, clockwise"),
            Line2D([], [], color=INK, lw=2.2, label="pressure force on body"),
            Line2D([], [], color=GREEN, lw=2.2, label="thrust"),
            Line2D([], [], marker="+", ls="none", color=INK, ms=10, mew=2, label="target"),
        ]
        leg = ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=True,
                        framealpha=0.9, facecolor=SURFACE, edgecolor=AXIS, ncol=2,
                        columnspacing=1.2, handlelength=1.6)
        for txt in leg.get_texts():
            txt.set_color(INK_2)
        if self.cbar is None:
            cax = ax.inset_axes(list(self.cbar_bounds))
            self.cbar = self.fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
            self.cbar.set_ticks([-self.p_lim, 0, self.p_lim])
            self.cbar.ax.tick_params(labelsize=7, colors=INK_2, length=2)
            self.cbar.outline.set_edgecolor(AXIS)
            cax.text(-0.09, 0.5, "pressure  p − p∞", transform=cax.transAxes, ha="right",
                     va="center", fontsize=8, color=INK_2)
            self._cax = cax
        else:
            ax.add_child_axes(self._cax)

    def _sensor_panel(self, env):
        ax = self.ax_p
        ax.clear()
        _style(ax)
        t = np.array(env.history["t"])
        p = np.array(env.history["p"]).T                  # (sensors, time)
        t_end = env.max_steps * env.step_time
        step = env.step_time
        n = env.n_sensors
        ax.imshow(p, aspect="auto", origin="lower", cmap=PRESSURE_CMAP, norm=self.norm,
                  extent=(t[0] - 0.5 * step, t[-1] + 0.5 * step, -0.5, n - 0.5),
                  interpolation="nearest")
        ax.set_xlim(0, t_end)
        ax.set_ylim(-0.5, n - 0.5)
        ticks = np.arange(0, n, max(1, n // 4))
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{int(round(np.degrees(env.sensor_angles[i])))}°" for i in ticks])
        ax.set_ylabel("sensor angle from nose", color=INK_2, fontsize=8)
        ax.set_title("Surface pressure at the sensors", loc="left", color=INK, fontsize=10)

    def _force_panel(self, env):
        ax = self.ax_f
        ax.clear()
        _style(ax)
        t = np.array(env.history["t"])
        f = np.array(env.history["F_hydro"])
        t_end = env.max_steps * env.step_time
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.plot(t, f.real, color=BLUE, lw=2, label="x component")
        ax.plot(t, f.imag, color=ORANGE, lw=2, label="y component")
        ax.set_xlim(0, t_end)
        lim = max(1.0, 1.1 * np.abs(np.concatenate([f.real, f.imag])).max())
        ax.set_ylim(-lim, lim)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlabel("time", color=INK_2, fontsize=8)
        ax.set_title("Pressure force on the body", loc="left", color=INK, fontsize=10)
        leg = ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2, handlelength=1.4)
        for txt in leg.get_texts():
            txt.set_color(INK_2)

    # --------------------------------------------------------------------- API
    def draw(self, env):
        self._flow_panel(env)
        self._sensor_panel(env)
        self._force_panel(env)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        plt.close(self.fig)


def save_gif(frames, path, fps=10):
    from PIL import Image
    imgs = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
            for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)

"""
m2_interactive.py - Milestone 2: interactive planning viewer (no learning yet).

Left board : Value Iteration, one Bellman backup per click.
Right board: Policy Iteration, one evaluation + improvement round per click.
Each board has a "Run robot" button: the robot follows the CURRENT policy of that
algorithm and the total reward is shown. Mazes come from the maze generator.

Run (a window opens):   python m2_interactive.py
Save a screenshot only: python m2_interactive.py --save
"""
import random
import sys

import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons

from dp import policy_evaluation, q_values
from env import ARROWS, COMPLEX_MAZE, SIMPLE_MAZE, GridWorld, generate_maze, shortest_path_length

GAMMA = 0.95
DENSITIES = {"few obstacles": 0.15, "medium": 0.25, "many obstacles": 0.35}


def draw_board(ax, env, vals, pol, robot=None, path=None, title=""):
    """Colour = value of the cell, arrow = policy, magenta dot = robot, orange frame = robot path."""
    ax.clear()
    H, W = env.H, env.W
    grid = np.full((H, W), np.nan)
    for s in env.decision_states:
        grid[env.rc(s)] = vals[s]
    lo, hi = (np.nanmin(grid), np.nanmax(grid)) if np.isfinite(grid).any() else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1
    ax.imshow(np.ma.masked_invalid(grid), cmap="GnBu", vmin=lo, vmax=hi, extent=(0, W, H, 0), aspect="equal")
    for s in range(env.n_states):
        r, c = env.rc(s)
        if s in env.obstacles:
            ax.add_patch(Rectangle((c, r), 1, 1, color="#37474f"))
            continue
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="#b0bec5", lw=0.8))
        if s == env.goal:
            ax.add_patch(Rectangle((c, r), 1, 1, color="#f2c14e"))
            ax.text(c + .5, r + .5, "G", ha="center", va="center", fontsize=15, weight="bold")
            continue
        dark = (vals[s] - lo) / (hi - lo) > 0.55
        if pol[s] >= 0:
            ax.text(c + .5, r + .4, ARROWS[int(pol[s])], ha="center", va="center", fontsize=14,
                    color="white" if dark else "#b3261e")
        ax.text(c + .5, r + .82, f"{vals[s]:.1f}", ha="center", va="center", fontsize=6.5,
                color="white" if dark else "black")
        if s == env.start:
            ax.add_patch(Rectangle((c + .04, r + .04), .92, .92, fill=False, edgecolor="#2e9e5b", lw=3))
            ax.text(c + .1, r + .15, "S", fontsize=8, weight="bold", va="center")
        if path and s in path:
            ax.add_patch(Rectangle((c + .08, r + .08), .84, .84, fill=False, edgecolor="#e07a2f", lw=2.5))
    if robot is not None:
        r, c = env.rc(robot)
        ax.plot(c + .5, r + .5, "o", ms=16, color="#d81b60", mec="white", mew=2)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)


class Panel:
    """One algorithm: its board, its text lines, its robot and its timers."""

    def __init__(self, app, rect, text_y, title):
        self.app, self.title = app, title
        self.ax = app.fig.add_axes(rect)
        self.txt = app.fig.text(rect[0], text_y, "", fontsize=9)
        self.txt_robot = app.fig.text(rect[0], text_y - 0.035, "", fontsize=9, color="#11686c")
        self.timer_auto = app.fig.canvas.new_timer(interval=450)
        self.timer_auto.add_callback(self.auto_tick)
        self.timer_robot = app.fig.canvas.new_timer(interval=300)
        self.timer_robot.add_callback(self.robot_tick)
        self.auto = self.moving = False
        self.rob = None

    # --- to be provided by the subclass: reset_algo(), step(), info() -------
    def reset(self):
        self.timer_auto.stop()
        self.timer_robot.stop()
        self.auto = self.moving = False
        self.rob, self.rob_path, self.rob_reward, self.rob_steps, self.rob_done = None, set(), 0.0, 0, False
        self.reset_algo()
        self.draw()

    def do_step(self):
        if self.converged():          # already finished: nothing more to compute
            return
        self.step()
        self.rob = None            # the policy changed: the robot goes back to the start
        self.rob_path, self.rob_reward, self.rob_steps, self.rob_done = set(), 0.0, 0, False
        if self.converged() and self.auto:
            self.toggle_auto()
        self.draw()

    def auto_tick(self):
        self.do_step()

    def toggle_auto(self):
        self.auto = not self.auto
        self.app.set_label(self.btn_auto, "Stop" if self.auto else "Auto run")
        (self.timer_auto.start if self.auto else self.timer_auto.stop)()
        self.app.fig.canvas.draw_idle()

    def run_robot(self):
        env = self.app.env
        self.rob, self.rob_path = env.start, {env.start}
        self.rob_reward, self.rob_steps, self.rob_done = 0.0, 0, False
        self.moving = True
        self.timer_robot.start()

    def robot_tick(self):
        env, pol = self.app.env, self.pol
        if self.rob_done or self.rob_steps >= 40 or pol[self.rob] < 0:
            self.moving = False
            self.timer_robot.stop()
            self.draw()
            return
        s2, r, done, _ = env.step(self.rob, int(pol[self.rob]), self.app.rng)
        self.rob, self.rob_reward, self.rob_steps, self.rob_done = s2, self.rob_reward + r, self.rob_steps + 1, done
        self.rob_path.add(s2)
        self.draw()

    def draw(self):
        env = self.app.env
        draw_board(self.ax, env, self.V, self.pol, self.rob, self.rob_path, self.title)
        self.txt.set_text(self.info())
        if self.rob is None:
            self.txt_robot.set_text("Robot: press 'Run robot' to follow the current policy")
        else:
            end = "reached the goal" if self.rob_done else ("stuck / not at the goal yet" if not self.moving else "moving...")
            self.txt_robot.set_text(f"Robot: {self.rob_steps} steps, total reward {self.rob_reward:.0f} ({end})")
        self.app.fig.canvas.draw_idle()


class VIPanel(Panel):
    def reset_algo(self):
        env = self.app.env
        self.V, self.pol, self.it, self.delta = np.zeros(env.n_states), -np.ones(env.n_states, dtype=int), 0, None

    def step(self):
        env, V_new, delta = self.app.env, self.V.copy(), 0.0
        for s in env.decision_states:
            V_new[s] = q_values(env, self.V, GAMMA, s).max()
            delta = max(delta, abs(V_new[s] - self.V[s]))
        self.V, self.it, self.delta = V_new, self.it + 1, delta
        for s in env.decision_states:
            self.pol[s] = int(np.argmax(q_values(env, self.V, GAMMA, s)))

    def converged(self):
        return self.delta is not None and self.delta < 1e-8

    def info(self):
        msg = f"Iteration {self.it}"
        if self.it:
            msg += f"  |  largest change {self.delta:.3f}"
        if self.converged():
            msg += f"  |  converged, V*(start) = {self.V[self.app.env.start]:.1f}"
        return msg


class PIPanel(Panel):
    def reset_algo(self):
        env = self.app.env
        self.V, self.it, self.changed, self.stable = np.zeros(env.n_states), 0, None, False
        self.pol = -np.ones(env.n_states, dtype=int)
        for s in env.decision_states:
            self.pol[s] = 0                                   # start with "always Up"

    def step(self):
        env = self.app.env
        self.V = policy_evaluation(env, self.pol, GAMMA, self.V)
        changed = 0
        for s in env.decision_states:
            q = q_values(env, self.V, GAMMA, s)
            best = int(np.argmax(q))
            if q[best] > q[self.pol[s]] + 1e-9:
                self.pol[s], changed = best, changed + 1
        self.it, self.changed, self.stable = self.it + 1, changed, changed == 0

    def converged(self):
        return self.stable

    def info(self):
        if not self.it:
            return "Iteration 0  |  initial policy: always Up"
        msg = f"Iteration {self.it}  |  states whose action changed: {self.changed}"
        if self.stable:
            msg += f"  |  stable, V*(start) = {self.V[self.app.env.start]:.1f}"
        return msg


class App:
    def __init__(self):
        self.density, self.rng, self._widgets = DENSITIES["medium"], random.Random(1), []
        self.fig = plt.figure(figsize=(14, 8.6))
        try:
            self.fig.canvas.manager.set_window_title("AI630 M2 - planning viewer")
        except Exception:
            pass
        self.env = GridWorld(SIMPLE_MAZE)
        self.vi = VIPanel(self, [0.04, 0.35, 0.43, 0.58], 0.31, "Value Iteration")
        self.pi = PIPanel(self, [0.53, 0.35, 0.43, 0.58], 0.31, "Policy Iteration")
        self.txt_maze = self.fig.text(0.04, 0.965, "", fontsize=10, color="#11686c")
        self._buttons()
        self.apply_maze(SIMPLE_MAZE)

    def set_label(self, button, text):
        button.label.set_text(text)

    def _btn(self, rect, label, cb, color="0.88"):
        b = Button(self.fig.add_axes(rect), label, color=color, hovercolor="0.78")
        b.on_clicked(cb)
        self._widgets.append(b)          # keep a reference, otherwise the button stops working
        return b

    def _buttons(self):
        for panel, x in ((self.vi, 0.04), (self.pi, 0.53)):
            self._btn([x, 0.19, 0.10, 0.05], "Next iteration", lambda e, p=panel: p.do_step(), "#c8e6c9")
            panel.btn_auto = self._btn([x + 0.11, 0.19, 0.10, 0.05], "Auto run", lambda e, p=panel: p.toggle_auto())
            self._btn([x + 0.22, 0.19, 0.10, 0.05], "Reset", lambda e, p=panel: p.reset())
            self._btn([x + 0.33, 0.19, 0.10, 0.05], "Run robot", lambda e, p=panel: p.run_robot(), "#f8bbd0")
        self._btn([0.04, 0.115, 0.17, 0.05], "New random maze", lambda e: self.new_maze(), "#ffe0b2")
        self._btn([0.22, 0.115, 0.09, 0.05], "Base maze 1", lambda e: self.apply_maze(SIMPLE_MAZE))
        self._btn([0.32, 0.115, 0.09, 0.05], "Base maze 2", lambda e: self.apply_maze(COMPLEX_MAZE))
        radio_ax = self.fig.add_axes([0.04, 0.005, 0.17, 0.10], frameon=False)
        self.radio = RadioButtons(radio_ax, list(DENSITIES), active=1)
        for lab in self.radio.labels:
            lab.set_fontsize(9)
        self.radio.on_clicked(lambda lab: setattr(self, "density", DENSITIES[lab]))
        self._widgets.append(self.radio)

    def new_maze(self):
        self.apply_maze(generate_maze(density=self.density))

    def apply_maze(self, layout):
        self.env = GridWorld(layout)
        L = shortest_path_length(layout)
        self.txt_maze.set_text(f"Maze: {len(self.env.obstacles)} obstacles, shortest path = {L} steps "
                               f"(best possible reward = {100 - (L - 1)})")
        self.vi.reset()
        self.pi.reset()


def main():
    app = App()
    if "--save" in sys.argv:
        for _ in range(6):
            app.vi.do_step()
        for _ in range(2):
            app.pi.do_step()
        for p in (app.vi, app.pi):
            p.rob, p.rob_path, p.rob_reward, p.rob_steps, p.rob_done = app.env.start, {app.env.start}, 0.0, 0, False
            for _ in range(40):
                if p.rob_done or p.pol[p.rob] < 0:
                    break
                p.moving = False
                s2, r, d, _ = app.env.step(p.rob, int(p.pol[p.rob]), app.rng)
                p.rob, p.rob_reward, p.rob_steps, p.rob_done = s2, p.rob_reward + r, p.rob_steps + 1, d
                p.rob_path.add(s2)
            p.draw()
        app.fig.savefig("figures/m2_interactive_preview.png", dpi=110)
        print("saved figures/m2_interactive_preview.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()

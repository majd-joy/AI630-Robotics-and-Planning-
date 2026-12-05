"""viz.py - plotting helpers: environment, value tables, policy arrows, curves, GIF."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
from env import ARROWS


def draw_grid(ax, env, path=None, title=""):
    ax.set_xlim(0, env.W)
    ax.set_ylim(env.H, 0)
    ax.set_aspect("equal")
    for s in range(env.n_states):
        r, c = env.rc(s)
        color = "white"
        if s in env.obstacles:
            color = "#37474f"
        elif s == env.start:
            color = "#a5d6a7"
        elif s == env.goal:
            color = "#ffe082"
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="#90a4ae"))
        if s == env.start:
            ax.text(c + .5, r + .5, "S", ha="center", va="center", fontsize=13, weight="bold")
        if s == env.goal:
            ax.text(c + .5, r + .5, "G", ha="center", va="center", fontsize=13, weight="bold")
    if path:
        xs = [env.rc(s)[1] + .5 for s in path]
        ys = [env.rc(s)[0] + .5 for s in path]
        ax.plot(xs, ys, "-o", color="#d81b60", lw=2, ms=4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def draw_values(ax, env, V, policy, title="", show_values=True):
    """Value table (colour + number) with policy arrows."""
    grid = np.full((env.H, env.W), np.nan)
    for s in env.free_states:
        r, c = env.rc(s)
        grid[r, c] = V[s]
    ax.imshow(np.ma.masked_invalid(grid), cmap="YlGnBu", aspect="equal",
              extent=(0, env.W, env.H, 0))
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    for s in range(env.n_states):
        r, c = env.rc(s)
        if s in env.obstacles:
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#37474f", edgecolor="white"))
            continue
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="white"))
        if s == env.goal:
            ax.text(c + .5, r + .5, "G", ha="center", va="center", fontsize=13, weight="bold")
            continue
        if policy is not None and policy[s] >= 0:
            dark = hi > lo and (V[s] - lo) / (hi - lo) > 0.55
            ax.text(c + .5, r + .42, ARROWS[int(policy[s])], ha="center", va="center", fontsize=15,
                    color="white" if dark else "#b71c1c")
        if show_values:
            ax.text(c + .5, r + .85, f"{V[s]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if (hi > lo and (V[s] - lo) / (hi - lo) > 0.55) else "black")
        if s == env.start:
            ax.add_patch(Rectangle((c, r), 1, 1, fill=False, edgecolor="#2e7d32", lw=2.5))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def format_value_table(env, V):
    lines = []
    for r in range(env.H):
        cells = []
        for c in range(env.W):
            s = r * env.W + c
            cells.append("  ####" if s in env.obstacles else f"{V[s]:6.1f}")
        lines.append(" ".join(cells))
    return "\n".join(lines)


def format_policy(env, policy):
    lines = []
    for r in range(env.H):
        row = ""
        for c in range(env.W):
            s = r * env.W + c
            row += "#" if s in env.obstacles else ("G" if s == env.goal else ARROWS[int(policy[s])])
            row += " "
        lines.append(row)
    return "\n".join(lines)


def format_q_table(env, Q):
    from env import ACTION_NAMES
    lines = ["state(row,col) |" + "".join(f"{n:>9}" for n in ACTION_NAMES) + " | best"]
    for s in env.decision_states:
        r, c = env.rc(s)
        best = ARROWS[int(np.argmax(Q[s]))]
        lines.append(f"({r},{c})".ljust(15) + "|" + "".join(f"{q:9.2f}" for q in Q[s]) + f" |  {best}")
    return "\n".join(lines)


def smooth(a, w):
    a = np.asarray(a, float)
    if w <= 1:
        return a
    c = np.cumsum(np.insert(a, 0, 0.0, axis=-1), axis=-1)
    out = np.empty_like(a)
    for i in range(a.shape[-1]):
        lo = max(0, i + 1 - w)
        out[..., i] = (c[..., i + 1] - c[..., lo]) / (i + 1 - lo)
    return out


def plot_mean_std(ax, x, arr, label, window=1, cumulative=False):
    arr = np.asarray(arr, float)
    if cumulative:
        arr = np.cumsum(arr, axis=1)
    else:
        arr = smooth(arr, window)
    m, s = np.nanmean(arr, 0), np.nanstd(arr, 0)
    ax.plot(x, m, label=label, lw=1.6)
    ax.fill_between(x, m - s, m + s, alpha=0.15)


def animate_path(env, path, filename, title=""):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    draw_grid(ax, env, title=title)
    robot = Circle((0, 0), 0.3, color="#d81b60")
    ax.add_patch(robot)
    trail, = ax.plot([], [], "-", color="#d81b60", alpha=.5, lw=2)
    xs = [env.rc(s)[1] + .5 for s in path]
    ys = [env.rc(s)[0] + .5 for s in path]

    def update(i):
        robot.center = (xs[i], ys[i])
        trail.set_data(xs[:i + 1], ys[:i + 1])
        return robot, trail

    ani = FuncAnimation(fig, update, frames=len(path), interval=300, blit=False)
    ani.save(filename, writer=PillowWriter(fps=4))
    plt.close(fig)

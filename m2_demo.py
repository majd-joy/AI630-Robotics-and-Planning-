"""
m2_demo.py - Milestone 2: environment and planning prototype.

Runs: (1) the grid-world simulation, (2) Value Iteration, (3) Policy Iteration,
(4) value tables and policy-arrow figures at selected iterations,
(5) a robot following the planned policy (figure + GIF).
Usage:  python m2_demo.py
"""
import os
import random
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import GridWorld, SIMPLE_MAZE, COMPLEX_MAZE, ACTION_NAMES, generate_maze, shortest_path_length
from dp import value_iteration, policy_iteration
from viz import draw_grid, draw_values, animate_path, format_value_table, format_policy

GAMMA = 0.95
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def follow_policy(env, policy, seed=0, max_steps=200):
    """Let the robot act with a fixed policy; returns visited states, total reward, collisions."""
    rng = random.Random(seed)
    s, path, total, col = env.start, [env.start], 0.0, 0
    for _ in range(max_steps):
        s, r, done, c = env.step(s, int(policy[s]), rng)
        path.append(s)
        total += r
        col += c
        if done:
            break
    return path, total, col


def main():
    out = []
    log = lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))

    # ---- 1. Environment (Task 1) -------------------------------------------
    env1, env2 = GridWorld(SIMPLE_MAZE), GridWorld(COMPLEX_MAZE)
    for name, e in [("Maze 1", env1), ("Maze 2", env2)]:
        log(f"{name}: {len(e.free_states)} free states, {len(e.obstacles)} obstacles, "
            f"4 actions, goal reachable = {e.is_connected()}")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
    draw_grid(axs[0], env1, title="Maze 1 (simple): S = start, G = goal, dark = obstacle")
    draw_grid(axs[1], env2, title="Maze 2 (complex)")
    fig.tight_layout()
    fig.savefig("figures/m2_environment.png", dpi=140)
    plt.close(fig)

    # ---- 2. MDP model check (Task 2) ---------------------------------------
    s = env1.start
    log("\nTransition model examples from the start cell (0,0), deterministic Maze 1:")
    for a in range(4):
        log(f"  action {ACTION_NAMES[a]:5s} -> {env1.P[(s, a)]}")
    stoch = GridWorld(SIMPLE_MAZE, slip=0.2)
    log("Stochastic version (slip 0.2), action Down from (0,0):")
    for p, s2, r, done, col in stoch.P[(s, 1)]:
        log(f"  prob {p:.1f} -> state {stoch.rc(s2)}, reward {r}, collision {col}")

    # ---- 3. Value Iteration (Task 3) ---------------------------------------
    t = time.perf_counter()
    V, pol_vi, it_vi, snaps = value_iteration(env1, GAMMA, snapshots=(1, 2, 3, 5, 10))
    t_vi = time.perf_counter() - t
    log(f"\nValue Iteration: converged after {it_vi} iterations ({t_vi * 1000:.1f} ms)")
    log("\nV(s) after iteration 1:\n" + format_value_table(env1, snaps[1][0]))
    log("\nV(s) after iteration 2:\n" + format_value_table(env1, snaps[2][0]))
    log("\nOptimal value function V*(s):\n" + format_value_table(env1, V))
    log("\nOptimal policy pi(s) (Value Iteration):\n" + format_policy(env1, pol_vi))
    shown = [1, 2, 5, 10, it_vi]
    fig, axs = plt.subplots(2, 3, figsize=(14, 9.6))
    axs = axs.ravel()
    axs[-1].axis("off")
    for ax, k in zip(axs, shown):
        v, p = snaps[k]
        draw_values(ax, env1, v, p, f"Value Iteration, iteration {k}")
    fig.tight_layout()
    fig.savefig("figures/m2_value_iteration.png", dpi=140)
    plt.close(fig)

    # ---- 4. Policy Iteration (Task 3) --------------------------------------
    t = time.perf_counter()
    V_pi, pol_pi, it_pi, snaps_pi = policy_iteration(env1, GAMMA)
    t_pi = time.perf_counter() - t
    log(f"\nPolicy Iteration: stable after {it_pi} iterations ({t_pi * 1000:.1f} ms)")
    for k in sorted(snaps_pi):
        v, p = snaps_pi[k]
        changed = "-" if k == 1 else int((snaps_pi[k][1] != snaps_pi[k - 1][1]).sum())
        log(f"  iteration {k}: V(start) of evaluated policy = {v[env1.start]:.1f}, "
            f"states whose action changed = {changed}")
    log("Optimal policy (Policy Iteration):\n" + format_policy(env1, pol_pi))
    log(f"Same V* as Value Iteration: {np.allclose(V, V_pi, atol=1e-4)}")
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 9.6))
    for ax, k in zip(axs.ravel(), sorted(snaps_pi)):
        v, p = snaps_pi[k]
        draw_values(ax, env1, v, p, f"Policy Iteration, iteration {k}")
    fig.tight_layout()
    fig.savefig("figures/m2_policy_iteration.png", dpi=140)
    plt.close(fig)

    # ---- 5. Robot follows the planned policy -------------------------------
    path, total, col = follow_policy(env1, pol_vi)
    log(f"\nRobot following the optimal policy in Maze 1: {len(path) - 1} steps, "
        f"total reward {total:.0f}, collisions {col}")
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    draw_grid(ax, env1, path, "Planned path (Value Iteration policy)")
    fig.savefig("figures/m2_planned_path.png", dpi=140)
    plt.close(fig)
    animate_path(env1, path, "figures/m2_robot_planned_path.gif", "Robot with planned policy")

    # Maze 2 and stochastic Maze 1 (to show the planner works on other settings)
    log("\nOther settings (Value Iteration):")
    for name, e in [("Maze 2, deterministic", env2), ("Maze 1, slip 0.2", stoch),
                    ("Maze 2, slip 0.2", GridWorld(COMPLEX_MAZE, slip=0.2))]:
        Vx, px, itx, _ = value_iteration(e, GAMMA, snapshots=())
        log(f"  {name}: {itx} iterations, V*(start) = {Vx[e.start]:.1f}")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.8))
    Vc, pc, _, _ = value_iteration(env2, GAMMA, snapshots=())
    draw_values(axs[0], env2, Vc, pc, "Maze 2: V* and policy (deterministic)")
    Vs, ps, _, _ = value_iteration(stoch, GAMMA, snapshots=())
    draw_values(axs[1], stoch, Vs, ps, "Maze 1: V* and policy (slip 0.2)")
    fig.tight_layout()
    fig.savefig("figures/m2_other_settings.png", dpi=140)
    plt.close(fig)

    # ---- 6. Generated mazes (the two mazes above are only base examples) ----
    log("\nGenerated mazes (generate_maze): the same planners solve any generated maze")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (density, seed) in zip(axs, [(0.15, 3), (0.25, 3), (0.35, 3)]):
        layout = generate_maze(density=density, seed=seed)
        e = GridWorld(layout)
        Vg, pg, itg, _ = value_iteration(e, GAMMA, snapshots=())
        Vp, pp, itp, _ = policy_iteration(e, GAMMA)
        path_g, total_g, col_g = follow_policy(e, pg)
        log(f"  density {density}, seed {seed}: {len(e.obstacles)} obstacles, shortest path "
            f"{shortest_path_length(layout)}, VI {itg} iterations, PI {itp} iterations, "
            f"robot reward {total_g:.0f}, same V*: {np.allclose(Vg, Vp, atol=1e-4)}")
        draw_values(ax, e, Vg, pg, f"Generated maze (density {density}, seed {seed})")
    fig.tight_layout()
    fig.savefig("figures/m2_generated_mazes.png", dpi=140)
    plt.close(fig)

    open("results/m2_output.txt", "w", encoding="utf-8").write("\n".join(out))


if __name__ == "__main__":
    main()

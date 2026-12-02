
import matplotlib.pyplot as plt
import msprime
import demesdraw
import numpy as np
from matplotlib.axes import Axes
import tskit

def plot_tree_on_ax(tree: tskit.Tree, ax: Axes, title: str = None, **kwargs):
    """
    Plots a single tskit.Tree on a given Matplotlib Axes object.

    This function manually draws the tree by calculating node positions
    and then plotting nodes and edges. This replaces the deprecated
    `draw_mpl` function from older tskit versions.

    Args:
        tree: The tskit.Tree object to plot.
        ax: The Matplotlib Axes object to draw on.
        title: An optional title for the subplot.
        **kwargs: Additional keyword arguments. Supported: 'node_color'.
    """
    pos = np.zeros((tree.num_nodes, 2))

    for i, u in enumerate(tree.samples()):
        pos[u, 0] = i

    for u in tree.nodes(order="postorder"):
        if not tree.is_sample(u):
            child_x_coords = [pos[c, 0] for c in tree.children(u)]
            if child_x_coords:
                pos[u, 0] = np.mean(child_x_coords)

    for u in tree.nodes():
        pos[u, 1] = tree.time(u)

    ax.set_ylim(0, tree.time(tree.root) * 1.05)
    ax.set_xlim(-0.5, len(list(tree.samples())) - 0.5)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Time Ago")

    for u in tree.nodes():
        if tree.parent(u) != tskit.NULL:
            parent_time = pos[tree.parent(u), 1]
            ax.plot(
                [pos[u, 0], pos[u, 0]],
                [pos[u, 1], parent_time],
                color='black', linewidth=1.0, zorder=1
            )

    for u in tree.nodes():
        if not tree.is_sample(u):
            children = tree.children(u)
            if children:
                min_child_x = min(pos[c, 0] for c in children)
                max_child_x = max(pos[c, 0] for c in children)
                ax.plot(
                    [min_child_x, max_child_x],
                    [pos[u, 1], pos[u, 1]],
                    color='black', linewidth=1.0, zorder=1
                )

    node_color = kwargs.get("node_color", "skyblue")
    ax.scatter(
        pos[:, 0], pos[:, 1],
        color=node_color, s=50, zorder=2, ec='black'
    )

    if title:
        ax.set_title(title)

def plot_demography(demography, log_time = True):
    graph = msprime.Demography.to_demes(demography)
    fig, ax = plt.subplots()
    demesdraw.tubes(graph, ax=ax, seed=1, log_time = log_time)
    plt.show()
    
"""
Plots piecewise constant size history. Must call plt.show() or plt.savefig() after one or more calls.
"""
def plot_size_history(Nt, max_t = None, color = 'k'):
    N = [u[0] for u in Nt]
    t = [u[1] for u in Nt]

    N = N[1:]
    t = np.log10(t[1:])

    for k in range(len(N) - 1):
        plt.plot([t[k], t[k + 1]], [N[k], N[k]], c = color)
        plt.plot([t[k + 1], t[k + 1]], [N[k], N[k + 1]], c = color)

    if max_t:
        plt.plot([t[-1], max_t], [N[-1], N[-1]], c = color)
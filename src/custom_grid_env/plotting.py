"""Matplotlib plots of the particle filter belief over the grid."""

from typing import Optional, Sequence, Tuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.contour import QuadContourSet
from mpl_toolkits.axes_grid1 import make_axes_locatable

#: Smoothing of the belief map in cells. At 0.3 the hills of neighbouring cells
#: stay separate, so the map does not suggest positions between cells or
#: across walls.
DEFAULT_BANDWIDTH = 0.3

#: Contour levels of the belief map. Values below the first level stay white.
PROBABILITY_LEVELS = np.array([0.02, *np.linspace(0.1, 1.0, 10)])


def position_probability_map(
    particles: np.ndarray,
    weights: np.ndarray,
    rows: int,
    cols: int,
    bandwidth: float = DEFAULT_BANDWIDTH,
    resolution: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooths the particle weights into a continuous map over the grid.

    The particles live on cell centres, so the weights are first summed per
    cell. Each cell then contributes a Gaussian hill whose peak equals the
    cell's probability. This is a Gaussian kernel density estimate scaled by
    ``2 * pi * bandwidth**2``: the value at a cell centre is (almost exactly)
    the probability that the agent is in that cell, which makes the colour
    scale readable as a probability from 0 to 1.

    Args:
        particles (np.ndarray): Particle positions of shape ``(n, 2)`` as
            integer ``(row, col)`` cells.
        weights (np.ndarray): Particle weights of shape ``(n,)``.
        rows (int): Number of grid rows.
        cols (int): Number of grid columns.
        bandwidth (float): Standard deviation of each hill, in cells.
        resolution (int): Sample points per cell along each axis.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Column coordinates, row
            coordinates (both as meshgrids) and the map values in ``[0, 1]``.

    Raises:
        ValueError: If the shapes do not match, a particle lies outside the
            grid, or the weights are negative or do not sum to a positive,
            finite value.
    """
    particles = np.asarray(particles)
    weights = np.asarray(weights, dtype=float)
    if particles.ndim != 2 or particles.shape[1] != 2:
        raise ValueError(f"particles must have shape (n, 2), got {particles.shape}.")
    if weights.shape != (len(particles),):
        raise ValueError(
            f"weights must have shape ({len(particles)},), got {weights.shape}."
        )
    particles = particles.astype(int)
    outside = (
        (particles[:, 0] < 0)
        | (particles[:, 0] >= rows)
        | (particles[:, 1] < 0)
        | (particles[:, 1] >= cols)
    )
    if outside.any():
        raise ValueError(
            f"Particles outside the {rows}x{cols} grid: "
            f"{particles[outside][:5].tolist()}"
        )
    total = weights.sum()
    if not np.isfinite(total) or total <= 0 or (weights < 0).any():
        raise ValueError("weights must be non-negative with a positive, finite sum.")

    cell_probs = np.zeros((rows, cols))
    np.add.at(cell_probs, (particles[:, 0], particles[:, 1]), weights / total)

    col_axis = np.linspace(-0.5, cols - 0.5, cols * resolution + 1)
    row_axis = np.linspace(-0.5, rows - 0.5, rows * resolution + 1)
    col_grid, row_grid = np.meshgrid(col_axis, row_axis)

    values = np.zeros_like(col_grid)
    for (row, col), prob in np.ndenumerate(cell_probs):
        if prob > 0:
            sq_dist = (col_grid - col) ** 2 + (row_grid - row) ** 2
            values += prob * np.exp(-sq_dist / (2 * bandwidth**2))

    # Overlapping tails can push a peak a hair above 1; keep it on the scale.
    return col_grid, row_grid, np.clip(values, 0.0, 1.0)


def plot_position_distribution(
    ax: Axes,
    particles: np.ndarray,
    weights: np.ndarray,
    rows: int,
    cols: int,
    walls_horizontal: Optional[np.ndarray] = None,
    walls_vertical: Optional[np.ndarray] = None,
    estimated_pos: Optional[Sequence[float]] = None,
    true_pos: Optional[Sequence[float]] = None,
    bandwidth: float = DEFAULT_BANDWIDTH,
    colorbar: bool = True,
) -> QuadContourSet:
    """Draws the particle filter belief as a contour plot over the grid.

    Filled contours show where the agent probably is, on a fixed scale from 0
    to 1 so that a spread-out belief looks pale and a confident one dark. Cell
    borders, walls, the estimated and the true position give orientation.

    Args:
        ax (Axes): The axes to draw on.
        particles (np.ndarray): Particle positions of shape ``(n, 2)`` as
            integer ``(row, col)`` cells.
        weights (np.ndarray): Particle weights of shape ``(n,)``.
        rows (int): Number of grid rows.
        cols (int): Number of grid columns.
        walls_horizontal (Optional[np.ndarray]): ``True`` at ``[r, c]`` for a
            wall between ``(r, c)`` and ``(r + 1, c)``.
        walls_vertical (Optional[np.ndarray]): ``True`` at ``[r, c]`` for a
            wall between ``(r, c)`` and ``(r, c + 1)``.
        estimated_pos (Optional[Sequence[float]]): Estimated ``(row, col)``,
            drawn as a red cross. The GUIs pass the most likely cell
            (``cell_pos``), the same position the agent uses.
        true_pos (Optional[Sequence[float]]): True ``(row, col)``, drawn as a
            green circle.
        bandwidth (float): Smoothing in cells, see ``position_probability_map``.
        colorbar (bool): Whether to add a colour bar next to the axes.

    Returns:
        QuadContourSet: The filled contours, e.g. for a custom colour bar.

    Raises:
        ValueError: If the particles or weights are invalid, see
            ``position_probability_map``.
    """
    col_grid, row_grid, values = position_probability_map(
        particles, weights, rows, cols, bandwidth
    )

    contours = ax.contourf(
        col_grid, row_grid, values, levels=PROBABILITY_LEVELS, cmap="Blues"
    )
    ax.contour(
        col_grid,
        row_grid,
        values,
        levels=PROBABILITY_LEVELS,
        colors="#08306b",
        linewidths=0.5,
        alpha=0.5,
    )

    # Cell borders lie at half-integer coordinates; cell centres are integers.
    for col in range(cols + 1):
        ax.axvline(col - 0.5, color="0.85", linewidth=0.8, zorder=0)
    for row in range(rows + 1):
        ax.axhline(row - 0.5, color="0.85", linewidth=0.8, zorder=0)
    _draw_walls(ax, walls_horizontal, walls_vertical)

    if estimated_pos is not None:
        ax.scatter(
            estimated_pos[1],
            estimated_pos[0],
            marker="X",
            s=150,
            color="#d62728",
            edgecolors="white",
            linewidths=1.5,
            zorder=5,
            label="Estimated position",
        )
    if true_pos is not None:
        ax.scatter(
            true_pos[1],
            true_pos[0],
            marker="o",
            s=110,
            facecolors="none",
            edgecolors="#2ca02c",
            linewidths=2.5,
            zorder=5,
            label="True position",
        )

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)  # row 0 at the top, as in the grid image
    ax.set_aspect("equal")
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Estimated Position (Particle Filter)")
    if estimated_pos is not None or true_pos is not None:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            frameon=False,
        )

    if colorbar:
        # A dedicated axes next to the plot keeps the colour bar exactly as tall
        # as the (square-celled) plot.
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.15)
        cbar = ax.figure.colorbar(contours, cax=cax)
        cbar.set_label("Probability of the cell")
        cbar.set_ticks(np.linspace(0.0, 1.0, 6))
    return contours


def _draw_walls(
    ax: Axes,
    walls_horizontal: Optional[np.ndarray],
    walls_vertical: Optional[np.ndarray],
) -> None:
    """Draws the walls of the grid as thick black lines.

    Args:
        ax (Axes): The axes to draw on.
        walls_horizontal (Optional[np.ndarray]): Walls below cell ``[r, c]``.
        walls_vertical (Optional[np.ndarray]): Walls right of cell ``[r, c]``.
    """
    segments = []
    if walls_horizontal is not None:
        for row, col in np.argwhere(walls_horizontal):
            segments.append([(col - 0.5, row + 0.5), (col + 0.5, row + 0.5)])
    if walls_vertical is not None:
        for row, col in np.argwhere(walls_vertical):
            segments.append([(col + 0.5, row - 0.5), (col + 0.5, row + 0.5)])
    if segments:
        ax.add_collection(
            LineCollection(segments, colors="black", linewidths=3, zorder=4)
        )

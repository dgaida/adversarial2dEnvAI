"""Tests for the contour plot of the particle filter belief."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.contour import QuadContourSet  # noqa: E402

from custom_grid_env.plotting import (  # noqa: E402
    plot_position_distribution,
    position_probability_map,
)

ROWS, COLS = 4, 5


def _value_at(cols, rows, values, row, col):
    """Returns the map value at the sample point closest to (row, col)."""
    idx = np.unravel_index(
        np.argmin((cols - col) ** 2 + (rows - row) ** 2), values.shape
    )
    return values[idx]


def test_peak_equals_cell_probability():
    particles = np.array([[1, 2]] * 3 + [[3, 4]])
    weights = np.ones(4)
    cols, rows, values = position_probability_map(particles, weights, ROWS, COLS)

    assert _value_at(cols, rows, values, 1, 2) == pytest.approx(0.75, abs=0.01)
    assert _value_at(cols, rows, values, 3, 4) == pytest.approx(0.25, abs=0.01)
    assert _value_at(cols, rows, values, 0, 0) == pytest.approx(0.0, abs=1e-6)
    assert values.max() <= 1.0


def test_weights_are_respected():
    particles = np.array([[0, 0], [2, 2]])
    cols, rows, values = position_probability_map(
        particles, np.array([0.9, 0.1]), ROWS, COLS
    )
    assert _value_at(cols, rows, values, 0, 0) == pytest.approx(0.9, abs=0.01)
    assert _value_at(cols, rows, values, 2, 2) == pytest.approx(0.1, abs=0.01)


def test_map_covers_whole_cells_including_the_border():
    # Cell centres are integers, so the map must reach from -0.5 to n - 0.5;
    # otherwise particles in the last row/column are cut in half.
    cols, rows, values = position_probability_map(
        np.array([[3, 4]]), np.ones(1), ROWS, COLS
    )
    assert cols.min() == -0.5 and cols.max() == COLS - 0.5
    assert rows.min() == -0.5 and rows.max() == ROWS - 0.5
    assert _value_at(cols, rows, values, 3, 4) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    "particles, weights, message",
    [
        (np.array([[4, 0]]), np.ones(1), "outside"),
        # A negative index would silently wrap around to the last row.
        (np.array([[-1, 0]]), np.ones(1), "outside"),
        (np.array([[0, 0], [1, 1]]), np.ones(3), "weights must have shape"),
        (np.array([0, 0]), np.ones(1), "particles must have shape"),
        (np.array([[0, 0]]), np.zeros(1), "positive, finite sum"),
        (np.array([[0, 0]]), np.array([np.nan]), "positive, finite sum"),
        (np.array([[0, 0], [1, 1]]), np.array([2.0, -1.0]), "non-negative"),
    ],
)
def test_invalid_input_is_rejected(particles, weights, message):
    with pytest.raises(ValueError, match=message):
        position_probability_map(particles, weights, ROWS, COLS)


def test_colorbar_gets_its_own_axes():
    # Regression: fig.colorbar(im, ax2) passed ax2 as `cax`, so the colour bar
    # was drawn over the contour plot and hid it completely.
    fig, ax = plt.subplots()
    contours = plot_position_distribution(
        ax,
        particles=np.array([[1, 1], [1, 2]]),
        weights=np.ones(2),
        rows=ROWS,
        cols=COLS,
        estimated_pos=[1.0, 1.5],
        true_pos=[1, 1],
    )

    assert isinstance(contours, QuadContourSet)
    assert contours.axes is ax
    assert len(fig.axes) == 2
    cbar_ax = next(a for a in fig.axes if a is not ax)
    assert cbar_ax.get_ylabel() == "Probability of the cell"
    assert ax.get_title() == "Estimated Position (Particle Filter)"
    assert ax.get_xlim() == (-0.5, COLS - 0.5)
    assert ax.get_ylim() == (ROWS - 0.5, -0.5)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Estimated position", "True position"]
    plt.close(fig)


def test_walls_are_drawn_on_cell_borders():
    walls_h = np.zeros((ROWS, COLS), dtype=bool)
    walls_v = np.zeros((ROWS, COLS), dtype=bool)
    walls_h[0, 3] = True  # between (0, 3) and (1, 3)
    walls_v[2, 1] = True  # between (2, 1) and (2, 2)

    fig, ax = plt.subplots()
    plot_position_distribution(
        ax,
        np.array([[0, 0]]),
        np.ones(1),
        ROWS,
        COLS,
        walls_horizontal=walls_h,
        walls_vertical=walls_v,
        colorbar=False,
    )
    walls = [c for c in ax.collections if isinstance(c, LineCollection)][-1]
    segments = sorted(tuple(map(tuple, s)) for s in walls.get_segments())
    assert segments == [
        ((1.5, 1.5), (1.5, 2.5)),
        ((2.5, 0.5), (3.5, 0.5)),
    ]
    assert len(fig.axes) == 1
    plt.close(fig)


def test_gui_shows_contour_plot():
    pytest.importorskip("ipywidgets")
    from custom_grid_env import colab_gui

    figures = []
    original_display = colab_gui.display
    colab_gui.display = lambda *objs, **kwargs: figures.extend(
        o for o in objs if hasattr(o, "axes")
    )
    try:
        gui = colab_gui.PFColabGUI()
        gui._update_display()
    finally:
        colab_gui.display = original_display

    fig = figures[-1]
    belief_ax = next(
        a for a in fig.axes if a.get_title() == "Estimated Position (Particle Filter)"
    )
    assert any(isinstance(c, QuadContourSet) for c in belief_ax.collections)
    # The red cross marks the most likely cell, like "Est. Pos" in the grid
    # image and the position agents use with "Agent Knowledge: estimated".
    cell_pos = gui.interface.pf.get_estimated_position()["cell_pos"]
    markers = {c.get_label(): c.get_offsets()[0] for c in belief_ax.collections}
    cross, circle = markers["Estimated position"], markers["True position"]
    assert tuple(cross) == (cell_pos[1], cell_pos[0])
    assert tuple(circle) == (
        gui.interface.env.agent_pos[1],
        gui.interface.env.agent_pos[0],
    )
    # Grid image, belief plot and its colour bar.
    assert len(fig.axes) == 3

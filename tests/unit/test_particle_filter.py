import numpy as np
from custom_grid_env.particle_filter import ParticleFilter
from custom_grid_env.env import CustomGridEnv


def test_particle_filter_init():
    pf = ParticleFilter(rows=4, cols=5, num_particles=100)
    assert len(pf.particles) == 100
    assert len(pf.weights) == 100
    assert np.allclose(np.sum(pf.weights), 1.0)


def test_particle_filter_predict():
    env = CustomGridEnv()
    # Test all four directions
    for action, expected in [(0, [0, 1]), (1, [1, 2]), (2, [0, 3]), (3, [0, 2])]:
        pf = ParticleFilter(rows=env.rows, cols=env.cols, num_particles=10)
        if action == 3:
            pf.particles = [[1, 2]] * 10
        else:
            pf.particles = [[0, 2]] * 10
        pf.predict(
            action=action,
            slip_prob=0.0,
            slip_type="perpendicular",
            env_is_move_valid_fn=env._is_move_valid,
        )
        for p in pf.particles:
            assert p == expected


def test_particle_filter_predict_slipping():
    # Perpendicular slip with dummy valid movement function
    pf = ParticleFilter(rows=10, cols=10, num_particles=100)
    pf.particles = [[5, 5]] * 100
    # Move DOWN (1), but slip with 1.0 prob. Perpendicular directions for 1 (down) are 0 (left: col - 1) and 2 (right: col + 1).
    pf.predict(
        action=1,
        slip_prob=1.0,
        slip_type="perpendicular",
        env_is_move_valid_fn=lambda x, y: True,
    )
    for p in pf.particles:
        assert p in [[5, 4], [5, 6]]

    # Longitudinal slip: 50% stay in place [5, 5], 50% move twice down [7, 5]
    pf2 = ParticleFilter(rows=10, cols=10, num_particles=100)
    pf2.particles = [[5, 5]] * 100
    pf2.predict(
        action=1,
        slip_prob=1.0,
        slip_type="longitudinal",
        env_is_move_valid_fn=lambda x, y: True,
    )
    for p in pf2.particles:
        assert p in [[5, 5], [7, 5]]


def test_particle_filter_update_color():
    env = CustomGridEnv()
    pf = ParticleFilter(rows=env.rows, cols=env.cols, num_particles=3)
    pf.particles = [[0, 0], [0, 1], [0, 2]]  # [0,0] is Green (2), [0,1] is Red (1)
    pf.weights = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

    # Measurement is Green (2)
    pf.update({"color_measurement": 2}, "color", env.grid, [])
    # Particle at [0,0] matches, so its weight should be higher
    assert pf.weights[0] > pf.weights[1]
    assert np.allclose(np.sum(pf.weights), 1.0)

    # Test update color mismatches too
    pf2 = ParticleFilter(rows=env.rows, cols=env.cols, num_particles=2)
    pf2.particles = [[0, 0], [0, 1]]
    pf2.weights = np.array([0.5, 0.5])
    # Give mismatched measurement color (e.g. 99)
    pf2.update({"color_measurement": 99}, "color", env.grid, [])
    assert np.allclose(np.sum(pf2.weights), 1.0)


def test_particle_filter_update_cnn():
    env = CustomGridEnv()
    pf = ParticleFilter(rows=env.rows, cols=env.cols, num_particles=3)
    # Put a dog, a flower, and a background/nothing item
    env.grid[0, 0]["items"] = ["dog"]
    env.grid[0, 1]["items"] = ["flower"]
    env.grid[0, 2]["items"] = []

    pf.particles = [[0, 0], [0, 1], [0, 2]]
    pf.weights = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

    cnn_class_names = ["dog", "flower", "background"]
    # Measurement cnn_probs maps to dog high prob (e.g. [0.9, 0.05, 0.05])
    pf.update({"cnn_probs": [0.9, 0.05, 0.05]}, "cnn", env.grid, cnn_class_names)
    # Dog particle [0,0] should have highest weight
    assert pf.weights[0] > pf.weights[1]
    assert pf.weights[0] > pf.weights[2]


def test_particle_filter_update_zero_weight_fallback():
    env = CustomGridEnv()
    pf = ParticleFilter(rows=env.rows, cols=env.cols, num_particles=2)
    pf.particles = [[0, 0], [0, 1]]
    pf.weights = np.array([0.0, 0.0])  # sum is 0

    pf.update({"color_measurement": 2}, "color", env.grid, [])
    # Should fall back to uniform weights
    assert np.allclose(pf.weights, [0.5, 0.5])


def test_particle_filter_get_estimated_position():
    pf = ParticleFilter(rows=3, cols=3, num_particles=3)
    pf.particles = [[0, 0], [1, 1], [2, 2]]
    pf.weights = np.array([0.1, 0.8, 0.1])

    est = pf.get_estimated_position()
    assert est["cell_pos"] == [1, 1]
    assert np.allclose(est["float_pos"], [1.0, 1.0])

    # Get particles
    assert pf.get_particles() == pf.particles


def test_particle_filter_resample():
    pf = ParticleFilter(rows=4, cols=5, num_particles=100)
    pf.weights = np.zeros(100)
    pf.weights[0] = 1.0  # Only the first particle has weight
    pf.particles[0] = [1, 1]

    pf.resample()
    for p in pf.particles:
        assert p == [1, 1]


def _run_filter(seed):
    env = CustomGridEnv(slip_probability=0.3)
    env.reset(seed=0)
    pf = ParticleFilter(
        rows=env.rows, cols=env.cols, num_particles=50, rng=np.random.default_rng(seed)
    )
    states = [list(map(list, pf.particles))]
    for action in [1, 2, 2, 3]:
        pf.predict(action, env.slip_probability, "perpendicular", env._is_move_valid)
        pf.weights = np.linspace(1.0, 2.0, pf.num_particles)
        pf.weights /= pf.weights.sum()
        pf.resample()
        states.append(list(map(list, pf.particles)))
    return states


def test_particle_filter_rng_is_reproducible():
    assert _run_filter(seed=3) == _run_filter(seed=3)
    assert _run_filter(seed=3) != _run_filter(seed=4)

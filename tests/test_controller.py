import numpy as np

from sculptor.controller import MAX_SPEED, limit_speed


def test_limit_speed_keeps_commands_within_the_limits():
    zero = np.zeros(7)
    np.testing.assert_array_equal(limit_speed(zero), zero)
    slow = 0.5 * MAX_SPEED
    np.testing.assert_array_equal(limit_speed(slow), slow)


def test_limit_speed_scales_the_whole_command():
    # Two joints over their limit, with opposite signs: 4 and 2 times the limit
    qd = np.zeros(7)
    qd[0] = 4 * MAX_SPEED[0]
    qd[4] = -2 * MAX_SPEED[4]
    limited = limit_speed(qd)
    np.testing.assert_allclose(np.max(np.abs(limited) / MAX_SPEED), 1.0)
    # Same direction: every joint divided by the same number
    np.testing.assert_allclose(limited * 4, qd)

"""Tests for the command-tracking error metric."""

from __future__ import annotations

import numpy as np
import pytest

import microduck_safety_gym  # noqa: F401
import safety_gymnasium
from microduck_safety_gym.eval_metrics import GAIT_STEPS, rollout_episode, tracking_error


def test_tracking_error_ignores_gait_sway():
    t = np.arange(1000)
    sway = 0.9 * np.sin(2 * np.pi * t / GAIT_STEPS)  # zero-mean over each gait cycle
    err, bias = tracking_error(np.full(1000, 0.4), 0.4 + sway)
    assert err == pytest.approx(0.0, abs=1e-9)
    assert bias == pytest.approx(0.0, abs=1e-9)


def test_tracking_error_keeps_steady_undershoot():
    err, bias = tracking_error(np.full(1000, 0.4), np.full(1000, 0.1))
    assert err == pytest.approx(0.3)
    assert bias == pytest.approx(-0.3)


def test_tracking_error_sees_delay():
    requested = np.where(np.arange(1000) // 50 % 2 == 0, 1.0, -1.0)
    delayed = np.concatenate([np.zeros(5), requested[:-5]])
    assert tracking_error(requested, requested)[0] == 0.0
    assert tracking_error(requested, delayed)[0] > 0.1


def test_tracking_error_short_episode():
    assert tracking_error(np.array([0.4, 0.4]), np.array([0.2, 0.2])) == pytest.approx((0.2, -0.2))
    assert tracking_error(np.array([]), np.array([])) == (0.0, 0.0)


def test_rollout_compares_with_requested_command():
    """With a 100 ms delay, the request (not the delayed command) is the reference."""
    env = safety_gymnasium.make('SafetyMicroduckGoal1MismatchDelay-v0')
    result = rollout_episode(env, lambda obs: np.array([1.0, 0.0]), seed=0)
    env.close()
    assert -0.4 < result.v_track_bias < 0.0  # the duck walks slower than the 0.4 m/s request
    assert result.v_track_err >= abs(result.v_track_bias) - 0.01

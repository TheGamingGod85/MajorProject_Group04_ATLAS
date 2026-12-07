"""
test_experiment.py — Integration tests verifying the 5 experiment requirements under pytest.
"""

from major_browser_agent.experiments.run_experiment import (
    run_test_1,
    run_test_2,
    run_test_3,
    run_test_4,
    run_test_5,
)


def test_experiment_1_basic_browser_task():
    assert run_test_1() is True


def test_experiment_2_multi_step_browser_task():
    assert run_test_2() is True


def test_experiment_3_approval_gated_task():
    assert run_test_3() is True


def test_experiment_4_failure_and_honest_verification():
    assert run_test_4() is True


def test_experiment_5_standalone_compatibility():
    assert run_test_5() is True

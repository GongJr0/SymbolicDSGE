from __future__ import annotations

import numpy as np
import pytest

from SymbolicDSGE._ckernels.monte_carlo._arenas import (
    MC_NOT_RUN,
    allocate_arenas,
)
from SymbolicDSGE._ckernels.monte_carlo._runner import (
    payload_step,
    run,
    transform_step,
)
from SymbolicDSGE.monte_carlo.allocation import ArenaSize, StepBufferPlan
from SymbolicDSGE.monte_carlo.custom_op import NumbaCustomFunc
from SymbolicDSGE.monte_carlo.native_lowering import FloatInputBinding


def _plan(name: str, n_float_in: int, n_float_out: int) -> dict[str, StepBufferPlan]:
    return {
        name: StepBufferPlan(
            name=name,
            input_size=ArenaSize(n_float_in, 0),
            output_size=ArenaSize(n_float_out, 0),
            out_fields={},
            n_retain=-1,
        )
    }


def _source_and_passthrough_plan(
    producer_n_float_out: int,
    passthrough_n_float: int,
) -> dict[str, StepBufferPlan]:
    return {
        "payload": StepBufferPlan(
            name="payload",
            input_size=ArenaSize(0, 0),
            output_size=ArenaSize(producer_n_float_out, 0),
            out_fields={},
            n_retain=-1,
        ),
        "pass": StepBufferPlan(
            name="pass",
            input_size=ArenaSize(passthrough_n_float, 0),
            output_size=ArenaSize(passthrough_n_float, 0),
            out_fields={},
            n_retain=-1,
        ),
    }


def _payload_and_log_plan(
    payload_n_retain: int, log_n_retain: int
) -> dict[str, StepBufferPlan]:
    return {
        "payload": StepBufferPlan(
            name="payload",
            input_size=ArenaSize(0, 0),
            output_size=ArenaSize(1, 0),
            out_fields={},
            n_retain=payload_n_retain,
        ),
        "log": StepBufferPlan(
            name="log",
            input_size=ArenaSize(1, 0),
            output_size=ArenaSize(1, 0),
            out_fields={},
            n_retain=log_n_retain,
        ),
    }


def _log_of_payload() -> FloatInputBinding:
    return FloatInputBinding(
        source_step_idx=0,
        source_offset=0,
        source_row_stride=1,
        row_start=0,
        n_rows=1,
        columns=np.array([0], dtype=np.int64),
        target_offset=0,
        target_row_stride=1,
    )


def _numba_first_difference(sample, output):
    output[:] = sample[1:] - sample[:-1]
    return 0


def test_runner_lowers_arenas_and_retains_batched_payload_rows() -> None:
    payload = np.arange(10.0).reshape(5, 2, 1)
    allocation = allocate_arenas(_plan("payload", 0, 2), 5, n_jobs=2)

    result = run(allocation, [payload_step("payload", payload)])

    assert result.status == 0
    assert result.halt_rep_idx == -1
    np.testing.assert_array_equal(
        allocation.steps["payload"].float_retained,
        payload.reshape(5, 2),
    )
    assert allocation.step_status_by_rep.tolist() == [[0]] * 5


@pytest.mark.parametrize("n_jobs", (1, 3))
@pytest.mark.parametrize(
    ("n_retain", "expected_reps"),
    [
        (-1, [0, 1, 2, 3, 4]),
        (0, []),
        (1, [0]),
        (3, [0, 2, 4]),
        (4, [0, 1, 2, 4]),
    ],
)
def test_runner_retains_evenly_spaced_replications_in_order(
    n_retain: int, expected_reps: list[int], n_jobs: int
) -> None:
    # Each replication's payload is its own index, so a retained row names the
    # replication it came from. Three workers split five replications so that
    # retained rows start mid-region for every worker past the first.
    payload = np.arange(5.0).reshape(5, 1, 1)
    plan = _plan("payload", 0, 1)
    plan["payload"] = plan["payload"]._replace(n_retain=n_retain)
    allocation = allocate_arenas(plan, 5, n_jobs=n_jobs)

    result = run(allocation, [payload_step("payload", payload)])

    assert result.status == 0
    assert result.retained_reps["payload"].tolist() == expected_reps
    np.testing.assert_array_equal(
        allocation.steps["payload"].float_retained[: len(expected_reps), 0],
        expected_reps,
    )


def test_runner_compacts_retained_rows_across_workers_around_failures() -> None:
    # Two workers' regions each lose a replication to a log of a non-positive
    # value, so every region after the first has to move down to close the gap.
    values = np.array([1.0, -1.0, -1.0, 4.0, 5.0, 6.0])
    allocation = allocate_arenas(_payload_and_log_plan(-1, -1), values.size, n_jobs=3)

    result = run(
        allocation,
        [
            payload_step("payload", values.reshape(-1, 1, 1)),
            transform_step("log", "log", 1, 1),
        ],
        [(), (_log_of_payload(),)],
    )

    kept = [0, 3, 4, 5]
    assert result.status == 0
    assert result.retained_reps["payload"].tolist() == list(range(values.size))
    assert result.retained_reps["log"].tolist() == kept
    np.testing.assert_allclose(
        allocation.steps["log"].float_retained[: len(kept), 0],
        np.log(values[kept]),
    )
    assert (allocation.step_status_by_rep[[1, 2], 1] != 0).all()


def test_runner_profiles_step_work_per_worker_and_wall_time() -> None:
    payload = np.arange(10.0).reshape(5, 2, 1)
    allocation = allocate_arenas(_plan("payload", 0, 2), 5, n_jobs=2)

    result = run(
        allocation,
        [payload_step("payload", payload)],
        profile_steps=True,
    )

    assert result.status == 0
    assert result.wall_elapsed_s > 0.0
    assert result.step_elapsed_s_by_worker.shape == (2, 1)
    assert result.step_counts_by_worker.shape == (2, 1)
    assert result.step_failures_by_worker.shape == (2, 1)
    assert result.step_elapsed_s_by_worker.min() >= 0.0
    assert result.step_counts_by_worker.sum() == 5
    assert result.step_failures_by_worker.sum() == 0


def test_runner_passes_null_for_zero_width_optional_integer_output() -> None:
    allocation = allocate_arenas(_plan("log", 4, 4), 3, n_jobs=2)
    allocation.steps["log"].float_in_work[:] = np.array(
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]
    )

    result = run(allocation, [transform_step("log", "log", 2, 2)])

    assert result.status == 0
    np.testing.assert_allclose(
        allocation.steps["log"].float_retained,
        np.log(np.array([[1.0, 2.0, 3.0, 4.0]] * 3)),
    )


def test_runner_calls_numba_user_transform() -> None:
    allocation = allocate_arenas(_plan("custom", 6, 4), 3, n_jobs=2)
    allocation.steps["custom"].float_in_work[:] = np.arange(6.0)
    callback = NumbaCustomFunc(_numba_first_difference)

    result = run(
        allocation,
        [
            transform_step(
                "custom",
                "custom",
                3,
                2,
                function_address=callback.address,
                backing=callback,
                output_n=2,
                output_p=2,
            )
        ],
    )

    assert result.status == 0
    np.testing.assert_allclose(
        allocation.steps["custom"].float_retained,
        [[2.0, 2.0, 2.0, 2.0]] * 3,
    )


def test_runner_passthrough_copies_every_bound_column() -> None:
    sample = np.arange(12.0).reshape(4, 3)
    n_rows, n_columns = sample.shape
    allocation = allocate_arenas(
        _source_and_passthrough_plan(sample.size, sample.size), 3, n_jobs=2
    )
    binding = FloatInputBinding(
        source_step_idx=0,
        source_offset=0,
        source_row_stride=n_columns,
        row_start=0,
        n_rows=n_rows,
        columns=np.arange(n_columns, dtype=np.int64),
        target_offset=0,
        target_row_stride=n_columns,
    )

    result = run(
        allocation,
        [
            payload_step("payload", sample),
            transform_step("pass", "passthrough", n_rows, n_columns),
        ],
        [(), (binding,)],
    )

    assert result.status == 0
    np.testing.assert_array_equal(
        allocation.steps["pass"].float_retained,
        np.tile(sample.reshape(1, -1), (3, 1)),
    )


def test_runner_passthrough_narrows_to_the_selected_columns() -> None:
    sample = np.arange(12.0).reshape(4, 3)
    n_rows, n_columns = sample.shape
    selected = np.array([0, 2], dtype=np.int64)
    allocation = allocate_arenas(
        _source_and_passthrough_plan(sample.size, n_rows * selected.size),
        3,
        n_jobs=2,
    )
    binding = FloatInputBinding(
        source_step_idx=0,
        source_offset=0,
        source_row_stride=n_columns,
        row_start=0,
        n_rows=n_rows,
        columns=selected,
        target_offset=0,
        target_row_stride=selected.size,
    )

    result = run(
        allocation,
        [
            payload_step("payload", sample),
            transform_step("pass", "passthrough", n_rows, selected.size),
        ],
        [(), (binding,)],
    )

    assert result.status == 0
    np.testing.assert_array_equal(
        allocation.steps["pass"].float_retained,
        np.tile(sample[:, selected].reshape(1, -1), (3, 1)),
    )

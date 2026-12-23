from __future__ import annotations

from dataclasses import fields

import pandas as pd

from spacex_falcon import saved


def test_saved_experiments_are_loaded_unchanged(tmp_path, launch_data, experiment_results):
    saved.save_experiments(experiment_results, launch_data, tmp_path)
    loaded = saved.load_saved_experiments(launch_data, tmp_path)

    assert loaded is not None
    for field in fields(loaded):
        pd.testing.assert_frame_equal(
            getattr(loaded, field.name),
            getattr(experiment_results, field.name).reset_index(drop=True),
            check_dtype=False,
            rtol=1e-9,
        )


def test_saved_experiments_are_ignored_when_out_of_date(
    tmp_path, monkeypatch, launch_data, experiment_results
):
    assert saved.load_saved_experiments(launch_data, tmp_path) is None
    saved.save_experiments(experiment_results, launch_data, tmp_path)

    changed = launch_data.assign(PayloadMass=launch_data["PayloadMass"] + 1)
    assert saved.load_saved_experiments(changed, tmp_path) is None

    monkeypatch.setattr(saved, "code_fingerprint", lambda: "another version")
    assert saved.load_saved_experiments(launch_data, tmp_path) is None

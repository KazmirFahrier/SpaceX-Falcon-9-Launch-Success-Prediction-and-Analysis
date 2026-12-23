from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from spacex_falcon import data as data_module
from spacex_falcon.data import DataValidationError, load_launch_data, validate_launch_data


@pytest.fixture
def cache_path(tmp_path, monkeypatch):
    path = tmp_path / "cache" / "launches.csv"
    monkeypatch.setenv("SPACEX_DATA_CACHE", str(path))
    return path


def _serve(monkeypatch, content: bytes) -> None:
    response = SimpleNamespace(content=content, raise_for_status=lambda: None)
    monkeypatch.setattr(data_module.requests, "get", lambda *_args, **_options: response)


def test_validation_normalizes_and_orders_rows(launch_data):
    shuffled = launch_data.sample(frac=1, random_state=7)

    result = validate_launch_data(shuffled)

    assert result["FlightNumber"].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(result["Date"])
    assert set(result["Class"].unique()) == {0, 1}


def test_validation_rejects_missing_columns(launch_data):
    with pytest.raises(DataValidationError, match="PayloadMass"):
        validate_launch_data(launch_data.drop(columns="PayloadMass"))


def test_loads_local_csv(tmp_path, launch_data):
    path = tmp_path / "launches.csv"
    launch_data.to_csv(path, index=False)

    result = load_launch_data(path)

    assert len(result) == len(launch_data)


def test_download_is_checked_and_cached(cache_path, monkeypatch, launch_data):
    content = launch_data.to_csv(index=False).encode()
    monkeypatch.setattr(data_module, "DATA_SHA256", sha256(content).hexdigest())
    _serve(monkeypatch, content)

    assert len(load_launch_data()) == len(launch_data)
    assert cache_path.read_bytes() == content


def test_changed_download_is_rejected(cache_path, monkeypatch):
    _serve(monkeypatch, b"something else")

    with pytest.raises(RuntimeError, match="remote dataset has changed"):
        load_launch_data()
    assert not cache_path.exists()


def test_changed_cache_is_rejected(cache_path, launch_data):
    cache_path.parent.mkdir()
    launch_data.to_csv(cache_path, index=False)

    with pytest.raises(RuntimeError, match="is not the pinned dataset"):
        load_launch_data()


def test_network_failure_is_reported_as_one(cache_path, monkeypatch):
    def fail(*_args, **_options):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(data_module.requests, "get", fail)

    with pytest.raises(RuntimeError, match="Could not download"):
        load_launch_data()


def test_invalid_download_is_reported_as_invalid(cache_path, monkeypatch, launch_data):
    content = launch_data.drop(columns="Orbit").to_csv(index=False).encode()
    monkeypatch.setattr(data_module, "DATA_SHA256", sha256(content).hexdigest())
    _serve(monkeypatch, content)

    with pytest.raises(DataValidationError, match="Orbit"):
        load_launch_data()

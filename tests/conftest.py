import sys

import pytest

from packedjit import data, engine


@pytest.fixture(scope="session")
def cat(tmp_path_factory):
    out = tmp_path_factory.mktemp("sf001")
    return data.prepare(out, sf=0.01, chunk_shift=8)


@pytest.fixture(scope="session")
def sorted_cat(tmp_path_factory):
    out = tmp_path_factory.mktemp("sf001_sorted")
    return data.prepare(out, sf=0.01, chunk_shift=8, order="sorted:l_shipdate")


@pytest.fixture(scope="session")
def duck(cat):
    con = data.connect_source(cat)
    yield con
    con.close()


@pytest.fixture
def fake_gpu(monkeypatch):
    import fake_cupy

    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setattr(engine, "_gpu", None)
    fake_cupy.launches.clear()
    yield fake_cupy
    engine._gpu = None

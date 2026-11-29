import pytest

from packedjit import data


@pytest.fixture(scope="session")
def cat(tmp_path_factory):
    """TPC-H lineitem at scale factor 0.01, with 256-row chunks."""
    out = tmp_path_factory.mktemp("sf001")
    return data.prepare(out, sf=0.01, chunk_shift=8)


@pytest.fixture(scope="session")
def duck(cat):
    con = data.connect_source(cat)
    yield con
    con.close()

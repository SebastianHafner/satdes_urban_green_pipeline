import pytest

from urban_green.maxndvi import scenes


@pytest.fixture(autouse=True)
def _no_stac_network(monkeypatch):
    """Tests never query the DES STAC catalogue; by default no scene lacks the DN offset."""
    monkeypatch.setattr(scenes, "no_offset_dates", lambda geom, crs, start, end: [])

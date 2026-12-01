import datetime as dt

import pytest

from urban_green.maxndvi import scenes


@pytest.fixture(autouse=True)
def _no_stac_network(monkeypatch):
    """Tests never query the DES STAC catalogue; by default no scene lacks the DN offset."""
    monkeypatch.setattr(scenes, "no_offset_dates", lambda geom, crs, start, end: [])
    # ... and every day has a usable scene.
    monkeypatch.setattr(
        scenes,
        "usable_dates",
        lambda geom, crs, start, end, cloud: [
            dt.date.fromisoformat(start) + dt.timedelta(days=i)
            for i in range((dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days)
        ],
    )

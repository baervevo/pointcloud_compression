from pathlib import Path

import pytest

from generate_terrain_data import main
from rangeimage.terrain import DEFAULT_GAZEBO_SIMULATION_ROOT

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


@requires_gazebo_simulation
def test_main_writes_figures_for_each_requested_world(tmp_path):
    paths = main(
        worlds=("erc2026",),
        output_dir=str(tmp_path),
        samples_per_world=2,
        width=80,
        height=16,
        seed=0,
    )
    assert len(paths) > 0
    for p in paths:
        path = Path(p)
        assert path.exists()
        assert path.stat().st_size > 0

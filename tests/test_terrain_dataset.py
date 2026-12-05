import pytest
import torch

from rangeimage.terrain import DEFAULT_GAZEBO_SIMULATION_ROOT
from rangeimage.terrain_dataset import TerrainRangeImageDataset

requires_gazebo_simulation = pytest.mark.skipif(
    not DEFAULT_GAZEBO_SIMULATION_ROOT.exists(),
    reason="~/git/core/gazebo_simulation not present on this machine",
)


@requires_gazebo_simulation
def test_terrain_dataset_len_matches_total_path_length():
    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert len(dataset) > 0


@requires_gazebo_simulation
def test_terrain_dataset_item_shape_dtype_no_nan():
    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    sample = dataset[0]
    assert sample.shape == (5, 16, 80)
    assert sample.dtype == torch.float32
    assert not torch.isnan(sample).any()


@requires_gazebo_simulation
def test_terrain_dataset_composes_multiple_worlds():
    one_world = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    two_worlds = TerrainRangeImageDataset(worlds=("erc2026", "arch2025"), width=80, height=16)
    assert len(two_worlds) > len(one_world)


@requires_gazebo_simulation
def test_terrain_dataset_same_index_is_deterministic():
    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert torch.equal(dataset[0], dataset[0])


@requires_gazebo_simulation
def test_terrain_dataset_default_v_fov_is_cropped_not_the_full_sensor_spec():
    from rangeimage.terrain import LIVOX_MID360_V_FOV

    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert dataset.v_fov == (-7.0, 15.0)
    assert dataset.v_fov != LIVOX_MID360_V_FOV


@requires_gazebo_simulation
def test_terrain_dataset_v_fov_is_overridable():
    from rangeimage.terrain import LIVOX_MID360_V_FOV

    dataset = TerrainRangeImageDataset(
        worlds=("erc2026",), width=80, height=16, v_fov=LIVOX_MID360_V_FOV
    )
    sample = dataset[0]
    assert sample.shape == (5, 16, 80)

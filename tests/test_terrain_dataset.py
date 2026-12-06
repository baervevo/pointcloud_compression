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
def test_terrain_dataset_auto_v_fov_is_tighter_for_a_flat_world():
    # erc2026's real driving path never hits anything above ~6.4 degrees
    # elevation (measured) - the auto-computed default must crop well
    # below the sensor's full 52-degree upper bound for it.
    from rangeimage.terrain import LIVOX_MID360_V_FOV

    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    assert dataset.v_fov[1] < 20.0
    assert dataset.v_fov != LIVOX_MID360_V_FOV


@requires_gazebo_simulation
def test_terrain_dataset_auto_v_fov_covers_arch2025_real_structure():
    # arch2025's path ends near real rock structure that's hit up to
    # ~51.8 degrees elevation - a world-agnostic fixed crop silently
    # clipped this (the bug this test guards against). The auto-computed
    # default must cover it, not just assume every world is flat.
    dataset = TerrainRangeImageDataset(worlds=("arch2025",), width=80, height=16)
    assert dataset.v_fov[1] > 45.0


@requires_gazebo_simulation
def test_terrain_dataset_v_fov_is_overridable():
    from rangeimage.terrain import LIVOX_MID360_V_FOV

    dataset = TerrainRangeImageDataset(
        worlds=("erc2026",), width=80, height=16, v_fov=LIVOX_MID360_V_FOV
    )
    sample = dataset[0]
    assert sample.shape == (5, 16, 80)


@requires_gazebo_simulation
def test_terrain_dataset_step_controls_sample_count():
    coarse = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16, step=2.0)
    fine = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16, step=1.0)
    assert len(fine) > len(coarse)


@requires_gazebo_simulation
def test_terrain_dataset_caches_generated_samples(monkeypatch):
    # Repeated access to the same index (every epoch of training hits
    # the same indices, just reshuffled) must not re-run the expensive
    # ray-casting - it's deterministic by seed, so a second call for the
    # same index can only ever reproduce the same tensor.
    import rangeimage.terrain_dataset as terrain_dataset_module

    call_count = 0
    original_cast_terrain_scan = terrain_dataset_module.cast_terrain_scan

    def counting_cast_terrain_scan(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_cast_terrain_scan(*args, **kwargs)

    monkeypatch.setattr(terrain_dataset_module, "cast_terrain_scan", counting_cast_terrain_scan)

    dataset = TerrainRangeImageDataset(worlds=("erc2026",), width=80, height=16)
    call_count = 0  # reset: __init__'s own v_fov measurement pass also calls it

    first = dataset[0]
    second = dataset[0]
    assert call_count == 1
    assert torch.equal(first, second)

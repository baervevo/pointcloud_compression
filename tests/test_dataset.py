import torch

from rangeimage.dataset import RangeImageDataset

WIDTH, HEIGHT, NUM_SAMPLES = 36, 16, 4


def test_dataset_len_matches_num_samples():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    assert len(dataset) == NUM_SAMPLES


def test_dataset_item_shape_and_dtype():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    sample = dataset[0]
    assert sample.shape == (5, HEIGHT, WIDTH)
    assert sample.dtype == torch.float32


def test_dataset_item_has_no_nan():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    sample = dataset[0]
    assert not torch.isnan(sample).any()


def test_dataset_occupancy_channel_is_binary():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    occupancy = dataset[0][1]
    assert set(torch.unique(occupancy).tolist()) <= {0.0, 1.0}


def test_dataset_same_index_is_deterministic():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    assert torch.equal(dataset[0], dataset[0])


def test_dataset_different_indices_differ():
    dataset = RangeImageDataset(WIDTH, HEIGHT, NUM_SAMPLES)
    assert not torch.equal(dataset[0], dataset[1])

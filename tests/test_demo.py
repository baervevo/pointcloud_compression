from pathlib import Path

from demo import main


def test_main_writes_all_expected_figures(tmp_path):
    paths = main(
        output_dir=str(tmp_path),
        width=60,
        height=16,
        oversample=2,
        seed=0,
    )

    assert len(paths) == 5
    names = {Path(p).name for p in paths}
    assert names == {
        "01_point_cloud.png",
        "02_range_image_comparison.png",
        "03_reconstruction_comparison.png",
        "04_occupancy_histogram.png",
        "05_normals.png",
    }
    for p in paths:
        path = Path(p)
        assert path.parent == tmp_path
        assert path.stat().st_size > 0

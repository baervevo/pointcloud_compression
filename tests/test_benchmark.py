from benchmark import run_benchmark


def test_run_benchmark_times_each_preset():
    presets = (
        ("tiny", 36, 16, 2),
        ("tinier", 18, 16, 2),
    )
    results = run_benchmark(presets=presets, repeats=1, seed=0)

    assert [r.label for r in results] == ["tiny", "tinier"]
    for preset, result in zip(presets, results):
        label, width, height, oversample = preset
        assert result.width == width
        assert result.height == height
        assert result.oversample == oversample
        assert result.n_points > 0
        assert result.generate_seconds > 0.0
        assert result.project_seconds > 0.0

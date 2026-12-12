"""Pipeline runs end to end (small market so the test is fast)."""
from illiquid import pipeline


def test_pipeline_runs(tmp_path):
    pipeline.run(seed=1, out_dir=str(tmp_path / "reports"), n_bonds=80, n_days=120)
    assert (tmp_path / "reports" / "report.md").is_file()
    assert (tmp_path / "reports" / "metrics.json").is_file()

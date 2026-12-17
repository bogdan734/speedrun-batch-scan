import pytest

from analyze import HERE, critical_batch, first_at_target, load, overtaken_at, step_at_loss, table


def test_step_at_loss_interpolates_and_is_none_when_the_curve_never_gets_there():
    curve = {100: 4.0, 200: 3.0}
    assert step_at_loss(curve, 3.5) == pytest.approx(150)
    assert step_at_loss(curve, 2.9) is None


def test_critical_batch_inverts_the_mccandlish_law_from_both_sides():
    for batch in (0.5, 2.0):
        ratio = (1 + 0.8 / batch) / (1 + 0.8)
        assert critical_batch(batch, ratio) == pytest.approx(0.8)


def test_overtaken_at_takes_the_last_change_of_sign():
    early = {0: 5.0, 100: 4.2, 200: 3.4, 300: 3.0, 400: 2.9}
    late = {0: 4.9, 100: 4.4, 200: 3.5, 300: 2.9, 400: 2.7}  # ahead at 0, behind at 100 and 200, ahead for good later
    assert overtaken_at(early, late) == pytest.approx(250)
    assert overtaken_at(late, {step: loss + 1 for step, loss in late.items()}) is None


def test_load_groups_seeds_by_batch_and_lr(tmp_path):
    line = "step:2430/2900 val_loss:3.29000 val_ema_loss:3.27900 train_time:1.0s"
    for name in ("s2_m10_seed5001.txt", "s2_m10_seed5002.txt", "s05_m14_seed5001.txt"):
        (tmp_path / name).write_text(line)
    runs = load(tmp_path)
    assert len(runs[2.0, 1.0]) == 2 and len(runs[0.5, 1.4]) == 1
    assert first_at_target(runs[2.0, 1.0][5001]) == 2430


def test_readme_table_is_the_one_the_logs_give():
    readme = [line for line in (HERE / "README.md").read_text().splitlines() if line.startswith("|")]
    assert readme[2:] == table(load(HERE / "code_logs"))

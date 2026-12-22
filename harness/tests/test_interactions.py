import numpy as np
import pytest

from harness4d.check import align_source_motion, run_interaction_pass, summarize_interactions


def test_alignment_preserves_time_and_bounds():
    rng = np.random.default_rng(9)
    a = rng.integers(0, 255, (19, 20, 32, 3), dtype=np.uint8)
    b = a.copy()
    b[:7] = b[0]
    t = np.asarray(align_source_motion(a, b, 4, 150))
    assert t[0] == 4 and t[-1] == 150
    assert np.all(np.diff(t) > 0)
    assert np.max(np.abs(t - np.arange(4, 151))) <= 146 / 36 + 1e-8
    assert align_source_motion(a, np.zeros_like(a), 4, 150) == list(range(4, 151))
    with pytest.raises(ValueError):
        align_source_motion(a, b[:2], 4, 150)


def test_contact_is_distinct_from_hold():
    data = dict(
        samples=5,
        substeps=4,
        start=1,
        events=[[2, [["a", "b"]]]],
        crossings=1,
        contacts=[[[1, 0.001, 0.001, True]], []],
        probes=[dict(held=False)],
    )
    s = summarize_interactions(data)
    assert s["paired"] == 1 and s["held"] == 0 and s["unobserved"] == 1


def test_do_not_edit_parent(tmp_path):
    p = tmp_path / "result.blend"
    p.write_bytes(b"parent")
    with pytest.raises(ValueError):
        run_interaction_pass(p, tmp_path, {}, propose=True)
    assert p.read_bytes() == b"parent"


@pytest.mark.parametrize("same_group, expected", [(False, [0]), (True, [])])
def test_clear_endpoints_can_hide_transit(tmp_path, same_group, expected):
    pytest.importorskip("ipctk")
    from harness4d.check import _swept_audit

    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 1], [0.5, 0.2, 1], [0.2, 0.5, 1]])
    w = v.copy()
    w[3:, 2] = -2
    np.savez(
        tmp_path / "sweep0.npz",
        ticks=[0],
        x=[[v, w]],
        faces=[[0, 1, 2], [3, 4, 5]],
        patch=np.array([0] * 3 + [int(not same_group)] * 3, dtype=np.int32),
    )
    r = _swept_audit(tmp_path, dict(events=[], samples=2, topology_changes=[]))
    assert r["extra_intervals"] == expected
    assert r["endpoint_intersections"] == 0

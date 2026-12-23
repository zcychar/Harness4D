import numpy as np
import pytest

from harness4d.check import align_source_motion, run_interaction_pass, summarize_interactions


def test_review_choice_follows_a_single_episode_and_preserves_fractional_time():
    from harness4d.check import _review_witness, contact_review_frames

    replay = dict(
        substeps=4,
        samples=9,
        start=17,
        events=[[0, [["a", "b"]]], [3, [["c", "b"]]], [4, [["a", "b"], ["c", "b"]]], [5, [["c", "b"]]]],
    )
    info = dict(review_times=contact_review_frames(replay, [17, 19]))
    assert _review_witness(info, replay) == dict(frame=18, pair=["b", "c"], source="missed")
    replay["events"].pop(2)
    info["review_times"] = contact_review_frames(replay, [17, 19])
    assert _review_witness(info, replay) == dict(frame=17.75, pair=["b", "c"], source="subframe")
    empty = dict(review_times={}, pair_history=[], start=-1, substeps=4)
    assert _review_witness(empty, {}) is None
    empty["pad_intersections"] = [dict(pair=["x", "y"], ticks=[3])]
    assert _review_witness(empty, {})["frame"] == -0.25


def test_intersection_curves_require_shared_3d_points():
    from harness4d.check import _contact_lines, _contact_views

    a = np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.8, 0.0]])
    b = np.array([[0.15, -0.2, -0.4], [0.15, -0.2, 0.4], [0.15, 0.5, 0.0]])
    f = np.array([[0, 1, 2]])
    lines = _contact_lines(a[f], b[f])
    assert len(lines) == 1
    assert np.allclose(lines[0, :, 0], 0.15)
    assert np.allclose(sorted(lines[0, :, 1]), [0.0, 0.5])
    assert np.allclose(lines[0, :, 2], 0.0)
    for c in (a, a + 0.05, b + [0, 1.0, 0.0], b + [0, 0, 0.5], b * 0.0):
        assert len(_contact_lines(a[f], c[f])) == 0
    arrays = dict(a=a, fa=f, b=b, fb=f, hits=np.array([[0, 0]]), axes=np.eye(3), camera=np.eye(4), aspect=1.5)
    event = dict(frame=5.25, pair=["first", "second"])
    panel, n = _contact_views(arrays, event)
    assert n == 1
    red = (np.asarray(panel) == [205, 37, 52]).all(axis=2)
    assert all(red[y : y + 236, x : x + 388].any() for y in (69, 345) for x in (18, 422))
    arrays["b"] = a + [0, 0, 0.5]
    panel, n = _contact_views(arrays, event)
    assert n == 0
    assert not (np.asarray(panel) == [205, 37, 52]).all(axis=2).any()
    assert (np.asarray(panel) == [107, 81, 147]).all(axis=2).any()
    arrays["camera"][3, 3] = -1
    with pytest.raises(ValueError, match="camera depth"):
        _contact_views(arrays, event)


def test_review_failure_does_not_reuse_previous_image_or_clear_a_scene_change(tmp_path, monkeypatch):
    from harness4d import check

    blend = tmp_path / "test.blend"
    blend.write_bytes(b"scene")
    old = tmp_path / "review_contact.png"
    old.write_bytes(b"old")
    info = dict(review_times={}, pair_history=[dict(pair=["a", "b"], longest_frames=[3, 4])], substeps=8)
    record = dict(
        interaction=info, blend_sha256=check.hashlib.sha256(b"scene").hexdigest(), contact_sheet_path=str(old)
    )

    def fail(*args, **kwargs):
        raise check.subprocess.CalledProcessError(2, [])

    monkeypatch.setattr(check.subprocess, "run", fail)
    check._attach_contact_views(record, {}, blend, tmp_path, "blender", 1)
    assert "contact_sheet_path" not in record
    assert info["contact_view"]["available"] is False
    blend.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Scene changed"):
        check._attach_contact_views(record, {}, blend, tmp_path, "blender", 1)


def test_contact_evidence_is_counted_once_per_instant_and_clock():
    from harness4d.check import format_check4d_report_md, group_coverage

    groups = {"P": ["u", "v", "w"], "Q": ["x"]}
    replay = dict(
        samples=9,
        start=17,
        substeps=2,
        actor_groups=[["u"], ["v"], ["x"], ["z"]],
        events=[
            [0, [["u", "v"]]],
            [1, [["v", "u"], ["u", "x"]]],
            [2, [["v", "x"]]],
            [4, [["u", "z"]]],
            [6, [["u", "v"], ["u", "x"]]],
        ],
    )
    c = group_coverage(groups, replay, [17, 19, 20, 21], source="caller")
    assert c["matched"] == dict(evaluated=4, crossings=3, across_groups=1, same_group_only=1, unmatched_only=1)
    assert c["native"]["crossings"] == 4 and c["sampled"]["crossings"] == 5
    assert c["unassigned"] == ["w"] and c["additional"] == ["z"]
    assert c["same_group_pairs"] == [["u", "v"]]
    msg = format_check4d_report_md(dict(group_coverage=c), "a" * 64)
    assert "Same 4 frames" in msg and "1 within groups" in msg
    for bad in ([18, 18], [16], [22]):
        with pytest.raises(ValueError, match="frame grids"):
            group_coverage(groups, replay, bad, source="caller")
    changed = group_coverage(groups, dict(replay, custom_clock=True), [17], source="caller")
    assert "matched" not in changed and "reason" in changed
    assert group_coverage(groups, None, [], source="hierarchy")["replay_groups"] == 0


def test_native_review_covers_unseen_episodes_and_preserves_between_frame_alerts():
    from harness4d.check import contact_review_frames

    data = dict(
        samples=21,
        substeps=4,
        start=17,
        events=[
            [0, [["a", "b"]]],
            [1, [["a", "b"]]],
            [4, [["b", "a"]]],
            [7, [["c", "d"]]],
            [8, [["d", "c"], ["a", "b"]]],
            [9, [["d", "c"]]],
            [15, [["a", "b"]]],
            [16, [["b", "a"]]],
            [19, [["a", "c"]]],
        ],
    )
    result = contact_review_frames(data, [17, 22], budget=1)
    assert result["unseen"] == 4 and result["remaining"] == 2
    assert result["suggestions"] == [dict(frame=19, pairs=[["a", "b"], ["c", "d"]])]
    assert result["between"] == [dict(pair=["a", "c"], ticks=[19, 19], frame=21.75)]
    assert result == contact_review_frames(dict(data, events=data["events"][::-1]), [22, 17], budget=1)
    covered = contact_review_frames(data, list(range(17, 23)))
    assert not covered["suggestions"] and covered["between_count"] == 1
    assert not contact_review_frames(data, [], budget=0)["suggestions"]
    assert not contact_review_frames(dict(data, custom_clock=True), [17])["suggestions"]
    for opts in (dict(budget=True), dict(budget=-1)):
        with pytest.raises(ValueError):
            contact_review_frames(data, [], **opts)
    with pytest.raises(ValueError):
        contact_review_frames(data, [23])
    with pytest.raises(ValueError):
        contact_review_frames(dict(data, events=[[-1, [["a", "b"]]]]), [])


def test_explicit_plane_counts_unique_ticks_and_preserves_units():
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    from harness4d import check

    code = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(code.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_DeclaredPlane"]
    env = dict(np=np)
    exec(compile(tree, str(code), "exec"), env)
    plane = env["_DeclaredPlane"]
    for bad in [False, np.inf, "0"]:
        with pytest.raises(ValueError):
            plane(bad, 1.0)
    probe = plane(-1.0, 0.01)
    assert not probe.report()["clear"]

    def pair(d):
        return {n: SimpleNamespace(xyz=np.array([[0.0, 0.0, d]])) for n in ("L", "R")}

    probe.add(pair(-1.009))
    assert probe.report()["clear"]
    probe.add(pair(-1.02))
    probe.add(pair(-1.15))
    v = probe.report()
    assert v["below"] == 2 and v["deep"] == 1 and not v["clear"]
    assert v["actors"]["R"]["minimum_tick"] == 2 and v["actors"]["L"]["min_mm"] == pytest.approx(-1.5)
    with pytest.raises(ValueError, match="Missing"):
        probe.add({})


def test_track_fixed_pad_points_after_slide_rotation_and_loss():
    from harness4d.check import _material_drift

    # Two parallel faces. Translating the upper one does not change its minimum distance.
    a = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], dtype=float)
    part = dict(xyz_mm=a, faces=[[0, 1, 2]])
    pad = dict(xyz_mm=a / 3, faces=[[0, 1, 2]])
    p = np.zeros((5, 3, 3))
    p[:, 1:, 2] = [0.25, -0.25]
    p[:, 1:, :2] = 2
    p[2:, 1, 0] += 2.6
    p[3, 2, 2] -= 9.0
    R = np.tile(np.eye(3), (len(p), 3, 1, 1))
    R[2:] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    pos = np.einsum("tnij,tnj->tni", R, p) + np.arange(len(p))[:, None, None] * 56
    near = np.ones((2, len(p)), bool)
    near[1, 3] = False

    def probe(gaps=(0.25, 0.25)):
        return _material_drift([part, pad, pad], pos, R, 1, near, gaps, 0.31)

    result = probe()
    assert result["status"] == "tracked" and result["samples"] == 4
    assert result["initial_opposition"] == pytest.approx(1)
    assert result["peak_tangent_mm"] == pytest.approx(2.6)
    assert result["sides"][1]["missed"] == 1
    assert result["sides"][1]["peak_normal_mm"] == pytest.approx(9)
    assert result["sides"][1]["peak_tangent_mm"] == pytest.approx(0)
    assert probe([0, 0.25])["status"] == "ambiguous_initial_normal"
    assert probe([0.1, 0.25])["status"] == "unverified_anchor"
    near[1, 1] = False
    assert probe()["status"] == "missing_initial_pair"


def test_pad_anchor_disjoint_skew_edges():
    from harness4d.check import _pad_anchor

    f = np.asarray([[0, 1, 2]])
    a = np.asarray([[-4, 0, 0.2], [4, 0, 0.2], [0, 1, 2.0]])
    b = np.asarray([[0, -4, 0.0], [0, 4, 0.0], [1, 0, -2.0]])
    d, x, y = _pad_anchor(a, f, b, f, 0.31)
    assert d == pytest.approx(0.2)
    assert np.allclose(x, [0, 0, 0.2]) and np.allclose(y, [0, 0, 0])
    assert _pad_anchor(a + 2, f, b, f, 0.31) is None


def test_frozen_motion_reports_path_cost_even_if_new_target_is_followed():
    from harness4d.check import compare_payload_motion, run_check4d

    def replay(centers):
        track = dict(stable=True, topology="triangles", vertices=3, centers_mm=centers)
        return dict(
            start=-1,
            substeps=2,
            samples=3,
            fps=30.0,
            actor_groups=[["load"], ["a", "b"]],
            grasp_roles=[["load", "a", "b"]],
            blend_sha256="e" * 64,
            payload_motion={"load": track},
        )

    initial = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    original = replay(initial)
    revised = replay(initial + np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]]))
    result = compare_payload_motion(original, revised, limit_mm=3.0)
    assert not result["passed"]
    t = result["tracks"]["load"]
    assert t["world_peak_mm"] == 2 and t["relative_peak_mm"] == 4
    assert t["relative_rms_mm"] == pytest.approx(4 / np.sqrt(3)) and t["relative_peak_frame"] == -0.5
    assert compare_payload_motion(original, revised, limit_mm=4.0)["passed"]
    assert not compare_payload_motion(original, replay(initial + 4.0), limit_mm=3.0)["passed"]
    for candidate in (
        replay(initial[:-1]),
        replay(initial + np.nan),
        original | {"start": 1},
        original | {"grasp_roles": []},
        original | {"fps": 24.0},
        original | {"blend_sha256": None},
        original | {"payload_motion": {}},
        original | {"actor_groups": []},
    ):
        with pytest.raises(ValueError):
            compare_payload_motion(original, candidate, limit_mm=4.0)
    for field, value in [("stable", False), ("topology", "mismatch"), ("vertices", 6)]:
        r = replay(initial)
        r["payload_motion"]["load"][field] = value
        with pytest.raises(ValueError, match="topology"):
            compare_payload_motion(original, r, limit_mm=4.0)
    for value in [np.nan, -1.0, np.inf, False, None]:
        with pytest.raises(ValueError, match="distance"):
            compare_payload_motion(original, original, limit_mm=value)
    with pytest.raises(ValueError, match="both"):
        run_check4d("absent.blend", ".", motion_reference=original)


def test_contact_feedback_needs_witness_and_preserves_entry():
    from harness4d.check import _contact_feedback

    contract = dict(groups=[["load"], ["a", "b"]], grasps=[["load", "a", "b"]], windows=[[2, 3, 4, 5]])
    record = dict(
        status="evaluated",
        started_open=True,
        on_time=True,
        contact_volume={"complete": True},
        rate=48,
        first=2,
        start=2,
        end=5,
        begin=1,
        grasp=0,
        interval=0,
        max_angle_deg=1.0,
        roles=["load", "a", "b"],
        poses=[[{"xyz": [0, 0, -0.01]}] for _ in range(9)],
        reference_mm=np.zeros((9, 3)).tolist(),
    )
    trace = dict(
        blend_sha256="a",
        context=True,
        records=[record],
        settings=dict(trace=True, context=True, rate=48, contract=contract),
    )
    result = _contact_feedback(trace, contract, "a")
    assert result[0]["fps"] == 24
    err = np.asarray(result[0]["errors_mm"])
    assert err.shape == (4, 3) and np.all(err[0] == 0) and np.all(err[:, :2] == 0)
    assert 0.5 < err[-1, 2] < 1.5
    with pytest.raises(ValueError, match="Stale"):
        _contact_feedback(trace, contract, "b")
    with pytest.raises(ValueError, match="roles"):
        _contact_feedback(trace, dict(contract, windows=[[2, 3, 4]]), "a")
    for change in ({"started_open": False}, {"contact_volume": {"complete": False}}, {"max_angle_deg": 35.0}):
        assert not _contact_feedback(dict(trace, records=[record | change]), contract, "a")
    with pytest.raises(ValueError, match="coordinates"):
        _contact_feedback(dict(trace, records=[record | dict(poses=record["poses"][:-1])]), contract, "a")
    with pytest.raises(ValueError, match="Repeated"):
        _contact_feedback(dict(trace, records=[record, record]), contract, "a")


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
    assert not s["internal_conflict"]
    no_external = dict(data, events=[], crossings=0)
    pads = [dict(pair=["a", "b"], ticks=[1, 2])]
    with_collision = summarize_interactions(dict(no_external, pad_intersections=pads))
    assert with_collision["internal_conflict"] and with_collision["crossings"] == 0
    assert with_collision["paired"] == s["paired"]
    from harness4d.check import format_check4d_report_md

    msg = format_check4d_report_md(dict(interaction=with_collision), "1234")
    assert "2/5 sampled instants within their own assembly" in msg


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


def test_articulation_requires_declared_grasp_and_preserves_input(tmp_path):
    from harness4d.check import propose_articulated_grip

    path = tmp_path / "result.blend"
    path.write_bytes(b"saved")
    with pytest.raises(ValueError, match="separate"):
        propose_articulated_grip(path, tmp_path, {"grasps": [["a", "b", "c"]]})
    with pytest.raises(ValueError, match="declared"):
        propose_articulated_grip(path, tmp_path / "proposal", {"groups": [["a"], ["b", "c"]]})
    assert path.read_bytes() == b"saved"


def test_hinge_and_physics_selection():
    # Load only the NumPy kernels so this regression also runs outside Blender.
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in {"_apply_pose", "_turn", "_rigid", "_lift_path", "_pick_grip"}
    ]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    axis = np.array([0.0, 1.0, 0.0])
    pivot = np.array([4.0, 2.0, -1.0])
    initial = np.stack([pivot, pivot + axis, pivot + [0.0, 0.0, 1.0]])
    pose = ns["_rigid"](ns["_turn"](axis, 0.13), pivot, np.zeros(3))
    out = ns["_apply_pose"](pose, initial)
    assert np.allclose(out[:2], initial[:2])
    assert np.isclose(np.linalg.norm(out[-1] - pivot), 1.0)
    assert not np.allclose(out[-1], initial[-1])
    info = {"contacts": [{"angle_deg": 6}], "offset": [0.0, 0.0, 0.0], "interfering": []}
    blocked = {"drift": 0.1, "info": dict(info, interfering=["link"])}
    unsupported = {"drift": 2.001, "info": info}
    valid = {"drift": 1.5, "info": info}
    assert ns["_pick_grip"]([blocked, unsupported]) is None
    assert ns["_pick_grip"]([valid, blocked, unsupported]) is valid
    seq = ns["_lift_path"]([(initial, [])], 1.0, steps=60, carry=0.02)
    assert np.allclose(seq[30][0][0] - seq[0][0][0], [0, 0, 0.03])
    assert np.allclose(seq[-1][0][0] - seq[0][0][0], [0.02, 0, 0.03])


def test_geometry_preserves_parent_and_requires_unambiguous_membership(tmp_path):
    from harness4d.check import prepare_contact_geometry

    path = tmp_path / "result.blend"
    path.write_bytes(b"saved")
    with pytest.raises(ValueError, match="separate"):
        prepare_contact_geometry(path, tmp_path, {"groups": [["a"]]})
    for groups in ([], [["a"], ["b", "a"]]):
        with pytest.raises(ValueError, match="disjoint"):
            prepare_contact_geometry(path, tmp_path / "proposal", {"groups": groups})
    assert path.read_bytes() == b"saved"


def test_gap_interrupts_pair_history():
    from harness4d.check import _pair_history

    events = [
        [0, [["b", "a"], ["a", "b"]]],
        [3, [["a", "b"]]],
        [4, [["a", "b"], ["b", "c"]]],
        [5, [["b", "a"]]],
    ]
    records = _pair_history(dict(start=2, substeps=4, events=events))
    assert records[0] == dict(pair=["a", "b"], native=2, samples=4, longest_frames=[2.75, 3.25])
    assert records[1] == dict(pair=["b", "c"], native=1, samples=1, longest_frames=[3, 3])


def test_layout_requires_a_matching_parent(tmp_path):
    import hashlib

    from harness4d.check import prepare_contact_geometry

    path = tmp_path / "parent.blend"
    path.write_bytes(b"current")
    destination = tmp_path / "placement"
    groups = dict(groups=[["a"], ["b"]])
    with pytest.raises(ValueError, match="Stale"):
        prepare_contact_geometry(path, destination, groups, layout_from={"blend_sha256": "old"})
    audit = dict(
        blend_sha256=hashlib.sha256(b"current").hexdigest(),
        start=1,
        samples=1,
        substeps=1,
        events=[[0, [["a", "absent"]]]],
    )
    with pytest.raises(ValueError, match="outside"):
        prepare_contact_geometry(path, destination, groups, layout_from=audit)


def test_annular_geometry_and_stress_gate():
    import ast
    from pathlib import Path

    import harness4d.check as check

    path = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(path.read_text())
    include = {"_ridge_profile", "_recess_rings", "_recess_points", "_contact_arc", "_choose_rim"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in include]
    ns = {"np": np}
    exec(compile(tree, str(path), "exec"), ns)

    def cloud(profile):
        return np.array(
            [
                [r * np.cos(t), r * np.sin(t), z]
                for r, z in profile
                for t in np.linspace(0, 2 * np.pi, 32, endpoint=False)
            ]
        )

    up = np.array([0.0, 0.0, 1.0])
    x = cloud([(20.0, 0.0), (20.0, 2.0), (15.0, 78.0), (14.0, 80.0), (13.0, 80.0), (12.0, 78.0), (12.0, 77.0)])
    data = ns["_ridge_profile"](x, up)
    assert data is not None
    y = ns["_recess_points"](data, x, 5)
    assert np.isclose(max(y[:, 2]), 80) and np.isclose(min(y[:, 2]), 0)
    assert np.isclose(np.ptp(y[-64:, 2]), 1)
    assert ns["_ridge_profile"](cloud([(20.0, 0.0), (20.0, 80.0)]), up) is None
    points, tri = ns["_contact_arc"](11, 14, 0, 12, 6, 6)
    assert np.linalg.det(points[np.array(tri)]).sum() > 0
    from collections import Counter

    edges = Counter(tuple(sorted((a, b))) for face in tri for a, b in zip(face, face[1:] + face[:1], strict=True))
    assert set(edges.values()) == {2}
    ok = dict(ok=True, mm=0.3, deg=1.0)
    bad = dict(ok=False, mm=4.0, deg=9.0)
    option = dict(screen=ok, transfer=ok, narrower=bad, wider=bad, volume_change=0.02)
    assert ns["_choose_rim"]([option]) is None
    passes = dict(option, narrower=ok)
    assert ns["_choose_rim"]([option, passes]) is passes


def test_approach_needs_matching_scene_times_and_roles(tmp_path):
    import hashlib

    from harness4d.check import prepare_contact_geometry

    path = tmp_path / "base.blend"
    path.write_bytes(b"scene")
    dst = tmp_path / "child"
    contract = dict(groups=[["b"], ["p", "q"]], grasps=[["b", "p", "q"]], windows=[[3, 4, 5]])
    report = dict(blend_sha256="bad", windows=[[3, 4]])
    with pytest.raises(ValueError, match="Stale"):
        prepare_contact_geometry(path, dst, contract, approach_from=report)
    report["blend_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="audited grasp"):
        prepare_contact_geometry(path, dst, contract, approach_from=report)
    report["windows"] = contract["windows"]
    with pytest.raises(ValueError, match="separate payload"):
        prepare_contact_geometry(path, dst, dict(contract, grasps=[["p", "b", "q"]]), approach_from=report)
    with pytest.raises(ValueError, match="grip report"):
        prepare_contact_geometry(path, dst, contract, align_faces=True)
    assert not (dst / "result.blend").exists()


def test_opening_precedes_retraction():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_approach_phase"]
    ns = {}
    exec(compile(tree, str(f), "exec"), ns)
    fn = ns["_approach_phase"]
    assert fn(0.0) == (0, 0, 1)
    assert fn(0.20) == (1, 0, 1)
    assert fn(1.0) == (1, 1, 0)
    for t in np.linspace(0, 0.8, 1001):
        opened, raised, blend = fn(t)
        if raised > 0:
            assert opened == 1
        if blend < 1:
            assert raised == 1


def test_pickup_requires_explicit_valid_roles_and_window(tmp_path):
    from harness4d.check import validate_pickup

    p = tmp_path / "p.blend"
    p.write_bytes(b"scene")
    contract = dict(groups=[["a"], ["b", "c"]], grasps=[["a", "b", "c"]])
    with pytest.raises(ValueError, match="windows"):
        validate_pickup(p, tmp_path, contract)
    with pytest.raises(ValueError, match="Invalid"):
        validate_pickup(p, tmp_path, dict(contract, windows=[[2, 1]]))
    with pytest.raises(ValueError, match="independent"):
        validate_pickup(p, tmp_path, dict(contract, grasps=[["a", "b", "b"]], windows=[[3, 4, 5]]))
    with pytest.raises(ValueError, match="rate"):
        validate_pickup(p, tmp_path, dict(contract, windows=[[3, 4, 5]]), rate=25)
    for bad in (np.nan, np.inf, False, "0"):
        with pytest.raises(ValueError, match="floor"):
            validate_pickup(p, tmp_path, dict(contract, windows=[[3, 4, 5]]), floor_z=bad)
    assert p.read_bytes() == b"scene"


def test_landing_change_is_limited_to_two_drive_translations():
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    names = {"_brake_mounts", "_placement_control"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]

    def quat(_):
        return SimpleNamespace(to_matrix=lambda: np.eye(3))

    ns = {"np": np, "mathutils": SimpleNamespace(Quaternion=quat)}
    exec(compile(tree, str(f), "exec"), ns)
    track = [[(np.array([0.0, 0.0, z]), np.eye(3)) for _ in range(4)] for z in np.linspace(0.04, 0.0, 61)]
    candidate = ns["_brake_mounts"](track, 240, 1.0, 0.1, 55, 1.0)
    assert candidate[32][1][0][2] > track[32][1][0][2]
    assert candidate[31][1] is track[31][1]
    for i, row in enumerate(candidate):
        assert row[0] is track[i][0] and row[3] is track[i][3]
        assert row[1][1] is track[i][1][1]
        assert np.array_equal(row[1][0], row[2][0])
    assert candidate[-1][2][0][2] == pytest.approx(0.001)

    def readout(offset):
        return [
            [dict(xyz=[0.0, 0.0, (position[0][0][2] - 0.04) * 10 + offset], quat=[1, 0, 0, 0])] for position in track
        ]

    tries = []

    def replay(state, units, proposal, measured, **kwargs):
        tries.append(proposal)
        assert kwargs["support_span_mm"] is span and kwargs["support"] == 0
        measured.extend(readout(-0.005 + 10 * proposal[-1][1][0][2]))
        kwargs["mount"]["controls"].append(len(tries))

    ns["_hold_probe"] = replay
    span = np.ones(2) * 500
    for dt, expected in [(-0.005, 2), (0.002, 0), (-0.05, 0)]:
        commands = [list(r) for r in track]
        meta = dict(first=5, rate=240, landing={"z_mm": -40.0})
        trace = readout(dt)
        mount = dict(controls=[0])
        tries.clear()
        ns["_placement_control"]([(np.zeros((2, 3)), [])], 1.0, track, commands, meta, trace, 0.0, span, mount)
        assert len(tries) == expected
        assert meta["landing"]["clear"] == (dt > -0.01)
        if expected:
            assert mount["controls"] == [1]
            assert commands[-1][1][0][2] == pytest.approx(0.0008)
        else:
            assert commands[-1][1][0][2] == 0 and mount["controls"] == [0]


def test_support_covers_swept_motion_and_signed_floor_catches_tunneling():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    names = {"_support_span_mm", "_floor_clearance"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    xyz = np.array([[0.02, 0.0, -0.01], [-0.02, 0.0, 0.01]])
    state = [(xyz, [])] * 3
    path = [[([0.0, 0.0, 0], None)] * 3, [([1.0, -0.3, 0], None)] * 3]
    width = ns["_support_span_mm"](state, path, 0.1)
    assert width[0] > 205 and width[1] > 65
    p = np.zeros((3, 3, 3))
    r = np.broadcast_to(np.eye(3), (3, 3, 3, 3)).copy()
    test = ns["_floor_clearance"]
    assert test(state, p, r, -1)["clear"]
    p[1, 0, 2] = -50.0
    r[2, 1] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    result = test(state, p, r, -1)
    assert not result["clear"]
    assert [a["below"] for a in result["actors"]] == [1, 1, 0]
    assert [a["step"] for a in result["actors"]] == [1, 2, 0]


def test_pickup_retains_failures_despite_matching_peak():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_pickup_metrics"]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    fn = ns["_pickup_metrics"]
    x = np.zeros((4, 3, 3))
    x[2, 0, 2] = 30
    y = x.copy()
    q = np.broadcast_to(np.eye(3), (4, 3, 3, 3))
    assert fn(x, y, q, q, 1, 2)["passed"]
    y[3, 0, 0] = 2.01
    result = fn(x, y, q, q, 1, 2)
    assert result["on_time"] and not result["passed"]
    y[3, 0, 0] = 0
    y[0, 1, 1] = 0.02
    assert fn(x, y, q, q, 1, 2)["status"] == "driver_mismatch"
    r = q.copy()
    r[1, 0] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    assert not fn(x, x, q, r, 1, 2)["passed"]
    y = x.copy()
    y[2, 0, 2] = 0
    y[3, 0, 2] = 30
    assert not fn(x, y, q, q, 1, 2)["on_time"]


def test_envelope_smooths_a_barrier_and_honors_fixed_endpoints():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_smooth_floor"]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    floor = np.zeros(18)
    floor[10] = 0.05
    floor[13] = 0.028
    fn = ns["_smooth_floor"]
    result = fn(floor)
    assert np.all(result >= floor)
    assert np.all(result[[0, 1, -2, -1]] == 0)
    assert np.linalg.norm(np.diff(result, 2)) < np.linalg.norm(np.diff(floor, 2))
    assert np.allclose(fn(floor[::-1]), result[::-1], atol=1.0e-6)
    floor[1] = 0.01
    assert fn(floor) is None


def test_transfer_requires_separate_parent_audit(tmp_path):
    from harness4d.check import prepare_contact_geometry

    p = tmp_path / "a.blend"
    p.write_bytes(b"parent")
    for kwarg in (dict(plan_carry=True), dict(plan_clearance=True)):
        with pytest.raises(ValueError, match="separately audited"):
            prepare_contact_geometry(p, tmp_path, dict(groups=[["a"], ["b"]]), **kwarg)
    assert p.read_bytes() == b"parent"


def test_opening_includes_edges_above_obstruction_and_budget():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_opening_displacement", "_opening_reach"}
    ]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    pts = np.array([[0.0, 0.0, -1.0], [2.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
    slab = np.array([[0.0, -0.5, -0.1], [2.0, 0.5, 0.1]])
    val = ns["_opening_reach"](pts, [[0, 1, 2]], slab, *np.eye(3), 0.0)
    assert val == pytest.approx(1.1)
    assert ns["_opening_reach"](pts, [[0, 1, 2]], slab + np.array([0, 5, 0]), *np.eye(3), 0.0) == -np.inf
    axis = np.array([1.0, 0.0, 0.0])
    rows = [("A", "B", axis, 0.012), ("C", "B", axis, 0.014)]
    limits = {"A": 0.008, "B": 0.007, "C": 0.008}
    res = ns["_opening_displacement"](limits, rows, limits, 1.0e-12)
    for a, b, n, t in rows:
        assert (res[b] - res[a]) @ n >= t - 1.0e-8
    for n in limits:
        assert np.linalg.norm(res[n]) <= limits[n] + 1e-10
    reversed_res = ns["_opening_displacement"](limits, rows[::-1], limits, 1.0e-12)
    for n in limits:
        assert np.allclose(res[n], reversed_res[n])


def test_unloaded_return_keeps_boundary_and_does_not_merge_simultaneous_grasps():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in {"_return_center", "_blend_s", "_idle_windows"}
    ]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    x = np.zeros((13, 3))
    x[6:, 1] = 2.2
    z = ns["_return_center"](x, np.array([0.0, 0.0, 1.0]), 1.0, 2.0)
    plateau = ns["_return_center"](x, np.array([0.0, 0.0, 1.0]), 1.0, 2.0, 0.4)
    assert np.allclose(plateau[4:9, 2], 1.0)
    assert np.allclose(plateau[:, :2], z[:, :2])
    assert (z[[0, -1]] == x[[0, -1]]).all()
    assert z[6, 2] >= 1.0 and np.linalg.norm(np.diff(z, axis=0), axis=1).max() < 2.2
    assert ns["_return_center"](x, np.array([0.0, 0.0, 1.0]), 5.0, 2.0) is None
    contract = dict(
        groups=[["a"], ["b"], ["c", "d"]],
        grasps=[["a", "c", "d"], ["b", "c", "d"]],
        windows=[[1, 2, 3, 15, 16], [8, 9, 10]],
    )
    g = list(ns["_idle_windows"](contract))
    assert len(g) == 1 and [(lo, h) for lo, h, _ in g[0][1]] == [(1, 3), (8, 10), (15, 16)]
    contract["windows"][1] = [3, 4, 5]
    assert not list(ns["_idle_windows"](contract))


def test_reserved_displacement_bounds_rotated_vertices_and_rejects_invalid_requests(tmp_path):
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_pose_reserve", "_crossing_span"}
    ]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    x = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert ns["_pose_reserve"](x, 0.1, 60) == pytest.approx(1.1)
    assert ns["_pose_reserve"](x + 4, 0, 0) == 0
    a, b = SimpleNamespace(xyz=x), SimpleNamespace(xyz=x + [2.1, 0.0, -4.0])
    assert ns["_crossing_span"](a, b, np.eye(3)[:, :2], 0.2)
    assert not ns["_crossing_span"](a, b, np.eye(3)[:, :2], 0.05)
    p = tmp_path / "source.blend"
    p.write_bytes(b"fixture")
    for args in (
        {"tilt_tolerance_deg": float("nan")},
        {"position_tolerance_mm": -0.1},
        {"position_tolerance_mm": 0.2},
        {"transfer_plateau": 1.1},
        {"transfer_plateau": 0.2},
    ):
        with pytest.raises(ValueError, match="tolerance|plateau"):
            check.prepare_contact_geometry(p, tmp_path / "out", {"groups": [["body"]]}, **args)


def test_joint_clearance_uses_one_offset_for_all_angles(tmp_path):
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in {"_joint_solution", "_outline", "_separating_cuts", "_rot2"}
    ]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    fixed = ns["_outline"]([[-5, -3], [0.2, -3], [0.2, 0], [-5, 0], [-3, -2]])
    moving = ns["_outline"]([[0, -1], [120, -1], [120, 0], [0, 0]])
    solve = ns["_joint_solution"]
    (lo, hi), shift = solve([(fixed, moving)], 0.0, 0.5, 120.0, True, 0.02)
    assert (lo, hi) == (0.0, 0.5) and 0 < np.linalg.norm(shift) < 1.0
    for a in np.linspace(lo, hi, 200):
        _, v = ns["_separating_cuts"](fixed, moving @ ns["_rot2"](a).T + shift, 0.019)
        assert v.min() <= 0
    raised = fixed + [76, 0.3]
    (lo, hi), shift = solve([(raised, moving)], 0.0, 0.5, 120.0, False, 0.02)
    assert 0 < lo < 0.03 and hi == 0.5 and np.linalg.norm(shift) == 0
    assert solve([(raised + [0, 6], moving)], 0.0, 0.5, 120.0, False, 0.02) is None
    p = tmp_path / "input.blend"
    p.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="Stale joint"):
        check.prepare_contact_geometry(
            p, tmp_path / "out", dict(groups=[["left"], ["right"]]), joint_from={}, joint_stops=True
        )


def test_coaxial_feature_needs_two_complete_aligned_rings():
    import ast
    from pathlib import Path

    import harness4d.check as check

    f = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(f.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_coaxial_pin"]
    ns = {"np": np}
    exec(compile(tree, str(f), "exec"), ns)
    pin = ns["_coaxial_pin"]
    a = np.arange(32) * np.pi / 16
    xy = np.tile(np.stack([np.cos(a), np.sin(a)], axis=1), (2, 1))
    z = np.repeat([-2, 3], 32)
    assert pin(xy, z) == pytest.approx((1, -2, 3))
    assert pin(xy + 0.1, z) is None
    assert pin(xy[:-8], z[:-8]) is None
    assert pin(xy, z * 0) is None
    assert pin(xy, np.arange(len(z))) is None


def test_free_body_overlap_threshold_units_and_missing_surfaces():
    md = pytest.importorskip("manifold3d")
    from harness4d.check import _pickup_overlap

    cube = md.Manifold.cube((2.0, 2.0, 2.0), True).to_mesh()
    mesh = dict(xyz_mm=cube.vert_properties[:, :3].tolist(), faces=cube.tri_verts.tolist())

    def pose(x):
        return dict(xyz=[x / 100.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])

    state = dict(
        contact_surfaces=[mesh] * 3,
        roles=["object", "a", "b"],
        first=1,
        poses=[[pose(x), pose(-3), pose(3)] for x in (-1.0, 0.0, 1.5)],
    )
    a = _pickup_overlap(state, 1.0)
    assert a["complete"] and not a["clear"] and a["above"] == a["carry_above"] == 1
    assert a["poses_above"] == [2] and a["peak_mm3"] == pytest.approx(2.0)
    assert _pickup_overlap(state, 2.01)["clear"]
    state["support_box"] = dict(size_mm=[10.0, 10.0, 1.0], center_mm=[0.0, 0.0, -0.75])
    b = _pickup_overlap(state, 2.1)
    assert b["above"] == b["environment_above"] == 3 and b["jaw_above"] == 0
    bad = dict(mesh, faces=mesh["faces"][:-1])
    state["contact_surfaces"][2] = bad
    c = _pickup_overlap(state, 3.1)
    assert c["clear"] is None and not c["complete"] and c["unmeasurable"] == ["b"]
    state["contact_surfaces"][0] = bad
    c = _pickup_overlap(state, 1.0)
    assert c["above"] is None and c["peak_mm3"] is None and c["measured_pairs"] == 0


def test_measured_gap_diagnosis_separates_penetration_from_proximity_loss():
    md = pytest.importorskip("manifold3d")
    from harness4d.check import _pickup_overlap

    shape = md.Manifold.cube((2.0, 2.0, 2.0), True).to_mesh()
    cube = dict(xyz_mm=shape.vert_properties[:, :3], faces=shape.tri_verts)
    offsets = [0.2, 0.305, 0.34, 0.76, 4.4, -0.6]

    def check(origin, axis):
        def pose(x):
            return dict(xyz=((np.array(origin) + x * np.array(axis)) / 100).tolist(), quat=[1, 0, 0, 0])

        state = dict(
            first=1,
            started_open=False,
            rate=240,
            roles=["load", "l", "r"],
            peak=4,
            reference_mm=np.zeros((len(offsets), 3)),
            contact_surfaces=[cube] * 3,
            poses=[[pose(0), pose(-2.2), pose(2 + x)] for x in offsets],
        )
        result = _pickup_overlap(state, 1)
        assert result["above"] == result["jaw_above"] == 1
        assert result["poses_above"] == [5]
        assert result["seating"]["carry_both"] == 1
        report = result["clearance_evidence"]
        assert report["separated"] == 3 and report["near_limit"] == 1
        assert report["overlap"] == 1 and report["samples"] == 5
        assert report["peak_state"][1] == dict(actor="r", status="separated", at_least_mm=2)
        assert [z["both"] for z in report["sensitivity"]] == [0, 0, 1, 2, 2, 3]
        assert result["seating"]["interruptions"][1]["missed"] == 4
        other = _pickup_overlap(dict(state, peak=5), 1)["clearance_evidence"]
        assert other["peak_state"][1]["status"] == "excess_overlap"
        return report["sensitivity"]

    assert check([0, 0, 0], [1, 0, 0]) == check([300, -50, 22], [0, -1, 0])


def test_visible_audit_rejects_nonfinite_thresholds(tmp_path):
    from harness4d.check import validate_pickup

    path = tmp_path / "in.blend"
    path.write_bytes(b"fixture")
    contract = dict(groups=[["body"], ["left", "right"]], grasps=[["body", "left", "right"]], windows=[[6, 7, 8]])
    with pytest.raises(ValueError, match="volume limit"):
        validate_pickup(path, tmp_path / "out", contract, overlap_limit_mm3=float("nan"))


def test_seating_needs_closing_before_motion_not_only_an_initial_gap():
    from harness4d.check import _seat_timing

    p = np.zeros((6, 3, 3))
    p[:, 1, 0] = -2
    p[:, 2, 0] = 2
    p[4:, :, 2] += 3
    rot = np.broadcast_to(np.eye(3), (6, 3, 3, 3))
    near = np.tile(np.arange(6) >= 2, (2, 1))
    r = dict(started_open=True, first=3, rate=100, peak=5, reference_mm=p[:, 0].copy())
    assert not _seat_timing(r, p, rot, near)["both_before_lift"]
    p[2:, 1, 0] += 0.3
    p[2:, 2, 0] -= 0.3
    t = _seat_timing(r, p, rot, near)
    assert t["both_before_lift"] and t["carry_both"] == 3 and t["lead_ms"] == 20.0
    assert not _seat_timing(dict(r, started_open=False), p, rot, near)["both_before_lift"]
    near[1, 3] = False
    assert not _seat_timing(r, p, rot, near)["both_before_lift"]
    near[1, 3] = True
    p[1, 0, 2] = 4.0
    assert not _seat_timing(r, p, rot, near)["both_before_lift"]


def test_mount_route_needs_a_supported_closing_pair_regardless_of_end_error():
    from harness4d.check import _mount_windows, _sustained_seat

    timing = dict(open_start=True, both_before_lift=True, paired_at_peak=True, carry_both=10, carry_samples=10)
    contract = dict(groups=[["load"], ["a", "b"]], grasps=[["load", "a", "b"]])
    r = dict(status="evaluated", grasp=0, interval=1, contact_volume=dict(seating=timing), passed=False)
    free = dict(settings=dict(contract=contract), records=[r])
    assert _mount_windows(free) == [[0, 1]]
    assert _sustained_seat(timing)
    timing["paired_at_peak"] = False
    assert not _sustained_seat(timing)
    r["passed"] = True
    assert _mount_windows(free) == [[0, 1]]
    timing["both_before_lift"] = False
    assert not _mount_windows(free)
    timing["both_before_lift"] = True
    contract["groups"] = [["load"], ["a"], ["b"]]
    assert not _mount_windows(free)


def test_mount_check_does_not_ignore_the_driven_link_environment(monkeypatch):
    import harness4d.check as check

    good = dict(complete=True, poses_above=[], peak_mm3=0)
    timing = dict(both_before_lift=True, paired_at_peak=True, carry_both=9, carry_samples=10)
    calls = []

    def fake(part, limit):
        calls.append(part["roles"])
        return dict(good, poses_above=[2], peak_mm3=22) if part["roles"][0] == "a" else good

    monkeypatch.setattr(check, "_pickup_overlap", fake)
    row = dict(
        roles=["x", "a", "b", "c", "d"],
        contact_surfaces=[{}] * 5,
        poses=[[{}] * 5 for _ in range(4)],
        first=0,
        contact_volume=dict(good, seating=timing),
        mount_test=dict(passed=True),
    )
    result = check._mount_audit(row, dict(groups=[["x"], ["a", "b", "c"], ["d"]]), 10.0)
    assert calls == [["a", "b", "d"], ["b", "a", "d"]]
    assert result["above"] == 1 and not result["controlled"]


def test_unlabelled_links_need_unique_pair_and_temporal_evidence():
    import ast
    from itertools import combinations
    from pathlib import Path

    import harness4d.check as check

    p = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(p.read_text())
    tree.body = [
        r
        for r in tree.body
        if isinstance(r, ast.FunctionDef) and r.name in {"_component_links", "_link_checks", "_link_evidence"}
    ]
    ns = dict(np=np, combinations=combinations)
    exec(compile(tree, str(p), "exec"), ns)
    # Unindexed parts can move inward while both touch a common moving piece.
    points = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    fs = np.array([[0, 1, 2], [1, 2, 3], [0, 4, 5], [0, 5, 1], [4, 5, 6], [5, 6, 7]])
    faces = np.vstack([fs + j * 8 for j in range(3)])
    pair = []
    for sign in (-1, 1):
        x = points * [1, 1, 9]
        x[:, 0] += sign * (6 + x[:, 2] * 0.4)
        pair.append(x)
    xyz = np.vstack([*pair, points * 3])
    assert len(ns["_component_links"](xyz, faces)) == 2
    rest = []
    links = ns["_component_links"](xyz, faces, remainder=rest)
    assert len(links) == 2 and len(rest) == 1
    np.testing.assert_array_equal(rest[0][0], np.arange(16, 24))
    np.testing.assert_array_equal(rest[0][1], fs)
    assert ns["_component_links"](xyz * [1, 0.01, 1], faces) is None
    target = [[1, 0.4, 0.5, [0.0, 0.0, 0.0]], [2, 0.2, None, [0.0, 0.0, 1.0]], [3, 1.0, 1.0, [0.0, 0.0, 2.0]]]
    history = dict(
        tool=dict(valid=True, openings_mm=[10.0, 9.0, 9.0, 9.0, 12.0], internal=[1, 2, 5], targets=dict(load=target))
    )
    summary = ns["_link_evidence"](history)[0]
    assert summary["crossing"] == 1 and summary["bilateral_near"] == 2
    assert summary["internal"] == dict(observed=5, crossing=3, windows=[[1, 2], [5, 5]])
    history["tool"]["valid"] = False
    assert ns["_link_evidence"](history) == []
    history["tool"].update(valid=True, internal=[])
    assert ns["_link_evidence"](history)[0]["internal"]["windows"] == []
    raw = dict(
        events=[],
        samples=5,
        crossings=0,
        contacts=[],
        probes=[],
        substeps=1,
        start=1,
        linked_surfaces=[summary, dict(summary, target="second")],
    )
    info = summarize_interactions(raw)
    assert info["crossings"] == 0 and info["internal_conflict"]
    md = check.format_check4d_report_md(dict(interaction=info), "1" * 64)
    assert md.count("Between links of") == 1 and "3/5 native frames" in md
    history["tool"]["targets"]["nearby"] = [[i, 0.5, 6.0, p] for i, _, _, p in target]
    assert len(ns["_link_evidence"](history)) == 1
    target[2][-1] = target[1][-1]
    assert not ns["_link_evidence"](history)


def test_internal_links_are_not_hidden_by_a_missing_external_target():
    import ast
    from pathlib import Path

    import harness4d.check as check

    path = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_link_checks", "_link_evidence"}
    ]
    ns = dict(np=np)
    exec(compile(tree, str(path), "exec"), ns)
    shared = {
        16: dict(vertex=16, vertices=8, diagonal_mm=3.0, frames=[1, 3]),
        24: dict(vertex=24, vertices=30, diagonal_mm=40.0, frames=[1, 2, 3]),
    }
    entry = dict(valid=True, openings_mm=[1.0, 1.0, 1.0], seeds=[0, 8], internal=[], shared=shared, targets={})
    history = dict(assembly=entry)
    assert ns["_link_evidence"](history) == []
    physical = ns["_link_checks"](history)
    assert physical[0]["shared_islands"][0]["vertex"] == 24
    assert physical[0]["shared_islands"][1]["windows"] == [[1, 1], [3, 3]]
    raw = dict(events=[], samples=3, crossings=0, contacts=[], probes=[], substeps=1, start=1, link_checks=physical)
    info = summarize_interactions(raw)
    assert not info["internal_conflict"] and not info["expected"] and not info["crossings"]
    report = check.format_check4d_report_md(dict(interaction=info), "f" * 64)
    assert "island containing vertex 24" in report and "intersects both links in 3/3" in report
    entry["internal"] = [2]
    raw["link_checks"] = ns["_link_checks"](history)
    info = summarize_interactions(raw)
    assert info["internal_conflict"] and not info["crossings"]
    assert raw["link_checks"][0]["internal"]["windows"] == [[2, 2]]
    entry.update(valid=False)
    assert ns["_link_checks"](history) == []


def test_summary_separates_verified_transfer_from_open_pickup():
    from harness4d.check import _summarize_pickup

    row = dict(
        grasp=0,
        status="evaluated",
        started_open=False,
        verified_transport=True,
        seated_pickup=None,
        max_drift_mm=1.0,
        passed=True,
        contact_volume=dict(complete=True, clear=True),
    )
    r = dict(records=[row], settings=dict(rate=240))
    q = _summarize_pickup(r)
    assert q["seated"] == 0 and q["transfers"] == 1 and not q["blocked"]
    row.update(started_open=True, seated_pickup=False)
    assert _summarize_pickup(r)["blocked"]
    row["contact_volume"] = dict(complete=False)
    row["verified_transport"] = None
    assert _summarize_pickup(r)["segments"][0]["result"] == "incomplete visible geometry"
    del row["contact_volume"]
    no_backend = _summarize_pickup(r)
    assert not no_backend["blocked"] and not no_backend["transfers"] and not no_backend["seated"]
    row["floor_clearance"] = dict(clear=False, actors=[dict(min_mm=-71)])
    assert _summarize_pickup(r)["blocked"]
    assert "floor" in _summarize_pickup(r)["segments"][0]["result"]
    del row["floor_clearance"]
    row["passed"] = False
    assert _summarize_pickup(r)["blocked"]


def test_contact_interruptions_keep_peak_failure_and_skip_approach():
    from harness4d.check import _carry_interruptions

    r = dict(first=4, peak=9, start=12, end=16, roles=["load", "a", "b"], rate=100)
    near = np.ones((2, 13), bool)
    near[:, :4] = False
    near[0, 4:7] = False
    near[0, 9] = False
    near[1, 12] = False
    a, b = _carry_interruptions(r, near)
    assert a["actor"] == "a" and a["missed"] == 4 and a["episodes"] == 2
    assert a["first"] == a["longest"]
    assert a["longest"]["steps"] == [4, 6] and a["longest"]["span_ms"] == 20
    assert a["at_peak"] == dict(steps=[9, 9], samples=1, span_ms=0, frames=[14.5, 14.5])
    assert b["at_peak"] is None and b["first"]["frames"] == [16, 16]
    assert "frames" not in _carry_interruptions(dict(r, synthetic_entry={}), near)[0]["at_peak"]
    near[:, 4:] = True
    assert all(z["episodes"] == 0 and z["longest"] is None for z in _carry_interruptions(r, near))


@pytest.mark.parametrize("initially_open", [True, False])
def test_transfer_cannot_mask_loss_of_bilateral_evidence(initially_open):
    from harness4d.check import _summarize_pickup

    timing = dict(
        carry_both=9,
        carry_samples=10,
        paired_at_peak=True,
        aperture_moved=True,
        both_before_lift=initially_open,
        lead_ms=25,
    )
    row = dict(
        grasp=1,
        status="evaluated",
        started_open=initially_open,
        verified_transport=True,
        seated_pickup=True if initially_open else None,
        max_drift_mm=0.7,
        passed=True,
        contact_volume=dict(complete=True, clear=True, seating=timing),
    )
    record = dict(records=[row], settings=dict(rate=240))
    result = _summarize_pickup(record)
    assert result["sustained_transfers"] == 1 and not result["blocked"]
    assert result["sustained_pickups"] == int(initially_open)
    assert result["continuity_evaluated"] == 1
    for hits, peak in [(9, False), (8, True)]:
        timing.update(carry_both=hits, paired_at_peak=peak)
        result = _summarize_pickup(record)
        assert result["transfers"] == 1 and not result["sustained_transfers"] and result["blocked"]
        assert not result["sustained_pickups"]
        assert "bilateral contact test failed" in result["segments"][0]["result"]
    timing.update(carry_both=10, paired_at_peak=None)
    result = _summarize_pickup(record)
    assert not result["continuity_evaluated"] and not result["sustained_transfers"]
    assert result["segments"][0]["sustained_transfer"] is None


def test_link_channels_preserve_geometry_and_correct_skew_edge_gap():
    import ast
    import math
    from pathlib import Path
    from types import SimpleNamespace

    import harness4d.check as check

    p = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(p.read_text())
    tree.body = [
        r
        for r in tree.body
        if isinstance(r, ast.FunctionDef)
        and r.name in {"_limited_link_path", "_shape_channels", "_interior_edge_distance"}
    ]
    ns = dict(np=np, math=math)
    exec(compile(tree, str(p), "exec"), ns)

    def tri(x):
        a = np.array(x, dtype=float)
        return SimpleNamespace(xyz=a, faces=[[0, 1, 2]], lo=a.min(0), hi=a.max(0))

    a = tri([(-1, 0, 0), (1, 0, 0), (0, 0, -1)])
    b = tri([(0, -1, 0.2), (0, 1, 0.2), (0, 0, 1.2)])
    assert abs(ns["_interior_edge_distance"](a, b, 1.0) - 0.2) < 1e-8
    q = np.zeros((31, 2))
    q[5:16, 0] = 0.05
    q[17:22, 1] = 0.03
    assert np.array_equal(ns["_limited_link_path"](q, 0), q)
    p = ns["_limited_link_path"](q, 6)
    assert np.all(p >= q) and np.linalg.norm(np.diff(p, axis=0)) < np.linalg.norm(np.diff(q, axis=0))
    result = np.zeros((31, 7, 3))
    result[:, 2:4, :2] = p[:, None, :]
    channels = ns["_shape_channels"](result, 1e-10)
    assert len(channels) == 2
    assert all(abs(w).max() <= 1 for _, w in channels)
    assert np.allclose(sum(spatial[None] * w[:, None, None] for spatial, w in channels), result)


def test_links_need_matching_audit(tmp_path):
    from harness4d.check import prepare_contact_geometry

    p = tmp_path / "input.blend"
    p.write_bytes(b"input")
    with pytest.raises(ValueError, match="Stale link"):
        prepare_contact_geometry(p, tmp_path / "output", dict(groups=[["a"], ["b"]]), links_from={})
    with pytest.raises(ValueError, match="bounded continuity"):
        prepare_contact_geometry(p, tmp_path / "output", dict(groups=[["a"], ["b"]]), continuity=-1.0)


def test_confinement_requires_unique_supported_motion(tmp_path):
    from harness4d.check import _confinement_pairs, prepare_contact_geometry

    groups = [["u"], ["v"], ["w"], ["x"]]
    data = dict(
        samples=11,
        substeps=2,
        start=0,
        events=[[4, [["v", "u"]]]],
        linked_surfaces=[dict(target="u", tool="w", bilateral_near=6, crossing=0, moving_intervals=3)],
    )
    assert _confinement_pairs(data, groups) == [("u", "v")]
    assert not _confinement_pairs(data, [["u"], ["v", "x"], ["w"]])
    data["events"].append([5, [["v", "x"]]])
    assert not _confinement_pairs(data, groups)
    p = tmp_path / "load.blend"
    p.write_bytes(b"parent")
    with pytest.raises(ValueError, match="Stale enclosure"):
        prepare_contact_geometry(p, tmp_path / "edit", dict(groups=groups), enclosure_from=data)
    assert p.read_bytes() == b"parent"


def test_confinement_requires_closed_regular_sections():
    from harness4d.check import _radial_rings

    n = 24
    t = np.arange(n) * 2 * np.pi / n
    x = np.vstack(
        [np.column_stack((r * np.cos(t), r * np.sin(t), np.full(n, z))) for r, z in [(3, 0), (3, 2), (2, 2), (2, 0)]]
    )
    f = []
    for i in range(4):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            f.extend([[a, b, (b + n) % len(x)], [(b + n) % len(x), (a + n) % len(x), a]])
    f = np.array(f)
    assert _radial_rings(x, f) == n
    assert _radial_rings(x, f[:-1]) is None
    x[3, 0] += 0.1
    assert _radial_rings(x, f) is None


def test_confinement_curve_does_not_move_endpoints_or_bridge_missing_coverage():
    from harness4d.check import _confinement_curve

    t = np.linspace(0, 1, 81)
    limit = np.full(len(t), 5.0)
    rel = np.column_stack((6 * np.sin(np.pi * t), np.zeros_like(t)))
    inside = np.ones(len(t), bool)
    out = _confinement_curve(rel, limit, inside, 4)
    assert out and out["info"]["max_shift_mm"] >= 0.999
    assert np.allclose(np.asarray(out["delta"])[[0, -1]], 0)
    assert np.allclose(np.asarray(out["slope"])[[0, -1]], 0)
    assert _confinement_curve(rel, limit, ~inside, 4) is None
    assert _confinement_curve(rel * 2, limit, inside, 4) is None


def test_transit_requires_consistent_native_evidence(tmp_path):
    from harness4d.check import _transit_events, prepare_contact_geometry

    groups = [["u"], ["a", "b"], ["v"]]
    spec = dict(groups=groups, grasps=[["u", "a", "b"]], windows=[list(range(6, 17))])
    data = dict(
        grasp_roles=spec["grasps"],
        actor_groups=groups,
        custom_clock=False,
        windows=spec["windows"],
        start=3,
        substeps=4,
        samples=101,
        events=[[3, [["u", "v"]]], [13, [["u", "v"], ["u", "a"]]], [14, [["v", "u"]]]],
    )
    assert _transit_events(data, spec) == [dict(actors=["u", "a", "b"], anchor=6, obstacle="v", ticks=[25, 26])]
    assert not _transit_events(dict(data, events=[[i, [["u", "v"]]] for i in range(12, 46)]), spec)
    different = dict(spec, grasps=spec["grasps"] + [["v", "a", "b"]], windows=spec["windows"] * 2)
    multiple = dict(data, grasp_roles=different["grasps"], windows=different["windows"])
    assert [q["actors"][0] for q in _transit_events(multiple, different)] == ["u", "v"]
    for conflict in [
        dict(actor_groups=groups[::-1]),
        dict(custom_clock=True),
        dict(topology_changes=[1]),
        dict(windows=[]),
        dict(substeps=0),
        dict(start=1.5),
        dict(events=[[101, [["u", "v"]]]]),
        dict(events=[[10, [["u", "unknown"]]]]),
    ]:
        with pytest.raises(ValueError):
            _transit_events({**data, **conflict}, spec)
    p = tmp_path / "in.blend"
    p.write_bytes(b"parent")
    with pytest.raises(ValueError, match="Stale transit"):
        prepare_contact_geometry(p, tmp_path / "out", spec, transit_from=data)
    with pytest.raises(ValueError, match="independently"):
        prepare_contact_geometry(p, tmp_path / "out", spec, transit_from=data, links_from=data)
    with pytest.raises(ValueError, match="pad gap"):
        prepare_contact_geometry(p, tmp_path / "out", spec, transit_gap_mm=0.2)
    assert p.read_bytes() == b"parent"


def test_preclosed_requires_complete_unmodified_free_replay(tmp_path):
    from harness4d.check import _preclosed_windows, prepare_contact_geometry

    roles = ["load", "l", "r"]
    contract = dict(groups=[["load"], ["l", "r"], ["part"]], grasps=[roles], windows=[[8, 9, 10, 12, 13, 14]])
    row = dict(
        grasp=0,
        interval=1,
        roles=[*roles, "part"],
        start=12,
        end=14,
        status="evaluated",
        started_open=False,
        contact_volume={"complete": True},
    )
    settings = dict(contract=contract, rate=240, context=True, floor=0.0)
    src = dict(settings=settings, context=True, records=[row], blend_sha256="source")
    assert _preclosed_windows(src, contract, "source") == [dict(grasp=0, interval=1, actors=roles, anchor=12)]
    for diff in [dict(started_open=True), dict(status="unavailable"), dict(contact_volume={"complete": False})]:
        assert not _preclosed_windows(dict(src, records=[dict(row, **diff)]), contract, "source")
    for diff in [dict(roles=roles), dict(start=8), dict(interval=0), dict(synthetic_entry={})]:
        with pytest.raises(ValueError):
            _preclosed_windows(dict(src, records=[dict(row, **diff)]), contract, "source")
    for diff in [dict(floor=None), dict(mount={}), dict(rate=48), dict(context=False), dict(approach={})]:
        with pytest.raises(ValueError):
            _preclosed_windows(dict(src, settings=dict(settings, **diff)), contract, "source")
    with pytest.raises(ValueError, match="Stale"):
        _preclosed_windows(src, contract, "new")
    with pytest.raises(ValueError, match="roles or times"):
        _preclosed_windows(src, dict(contract, windows=[[12, 13, 14]]), "source")
    path = tmp_path / "sample.blend"
    path.write_bytes(b"test")
    for params in [
        dict(pad_width_ratio=0.6),
        dict(pad_fit_from=src, pad_width_ratio=1.0),
        dict(pad_fit_from=src),
        dict(pad_fit_from=src, transit_from=src, transit_gap_mm=0.2),
    ]:
        with pytest.raises(ValueError):
            prepare_contact_geometry(path, tmp_path / "new", contract, **params)
    assert path.read_bytes() == b"test"


def test_entry_is_not_accepted_as_observed_closure():
    from harness4d.check import _entry_brake, _mount_windows

    with pytest.raises(ValueError, match="Synthetic entry"):
        _mount_windows({"settings": {"approach": {}}})
    goal = [0.0, 0.0, 0.0, 2.0, 11.0, 8.0, 3.0, 0.1, 0.0]
    row = dict(
        bottom_mm=[0.0, 0.0, 0.0, 1.0, 10.0, 6.0, 3.0, 0.05, -0.37],
        desired_bottom_mm=goal,
        reference_mm=[[0, 0, g] for g in goal],
        rate=240,
        first=3,
    )
    assert _entry_brake(row) == dict(stop=7, offset_mm=pytest.approx(0.57))
    assert _entry_brake(dict(row, bottom_mm=goal)) is None
    assert _entry_brake(dict(row, desired_bottom_mm=goal[:-1] + [5.0])) is None


def test_entry_checks_other_actors_even_with_clear_fingers():
    pytest.importorskip("scipy")
    md = pytest.importorskip("manifold3d")
    from harness4d.check import _audit_entry

    cube = md.Manifold.cube((2, 2, 2), True).to_mesh()
    mesh = dict(xyz_mm=np.array(cube.vert_properties[:, :3]).tolist(), faces=cube.tri_verts.tolist())
    pose = dict(xyz=[0.0, 0.0, 0.02], quat=[1, 0, 0, 0])
    actor = dict(xyz=[0.0, 0.0, 0.0], quat=[1, 0, 0, 0])
    check = dict(complete=True, peak_mm3=0.0, poses_above=[], seating={"open_start": True})
    row = dict(
        roles=["a", "b", "c", "d"],
        poses=[[pose, pose, pose, actor]],
        first=0,
        support_box=dict(size_mm=[20, 20, 2], center_mm=[0, 0, -1]),
        contact_surfaces=[mesh] * 4,
        bottom_mm=[0.1],
        desired_bottom_mm=[0.0],
        contact_volume=check,
        mount_audit=dict(links=[check, check], controlled=True),
    )
    contract = dict(groups=[["a"], ["b", "c"], ["d"]])
    result = _audit_entry(row, contract, 1.0)
    assert result["complete"] and not result["clear"] and result["above"] == 1
    assert result["peak_mm3"] == pytest.approx(4.0)
    actor["xyz"][2] = 0.02
    assert _audit_entry(row, contract, 1.0)["clear"]
    assert not _audit_entry(dict(row, bottom_mm=[0.51]), contract, 1.0)["clear"]


def test_assembly_detour_and_parallel_pad_geometry():
    import ast
    from pathlib import Path

    import harness4d.check as check

    p = Path(check.__file__).with_name("blender_audit.py")
    t = ast.parse(p.read_text())
    t.body = [
        r
        for r in t.body
        if isinstance(r, ast.FunctionDef) and r.name in {"_passage_offset", "_detour_profile", "_parallel_pad"}
    ]
    api = dict(np=np)
    exec(compile(t, str(p), "exec"), api)
    x = np.arange(101)
    z = (x - 45) * 0.3
    out = (55 - x)[:, None]
    q = api["_passage_offset"](z, out, 46, 54, 100)
    v, s = api["_detour_profile"](x, **q)
    assert not np.any(v[:, :2]) and np.allclose(v[[0, -1]], 0) and np.allclose(s[[0, -1]], 0)
    assert np.all((v[:, 2] + 1e-8 >= z) | (out[:, 0] <= 0))
    assert api["_passage_offset"](z, np.ones_like(out), 46, 54, 100) is None
    angle = np.arange(-4, 5) * 0.11
    norm = np.array([np.cos(angle), np.sin(angle)]).T
    a = np.full(len(angle), 30.0)
    for side in [0, 1]:
        V, F = api["_parallel_pad"](np.array([[30.0, -6.0, 1.0], [38.0, 6.0, 10.0]]), norm, a, 0.2, side)
        assert np.isfinite(V).all() and np.linalg.det(V[F]).sum() > 0
        support = V[1 - side :: 4, :2] @ norm.T
        assert np.allclose(support.max(1), 30.0 + (0.2 if side else -0.2))
        E = np.asarray(F)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        assert sorted(map(tuple, E)) == sorted(map(tuple, E[:, ::-1]))


def test_rotating_surface_needs_a_curvature_bound_and_initial_check():
    import itertools

    from scipy.spatial.transform import Rotation

    from harness4d.check import audit_surface_motion

    ipc = pytest.importorskip("ipctk")
    ipc.set_num_threads(1)
    f = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 3, 7],
            [1, 7, 5],
        ]
    )
    cube = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
    rod = cube * [1, 0.03, 0.06]
    moving = rod @ Rotation.from_euler("z", [[-60], [60]], degrees=True).as_matrix()
    fixed = cube * 0.05 + [0.8, 0, 0]
    poses = dict(a=moving, b=np.stack([fixed] * 2))
    triangles = dict(a=f, b=f)
    groups = [["a"], ["b"]]
    assert moving[:, :, 0].max() < fixed[:, 0].min()
    report = audit_surface_motion(poses, triangles, groups)
    assert report["alerts"] == [dict(pair=["a", "b"], interval=0, witness=0.5)]
    assert not report["clear"]
    fixed_report = audit_surface_motion(poses, triangles, groups, knots={0: [(0.5, dict(b=[0.0, 0.0, 1.0]))]})
    assert fixed_report["clear"] and fixed_report["flagged"] == 0
    at_rest = poses | dict(a=np.stack([rod] * 2))
    assert audit_surface_motion(at_rest, triangles, groups)["alerts"][0]["witness"] == 0
    bad = triangles | dict(b=np.vstack([f, [1, 1, 1]]))
    partial = audit_surface_motion(poses | dict(b=poses["b"] + 5), bad, groups)
    assert not partial["clear"] and partial["partial"] == dict(b=1)
    with pytest.raises(ValueError, match="offset"):
        audit_surface_motion(poses, triangles, groups, knots={0: [(0.5, dict(a=[2, np.nan, 0]))]})
    with pytest.raises(ValueError, match="positions"):
        audit_surface_motion(poses | dict(a=moving[:1]), triangles, groups)
    with pytest.raises(ValueError, match="triangle"):
        audit_surface_motion(poses, triangles | dict(b=f + 2), groups)
    with pytest.raises(ValueError, match="disjoint"):
        audit_surface_motion(poses, triangles, [["a"], ["a", "b"]])


def test_native_curve_replay_rejects_changed_or_stale_geometry(tmp_path):
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    import harness4d.check as check

    src = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(src.read_text())
    tree.body = [r for r in tree.body if isinstance(r, ast.ClassDef) and r.name == "_NativePaths"]
    ns = dict(np=np)
    exec(compile(tree, str(src), "exec"), ns)
    capture = ns["_NativePaths"]
    groups = [["fixed"], ["moving"]]
    f = [[0, 1, 2]]
    p = np.eye(3)
    fixed = SimpleNamespace(xyz=p, faces=f)
    moving = SimpleNamespace(xyz=p + [0, 0, 4], faces=f)
    meshes = dict(fixed=fixed, moving=moving)
    broken = capture(2)
    broken.add(0, meshes, 10)
    moving.faces = [[0, 2, 1]]
    broken.add(1, meshes, 10)
    err = check._verify_native(tmp_path, groups, broken.save(tmp_path))
    assert not err["clear"] and "topology change" in err["unknown"]
    moving.faces = f
    record = capture(2)
    for j in range(2):
        record.add(j, meshes, 10.0)
    assert record.save(tmp_path) is None
    with np.load(tmp_path / "native_0.npz") as rec:
        assert np.allclose(rec["points"][1], p * 10)
    with pytest.raises(ValueError, match="Mismatched"):
        check._verify_native(tmp_path, groups[::-1], None)
    pytest.importorskip("ipctk")
    assert check._verify_native(tmp_path, groups, None)["clear"]


def _free_example(settle=0):
    groups, grip = [["payload"], ["left", "right"]], [["payload", "left", "right"]]
    windows = [[4, 5, 6]]
    contract = dict(groups=groups, grasps=grip, windows=windows)

    # Four animation checks and ten engine measurements per frame have two shared instants.
    def motion(shift, drift, stamp):
        t = np.arange(21) / 4
        x = np.column_stack((t + shift, t * 0, drift * t))
        track = dict(stable=True, vertices=3, topology="patch", centers_mm=x.tolist())
        return dict(
            fps=24,
            substeps=4,
            start=1,
            samples=21,
            blend_sha256=stamp * 64,
            actor_groups=groups,
            grasp_roles=grip,
            windows=windows,
            payload_motion={"payload": track},
        )

    before = motion(0, 0, "a")
    after = motion(2, 1, "b")
    t = np.r_[np.zeros(settle), np.arange(51) / 10]
    target = np.column_stack((t, t * 0, t))
    settings = dict(rate=240, contract=contract, context=True)
    if settle:
        settings["mount"] = dict(initial_settle=settle, intervals=[[0, 0]])
    r = dict(
        begin=1,
        start=4,
        end=6,
        first=30 + settle,
        settling=settle,
        roles=grip[0],
        grasp=0,
        interval=0,
        rate=240,
        status="evaluated",
        reference_mm=target.tolist(),
        poses=[[dict(xyz=p.tolist())] for p in target / 100],
    )
    if settle:
        r["mount_test"] = {"status": "evaluated"}
    free = dict(context=True, settings=settings, records=[r], blend_sha256=after["blend_sha256"])
    return before, after, free


@pytest.mark.parametrize("settle", [0, 4])
def test_topology_edit_remains_a_missing_free_measurement(settle):
    from harness4d.check import _compare_free_motion, _payload_motion_report, compare_payload_motion

    parent, child, replay = _free_example(settle)
    child["payload_motion"]["payload"]["vertices"] = 6
    with pytest.raises(ValueError, match="Unmatched payload topology"):
        compare_payload_motion(parent, child, limit_mm=6.0)
    animation = _payload_motion_report(parent, child, limit_mm=6.0)
    assert not animation["passed"] and not animation["tracks"]
    assert animation["unmatched"] == {"payload": {"parent_vertices": 3, "candidate_vertices": 6}}
    result = _compare_free_motion(parent, child, replay, 6.0)
    assert result["requested"] == 1 and result["missing"] == [[0, 0]]
    assert not result["complete"] and result["passed"] is None and result["evaluated"] == 0
    # A shape edit must not bypass the provenance and clock checks.
    replay["records"][0]["first"] += 1
    with pytest.raises(ValueError, match="Unaligned"):
        _compare_free_motion(parent, child, replay, 6.0)


def test_partial_topology_change_keeps_other_tracks_without_shrinking_the_denominator():
    from copy import deepcopy

    from harness4d.check import _compare_free_motion, _payload_motion_report

    parent, child, replay = _free_example()
    # The fixture intentionally shares role definitions between the replays.
    roles = ["second", "left", "right"]
    child["actor_groups"].append(["second"])
    child["grasp_roles"].append(roles)
    child["windows"].append([4, 5, 6])
    for data in [parent, child]:
        data["payload_motion"]["second"] = deepcopy(data["payload_motion"]["payload"])
    child["payload_motion"]["second"]["topology"] = "other"
    replay["records"].append(dict(deepcopy(replay["records"][0]), grasp=1, roles=roles))
    report = _payload_motion_report(parent, child, limit_mm=6.0)
    assert set(report["tracks"]) == {"payload"} and set(report["unmatched"]) == {"second"}
    assert report["tracks"]["payload"]["within_budget"] and not report["passed"]
    direct = _compare_free_motion(parent, child, replay, 6.0)
    assert direct["requested"] == 2 and direct["missing"] == [[1, 0]]
    assert direct["evaluated"] == direct["within"] == 1 and direct["passed"] is False
    child["payload_motion"]["second"]["centers_mm"] = []
    with pytest.raises(ValueError, match="Incomplete motion"):
        _payload_motion_report(parent, child, limit_mm=6.0)


@pytest.mark.parametrize("settle", [0, 4])
def test_compare_free_motion_on_shared_clock(settle):
    from harness4d.check import _compare_free_motion, compare_payload_motion

    a, b, replay = _free_example(settle)
    assert compare_payload_motion(a, b, limit_mm=6.0)["passed"]
    q = _compare_free_motion(a, b, replay, 5.0)
    assert q["shared_hz"] == 48 and not q["passed"]
    row = q["segments"][0]
    assert row["samples"] == 5
    assert row["tracking_peak_mm"] == pytest.approx(0.0)
    assert row["world_peak_mm"] == pytest.approx(np.hypot(2.0, 5.0))
    assert row["relative_peak_mm"] == pytest.approx(5.0)
    assert row["relative_peak_frame"] == 6
    assert _compare_free_motion(a, b, replay, 6.0)["passed"]
    # The edited animation is admissible, but the uncommanded load drifts mid-carry.
    replay["records"][0]["poses"][settle + 35][0]["xyz"][2] += 0.04
    bad = _compare_free_motion(a, b, replay, 6.0)
    assert not bad["passed"]
    assert bad["segments"][0]["relative_peak_frame"] == 4.5
    assert bad["segments"][0]["tracking_peak_mm"] == pytest.approx(4.0)


def test_free_trajectory_provenance_and_missing_data():
    from harness4d.check import _compare_free_motion

    a, b, replay = _free_example()
    for row in (
        dict(settling=3),
        dict(grasp=1),
        dict(start=5),
        dict(interval=1),
        dict(roles=["left"]),
        dict(poses=[]),
        dict(rate=480),
        dict(first=1),
        dict(synthetic_entry={}),
    ):
        altered = replay | {"records": [replay["records"][0] | row]}
        with pytest.raises(ValueError):
            _compare_free_motion(a, b, altered, 10.0)
    with pytest.raises(ValueError):
        _compare_free_motion(a, b, replay | {"blend_sha256": a["blend_sha256"]}, 10.0)
    with pytest.raises(ValueError):
        _compare_free_motion(a | {"windows": [[]]}, b, replay, 10.0)
    with pytest.raises(ValueError):
        _compare_free_motion(a, b, replay | {"records": replay["records"] * 2}, 10.0)
    with pytest.raises(ValueError):
        _compare_free_motion(a, b, replay | {"records": [dict(status="evaluated")]}, 10.0)
    assert _compare_free_motion(a, b, replay | {"records": [dict(status="unavailable")]}, 10.0)["passed"] is None
    replay["records"][0]["reference_mm"][-1][1] += 3.0
    with pytest.raises(ValueError, match="targets"):
        _compare_free_motion(a, b, replay, 10.0)


def test_missing_span_cannot_turn_a_partial_motion_comparison_into_a_pass():
    from harness4d.check import _compare_free_motion, _freeze_grasp_windows

    a, b, replay = _free_example()
    spec = replay["settings"]["contract"]
    original = {"groups": spec["groups"], "grasps": spec["grasps"]}
    assert _freeze_grasp_windows(original, a) == spec
    assert "windows" not in original
    with pytest.raises(ValueError, match="windows"):
        _freeze_grasp_windows(spec | {"windows": [[5]]}, a)
    with pytest.raises(ValueError, match="roles"):
        _freeze_grasp_windows(spec | {"grasps": []}, a)
    # The first interval is present in the animation but absent in the free replay.
    spec["windows"] = a["windows"] = b["windows"] = [[1, 2, 4, 5, 6]]
    replay["records"][0]["interval"] = 1
    report = _compare_free_motion(a, b, replay, 6.0)
    assert report["requested"] == 2 and report["within"] == report["evaluated"] == 1
    assert report["missing"] == [[0, 0]] and not report["complete"] and not report["passed"]
    replay["records"].append({"status": "unavailable", "grasp": 0, "interval": 0})
    assert report == _compare_free_motion(a, b, replay, 6.0)
    replay["records"][0]["status"] = "driver_mismatch"
    assert not _compare_free_motion(a, b, replay, 6.0)["segments"][0]["driver_verified"]


def test_only_requested_mount_intervals_define_mounted_coverage():
    from harness4d.check import _compare_free_motion, _requested_motion_spans

    a, b, replay = _free_example(4)
    settings = replay["settings"]
    settings["contract"]["windows"] = a["windows"] = b["windows"] = [[1, 2, 4, 5, 6]]
    replay["records"][0]["interval"] = 1
    settings["mount"]["intervals"] = [[0, 1]]
    report = _compare_free_motion(a, b, replay, 6.0)
    assert report["passed"] and report["complete"] and report["requested"] == 1
    replay["records"][0]["status"] = "driver_mismatch"
    assert _compare_free_motion(a, b, replay, 6.0)["passed"]
    replay["records"][0].pop("mount_test")
    assert not _compare_free_motion(a, b, replay, 6.0)["passed"]
    for intervals in ([], [[1, 2]], [[0, 1], [0, 1]], [[False, 1]], [[0, 0]]):
        settings["mount"]["intervals"] = intervals
        with pytest.raises(ValueError):
            _compare_free_motion(a, b, replay, 6.0)
    assert _requested_motion_spans([[1, 3, 4], [], [3]], None) == ({(0, 0), (0, 1), (2, 0)}, [1])
    for invalid in ([[2, 2]], [[3, 1]], [[True]], [[3.5]]):
        with pytest.raises(ValueError):
            _requested_motion_spans(invalid, None)


def test_supported_travel_has_its_own_motion_peak_and_ignores_pre_roll():
    import ast
    from pathlib import Path

    import harness4d.check as check

    src = Path(check.__file__).with_name("blender_audit.py")
    tree = ast.parse(src.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_travel_window"]
    ns = {"np": np}
    exec(compile(tree, str(src), "exec"), ns)
    travel = ns["_travel_window"]
    xyz = np.array([[0., 0., 35.], [0., 0., 0.], [10., 0., 0.], [4., 0., 2.]])
    assert travel(xyz, 1, 1) == dict(peak=2, travel_mm=10.0, rise_mm=2.0, approach_frames=1, truncated=True)
    assert not travel(xyz, 1, 4)["truncated"]
    assert travel(xyz, 0, 0)["peak"] == 2
    with pytest.raises(ValueError, match="10 mm"):
        travel(xyz, 2, 1)
    with pytest.raises(ValueError):
        travel(xyz + np.nan, 1, 1)


def test_supported_travel_requires_tracking_both_pads_and_all_visible_surfaces():
    from harness4d.check import _travel_result

    seat = dict(carry_both=9, carry_samples=10, paired_at_peak=True)
    record = dict(
        contact_volume={"seating": seat}, transport_audit=dict(complete=True, above=0),
        floor_clearance={"clear": True}, status="evaluated", mount_test={"status": "driver_mismatch"},
        max_drift_mm=2.0, max_angle_deg=6.0,
    )
    assert _travel_result(record, False)["carried"]
    assert _travel_result(record, True)["carried"] is None
    for diff in [
        dict(floor_clearance={"clear": False}), dict(max_angle_deg=6.1), dict(max_drift_mm=2.1),
        dict(contact_volume={"seating": seat | {"paired_at_peak": False}}),
        dict(contact_volume={"seating": seat | {"carry_both": 8}}),
        dict(transport_audit={"complete": True, "above": 1}),
    ]:
        assert _travel_result(record | diff, False)["carried"] is False
    for diff in [
        dict(floor_clearance={}), dict(status="driver_mismatch"), dict(contact_volume={"seating": None}),
        dict(transport_audit={"complete": False, "above": 0}),
    ]:
        assert _travel_result(record | diff, False)["carried"] is None


def test_supported_transport_must_not_count_as_an_observed_pickup(tmp_path):
    from harness4d.check import (
        _compare_free_motion,
        _mount_windows,
        _preclosed_windows,
        _summarize_pickup,
        validate_supported_transport,
    )
    a, b, replay = _free_example()
    replay["settings"]["transport_only"] = True
    contract = replay["settings"]["contract"]
    with pytest.raises(ValueError):
        _compare_free_motion(a, b, replay, 1.0)
    with pytest.raises(ValueError):
        _mount_windows(replay)
    with pytest.raises(ValueError):
        _preclosed_windows(replay, contract, replay["blend_sha256"])
    with pytest.raises(ValueError):
        _summarize_pickup(replay)
    with pytest.raises(ValueError, match="known floor"):
        validate_supported_transport("missing.blend", tmp_path, contract, floor_z=None, overlap_limit_mm3=1)

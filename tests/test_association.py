import numpy as np

from cctrack.association import (associate, constrained_average_linkage, forbid_matrix, motion_compat,
                                 pairwise_similarity, sequential_hungarian)
from cctrack.config import load_config
from cctrack.reid import l2norm
from cctrack.tracklets import Tracklet

D = 32


def make_tracklet(tid, cam_idx, start, end, emb, box=(100, 100, 140, 220), n_emb=6, seed=0, local_id=None):
    rng = np.random.default_rng(seed + tid)
    frames = np.arange(start, end + 1)
    obs = np.zeros((len(frames), 9))
    obs[:, 0] = frames
    obs[:, 1] = local_id if local_id is not None else tid
    obs[:, 2:6] = box
    obs[:, 6] = 0.9
    e = l2norm(emb[None, :] + 0.08 * rng.normal(size=(n_emb, len(emb)))).astype(np.float32)
    t = Tracklet(tid=tid, camera=f"cam{cam_idx}", cam_idx=cam_idx, local_id=tid, seg=0, obs=obs, embs=e,
                 emb_q=np.full(n_emb, 0.8), emb_frames=np.linspace(start, end, n_emb), fps=10.0)
    t.descriptor = l2norm(e.mean(0)).astype(np.float32)
    t.protos = e[:3].copy()
    return t


def identities(k, seed=1):
    rng = np.random.default_rng(seed)
    return l2norm(rng.normal(size=(k, D)))


def cfg():
    return load_config(None, ["association.cross_cam_threshold=0.6", "association.same_cam_threshold=0.5"])


def test_recovers_identities_across_cameras():
    ids = identities(4)
    ts, truth = [], []
    tid = 0
    for cam in range(3):
        for p in range(4):
            ts.append(make_tracklet(tid, cam, 0 + p * 5, 100 + p * 5, ids[p]))
            truth.append(p)
            tid += 1
    gids, _ = associate(cfg(), ts)
    truth = np.array(truth)
    assert len(set(gids)) == 4
    for p in range(4):                      # every identity maps to exactly one global id
        assert len(set(gids[truth == p])) == 1


def test_same_camera_overlap_is_never_merged():
    e = identities(1)[0]
    a = make_tracklet(0, 0, 0, 100, e)
    b = make_tracklet(1, 0, 20, 120, e)        # identical appearance, but overlapping in the same camera
    gids, _ = associate(cfg(), [a, b])
    assert gids[0] != gids[1]
    assert forbid_matrix([a, b], 5)[0, 1]


def test_cannot_link_propagates_through_clusters():
    e = identities(1)[0]
    a = make_tracklet(0, 0, 0, 100, e)
    b = make_tracklet(1, 1, 0, 100, e)
    c = make_tracklet(2, 0, 10, 90, e)         # overlaps a in camera 0, similar to b
    gids, _ = associate(cfg(), [a, b, c])
    assert gids[0] != gids[2]                   # a and c can never share an identity, even via b


def test_fragments_in_one_camera_are_stitched():
    e = identities(1)[0]
    a = make_tracklet(0, 0, 0, 50, e, box=(100, 100, 140, 220))
    b = make_tracklet(1, 0, 55, 120, e, box=(104, 100, 144, 220))     # continues right after
    gids, _ = associate(cfg(), [a, b])
    assert gids[0] == gids[1]


def test_different_people_stay_apart():
    ids = identities(2)
    a = make_tracklet(0, 0, 0, 100, ids[0])
    b = make_tracklet(1, 1, 0, 100, ids[1])
    gids, _ = associate(cfg(), [a, b])
    assert gids[0] != gids[1]


def test_pair_floor_blocks_chaining():
    # A~B and B~C are similar, A~C is not: average linkage with a floor must not build one chain
    sim = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.8], [0.1, 0.8, 1.0]])
    forb = np.zeros((3, 3), bool)
    no_floor = constrained_average_linkage(sim, forb, 0.45)
    with_floor = constrained_average_linkage(sim, forb, 0.45, floor=0.45 - 0.2)
    assert len(set(no_floor)) == 1          # (0.8+0.8+0.1)/3 ... would chain everything together
    assert len(set(with_floor)) == 2


def test_orphan_with_wrong_appearance_is_not_attached():
    ids = identities(2)
    a = make_tracklet(0, 0, 0, 60, ids[0])
    orphan = make_tracklet(1, 0, 63, 80, ids[1], n_emb=1, box=(102, 100, 142, 220))   # right place, wrong person
    gids, _ = associate(cfg(), [a, orphan])
    assert gids[0] != gids[1]


def test_orphan_without_embedding_is_attached_by_motion():
    e = identities(1)[0]
    a = make_tracklet(0, 0, 0, 60, e)
    o = make_tracklet(1, 0, 63, 80, e, n_emb=1, box=(102, 100, 142, 220))
    o.descriptor, o.protos = None, None
    o.embs, o.emb_q, o.emb_frames = o.embs[:0], o.emb_q[:0], o.emb_frames[:0]
    gids, _ = associate(cfg(), [a, o])
    assert gids[0] == gids[1]


def test_hungarian_baseline_runs_and_respects_one_to_one():
    ids = identities(3)
    ts = [make_tracklet(i + 3 * c, c, 0, 100, ids[i]) for c in range(2) for i in range(3)]
    c = load_config(None, ["association.method=hungarian", "association.cross_cam_threshold=0.6"])
    gids, _ = associate(c, ts)
    assert len(set(gids)) == 3


def test_pairwise_similarity_is_symmetric_and_bounded():
    ids = identities(3)
    ts = [make_tracklet(i, i % 2, 0, 50, ids[i]) for i in range(3)]
    S = pairwise_similarity(ts, 0.7)
    assert np.allclose(S, S.T, atol=1e-5)
    assert S.max() <= 1.0001


def test_motion_compat_rules():
    e = identities(1)[0]
    a = make_tracklet(0, 0, 0, 50, e)
    near = make_tracklet(1, 0, 55, 90, e, box=(105, 100, 145, 220))
    far = make_tracklet(2, 0, 55, 90, e, box=(900, 100, 940, 220))
    late = make_tracklet(3, 0, 300, 340, e)
    other_cam = make_tracklet(4, 1, 55, 90, e)
    assert motion_compat(a, near, 3.0, 1.5) > 0.5
    assert motion_compat(a, far, 3.0, 1.5) == 0.0
    assert motion_compat(a, late, 3.0, 1.5) == 0.0
    assert motion_compat(a, other_cam, 3.0, 1.5) == 0.0


def _make_trk_ext(tid: int, cam: str, cam_idx: int, start: int, n: int, vec: np.ndarray,
                  color_torso: np.ndarray | None = None, color_legs: np.ndarray | None = None):
    from cctrack.extract import OCC
    from cctrack.tracklets import Tracklet

    obs = np.zeros((n, OCC + 1), dtype=np.float32)
    obs[:, 0] = np.arange(start, start + n)
    obs[:, 1] = tid
    obs[:, 2:6] = [100, 100, 150, 240]
    obs[:, 6] = 0.9
    embs = np.tile(vec[None, :], (max(4, min(n, 6)), 1))
    t = Tracklet(
        tid=tid, camera=cam, cam_idx=cam_idx, local_id=tid, seg=0,
        obs=obs, embs=embs, emb_q=np.ones(len(embs), np.float32),
        emb_frames=np.arange(start, start + len(embs)),
        color_torso=color_torso, color_legs=color_legs,
    )
    t.descriptor = vec.astype(np.float32).copy()
    t.protos = embs.astype(np.float32).copy()
    return t


def test_color_veto_blocks_different_outfits():
    cfg = load_config(None, ["association.center_mode=none", "association.color_veto_threshold=0.45"])
    v = np.eye(32, dtype=np.float32)[0]
    ct1 = np.eye(76, dtype=np.float32)[0]
    cl1 = np.eye(76, dtype=np.float32)[1]
    ct2 = np.eye(76, dtype=np.float32)[2]
    cl2 = np.eye(76, dtype=np.float32)[3]
    t1 = _make_trk_ext(0, "c0", 0, 0, 20, v, ct1, cl1)
    t2 = _make_trk_ext(1, "c1", 1, 0, 20, v, ct2, cl2)
    gids, _ = associate(cfg, [t1, t2])
    assert len(set(gids.tolist())) == 2
    assert t1.confidence == "rejected" and t2.confidence == "rejected"


def test_ambiguity_margin_defers_borderline_rival():
    cfg = load_config(None, [
        "association.center_mode=none",
        "association.cross_cam_threshold=0.35",
        "association.confirmed_threshold=0.46",
        "association.ambiguity_margin=0.05",
        "association.color_veto_threshold=0.0",
    ])
    # Query in cam0; two overlapping rivals in cam1 both near ~0.40 and ~0.38 (< 0.46, diff 0.02 < 0.05)
    v0 = np.eye(32, dtype=np.float32)[0]
    v1 = 0.40 * v0 + np.sqrt(1 - 0.40 ** 2) * np.eye(32, dtype=np.float32)[1]
    v2 = 0.38 * v0 + np.sqrt(1 - 0.38 ** 2) * np.eye(32, dtype=np.float32)[2]
    t0 = _make_trk_ext(0, "c0", 0, 0, 20, v0)
    t1 = _make_trk_ext(1, "c1", 1, 0, 20, v1)
    t2 = _make_trk_ext(2, "c1", 1, 0, 20, v2)
    gids, info = associate(cfg, [t0, t1, t2])
    assert len(set(gids.tolist())) == 3
    assert t0.confidence == "uncertain"
    assert info["tiers"]["uncertain"] >= 1


def test_non_destructive_centering_and_min_pool():
    cfg = load_config(None, ["association.center_mode=global", "association.min_center_tracklets=8"])
    ts = [_make_trk_ext(k, f"c{k % 2}", k % 2, 0, 20, np.eye(32, dtype=np.float32)[k]) for k in range(10)]
    orig_desc = [t.descriptor.copy() for t in ts]
    g1, info1 = associate(cfg, ts)
    g2, info2 = associate(cfg, ts)
    assert np.array_equal(g1, g2)
    assert np.allclose(info1["S"], info2["S"])
    for t, d0 in zip(ts, orig_desc):
        assert np.allclose(t.descriptor, d0)

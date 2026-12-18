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

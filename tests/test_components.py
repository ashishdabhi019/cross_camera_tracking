import numpy as np
import pytest

from cctrack.config import load_config
from cctrack.quality import cheap_quality, occlusion_ratio
from cctrack.reid import ColorHistEmbedder, OnnxEmbedder, l2norm
from cctrack.tracklets import find_split_points, interaction_cut_frames


def test_split_finds_the_switch():
    rng = np.random.default_rng(0)
    a, b = l2norm(rng.normal(size=(2, 64)))
    e = np.concatenate([l2norm(a + 0.1 * rng.normal(size=(12, 64))), l2norm(b + 0.1 * rng.normal(size=(9, 64)))])
    cuts = find_split_points(e, np.ones(len(e)), 0.45, 3, 3)
    assert cuts == [12]


def test_split_leaves_homogeneous_track_alone():
    rng = np.random.default_rng(1)
    a = l2norm(rng.normal(size=64))
    e = l2norm(a + 0.1 * rng.normal(size=(30, 64)))
    assert find_split_points(e, np.ones(30), 0.45, 3, 3) == []


def test_occlusion_ratio():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], float)
    occ = occlusion_ratio(boxes)
    assert abs(occ[0] - 0.5) < 1e-6 and abs(occ[1] - 0.5) < 1e-6 and occ[2] == 0


def test_quality_gates():
    q = load_config().quality
    boxes = np.array([[100, 100, 160, 260],     # good
                      [100, 100, 110, 130],     # too small
                      [0, 100, 60, 260],        # touches the border (kept, penalised)
                      [300, 100, 460, 160]], float)   # wrong aspect (lying/horizontal), clear of the others
    conf = np.array([0.9, 0.9, 0.9, 0.9])
    qual, ok, occ = cheap_quality((480, 640, 3), boxes, conf, q)
    assert ok[0] and not ok[1] and not ok[3]
    assert qual[2] < qual[0]


def test_color_hist_embeddings_are_unit_norm_and_discriminative():
    def person(shirt, pants):
        im = np.zeros((128, 48, 3), np.uint8)
        im[:] = (110, 110, 110)
        im[20:70, 6:42] = shirt
        im[70:125, 8:40] = pants
        return im
    emb = ColorHistEmbedder().embed([person((0, 0, 200), (120, 40, 20)), person((0, 0, 205), (125, 45, 20)),
                                     person((40, 180, 40), (30, 30, 30))])
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    assert emb[0] @ emb[1] > 0.9 > emb[0] @ emb[2]


def test_onnx_embedder_roundtrip(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    # tiny "Re-ID model": global mean over H and W -> a 3-d feature per image, dynamic batch
    node = helper.make_node("ReduceMean", ["x"], ["y"], axes=[2, 3], keepdims=0)
    graph = helper.make_graph(
        [node], "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 256, 128])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "tiny.onnx"
    onnx.save(model, str(path))
    emb = OnnxEmbedder(path, device="cpu", flip_tta=True, batch_size=2)
    crops = [np.full((100, 40, 3), v, np.uint8) for v in (30, 120, 220)]
    out = emb.embed(crops)
    assert out.shape == (3, 3) and np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_interaction_cut_is_made_mid_occlusion_and_respects_min_piece():
    frames = np.arange(0, 60)
    occ = np.zeros(60)
    occ[30:36] = 0.6                      # occluded run
    cuts = interaction_cut_frames(frames, occ, 0.3, 2, 6)
    assert cuts == [32.5]
    # too close to the start => would create a tiny piece => rejected
    occ2 = np.zeros(60)
    occ2[2:6] = 0.6
    assert interaction_cut_frames(frames, occ2, 0.3, 2, 6) == []
    # a single hot frame is not an interaction
    occ3 = np.zeros(60)
    occ3[30] = 0.9
    assert interaction_cut_frames(frames, occ3, 0.3, 2, 6) == []


def test_color_hist_embed_parts_dim_and_norm():
    import numpy as np
    from cctrack.reid import ColorHistEmbedder

    emb = ColorHistEmbedder()
    c1 = np.zeros((96, 48, 3), dtype=np.uint8)
    c1[:48, :] = (0, 0, 220)     # red torso (BGR)
    c1[48:, :] = (200, 0, 0)     # blue legs (BGR)
    c2 = np.zeros((96, 48, 3), dtype=np.uint8)
    c2[:48, :] = (0, 200, 0)     # green torso (BGR)
    c2[48:, :] = (30, 30, 30)    # dark legs

    P = emb.embed_parts([c1, c1.copy(), c2])
    assert P.shape == (3, 152)
    half = 76
    assert np.allclose(np.linalg.norm(P[:, :half], axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(P[:, half:], axis=1), 1.0, atol=1e-5)
    assert float(P[0, :half] @ P[1, :half]) > 0.99
    assert float(P[0, :half] @ P[2, :half]) < 0.7


def test_drop_densest_temporal_preserves_endpoints():
    from cctrack.extract import _drop_densest_temporal

    # Dense burst at frames 50..59 plus isolated endpoints at frame 0 and frame 100
    items = [(0.5, 0, b"a")] + [(0.6 + 0.01 * k, 50 + k, b"m") for k in range(10)] + [(0.4, 100, b"z")]
    while len(items) > 4:
        _drop_densest_temporal(items, 4, frame_fn=lambda x: x[1], qual_fn=lambda x: x[0])
    kept_frames = sorted(x[1] for x in items)
    assert kept_frames[0] == 0 and kept_frames[-1] == 100


def test_centered_split_and_dedup():
    import numpy as np
    from cctrack.reid import l2norm
    from cctrack.tracklets import Tracklet, _dedup_camera_tracklets, find_split_points
    from cctrack.extract import OCC

    # Positive-orthant bias makes uncentered cos > 0.9 even across two distinct IDs
    rng = np.random.default_rng(7)
    mu = np.zeros(32, dtype=np.float32)
    mu[:16] = 1.0
    a = np.zeros(32, dtype=np.float32)
    a[16] = 0.25
    b = np.zeros(32, dtype=np.float32)
    b[17] = 0.25
    raw_e = np.stack([l2norm(mu + a + 0.01 * rng.normal(size=32).astype(np.float32)) for _ in range(6)]
                     + [l2norm(mu + b + 0.01 * rng.normal(size=32).astype(np.float32)) for _ in range(6)])
    q = np.ones(12, dtype=np.float32)
    assert find_split_points(raw_e, q, thr=0.40, min_support=3, max_splits=4) == []
    centered = l2norm(raw_e - l2norm(mu))
    assert find_split_points(centered, q, thr=0.40, min_support=3, max_splits=4) == [6]

    # Dedup twin overlapping NMS boxes without merging separate boxes
    def _mk(tid: int, box: tuple[float, float, float, float], vec: np.ndarray) -> Tracklet:
        obs = np.zeros((10, OCC + 1), dtype=np.float32)
        obs[:, 0] = np.arange(10)
        obs[:, 1] = tid
        obs[:, 2:6] = box
        obs[:, 6] = 0.9 - 0.1 * (tid - 1)
        embs = np.tile(vec[None, :], (4, 1))
        t = Tracklet(tid=tid, camera="cam0", cam_idx=0, local_id=tid, seg=0, obs=obs, embs=embs,
                     emb_q=np.ones(4, np.float32), emb_frames=np.arange(4))
        t.descriptor = vec.copy()
        t.protos = embs.copy()
        return t

    v1 = np.eye(32, dtype=np.float32)[0]
    v2 = np.eye(32, dtype=np.float32)[1]
    t1 = _mk(1, (100, 100, 150, 220), v1)
    t2 = _mk(2, (102, 102, 149, 218), v1)  # twin overlap > 0.85 IoU
    t3 = _mk(3, (300, 100, 350, 220), v2)  # far apart
    kept = _dedup_camera_tracklets([t1, t2, t3], max_protos=4, mu_split=None, min_iou=0.22, min_sim=0.48, min_ov=5)
    assert len(kept) == 2

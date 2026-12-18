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

import numpy as np

from cctrack.evaluation import metrics as M
from cctrack.evaluation.gt_io import CamBoxes


def gt_track(gid, frames, x=10, y=10, w=40, h=100, dx=0):
    return [(f, gid, x + dx * i, y, x + dx * i + w, y + h) for i, f in enumerate(frames)]


def cam(rows):
    rows = sorted(rows)
    return CamBoxes(np.array([r[0] for r in rows]), np.array([r[2:6] for r in rows], float),
                    np.array([r[1] for r in rows]), np.ones(len(rows)))


def test_iou():
    a = np.array([[0, 0, 10, 10.0]])
    b = np.array([[5, 0, 15, 10.0], [0, 0, 10, 10.0], [20, 20, 30, 30.0]])
    np.testing.assert_allclose(M.iou_matrix(a, b)[0], [1 / 3, 1.0, 0.0], atol=1e-6)


def test_perfect_prediction():
    g = cam(gt_track(1, range(20)) + gt_track(2, range(20), x=200))
    p = cam(gt_track(7, range(20)) + gt_track(8, range(20), x=200))
    d = M.detection_metrics(p.frames, p.boxes, p.conf, g)
    assert d["precision"] == d["recall"] == d["f1"] == 1.0 and abs(d["ap50"] - 1.0) < 1e-9
    c = M.clear_mot(p.frames, p.boxes, p.ids, g)
    assert c["mota"] == 1.0 and c["idsw"] == 0
    assert M.idf1_pooled([(p.frames, p.boxes, p.ids, g)])["idf1"] == 1.0


def test_one_id_switch_is_counted_once():
    g = cam(gt_track(1, range(10)))
    rows = gt_track(10, range(5)) + gt_track(11, range(5, 10))
    p = cam(rows)
    c = M.clear_mot(p.frames, p.boxes, p.ids, g)
    assert c["idsw"] == 1 and c["fp"] == 0 and c["fn"] == 0
    # IDF1: best single predicted id covers only half of the frames
    r = M.idf1_pooled([(p.frames, p.boxes, p.ids, g)])
    assert abs(r["idf1"] - 0.5) < 1e-9


def test_idf1_penalises_same_person_with_different_ids_across_cameras():
    g1, g2 = cam(gt_track(1, range(10))), cam(gt_track(1, range(10)))
    same = [(g1.frames, g1.boxes, np.full(10, 5), g1), (g2.frames, g2.boxes, np.full(10, 5), g2)]
    diff = [(g1.frames, g1.boxes, np.full(10, 5), g1), (g2.frames, g2.boxes, np.full(10, 6), g2)]
    assert M.idf1_pooled(same)["idf1"] == 1.0
    assert abs(M.idf1_pooled(diff)["idf1"] - 0.5) < 1e-9


def test_detection_counts_fp_fn():
    g = cam(gt_track(1, range(10)))
    p = cam(gt_track(1, range(8)) + [(0, 9, 300, 300, 340, 400)])
    d = M.detection_metrics(p.frames, p.boxes, p.conf, g)
    assert (d["tp"], d["fp"], d["fn"]) == (8, 1, 2)


def test_identity_accuracy_and_switches():
    gt = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    pred = np.array([5, 5, 5, 6, 7, 7, 7, 7])
    assert abs(M.identity_accuracy(gt, pred)["accuracy"] - 7 / 8) < 1e-9
    cams = np.zeros(8, int)
    fr = np.arange(8)
    assert M.id_switches_from_labels(cams, fr, gt, pred) == 1


def test_identity_accuracy_ignores_unlabelled():
    gt = np.array([1, 1, -1, -2])
    assert M.identity_accuracy(gt, np.array([3, 3, 9, 9]))["accuracy"] == 1.0


def test_pairwise_false_and_missed_matches():
    true = np.array([1, 1, 2, 2])
    pred = np.array([1, 2, 2, 2])         # tracklet 1 was assigned to the wrong identity
    cams = np.array([0, 1, 0, 1])
    r = M.pairwise_metrics(true, pred, cams)
    # pairs: (0,1) same-true,diff-pred -> missed ; (2,3) TP ; (1,2),(1,3) diff-true,same-pred -> false
    assert (r["tp"], r["false_matches"], r["missed_matches"]) == (1, 2, 1)
    rc = M.pairwise_metrics(true, pred, cams, cross_camera_only=True)
    assert rc["false_matches"] == 1 and rc["missed_matches"] == 1 and rc["tp"] == 1


def test_purity_completeness():
    true = np.array([1, 1, 2, 2])
    pred = np.array([1, 1, 1, 2])
    r = M.purity_completeness(true, pred, np.ones(4))
    assert abs(r["purity"] - 0.75) < 1e-9 and abs(r["completeness"] - 0.75) < 1e-9


def test_retrieval_perfect_and_wrong():
    desc = np.array([[1, 0], [0, 1], [1, 0.01], [0.01, 1]], float)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    true = np.array([1, 2, 1, 2])
    cams = np.array([0, 0, 1, 1])
    r = M.retrieval_metrics(desc, true, cams)
    assert r["rank1"] == 1.0 and r["mAP"] == 1.0
    bad = M.retrieval_metrics(desc, np.array([1, 2, 2, 1]), cams)
    assert bad["rank1"] == 0.0


def test_obs_to_gt_matching():
    g = cam(gt_track(3, range(5)))
    out = M.obs_to_gt(g.frames, g.boxes + 1.0, g)
    assert (out == 3).all()
    far = M.obs_to_gt(g.frames, g.boxes + 500.0, g)
    assert (far == -1).all()


def test_hota_perfect_and_id_switch():
    import numpy as np
    from cctrack.evaluation import metrics as M
    from cctrack.evaluation.gt_io import CamBoxes

    boxes = np.tile(np.array([[10.0, 10.0, 50.0, 90.0]]), (10, 1))
    frames = np.arange(10)
    gt0 = CamBoxes(frames=frames, ids=np.ones(10, int), boxes=boxes, conf=np.ones(10))
    gt1 = CamBoxes(frames=frames, ids=np.ones(10, int), boxes=boxes, conf=np.ones(10))

    # Perfect cross-camera pooled GID
    per_cam_ok = [
        (frames, boxes, np.ones(10, int), gt0),
        (frames, boxes, np.ones(10, int), gt1),
    ]
    h_ok = M.hota_pooled(per_cam_ok)
    assert abs(h_ok["hota"] - 1.0) < 1e-6
    assert abs(h_ok["deta"] - 1.0) < 1e-6
    assert abs(h_ok["assa"] - 1.0) < 1e-6

    # Mismatched cross-camera IDs halve global AssA
    per_cam_bad = [
        (frames, boxes, np.ones(10, int), gt0),
        (frames, boxes, np.full(10, 2, int), gt1),
    ]
    h_bad = M.hota_pooled(per_cam_bad)
    assert abs(h_bad["deta"] - 1.0) < 1e-6
    assert abs(h_bad["assa"] - 0.5) < 1e-6
    assert abs(h_bad["hota"] - float(np.sqrt(0.5))) < 1e-5

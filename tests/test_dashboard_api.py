import csv
import io
import json
import pathlib
import sys
import time
import types

import cv2
import numpy as np


def _make_sample_run(root_dir):
    out_dir = root_dir / "outputs" / "demo_run"
    (out_dir / "gallery").mkdir(parents=True, exist_ok=True)
    vid_dir = root_dir / "data" / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    dist_dir = root_dir / "frontend" / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>TraceGrid UI</body></html>")

    for cam in ("cam_a", "cam_b"):
        vp = vid_dir / f"{cam}.mp4"
        vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for k in range(10):
            fr = np.full((240, 320, 3), 80 + k * 5, dtype=np.uint8)
            cv2.rectangle(fr, (60, 40), (140, 200), (200, 200, 200), -1)
            vw.write(fr)
        vw.release()

    with open(out_dir / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "frame", "time_sec", "local_id", "tracklet_id", "global_id", "x1", "y1", "x2", "y2", "conf"])
        for fr in range(5):
            w.writerow(["cam_a", fr, f"{fr/10:.3f}", 1, 0, 1, 60, 40, 140, 200, 0.92])
            w.writerow(["cam_b", fr + 2, f"{(fr+2)/10:.3f}", 2, 1, 1, 60, 40, 140, 200, 0.89])

    with open(out_dir / "tracklets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tracklet_id", "camera", "local_id", "segment", "start_frame", "end_frame",
                    "n_obs", "n_embeddings", "mean_quality", "global_id", "purity", "confidence"])
        w.writerow([0, "cam_a", 1, 0, 0, 4, 5, 3, 0.91, 1, 0.98, "confirmed"])
        w.writerow([1, "cam_b", 2, 0, 2, 6, 5, 3, 0.88, 1, 0.95, "confirmed"])

    np.savez_compressed(
        out_dir / "similarity.npz",
        S=np.array([[1.0, 0.62], [0.62, 1.0]]),
        gids=np.array([1, 1]),
        tracklet_ids=np.array([0, 1]),
    )
    summary = {
        "run": "demo_run",
        "cameras": ["cam_a", "cam_b"],
        "n_tracklets": 2,
        "n_identities": 1,
        "n_identities_multi_camera": 1,
        "n_orphan_tracklets": 0,
        "confidence_tiers": {"confirmed": 2},
        "n_uncertain_pairs": 1,
        "uncertain_pairs": [{"tid_a": 0, "tid_b": 1, "score": 0.41, "reason": "ambiguous_rival"}],
        "config": {"association": {"cross_cam_threshold": 0.35, "confirmed_threshold": 0.46}},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary))
    return out_dir


class _MockReq:
    def __init__(self, raw_bytes: bytes) -> None:
        self._r = io.BytesIO(raw_bytes)
        self._w = io.BytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._r if "r" in mode else self._w

    def sendall(self, data: bytes) -> None:
        self._w.write(data)

    def raw_response(self) -> tuple[int, dict[str, str], bytes]:
        data = self._w.getvalue()
        head, _, body = data.partition(b"\r\n\r\n")
        lines = head.decode("utf-8", errors="replace").split("\r\n")
        status = int(lines[0].split(" ")[1])
        headers = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return status, headers, body


def _dispatch(handler_cls, method: str, path: str, body: bytes = b"") -> tuple[int, dict[str, str], bytes]:
    hdrs = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    req = _MockReq(hdrs)
    handler_cls(req, ("127.0.0.1", 0), None)
    return req.raw_response()


def test_dashboard_api_endpoints_and_security(tmp_path, monkeypatch):
    from cctrack import annotate as annotate_mod
    from cctrack import dashboard_api as api

    _make_sample_run(tmp_path)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(annotate_mod, "ROOT", tmp_path)
    monkeypatch.setattr(api.DashboardHandler, "dist_dir", tmp_path / "frontend" / "dist")
    api._RUN_CACHE.clear()

    try:
        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/runs")
        assert st == 200 and json.loads(b)["default_run"] == "demo_run"

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/overview?run=demo_run")
        ov = json.loads(b)
        assert st == 200 and ov["total_detections"] == 10 and len(ov["cameras"]) == 2

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/identities?run=demo_run&multi_only=1")
        ids = json.loads(b)
        assert st == 200 and ids["total"] == 1 and ids["items"][0]["global_id"] == 1

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/identity?run=demo_run&gid=1")
        assert st == 200 and json.loads(b)["similarity_matrix"]["values"][0][1] == 0.62

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/transitions?run=demo_run")
        assert st == 200 and json.loads(b)["total_events"] == 1

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/mismatches?run=demo_run")
        assert st == 200 and json.loads(b)["n_uncertain_pairs"] == 1

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/analytics?run=demo_run")
        assert st == 200 and len(json.loads(b)["similarity_histogram"]["bins"]) == 26

        st, _, b = _dispatch(api.DashboardHandler, "GET", "/api/system")
        assert st == 200 and json.loads(b)["cpu"]["cores_logical"] >= 1

        st, _, jpg_fr = _dispatch(api.DashboardHandler, "GET", "/api/frame?run=demo_run&camera=cam_a&frame=0&annotate=1&width=320")
        assert st == 200 and jpg_fr[:2] == b"\xff\xd8"

        st, _, jpg_cr = _dispatch(api.DashboardHandler, "GET", "/api/crop?run=demo_run&camera=cam_a&frame=0&x1=60&y1=40&x2=140&y2=200")
        assert st == 200 and jpg_cr[:2] == b"\xff\xd8"

        post_body = json.dumps({"global_id": 1, "status": "verified", "note": "checked"}).encode()
        st, _, rev = _dispatch(api.DashboardHandler, "POST", "/api/identities/review?run=demo_run", post_body)
        assert st == 200 and json.loads(rev)["review"]["status"] == "verified"

        st, _, _ = _dispatch(api.DashboardHandler, "GET", "/api/video_file?path=../../etc/passwd")
        assert st == 404

        st, _, html = _dispatch(api.DashboardHandler, "GET", "/")
        assert st == 200 and b"TraceGrid UI" in html

        # Phase 2 Annotation workspace endpoints
        import base64
        buf = np.full((120, 80, 3), 140, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", buf)
        assert ok
        b64 = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
        st, _, up = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/upload",
            json.dumps({"files": [{"filename": "sample_a.jpg", "data_url": b64}]}).encode(),
        )
        up_json = json.loads(up)
        assert st == 200 and len(up_json["added"]) == 1
        img_id = up_json["added"][0]["id"]

        st, _, imp = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/import_run?run=demo_run",
            json.dumps({"limit": 2}).encode(),
        )
        assert st == 200 and len(json.loads(imp)["added"]) >= 1

        st, _, sav = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/save",
            json.dumps({
                "image_id": img_id,
                "status": "reviewed",
                "boxes": [{"x1": 10, "y1": 10, "x2": 60, "y2": 110, "label": "person", "person_id": "id_test01", "conf": 0.91}],
            }).encode(),
        )
        sav_j = json.loads(sav)
        assert st == 200 and sav_j["image"]["status"] == "reviewed" and "dataset" in sav_j

        st, _, bat = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/batch_status",
            json.dumps({"image_ids": [img_id], "status": "labeled"}).encode(),
        )
        bat_j = json.loads(bat)
        assert st == 200 and len(bat_j["updated"]) == 1 and bat_j["updated"][0]["status"] == "labeled"

        st, _, _ = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/save",
            json.dumps({
                "image_id": img_id,
                "status": "reviewed",
                "boxes": [{"x1": 10, "y1": 10, "x2": 60, "y2": 110, "label": "person", "person_id": "id_test01", "conf": 0.91}],
            }).encode(),
        )
        assert st == 200

        st, _, raw_im = _dispatch(api.DashboardHandler, "GET", f"/api/annotate/image?id={img_id}")
        assert st == 200 and raw_im[:2] == b"\xff\xd8"

        st, _, ex_reid = _dispatch(api.DashboardHandler, "POST", "/api/annotate/export", json.dumps({"format": "reid"}).encode())
        assert st == 200 and json.loads(ex_reid)["export"]["crops"] >= 1

        st, _, ex_yolo = _dispatch(api.DashboardHandler, "POST", "/api/annotate/export", json.dumps({"format": "yolo"}).encode())
        assert st == 200 and json.loads(ex_yolo)["export"]["boxes"] >= 1

        st, hdrs, zip_bytes = _dispatch(api.DashboardHandler, "GET", "/api/annotate/download?format=yolo")
        assert st == 200 and zip_bytes[:2] == b"PK"

        st, _, state = _dispatch(api.DashboardHandler, "GET", "/api/annotate/state")
        st_j = json.loads(state)
        assert st == 200 and st_j["dataset"]["annotation_progress"]["reviewed"] >= 1
        assert "id_test01" in st_j["known_ids"]

        # Prelabel & Retrain comparison endpoints with lightweight stubs
        class _FakeTensor:
            def __init__(self, arr): self._arr = arr
            def cpu(self): return self
            def numpy(self): return self._arr
        class _FakeBoxes:
            xyxy = _FakeTensor(np.array([[8.0, 12.0, 68.0, 112.0]], dtype=np.float32))
            conf = _FakeTensor(np.array([0.82], dtype=np.float32))
            def __len__(self): return 1
        class _FakeYOLO:
            def __init__(self, *_a, **_k): pass
            def predict(self, *_a, **_k):
                r = types.SimpleNamespace(boxes=_FakeBoxes())
                return [r]
        orig_ultra = sys.modules.get("ultralytics")
        sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=_FakeYOLO)
        try:
            st, _, pre = _dispatch(
                api.DashboardHandler, "POST", "/api/annotate/prelabel",
                json.dumps({"image_ids": [img_id], "match_reid": False}).encode(),
            )
            assert st == 200 and len(json.loads(pre)["updated"][0]["boxes"]) == 1
        finally:
            if orig_ultra is not None:
                sys.modules["ultralytics"] = orig_ultra
            else:
                sys.modules.pop("ultralytics", None)

        # Save 2 identities so retrain flow can run with mocked trainer
        _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/save",
            json.dumps({
                "image_id": img_id, "status": "reviewed",
                "boxes": [
                    {"x1": 5, "y1": 5, "x2": 35, "y2": 80, "label": "person", "person_id": "id_test01", "conf": 0.9},
                    {"x1": 40, "y1": 5, "x2": 75, "y2": 85, "label": "person", "person_id": "id_test02", "conf": 0.9},
                ],
            }).encode(),
        )
        orig_train = annotate_mod.train_reid
        orig_eval = annotate_mod._eval_weights_on_split
        def _fake_train(tcfg, val_items=None, progress_cb=None):
            pathlib.Path(tcfg.output_weights).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(tcfg.output_weights).write_bytes(b"weights")
            pathlib.Path(tcfg.log_path).write_text(json.dumps({"history": [], "best_epoch": 1, "baseline_val": {"proto_mAP": 0.7, "crop_mAP": 0.7}, "best_val": {"proto_mAP": 0.85, "crop_mAP": 0.85}}))
            if progress_cb:
                progress_cb({"epoch": 1, "loss": 0.1, "proto_rank1": 0.9, "proto_mAP": 0.85, "crop_rank1": 0.8, "crop_mAP": 0.85})
            return {"best_epoch": 1, "baseline_val": {"proto_mAP": 0.7, "crop_mAP": 0.7}, "best_val": {"proto_mAP": 0.85, "crop_mAP": 0.85}, "dataset": {"identities": 2}}
        annotate_mod.train_reid = _fake_train
        annotate_mod._eval_weights_on_split = lambda *_a: {"proto_mAP": 0.85, "crop_mAP": 0.85}
        (tmp_path / "models" / "osnet_ain_finetuned.pt").parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "osnet_ain_finetuned.pt").write_bytes(b"old_weights")
        try:
            st, _, ret = _dispatch(api.DashboardHandler, "POST", "/api/annotate/retrain", json.dumps({"epochs": 1, "lr": 1e-5}).encode())
            assert st == 200
            for _ in range(30):
                st_t, _, ts = _dispatch(api.DashboardHandler, "GET", "/api/annotate/train_status")
                tj = json.loads(ts)
                if tj["state"] in {"completed", "failed"}:
                    break
                time.sleep(0.05)
            assert st_t == 200 and tj["state"] == "completed" and tj["comparison"]["promoted"] is True
        finally:
            annotate_mod.train_reid = orig_train
            annotate_mod._eval_weights_on_split = orig_eval
            with annotate_mod._TRAIN_JOB_LOCK:
                annotate_mod._TRAIN_JOB.update({"state": "idle", "comparison": None, "error": None, "history": [], "current_epoch": 0})

        st, _, dlt = _dispatch(api.DashboardHandler, "POST", "/api/annotate/delete", json.dumps({"image_id": img_id}).encode())
        assert st == 200 and json.loads(dlt)["ok"] is True
    finally:
        api._RUN_CACHE.clear()
        annotate_mod._clear_prelabel_cache()


def test_annotation_regression_fixes(tmp_path, monkeypatch):
    import base64
    from PIL import Image
    from cctrack import annotate as annotate_mod
    from cctrack import dashboard_api as api
    from cctrack import reid as reid_mod
    from cctrack import trainer as trainer_mod

    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(annotate_mod, "ROOT", tmp_path)
    api._RUN_CACHE.clear()
    annotate_mod._clear_prelabel_cache()

    try:
        # 1. Empty export ZIP returns HTTP 400 JSON instead of broken 22-byte archive
        st, _, err_body = _dispatch(api.DashboardHandler, "GET", "/api/annotate/download?format=reid")
        assert st == 400 and "error" in json.loads(err_body)

        # 2. EXIF Orientation=6 upload normalizes pixel dimensions (40x60 -> 60x40)
        raw_im = Image.new("RGB", (40, 60), color=(120, 150, 180))
        exif = raw_im.getexif()
        exif[274] = 6
        bio = io.BytesIO()
        raw_im.save(bio, format="JPEG", exif=exif)
        b64_exif = "data:image/jpeg;base64," + base64.b64encode(bio.getvalue()).decode("ascii")
        st, _, up = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/upload",
            json.dumps({"files": [{"filename": "rotated.jpg", "data_url": b64_exif}]}).encode(),
        )
        up_j = json.loads(up)
        assert st == 200 and len(up_j["added"]) == 1 and "dataset" in up_j and "known_ids" in up_j
        assert up_j["added"][0]["width"] == 60 and up_j["added"][0]["height"] == 40
        saved_disk = tmp_path / "data" / "annotations" / "images" / up_j["added"][0]["filename"]
        with Image.open(saved_disk) as check_im:
            assert check_im.size == (60, 40)

        # 3. Repeat import_run pulls unseen frames round-robin across cameras
        out_dir = tmp_path / "outputs" / "multi_run"
        out_dir.mkdir(parents=True, exist_ok=True)
        vid_dir = tmp_path / "data" / "videos"
        vid_dir.mkdir(parents=True, exist_ok=True)
        cams = ("bullpen_camera_1", "entrance_camera_2")
        for cam in cams:
            vw = cv2.VideoWriter(str(vid_dir / f"{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 160))
            for k in range(60):
                vw.write(np.full((160, 160, 3), (k * 3) % 255, dtype=np.uint8))
            vw.release()
        with open(out_dir / "tracks.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["camera", "frame", "time_sec", "local_id", "tracklet_id", "global_id", "x1", "y1", "x2", "y2", "conf"])
            for tid, cam in enumerate(cams):
                for fr in (0, 25, 50):
                    w.writerow([cam, fr, f"{fr/25:.3f}", tid + 1, tid, tid + 1, 10, 10, 50, 130, 0.35 + 0.01 * fr])
        with open(out_dir / "tracklets.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tracklet_id", "camera", "local_id", "segment", "start_frame", "end_frame",
                        "n_obs", "n_embeddings", "mean_quality", "global_id", "purity", "confidence"])
            for tid, cam in enumerate(cams):
                w.writerow([tid, cam, tid + 1, 0, 0, 50, 3, 3, 0.9, tid + 1, 0.99, "confirmed"])
        (out_dir / "summary.json").write_text(json.dumps({"run": "multi_run", "cameras": list(cams), "config": {}}))

        st, _, imp1 = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/import_run?run=multi_run",
            json.dumps({"limit": 2}).encode(),
        )
        j1 = json.loads(imp1)
        assert st == 200 and len(j1["added"]) == 2
        assert {it["camera"] for it in j1["added"]} == set(cams)

        st, _, imp2 = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/import_run?run=multi_run",
            json.dumps({"limit": 2}).encode(),
        )
        j2 = json.loads(imp2)
        assert st == 200 and len(j2["added"]) == 2
        assert {it["camera"] for it in j2["added"]} == set(cams)
        assert {it["id"] for it in j2["added"]}.isdisjoint({it["id"] for it in j1["added"]})

        # 4. Prelabel preserves human edits and enforces unique 1-to-1 IDs per frame
        for idx_id in range(1, 5):
            d = tmp_path / "data" / "datasets" / "reid_train" / f"id_{idx_id:04d}"
            d.mkdir(parents=True, exist_ok=True)
            crop = np.full((64, 32, 3), idx_id * 50, dtype=np.uint8)
            cv2.imwrite(str(d / f"id_{idx_id:04d}_c0_{idx_id}.jpg"), crop)
        (tmp_path / "models").mkdir(parents=True, exist_ok=True)
        (tmp_path / "models" / "osnet_ain_finetuned.pt").write_bytes(b"stub")

        im160 = np.full((160, 160, 3), 25, dtype=np.uint8)
        ok, enc160 = cv2.imencode(".jpg", im160)
        assert ok
        b64_160 = "data:image/jpeg;base64," + base64.b64encode(enc160.tobytes()).decode("ascii")
        st, _, up2 = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/upload",
            json.dumps({"files": [
                {"filename": "human_keep.jpg", "data_url": b64_160},
                {"filename": "two_people.jpg", "data_url": b64_160},
            ]}).encode(),
        )
        added2 = json.loads(up2)["added"]
        keep_id, dup_check_id = added2[0]["id"], added2[1]["id"]

        st, _, _ = _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/save",
            json.dumps({
                "image_id": keep_id,
                "status": "labeled",
                "boxes": [{"x1": 10, "y1": 10, "x2": 45, "y2": 130, "label": "person", "person_id": "id_human", "conf": 1.0, "source": "human"}],
            }).encode(),
        )
        assert st == 200

        class _FakeTensor:
            def __init__(self, arr): self._arr = arr
            def cpu(self): return self
            def numpy(self): return self._arr
        class _FakeBoxes:
            xyxy = _FakeTensor(np.array([[11.0, 11.0, 46.0, 131.0], [80.0, 10.0, 120.0, 130.0]], dtype=np.float32))
            conf = _FakeTensor(np.array([0.85, 0.88], dtype=np.float32))
            def __len__(self): return 2
        class _FakeYOLO2:
            def __init__(self, *_a, **_k): pass
            def predict(self, *_a, **_k):
                return [types.SimpleNamespace(boxes=_FakeBoxes())]
        class _FakeEmbedder:
            def __init__(self, *_a, **_k): pass
            def embed(self, crops):
                out = []
                for cr in crops:
                    mean_val = float(cr.mean())
                    if mean_val > 40.0:
                        idx = max(0, min(3, int(round(mean_val / 50.0)) - 1))
                        vec = np.zeros(8, dtype=np.float32)
                        vec[idx] = 1.0
                    else:
                        # Query crops match id_0001 strongly so two crops in one frame compete for id_0001
                        vec = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    out.append(vec)
                return np.stack(out, axis=0)

        orig_ultra = sys.modules.get("ultralytics")
        orig_embed = reid_mod.TorchReIDEmbedder
        sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=_FakeYOLO2)
        monkeypatch.setattr(reid_mod, "TorchReIDEmbedder", _FakeEmbedder)
        try:
            st, _, pre = _dispatch(
                api.DashboardHandler, "POST", "/api/annotate/prelabel",
                json.dumps({"image_ids": [keep_id, dup_check_id], "match_reid": True}).encode(),
            )
            assert st == 200
            upd = {im["id"]: im for im in json.loads(pre)["updated"]}
            keep_boxes = upd[keep_id]["boxes"]
            assert any(b["person_id"] == "id_human" and b["source"] == "human" for b in keep_boxes)
            assert len(keep_boxes) == 2

            dup_pids = [b["person_id"] for b in upd[dup_check_id]["boxes"] if b.get("person_id")]
            assert len(dup_pids) == len(set(dup_pids))
        finally:
            if orig_ultra is not None:
                sys.modules["ultralytics"] = orig_ultra
            else:
                sys.modules.pop("ultralytics", None)
            monkeypatch.setattr(reid_mod, "TorchReIDEmbedder", orig_embed)

        # 5. Export preserves _c<cam>_ for Re-ID and multi-class names for YOLO
        ec2_id = next(it["id"] for it in j1["added"] if it["camera"] == "entrance_camera_2")
        _dispatch(
            api.DashboardHandler, "POST", "/api/annotate/save",
            json.dumps({
                "image_id": ec2_id,
                "status": "reviewed",
                "boxes": [
                    {"x1": 10, "y1": 10, "x2": 50, "y2": 130, "label": "person", "person_id": "id_alpha", "conf": 1.0},
                    {"x1": 70, "y1": 10, "x2": 110, "y2": 130, "label": "staff", "person_id": "id_beta", "conf": 1.0},
                ],
            }).encode(),
        )
        st, _, ex_r = _dispatch(api.DashboardHandler, "POST", "/api/annotate/export", json.dumps({"format": "reid"}).encode())
        assert st == 200 and json.loads(ex_r)["export"]["crops"] >= 1
        alpha_files = list((tmp_path / "data" / "datasets" / "reid_annotated" / "id_alpha").glob("*.jpg"))
        assert len(alpha_files) == 1 and "_c3_" in alpha_files[0].name
        assert trainer_mod._CAM_RE.search(alpha_files[0].name) is not None

        st, _, ex_y = _dispatch(api.DashboardHandler, "POST", "/api/annotate/export", json.dumps({"format": "yolo"}).encode())
        ex_yj = json.loads(ex_y)
        assert st == 200 and ex_yj["export"]["boxes"] >= 2
        assert ex_yj["export"]["classes"] == ["person", "staff"]
        data_yaml = (tmp_path / "data" / "datasets" / "yolo_annotated" / "data.yaml").read_text()
        assert "0: person" in data_yaml and "1: staff" in data_yaml
        label_files = list((tmp_path / "data" / "datasets" / "yolo_annotated" / "labels").glob("*.txt"))
        assert label_files and any(ln.startswith("1 ") for lf in label_files for ln in lf.read_text().splitlines())
    finally:
        api._RUN_CACHE.clear()
        annotate_mod._clear_prelabel_cache()

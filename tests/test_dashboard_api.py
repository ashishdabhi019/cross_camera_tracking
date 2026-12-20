import csv
import io
import json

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
    from cctrack import dashboard_api as api

    _make_sample_run(tmp_path)
    monkeypatch.setattr(api, "ROOT", tmp_path)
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
    finally:
        api._RUN_CACHE.clear()

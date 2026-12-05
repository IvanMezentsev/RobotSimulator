"""Integration tests: real localhost HTTP connections, actual MP4 and GT files."""
from __future__ import annotations

import copy
import http.client
import json
import math
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import cv2

from server import (ApiError, DatasetCatalog, RobotHTTPServer, micros)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "output_data"


def receive_part(fp):
    boundary = fp.readline()
    if boundary == b"--frame--\r\n":
        return None
    if boundary != b"--frame\r\n":
        raise AssertionError(f"Incorrect boundary: {boundary!r}")
    headers = {}
    while True:
        line = fp.readline()
        if line == b"\r\n":
            break
        if not line or len(line) > 2048:
            raise AssertionError("Malformed/overlong part header")
        key, val = line.decode("ascii").strip().split(": ", 1)
        headers[key.lower()] = val
    size = int(headers["content-length"])
    if not (0 < size <= 8 * 1024 * 1024):
        raise AssertionError("Unbounded JPEG frame")
    data = fp.read(size)
    assert len(data) == size
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    assert fp.read(2) == b"\r\n"
    return headers, data


def short_dataset(tmp: Path, *, frames: int = 4, scenario: str = "S1", variant: str = "baseline") -> Path:
    """Independent test dataset: 4 frames but real video frames and real GT."""
    src_meta = json.loads((DATASET / "dataset_metadata.json").read_text(encoding="utf-8"))
    src_meta["scenarios"] = {scenario: copy.deepcopy(src_meta["scenarios"][scenario])}
    s = src_meta["scenarios"][scenario]
    s["variants"] = {variant: s["variants"][variant]}
    s["frame_count"] = frames
    s["duration_s"] = frames / src_meta["fps"]
    s["variants"][variant]["frame_count"] = frames
    src_meta["frame_count_per_scenario"] = frames
    video = s["variants"][variant]["video"]
    gt = s["variants"][variant]["ground_truth"]
    rows = json.loads((DATASET / gt).read_text(encoding="utf-8"))[:frames]
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / gt).write_text(json.dumps(rows), encoding="utf-8")
    capture = cv2.VideoCapture(str(DATASET / video))
    writer = cv2.VideoWriter(str(tmp / video), cv2.VideoWriter_fourcc(*"mp4v"),
                             src_meta["fps"], (src_meta["camera_size_px"]["width"], src_meta["camera_size_px"]["height"]))
    if not writer.isOpened():
        raise RuntimeError("Cannot open test VideoWriter")
    try:
        for _ in range(frames):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Cannot read test source frame")
            writer.write(frame)
    finally:
        capture.release()
        writer.release()
    for resource in ("world_map.png", "landmarks.json"):
        (tmp / resource).symlink_to(DATASET / resource)
    (tmp / "dataset_metadata.json").write_text(json.dumps(src_meta), encoding="utf-8")
    return tmp


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = DatasetCatalog(DATASET, deep_validate=False)
        cls.server = RobotHTTPServer(("127.0.0.1", 0), cls.catalog)
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        for _ in range(100):
            if cls.server.active_streams == 0:
                break
            time.sleep(.02)
        cls.server.server_close()
        cls.thread.join(timeout=5)
        assert cls.server.active_streams == 0, "Streams not released"

    def load(self, route):
        with urlopen(self.base + route, timeout=5) as f:
            return json.load(f)

    def test_all_scenarios_and_variants_exposed(self):
        payload = self.load("/api/scenarios")
        self.assertEqual({s["name"] for s in payload["scenarios"]}, {f"S{i}" for i in range(1, 7)})
        for scenario in payload["scenarios"]:
            self.assertEqual(set(scenario["variants"]), {"baseline", "affine", "perspective", "dynamic"})
            for variant in scenario["variants"]:
                p = self.load(f"/api/scenarios/{scenario['name']}/{variant}/metadata")
                self.assertEqual((p["scenario"], p["variant"]), (scenario["name"], variant))
                self.assertEqual((p["fps"], p["frame_count"]), (30, 180))
                self.assertEqual(p["resolution_px"], {"width": 640, "height": 480})
                self.assertIn("coordinate_system", p)
                self.assertIn("X-Cumulative-Yaw-Rad", p["stream"]["telemetry_headers"])
                self.assertNotIn("distortion_matrix", json.dumps(p))
                self.assertNotIn("distortion_parameters", json.dumps(p))

    def test_bad_routes_modes_and_json_errors(self):
        for route, status, code in (
            ("/api/scenarios/S99/affine/metadata", 404, "unknown_scenario"),
            ("/api/scenarios/S1/strange/metadata", 404, "unknown_variant"),
            ("/api/scenarios/S1/affine/strange", 404, "unknown_route"),
            ("/api/scenarios/S1/affine/video_feed?mode=invalid", 400, "invalid_mode"),
        ):
            with self.subTest(route=route), self.assertRaises(HTTPError) as raised:
                urlopen(self.base + route, timeout=5)
            self.assertEqual(raised.exception.code, status)
            result = json.load(raised.exception)
            self.assertEqual(result["error"]["code"], code)

    def test_map_landmarks_http_cache(self):
        for route, expected_type in (("/api/world_map.png", "image/png"), ("/api/landmarks.json", "application/json")):
            with urlopen(self.base + route, timeout=5) as f:
                etag = f.headers["ETag"]
                self.assertTrue(f.headers["Content-Type"].startswith(expected_type))
                self.assertGreater(len(f.read()), 100)
            try:
                urlopen(Request(self.base + route, headers={"If-None-Match": etag}), timeout=5)
                self.fail("Expected 304 Not Modified")
            except HTTPError as exc:
                self.assertEqual(exc.code, 304)
                self.assertEqual(exc.headers["ETag"], etag)
        self.assertEqual(len(self.load("/api/landmarks.json")), 240)

    def test_first_and_following_multipart_frames(self):
        rec = self.catalog.get("S2", "affine")
        with urlopen(self.base + "/api/scenarios/S2/affine/video_feed?mode=all", timeout=7) as f:
            self.assertIn("multipart/x-mixed-replace; boundary=frame", f.headers["Content-Type"])
            stream_id = f.headers["X-Stream-Id"]
            for i in range(3):
                header, jpeg = receive_part(f)
                self.assertEqual(header["content-type"], "image/jpeg")
                self.assertEqual(header["x-stream-id"], stream_id)
                self.assertEqual(int(header["x-frame-id"]), i)
                self.assertEqual(int(header["x-timestamp-us"]), micros(rec.rows[i]["timestamp_s"]))
                self.assertAlmostEqual(float(header["x-linear-speed"]), rec.rows[i]["v"], places=10)
                self.assertAlmostEqual(float(header["x-angular-speed"]), rec.rows[i]["w"], places=10)
                self.assertAlmostEqual(float(header["x-cumulative-yaw-rad"]), (i+1)*.2/30, places=10)
                self.assertGreater(len(jpeg), 2000)

    def test_legacy_route_baseline(self):
        with urlopen(self.base + "/video_feed/S6", timeout=5) as f:
            header, frame = receive_part(f)
            self.assertEqual(int(header["x-frame-id"]), 0)
            self.assertEqual(float(header["x-angular-speed"]), 0.0)
            self.assertGreater(len(frame), 500)

    def test_no_gt_in_operational_protocol(self):
        payload = self.load("/api/scenarios/S4/dynamic/telemetry")
        self.assertEqual(len(payload["records"]), 180)
        for row in payload["records"]:
            self.assertEqual(set(row), {"frame_id", "timestamp_us", "v_m_s", "w_rad_s", "cumulative_yaw_rad"})
        full_gt = self.load("/api/scenarios/S4/dynamic/ground_truth")
        self.assertEqual(len(full_gt), 180)
        self.assertIn("theta", full_gt[0])
        self.assertIn("correction_matrix", full_gt[0])
        self.assertIn("distortion_type", full_gt[0])

    def test_cumulative_yaw_after_skipped_frames(self):
        rec = self.catalog.get("S5", "dynamic")
        for i in (0, 1, 5, 30, 90, 179):
            expected = sum(rec.rows[j]["w"] *
                           (rec.rows[j]["timestamp_s"] - (rec.rows[j-1]["timestamp_s"] if j else 0.))
                           for j in range(i+1))
            self.assertAlmostEqual(rec.cumulative_yaw[i], expected, places=12)
        telemetry = self.load("/api/scenarios/S5/dynamic/telemetry")["records"]
        self.assertAlmostEqual(telemetry[90]["cumulative_yaw_rad"], rec.cumulative_yaw[90])
        self.assertEqual(telemetry[0]["frame_id"], 0)
        self.assertEqual(micros(rec.rows[0]["timestamp_s"]), 33333)

    def test_independent_connections_start_at_frame_zero(self):
        with urlopen(self.base + "/api/scenarios/S3/perspective/video_feed", timeout=5) as f1, \
             urlopen(self.base + "/api/scenarios/S3/perspective/video_feed", timeout=5) as f2:
            self.assertNotEqual(f1.headers["X-Stream-Id"], f2.headers["X-Stream-Id"])
            a, _ = receive_part(f1)
            b, _ = receive_part(f2)
            self.assertEqual(a["x-frame-id"], "0")
            self.assertEqual(b["x-frame-id"], "0")

    def test_complete_short_video_and_disconnect_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = DatasetCatalog(short_dataset(Path(tmp)), deep_validate=True)
            server = RobotHTTPServer(("127.0.0.1", 0), small)
            t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            t.start()
            url = f"http://127.0.0.1:{server.server_port}/api/scenarios/S1/baseline/video_feed"
            try:
                with urlopen(url, timeout=5) as f:
                    ids = []
                    for i in range(4):
                        headers, _ = receive_part(f)
                        ids.append(int(headers["x-frame-id"]))
                    self.assertEqual(ids, [0, 1, 2, 3])
                    self.assertIsNone(receive_part(f))
                    self.assertEqual(f.read(), b"")
                for _ in range(50):
                    if server.active_streams == 0:
                        break
                    time.sleep(.01)
                self.assertEqual(server.active_streams, 0)
                fp = urlopen(url, timeout=5)
                receive_part(fp)
                fp.close()
                for _ in range(100):
                    if server.active_streams == 0:
                        break
                    time.sleep(.01)
                self.assertEqual(server.active_streams, 0)
            finally:
                server.shutdown(); server.server_close(); t.join(timeout=5)

    def test_realtime_drops_and_keeps_original_indices(self):
        # Inject a predictable CPU slowdown to force skipping, not just delayed TCP reading.
        orig = cv2.imencode
        def slow_encode(*args, **kwargs):
            time.sleep(.105)
            return orig(*args, **kwargs)
        with patch("server.cv2.imencode", side_effect=slow_encode):
            with urlopen(self.base + "/api/scenarios/S2/dynamic/video_feed?mode=realtime", timeout=10) as f:
                frames = []
                for _ in range(4):
                    h, _ = receive_part(f)
                    frames.append((int(h["x-frame-id"]), float(h["x-cumulative-yaw-rad"])))
        self.assertEqual(frames[0][0], 0)
        self.assertTrue(any(b[0] > a[0] + 1 for a, b in zip(frames, frames[1:])))
        for index, yaw in frames:
            self.assertAlmostEqual(yaw, self.catalog.get("S2", "dynamic").cumulative_yaw[index], places=11)

    def test_missing_files_and_video_metadata_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = short_dataset(Path(tmp))
            p = root / "dataset_metadata.json"
            meta = json.loads(p.read_text(encoding="utf-8"))
            meta["camera_size_px"]["width"] = 320
            p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ApiError) as ex:
                DatasetCatalog(root, deep_validate=False)
            self.assertEqual(ex.exception.code, "video_metadata_mismatch")
            meta["camera_size_px"]["width"] = 640
            p.write_text(json.dumps(meta), encoding="utf-8")
            (root / "s1_baseline_video.mp4").unlink()
            with self.assertRaises(ApiError) as ex:
                DatasetCatalog(root, deep_validate=False)
            self.assertEqual(ex.exception.code, "missing_scenario_file")

    def test_invalid_dataset_video_and_gt_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = short_dataset(Path(tmp))
            p = root / "dataset_metadata.json"
            meta = json.loads(p.read_text(encoding="utf-8"))
            meta["frame_count_per_scenario"] = 6
            p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ApiError) as ex:
                DatasetCatalog(root, deep_validate=False)
            self.assertEqual(ex.exception.code, "gt_count_mismatch")
            meta["frame_count_per_scenario"] = 4
            p.write_text(json.dumps(meta), encoding="utf-8")
            gt_path = root / "s1_baseline_gt.json"
            rows = json.loads(gt_path.read_text(encoding="utf-8"))
            rows[1]["frame_id"] = 0
            gt_path.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaises(ApiError) as ex:
                DatasetCatalog(root, deep_validate=False)
            self.assertEqual(ex.exception.code, "invalid_frame_id")
            rows[1]["frame_id"] = 1
            rows[1]["timestamp_s"] = rows[0]["timestamp_s"]
            gt_path.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaises(ApiError) as ex:
                DatasetCatalog(root, deep_validate=False)
            self.assertEqual(ex.exception.code, "invalid_timestamp")


if __name__ == "__main__":
    unittest.main(verbosity=2)

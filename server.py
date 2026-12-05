"""HTTP/MJPEG server for previously generated robot-simulator datasets (schema 4.x).

No Flask required. Start with:
    python server.py --dataset output_data --host 0.0.0.0 --port 5050

Operational stream never transmits ground-truth pose, distortion type or matrices.
Every connection owns its own VideoCapture and starts from simulator frame 0.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import cv2

VALID_SCENARIOS = tuple(f"S{i}" for i in range(1, 7))
VALID_VARIANTS = ("baseline", "affine", "perspective", "dynamic")
BOUNDARY = "frame"
MAX_JPEG_BYTES = 8 * 1024 * 1024
MAX_REQUEST_HEADERS_BYTES = 16 * 1024
MAX_ERROR_BYTES = 2048


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def require_safe_name(name: str) -> str:
    if not name or name != Path(name).name or "/" in name or "\\" in name or "\x00" in name:
        raise ApiError(422, "invalid_dataset_path", "Метадані містять неприпустиме ім'я файлу.")
    return name


def micros(timestamp_s: float) -> int:
    """Round half up in decimal space (simulation time; NOT transmission time)."""
    return int((Decimal(str(timestamp_s)) * Decimal(1_000_000)).to_integral_value(rounding=ROUND_HALF_UP))


def finite_number(obj: Any, field: str) -> float:
    try:
        value = float(obj[field])
    except (ValueError, TypeError, KeyError) as exc:
        raise ApiError(422, "invalid_ground_truth", f"Відсутнє/некоректне поле GT: {field}.") from exc
    if not math.isfinite(value):
        raise ApiError(422, "invalid_ground_truth", f"Нескінченне значення GT: {field}.")
    return value


@dataclass(frozen=True)
class VideoRecord:
    scenario: str
    variant: str
    video_path: Path
    gt_path: Path
    rows: tuple[dict, ...]
    cumulative_yaw: tuple[float, ...]
    fps: float
    width: int
    height: int


class DatasetCatalog:
    def __init__(self, directory: str | Path, *, deep_validate: bool = True):
        self.root = Path(directory).resolve()
        metadata_file = self.root / "dataset_metadata.json"
        if not metadata_file.is_file():
            raise ApiError(404, "dataset_not_found", f"Немає файлу метаданих: {metadata_file}")
        try:
            self.metadata_bytes = metadata_file.read_bytes()
            self.metadata = json.loads(self.metadata_bytes)
        except (OSError, ValueError) as exc:
            raise ApiError(422, "invalid_metadata", "Неможливо прочитати dataset_metadata.json") from exc
        self.schema_version = str(self.metadata.get("schema_version", ""))
        if not self.schema_version.startswith("4."):
            raise ApiError(422, "unsupported_schema", "Для сервера потрібен набір schema 4.x з variants.")
        try:
            self.fps = float(self.metadata["fps"])
            self.count = int(self.metadata["frame_count_per_scenario"])
            self.width = int(self.metadata["camera_size_px"]["width"])
            self.height = int(self.metadata["camera_size_px"]["height"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ApiError(422, "invalid_metadata", "Відсутні FPS, кількість кадрів або розмір кадру.") from exc
        if not math.isfinite(self.fps) or self.fps <= 0 or self.count < 1 or min(self.width, self.height) < 1:
            raise ApiError(422, "invalid_metadata", "Некоректні FPS, кількість кадрів або розмір кадру.")
        self.dataset_id = hashlib.sha256(self.metadata_bytes).hexdigest()[:24]
        self.resources = {}
        for key, expected_name in (("world_map", "world_map.png"), ("landmarks", "landmarks.json")):
            name = require_safe_name(self.metadata.get(key, expected_name))
            file = self.root / name
            if not file.is_file():
                raise ApiError(404, "missing_resource", f"Відсутній ресурс {file.name}")
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            expected_digest = self.metadata.get(f"{key}_sha256")
            if expected_digest and expected_digest != digest:
                raise ApiError(422, "checksum_mismatch", f"Помилка контрольної суми {file.name}")
            self.resources[key] = (file, digest)
        self.scenarios = self.metadata.get("scenarios", {})
        if not isinstance(self.scenarios, dict) or not self.scenarios:
            raise ApiError(422, "invalid_metadata", "Не знайдено сценаріїв у метаданих.")
        self.records: dict[tuple[str, str], VideoRecord] = {}
        for scenario, cfg in self.scenarios.items():
            if scenario not in VALID_SCENARIOS or not isinstance(cfg, dict):
                raise ApiError(422, "invalid_metadata", f"Неприпустимий сценарій: {scenario}")
            variants = cfg.get("variants", {})
            if not isinstance(variants, dict) or not variants:
                raise ApiError(422, "invalid_metadata", f"Немає variants для {scenario}.")
            for variant, info in variants.items():
                if variant not in VALID_VARIANTS or not isinstance(info, dict):
                    raise ApiError(422, "invalid_metadata", f"Неприпустимий варіант {variant}")
                path = self.root / require_safe_name(info.get("video", ""))
                gt_path = self.root / require_safe_name(info.get("ground_truth", ""))
                if not path.is_file() or not gt_path.is_file():
                    # A missing declared file is an explicit error rather than silent fallback.
                    raise ApiError(404, "missing_scenario_file", f"Відсутній файл {scenario}/{variant}.")
                try:
                    rows = json.loads(gt_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ApiError(422, "invalid_ground_truth", f"Неможливо прочитати {gt_path.name}") from exc
                if not isinstance(rows, list) or len(rows) != self.count:
                    raise ApiError(422, "gt_count_mismatch", f"{gt_path.name}: невірна кількість кадрів GT.")
                yaw: list[float] = []
                previous_t = 0.0
                cumulative = 0.0
                for i, row in enumerate(rows):
                    if not isinstance(row, dict) or type(row.get("frame_id")) is not int or row["frame_id"] != i:
                        raise ApiError(422, "invalid_frame_id", f"{gt_path.name}: порушено порядок frame_id={i}.")
                    timestamp = finite_number(row, "timestamp_s")
                    if timestamp <= previous_t or not math.isclose(timestamp, (i + 1) / self.fps, rel_tol=0, abs_tol=1e-6):
                        raise ApiError(422, "invalid_timestamp", f"{gt_path.name}: невірний timestamp_s у кадрі {i}.")
                    w = finite_number(row, "w")
                    finite_number(row, "v")
                    # theta is checked only for dataset integrity; never put into operational telemetry.
                    for key in ("x", "y", "theta", "lighting"):
                        finite_number(row, key)
                    if row.get("variant") != variant:
                        raise ApiError(422, "variant_mismatch", f"{gt_path.name}: варіант не збігається з метаданими.")
                    cumulative += w * (timestamp - previous_t)
                    yaw.append(cumulative)
                    previous_t = timestamp
                record = VideoRecord(scenario, variant, path, gt_path, tuple(rows),
                                     tuple(yaw), self.fps, self.width, self.height)
                self._validate_video(record, deep=deep_validate)
                self.records[(scenario, variant)] = record

        # Cross-variant synchronization: all variants must share the same robot state.
        for scenario in self.scenarios:
            variants = {variant: self.records[(scenario, variant)] for variant in self.scenarios[scenario]["variants"]}
            ref = next(iter(variants.values()))
            for variant, rec in variants.items():
                for i, (a, b) in enumerate(zip(ref.rows, rec.rows)):
                    if any(a[key] != b[key] for key in ("timestamp_s", "x", "y", "theta", "v", "w", "lighting", "source_frame_sha256")):
                        raise ApiError(422, "variant_desynchronization", f"{scenario}/{variant}: різні параметри кадру {i}")

    def _validate_video(self, record: VideoRecord, *, deep: bool) -> None:
        cap = cv2.VideoCapture(str(record.video_path))
        if not cap.isOpened():
            raise ApiError(422, "video_open_failed", f"Не відкривається {record.video_path.name}")
        try:
            w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if (w, h) != (record.width, record.height) or not math.isclose(fps, record.fps, abs_tol=.02):
                raise ApiError(422, "video_metadata_mismatch", f"{record.video_path.name}: невідповідність FPS/розміру.")
            reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if reported_count not in (0, len(record.rows)):
                raise ApiError(422, "video_frame_count_mismatch", f"{record.video_path.name}: невідповідність числа кадрів.")
            if deep:
                count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[:2] != (record.height, record.width):
                        raise ApiError(422, "video_frame_size_mismatch", f"{record.video_path.name}: кадр з іншими розмірами.")
                    count += 1
                    if count > len(record.rows):
                        break
                if count != len(record.rows):
                    raise ApiError(422, "video_frame_count_mismatch", f"{record.video_path.name}: декодовано {count}, GT={len(record.rows)}")
        finally:
            cap.release()

    def get(self, scenario: str, variant: str) -> VideoRecord:
        if scenario not in self.scenarios:
            raise ApiError(404, "unknown_scenario", f"Невідомий сценарій {scenario!r}.")
        if variant not in VALID_VARIANTS:
            raise ApiError(404, "unknown_variant", f"Невідомий варіант {variant!r}.")
        if (scenario, variant) not in self.records:
            raise ApiError(404, "variant_not_available", f"Варіант {variant} відсутній у {scenario}.")
        return self.records[(scenario, variant)]

    def describe(self, rec: VideoRecord) -> dict:
        initial = self.metadata.get("motion_model", {}).get("initial_pose")
        return {
            "dataset_id": self.dataset_id, "schema_version": self.schema_version,
            "scenario": rec.scenario, "variant": rec.variant,
            "fps": self.fps, "frame_count": len(rec.rows),
            "duration_s": len(rec.rows) / self.fps,
            "resolution_px": {"width": self.width, "height": self.height},
            "initial_pose_gt": initial,
            "initial_pose_note": "Known initial condition; use initial theta in gyro-integration mode. Initial pose is not current GT.",
            "coordinate_system": self.metadata.get("coordinate_system"),
            "camera_view_size_world_px": self.metadata.get("camera_view_size_world_px"),
            "camera_content_rect_px": self.metadata.get("camera_content_rect_px"),
            "camera_projection_matrix": self.metadata.get("camera_projection_matrix"),
            "world_size_px": self.metadata.get("world_size_px"),
            "resources": {
                "map": {"url": "/api/world_map.png", "sha256": self.resources["world_map"][1]},
                "landmarks": {"url": "/api/landmarks.json", "sha256": self.resources["landmarks"][1]},
                "ground_truth_evaluation_only": f"/api/scenarios/{rec.scenario}/{rec.variant}/ground_truth",
                "telemetry": f"/api/scenarios/{rec.scenario}/{rec.variant}/telemetry",
                "video_feed": f"/api/scenarios/{rec.scenario}/{rec.variant}/video_feed",
            },
            "stream": {
                "type": "multipart/x-mixed-replace", "boundary": BOUNDARY, "content_type": "image/jpeg",
                "modes": ["all", "realtime"], "default_mode": "all",
                "stream_id": "new UUID for every connection; every stream starts at frame_id 0",
                "timestamps": "timestamp_us = ROUND_HALF_UP(timestamp_s * 1000000); starts at timestamp_s=1/fps for frame 0",
                "telemetry_headers": {"X-Stream-Id": "stream UUID", "X-Frame-Id": "simulator frame index",
                                      "X-Timestamp-Us": "simulation microseconds", "X-Linear-Speed": "m/s",
                                      "X-Angular-Speed": "rad/s", "X-Cumulative-Yaw-Rad": "sum(w_i * delta_timestamp_i) in rad, including first interval"},
                "angle_initial_condition": "theta_0 from initial_pose_gt; each w is constant over its prior integration interval",
                "all": "all decoded frames, backpressure can slow delivery; frame_id never renumbered",
                "realtime": "pace by monotonic wall-clock; skip source frames if behind; frame_id and cumulative yaw remain dataset-original",
                "end": "multipart final boundary then EOF; reconnect starts a NEW stream_id and frame_id=0",
                "ground_truth_policy": "No GT theta or distortion kind/matrices in MJPEG or operational telemetry",
            },
        }

    def operational_telemetry(self, rec: VideoRecord) -> list[dict]:
        return [{"frame_id": row["frame_id"], "timestamp_us": micros(row["timestamp_s"]),
                 "v_m_s": row["v"], "w_rad_s": row["w"], "cumulative_yaw_rad": rec.cumulative_yaw[i]}
                for i, row in enumerate(rec.rows)]


class RobotHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def __init__(self, address: tuple[str, int], catalog: DatasetCatalog):
        self.catalog = catalog
        self.active_streams = 0
        self.active_lock = threading.Lock()
        self.stopping = threading.Event()
        super().__init__(address, RobotRequestHandler)

    def shutdown(self) -> None:
        # Finish all active stream loops before interpreter termination.
        self.stopping.set()
        super().shutdown()


class RobotRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "RobotSimulatorHTTP/8.0"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[{self.log_date_time_string()}] {self.client_address[0]} " + fmt % args + "\n")

    @property
    def catalog(self) -> DatasetCatalog:
        return self.server.catalog

    def _json(self, data: Any, status: int = 200, *, headers: dict[str, str] | None = None) -> None:
        raw = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    def _error(self, error: ApiError) -> None:
        self._json({"error": {"code": error.code, "message": error.message, "status": error.status}}, error.status)

    def do_HEAD(self) -> None:
        self._dispatch()

    def do_GET(self) -> None:
        self._dispatch()

    def _dispatch(self) -> None:
        if len(str(self.headers).encode("utf-8", errors="replace")) > MAX_REQUEST_HEADERS_BYTES:
            self._error(ApiError(431, "headers_too_large", "Завеликі HTTP-заголовки."))
            return
        try:
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            parts = [part for part in path.strip("/").split("/") if part]
            if path == "/":
                self._index()
            elif path == "/api/scenarios":
                self._json({"dataset_id": self.catalog.dataset_id,
                            "schema_version": self.catalog.schema_version,
                            "scenarios": [{"name": name, "variants": list(self.catalog.scenarios[name]["variants"].keys())}
                                          for name in sorted(self.catalog.scenarios)],
                            "map": "/api/world_map.png", "landmarks": "/api/landmarks.json"})
            elif path == "/api/dataset/metadata":
                self._json({"dataset_id": self.catalog.dataset_id,
                            "schema_version": self.catalog.schema_version,
                            "fps": self.catalog.fps, "frame_count_per_scenario": self.catalog.count,
                            "resolution_px": {"width": self.catalog.width, "height": self.catalog.height},
                            "camera_view_size_world_px": self.catalog.metadata.get("camera_view_size_world_px"),
                            "coordinate_system": self.catalog.metadata.get("coordinate_system"),
                            "map_sha256": self.catalog.resources["world_map"][1],
                            "landmarks_sha256": self.catalog.resources["landmarks"][1]})
            elif path == "/api/world_map.png":
                self._static("world_map", "image/png")
            elif path == "/api/landmarks.json":
                self._static("landmarks", "application/json; charset=utf-8")
            elif len(parts) == 4 and parts[0:2] == ["api", "scenarios"] and parts[3] == "metadata":
                scenario = parts[2]
                raise ApiError(404, "unknown_route", f"Для /metadata потрібен також варіант, наприклад /api/scenarios/{scenario}/affine/metadata.")
            elif len(parts) == 5 and parts[0:2] == ["api", "scenarios"]:
                rec = self.catalog.get(parts[2].upper(), parts[3].lower())
                resource = parts[4]
                if resource == "metadata":
                    self._json(self.catalog.describe(rec))
                elif resource == "ground_truth":
                    # Evaluator ONLY: contains GT pose and distortion matrices.
                    self._json(list(rec.rows), headers={"X-Ground-Truth-Use": "evaluation-only"})
                elif resource == "telemetry":
                    self._json({"dataset_id": self.catalog.dataset_id, "scenario": rec.scenario,
                                "variant": rec.variant, "records": self.catalog.operational_telemetry(rec)})
                elif resource == "video_feed":
                    self._feed(rec, parsed.query)
                elif resource == "baseline_video":
                    self._baseline_video(rec)
                else:
                    raise ApiError(404, "unknown_route", f"Невідомий маршрут /{resource}")
            elif len(parts) == 2 and parts[0] == "video_feed":
                # Backwards-compatible /video_feed/S2 : baseline, NOT an infinite live simulation.
                rec = self.catalog.get(parts[1].upper(), "baseline")
                self._feed(rec, parsed.query)
            else:
                raise ApiError(404, "unknown_route", "Невідомий API-маршрут.")
        except ApiError as exc:
            self._error(exc)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _index(self) -> None:
        links = "".join(f'<li><a href="/api/scenarios/{name}/baseline/video_feed">{html.escape(name)}: baseline</a></li>'
                        for name in sorted(self.catalog.scenarios))
        body = ("<!doctype html><html lang='uk'><meta charset='utf-8'><title>Robot Stream</title>"
                "<body><h1>Robot Simulator HTTP</h1><p>API: <a href='/api/scenarios'>/api/scenarios</a></p>"
                f"<ul>{links}</ul><p>MJPEG ends when the six-second video ends; reconnect for a new run.</p></body></html>").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _static(self, resource: str, media_type: str) -> None:
        file, sha = self.catalog.resources[resource]
        etag = f'"{sha}"'
        if self.headers.get("If-None-Match") in (etag, sha):
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "private, max-age=3600")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", media_type)
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "private, max-age=3600")
        self.send_header("Content-Length", str(file.stat().st_size))
        self.end_headers()
        if self.command != "HEAD":
            with file.open("rb") as src:
                while chunk := src.read(64 * 1024):
                    self.wfile.write(chunk)

    def _baseline_video(self, rec: VideoRecord) -> None:
        """Download a paired baseline MP4 for evaluation, never for selection."""
        baseline = self.catalog.get(rec.scenario, "baseline")
        if len(rec.rows) != len(baseline.rows):
            raise ApiError(422, "baseline_mismatch", "Кількість еталонних кадрів не збігається")
        for index, (source, reference) in enumerate(zip(rec.rows, baseline.rows)):
            source_hash = source.get("source_frame_sha256")
            if (source.get("frame_id") != index or reference.get("frame_id") != index
                    or micros(source["timestamp_s"]) != micros(reference["timestamp_s"])
                    or not isinstance(source_hash, str) or len(source_hash) != 64
                    or source_hash != reference.get("source_frame_sha256")):
                raise ApiError(422, "baseline_mismatch", f"Еталонні дані не відповідають кадру {index}")
        digest = hashlib.sha256()
        with baseline.video_path.open("rb") as source:
            while chunk := source.read(64 * 1024):
                digest.update(chunk)
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(baseline.video_path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Dataset-Id", self.catalog.dataset_id)
        self.send_header("X-Scenario", rec.scenario)
        self.send_header("X-Source-Variant", rec.variant)
        self.send_header("X-Frame-Count", str(len(baseline.rows)))
        self.send_header("X-Video-SHA256", digest.hexdigest())
        self.end_headers()
        if self.command != "HEAD":
            with baseline.video_path.open("rb") as source:
                while chunk := source.read(64 * 1024):
                    self.wfile.write(chunk)

    def _feed(self, rec: VideoRecord, query_string: str) -> None:
        args = parse_qs(query_string, keep_blank_values=True)
        mode_values = args.get("mode", ["all"])
        if len(mode_values) != 1 or mode_values[0] not in ("all", "realtime"):
            raise ApiError(400, "invalid_mode", "mode має бути all або realtime")
        mode = mode_values[0]
        cap = cv2.VideoCapture(str(rec.video_path))
        if not cap.isOpened():
            raise ApiError(503, "video_unavailable", f"Не вдалося відкрити {rec.video_path.name}")
        stream_id = uuid.uuid4().hex
        with self.server.active_lock:
            self.server.active_streams += 1
        try:
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("X-Stream-Id", stream_id)
            self.send_header("X-Stream-Mode", mode)
            self.send_header("X-Dataset-Id", self.catalog.dataset_id)
            self.send_header("X-Frame-Count", str(len(rec.rows)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command == "HEAD":
                return
            index = 0
            started = time.monotonic()
            while index < len(rec.rows) and not self.server.stopping.is_set():
                elapsed = time.monotonic() - started
                if mode == "realtime":
                    target = min(len(rec.rows) - 1, int(elapsed * rec.fps))
                    while index < target:
                        if not cap.grab():
                            raise RuntimeError(f"Помилка пропуску кадру {index} у {rec.video_path.name}")
                        index += 1
                # Pace both modes; realtime additionally skips frames when behind.
                target_time = index / rec.fps
                remaining = target_time - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Неможливо декодувати кадр {index} у {rec.video_path.name}")
                if frame.shape[:2] != (rec.height, rec.width):
                    raise RuntimeError(f"Кадр {index}: неправильна роздільна здатність")
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise RuntimeError(f"JPEG encoding failed for frame {index}")
                frame_bytes = encoded.tobytes()
                if len(frame_bytes) > MAX_JPEG_BYTES:
                    raise RuntimeError("JPEG frame too large")
                row = rec.rows[index]
                headers = (
                    f"--{BOUNDARY}\r\n"
                    "Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(frame_bytes)}\r\n"
                    f"X-Stream-Id: {stream_id}\r\n"
                    f"X-Frame-Id: {row['frame_id']}\r\n"
                    f"X-Timestamp-Us: {micros(row['timestamp_s'])}\r\n"
                    f"X-Linear-Speed: {row['v']:.15g}\r\n"
                    f"X-Angular-Speed: {row['w']:.15g}\r\n"
                    f"X-Cumulative-Yaw-Rad: {rec.cumulative_yaw[index]:.17g}\r\n"
                    "\r\n"
                ).encode("ascii")
                if len(headers) > 2048:
                    raise RuntimeError("Multipart part headers too large")
                self.wfile.write(headers)
                self.wfile.write(frame_bytes)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                index += 1
            if not self.server.stopping.is_set():
                self.wfile.write(f"--{BOUNDARY}--\r\n".encode("ascii"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            # A client closed a connection: free its private decoder, nothing to retry.
            pass
        except RuntimeError as exc:
            self.log_error("Stream aborted (%s/%s): %s", rec.scenario, rec.variant, exc)
            # Headers have been sent: cannot send an HTTP JSON error now.
            # Unexpected EOF (no final boundary) signals an incomplete stream.
        finally:
            cap.release()
            with self.server.active_lock:
                self.server.active_streams -= 1
            self.close_connection = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="output_data", help="Path to dataset_metadata.json and MP4/GT pairs")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 local only; 0.0.0.0 for LAN Android phone")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--quick-start", action="store_true", help="Skip full video decode during initial validation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        catalog = DatasetCatalog(args.dataset, deep_validate=not args.quick_start)
    except ApiError as exc:
        raise SystemExit(f"Помилка набору даних [{exc.code}]: {exc.message}") from exc
    with RobotHTTPServer((args.host, args.port), catalog) as server:
        print(f"RobotSimulator HTTP: http://{args.host}:{server.server_port}/", flush=True)
        print(f"Dataset={catalog.dataset_id}, schema={catalog.schema_version}, "
              f"videos={len(catalog.records)}, fps={catalog.fps}, size={catalog.width}x{catalog.height}", flush=True)
        try:
            server.serve_forever(poll_interval=.1)
        except KeyboardInterrupt:
            print("Server stopped", flush=True)


if __name__ == "__main__":
    main()

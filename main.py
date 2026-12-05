"""Відтворюваний симулятор мобільного робота та генератор набору даних S1–S6.

Залежності: pip install numpy opencv-python
Запуск: python main.py --output-dir output_data
Тести:  python -m unittest -v test_simulator.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6")

# Єдине джерело числових значень сценаріїв; цю таблицю зберігаємо в метаданих.
SCENARIO_PARAMETERS = {
    # Лінійна швидкість у м/с, кутова — у рад/с, як у таблиці сценаріїв.
    "S1": {"v_m_s": 0.1, "w_rad_s": 0.0, "lighting": 1.0},
    "S2": {"v_m_s": 0.3, "w_rad_s": 0.2, "lighting": 1.0},
    # Для S3/S4 вказана кутова швидкість діє ТІЛЬКИ під час поворотів.
    # Вікна повороту задаємо частками тривалості сценарію [0, 1].
    "S3": {"v_m_s": 0.6, "turn_w_rad_s": 0.5,
           "turn_windows": [[0.30, 0.50, 1.0]], "lighting": 0.85},
    "S4": {"v_m_s": 1.0, "turn_w_rad_s": 0.8,
           "turn_windows": [[0.20, 0.35, 1.0], [0.55, 0.70, -1.0]],
           "lighting": 0.70},
    "S5": {
        "v_base_m_s": 0.55, "v_amplitude_m_s": 0.45, "v_frequency_hz": 0.30,
        "w_amplitude_rad_s": 0.8, "w_frequency_hz": 0.20,
        "lighting_base": 1.0, "lighting_amplitude": 0.20,
        "lighting_frequency_hz": 0.15,
    },
    "S6": {"v_min_m_s": 0.0, "v_max_m_s": 0.5,
           "acceleration_fraction": 0.5, "w_rad_s": 0.0, "lighting": 1.0},
}


@dataclass(frozen=True)
class SimulatorConfig:
    # Розміри в порядку (ширина, висота), не (висота, ширина).
    world_size: tuple[int, int] = (3000, 3000)
    cam_resolution: tuple[int, int] = (640, 480)  # Пікселі вихідного відео
    camera_view_size_px: tuple[int, int] = (640, 480)  # Незмінна площа світу у px
    fps: float = 30.0
    pixels_per_meter: float = 100.0  # 1 м = 100 px; 1 px = 0.01 м
    total_frames: int = 180
    world_seed: int = 42
    noise_seed: int = 1000
    grid_step_px: int = 100
    marker_count: int = 240
    marker_radius_px: int = 42
    noise_sigma: float = 6.0
    shutter_fraction: float = 0.55
    codec: str = "mp4v"

    def validate(self) -> None:
        ww, wh = self.world_size
        cw, ch = self.cam_resolution
        view_w, view_h = self.camera_view_size_px
        if min(ww, wh, cw, ch, view_w, view_h) <= 0:
            raise ValueError("Розміри світу й камери повинні бути додатними.")
        if self.fps <= 0 or not math.isfinite(self.fps):
            raise ValueError("fps має бути скінченним додатним числом.")
        if not math.isfinite(self.pixels_per_meter) or self.pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter має бути скінченним додатним числом.")
        if self.total_frames <= 0:
            raise ValueError("Кількість кадрів має бути додатною.")
        if self.grid_step_px <= 0 or self.marker_radius_px <= 0 or self.marker_count < 0:
            raise ValueError("Некоректні параметри сітки або маркерів.")
        if self.noise_sigma < 0 or not 0 <= self.shutter_fraction <= 1:
            raise ValueError("noise_sigma має бути >= 0, shutter_fraction від 0 до 1.")
        if len(self.codec) != 4:
            raise ValueError("Кодек FourCC має містити рівно чотири символи.")
        margin = self.camera_margin_px
        if 2 * margin >= min(ww, wh):
            raise ValueError("Світ надто малий для камери з довільним кутом повороту.")
        if self.marker_count and min(ww, wh) <= 2 * (self.marker_radius_px + 12):
            raise ValueError("Світ надто малий для маркерів заданого радіуса.")

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    @property
    def camera_margin_px(self) -> int:
        # Відступ від країв світу залежить від ФІЗИЧНОГО огляду, а не від FPS/роздільності.
        w, h = self.camera_view_size_px
        return math.ceil(math.hypot(w, h) / 2.0) + 2

    @property
    def camera_content_rect(self) -> tuple[int, int, int, int, float]:
        """(left, top, width, height, scale) вписаного огляду в кадр.

        При зміні aspect ratio додаємо поля; НЕ розтягуємо геометрію світу.
        Розмір огляду у світових пікселях завжди camera_view_size_px.
        """
        out_w, out_h = self.cam_resolution
        view_w, view_h = self.camera_view_size_px
        scale = min(out_w / view_w, out_h / view_h)
        width = min(out_w, max(1, int(round(view_w * scale))))
        height = min(out_h, max(1, int(round(view_h * scale))))
        left = (out_w - width) // 2
        top = (out_h - height) // 2
        return left, top, width, height, scale

    @property
    def camera_projection_matrix(self) -> np.ndarray:
        """Координати пікселів фіксованої еталонної камери -> вихідні пікселі."""
        left, top, width, height, scale = self.camera_content_rect
        view_w, view_h = self.camera_view_size_px
        offset_x = left + (width - 1) / 2 - scale * (view_w - 1) / 2
        offset_y = top + (height - 1) / 2 - scale * (view_h - 1) / 2
        return np.array([[scale, 0., offset_x], [0., scale, offset_y],
                         [0., 0., 1.]], dtype=np.float64)

    @property
    def camera_center_uv_px(self) -> tuple[float, float]:
        left, top, width, height, _ = self.camera_content_rect
        return (left + (width - 1) / 2, top + (height - 1) / 2)


class RobotSimulator:
    """Камера зверху; x,y у px, а лінійна швидкість v у м/с."""

    def __init__(self, config: SimulatorConfig | None = None):
        self.config = config or SimulatorConfig()
        self.config.validate()
        self.world_size = self.config.world_size
        self.cam_res = self.config.cam_resolution
        self.world, self.landmarks = self._create_virtual_world()
        self._default_noise_rng = np.random.default_rng(self.config.noise_seed)
        self.reset_pose()

    def reset_pose(self) -> None:
        """Початок у центрі світу, theta=0 спрямований вздовж +x."""
        self.x = float(self.world_size[0]) / 2.0
        self.y = float(self.world_size[1]) / 2.0
        self.theta = 0.0  # Радіани; +theta — візуально за годинниковою стрілкою.
        self.sim_time_s = 0.0
        self.step_count = 0
        self.boundary_clamps = 0

    def _create_virtual_world(self) -> tuple[np.ndarray, list[dict]]:
        """Малює сітку та маркери; одразу записує їх фактичні координати/кольори."""
        width, height = self.world_size
        cfg = self.config
        world = np.full((height, width, 3), 240, dtype=np.uint8)
        for x in range(0, width, cfg.grid_step_px):
            cv2.line(world, (x, 0), (x, height - 1), (200, 200, 200), 2)
        for y in range(0, height, cfg.grid_step_px):
            cv2.line(world, (0, y), (width - 1, y), (200, 200, 200), 2)

        rng = np.random.default_rng(cfg.world_seed)
        landmarks: list[dict] = []
        pad = cfg.marker_radius_px + 12
        # Не накладаємо підписані маркери один на одного, щоб ознаки були читабельні.
        minimum_distance_sq = (2 * cfg.marker_radius_px + 6) ** 2
        attempts = 0
        max_attempts = max(10_000, 200 * cfg.marker_count)
        while len(landmarks) < cfg.marker_count:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError(
                    "Неможливо розташувати маркери без накладання. "
                    "Зменште --landmarks або --marker-radius, чи збільште світ."
                )
            x = int(rng.integers(pad, width - pad))
            y = int(rng.integers(pad, height - pad))
            if any((x - lm["x"]) ** 2 + (y - lm["y"]) ** 2 < minimum_distance_sq
                   for lm in landmarks):
                continue
            color = [int(c) for c in rng.integers(50, 200, size=3)]
            marker_id = len(landmarks)
            cv2.circle(world, (x, y), cfg.marker_radius_px, color, -1)
            text = f"ID:{marker_id}"
            font_scale = min(0.65, max(0.32, cfg.marker_radius_px / 90.0))
            thickness = 1 if cfg.marker_radius_px < 30 else 2
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            cv2.putText(world, text, (x - tw // 2, y + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (255, 255, 255), thickness, cv2.LINE_AA)
            landmarks.append({
                "id": marker_id,
                "x": x,
                "y": y,
                "radius": cfg.marker_radius_px,
                "color_bgr": color,
            })
        return world, landmarks

    def world_to_camera(self, world_x: float, world_y: float) -> tuple[float, float]:
        """Проєктує координату світу на камеру без шуму/розмиття."""
        dx, dy = world_x - self.x, world_y - self.y
        c, s = math.cos(self.theta), math.sin(self.theta)
        cx, cy = self.config.camera_center_uv_px
        scale = self.config.camera_content_rect[4]
        return (cx + scale * (c * dx + s * dy),
                cy + scale * (-s * dx + c * dy))

    def _camera_frame(self) -> np.ndarray:
        """Формує незмінне поле огляду світу, рендерить його в обраному розмірі.

        Якщо формат вихідного відео відрізняється, додаємо нейтральні поля.
        Масштаб рендерингу впливає тільки на кількість пікселів виходу.
        """
        output_w, output_h = self.cam_res
        left, top, content_w, content_h, scale = self.config.camera_content_rect
        cx, cy = (content_w - 1) / 2.0, (content_h - 1) / 2.0
        c, s = math.cos(self.theta), math.sin(self.theta)
        # (u,v) області контенту -> світ: обернений масштаб і поворот.
        matrix = np.array([
            [c / scale, -s / scale, self.x - (c * cx - s * cy) / scale],
            [s / scale,  c / scale, self.y - (s * cx + c * cy) / scale],
        ], dtype=np.float64)
        visible = cv2.warpAffine(
            self.world, matrix, (content_w, content_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(240, 240, 240),
        )
        if (content_w, content_h) == (output_w, output_h):
            return visible
        frame = np.full((output_h, output_w, 3), 240, dtype=np.uint8)
        frame[top:top + content_h, left:left + content_w] = visible
        return frame

    def _apply_environmental_effects(self, frame: np.ndarray, v: float,
                                     lighting: float, noise_rng: np.random.Generator
                                     ) -> np.ndarray:
        cfg = self.config
        if lighting != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=lighting, beta=0)
        if cfg.noise_sigma > 0:
            noise = noise_rng.normal(0.0, cfg.noise_sigma, frame.shape)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # Горизонталь кадру — напрям поступального руху робота при theta=0.
        smear_px = (abs(v) * cfg.pixels_per_meter * cfg.dt
                    * cfg.shutter_fraction * cfg.camera_content_rect[4])
        kernel_size = max(1, 2 * int(round(smear_px / 2.0)) + 1)
        kernel_size = min(31, kernel_size)
        if kernel_size > 1:
            kernel = np.full((1, kernel_size), 1.0 / kernel_size, dtype=np.float32)
            frame = cv2.filter2D(frame, -1, kernel)
        return frame

    def step(self, v: float, w: float, *, lighting: float = 1.0,
             noise_rng: np.random.Generator | None = None
             ) -> tuple[np.ndarray, dict]:
        """За один dt оновлює позу, формує кадр, повертає кадр і синхронний GT.

        v: метрів/сек; w: радіанів/сек. Інтегрування точне для
        сталих v,w протягом одного інтервалу; координати НЕ округлюються.
        """
        if not all(math.isfinite(val) for val in (v, w, lighting)) or lighting < 0:
            raise ValueError("v, w і lighting мають бути скінченними; lighting >= 0.")
        dt = self.config.dt
        v_px_s = v * self.config.pixels_per_meter
        old_theta = self.theta
        new_theta = old_theta + w * dt
        if abs(w) < 1e-12:
            dx = v_px_s * dt * math.cos(old_theta)
            dy = v_px_s * dt * math.sin(old_theta)
        else:
            dx = v_px_s / w * (math.sin(new_theta) - math.sin(old_theta))
            dy = v_px_s / w * (math.cos(old_theta) - math.cos(new_theta))
        self.x += dx
        self.y += dy
        self.theta = new_theta  # Не нормалізуємо кут, зберігаємо повний поворот.
        margin = self.config.camera_margin_px
        next_x = float(np.clip(self.x, margin, self.world_size[0] - 1 - margin))
        next_y = float(np.clip(self.y, margin, self.world_size[1] - 1 - margin))
        if next_x != self.x or next_y != self.y:
            self.boundary_clamps += 1
            self.x, self.y = next_x, next_y
        self.step_count += 1
        self.sim_time_s = self.step_count * dt

        frame = self._camera_frame()
        if noise_rng is None:
            # Для ручних кроків використовуємо один послідовний RNG.
            noise_rng = self._default_noise_rng
        left, top, width, height, _ = self.config.camera_content_rect
        if (width, height) == self.cam_res:
            frame = self._apply_environmental_effects(frame, v, lighting, noise_rng)
        else:
            # Не генеруємо шум на полях: вони не є зображенням сцени.
            region = frame[top:top + height, left:left + width].copy()
            frame[top:top + height, left:left + width] = (
                self._apply_environmental_effects(region, v, lighting, noise_rng))
        gt = {
            "timestamp_s": float(self.sim_time_s),
            "x": float(self.x),
            "y": float(self.y),
            "theta": float(self.theta),
            "v": float(v),
            "w": float(w),
            "lighting": float(lighting),
        }
        return frame, gt


def scenario_controls(name: str, time_s: float, duration_s: float = 6.0
                      ) -> tuple[float, float, float]:
    """Повертає (v у м/с, w у рад/с, освітлення) для інтервалу моделі.

    S2: один рівномірний пологий дуговий рух (v=0.3, w=0.2).
    S3: прямо → один поворот → прямо (w=0.5 лише під час повороту).
    S4: прямо → крутий поворот → прямо → зворотний поворот → прямо.
    S5: плавна зміна швидкості і напряму.
    S6: лише +X, розгін 0→0.5 і гальмування 0.5→0 без повороту.
    """
    if name not in SCENARIO_PARAMETERS:
        raise ValueError(f"Невідомий сценарій: {name}")
    if not math.isfinite(time_s) or not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Час і тривалість мають бути скінченними, duration_s > 0.")
    p = SCENARIO_PARAMETERS[name]
    if name in ("S1", "S2"):
        return p["v_m_s"], p["w_rad_s"], p["lighting"]
    if name in ("S3", "S4"):
        fraction = max(0.0, min(time_s / duration_s, 1.0))
        w = 0.0
        for start, end, direction in p["turn_windows"]:
            if start <= fraction < end:
                w = direction * p["turn_w_rad_s"]
                break
        return p["v_m_s"], w, p["lighting"]
    if name == "S5":
        return (
            p["v_base_m_s"] + p["v_amplitude_m_s"]
            * math.sin(2 * math.pi * p["v_frequency_hz"] * time_s),
            p["w_amplitude_rad_s"]
            * math.cos(2 * math.pi * p["w_frequency_hz"] * time_s),
            p["lighting_base"] + p["lighting_amplitude"]
            * math.sin(2 * math.pi * p["lighting_frequency_hz"] * time_s),
        )
    # S6: протягом ПОВНОГО сценарію один розгін і одне гальмування,
    # без жодного повороту. Зокрема, theta=0, y=const для всіх кадрів.
    fraction = max(0.0, min(time_s / duration_s, 1.0))
    accel_part = p["acceleration_fraction"]
    profile = (fraction / accel_part if fraction <= accel_part else
               (1.0 - fraction) / (1.0 - accel_part))
    return (p["v_min_m_s"] + (p["v_max_m_s"] - p["v_min_m_s"]) * profile,
            0.0, p["lighting"])


def camera_metadata(cfg: SimulatorConfig) -> dict:
    left, top, width, height, scale = cfg.camera_content_rect
    return {
        "camera_view_size_world_px": {"width": cfg.camera_view_size_px[0],
                                      "height": cfg.camera_view_size_px[1]},
        "camera_view_size_m": {"width": cfg.camera_view_size_px[0] / cfg.pixels_per_meter,
                               "height": cfg.camera_view_size_px[1] / cfg.pixels_per_meter},
        "camera_content_rect_px": {"x": left, "y": top, "width": width, "height": height},
        "camera_pixels_per_world_pixel": scale,
        "camera_padding": "centered neutral BGR=(240,240,240) for different aspect ratio",
        "camera_projection_matrix": cfg.camera_projection_matrix.tolist(),
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_output_directory(output_dir: Path, overwrite: bool) -> None:
    """Не змішує старі/нові набори та не видаляє сторонні файли."""
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Папка {output_dir} не порожня. Вкажіть нову --output-dir "
                "або явно --overwrite для заміни тільки файлів набору."
            )
        allowed = {"world_map.png", "landmarks.json", "dataset_metadata.json", "trajectories.png"}
        allowed |= {f"{name.lower()}_{suffix}" for name in SCENARIOS
                    for suffix in ("video.mp4", "gt.json")}
        unknown = {p.name for p in output_dir.iterdir()} - allowed
        if unknown:
            raise FileExistsError(
                f"Папка містить сторонні файли {sorted(unknown)}; "
                "не видаляємо їх. Оберіть нову --output-dir."
            )
        for file in output_dir.iterdir():
            file.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)


def generate_scenario_videos(
    output_dir: str | Path = "output_data",
    config: SimulatorConfig | None = None,
    scenarios: Iterable[str] = SCENARIOS,
    *,
    overwrite: bool = False,
    verify: bool = True,
) -> dict:
    """Генерує карту, маркери, mp4, GT, метадані й перевіряє декодування."""
    cfg = config or SimulatorConfig()
    cfg.validate()
    names = tuple(scenarios)
    if not names or len(set(names)) != len(names) or any(n not in SCENARIOS for n in names):
        raise ValueError("Вкажіть неповторювані сценарії з S1–S6.")
    path = Path(output_dir)
    prepare_output_directory(path, overwrite=overwrite)
    sim = RobotSimulator(cfg)
    world_path = path / "world_map.png"
    landmarks_path = path / "landmarks.json"
    if not cv2.imwrite(str(world_path), sim.world):
        raise OSError(f"Не вдалося записати карту {world_path}.")
    _write_json(landmarks_path, sim.landmarks)

    metadata: dict = {
        "schema_version": "3.0",
        "software_versions": {"python": sys.version.split()[0],
                              "numpy": np.__version__, "opencv": cv2.__version__},
        "description": "S1–S6: спільна карта і покадровий Ground Truth для локалізації",
        "world_map": world_path.name,
        "world_map_sha256": _sha256(world_path),
        "landmarks": landmarks_path.name,
        "landmarks_sha256": _sha256(landmarks_path),
        "world_size_px": {"width": cfg.world_size[0], "height": cfg.world_size[1]},
        "camera_size_px": {"width": cfg.cam_resolution[0], "height": cfg.cam_resolution[1]},
        "camera_model": "orthographic top-down; fixed world field of view; no perspective distortion",
        "camera_center_uv_px": list(cfg.camera_center_uv_px),
        **camera_metadata(cfg),
        "coordinate_system": {
            "origin": "top-left pixel center of world_map.png",
            "x_axis": "right",
            "y_axis": "down",
            "theta_zero": "robot +x (right)",
            "positive_theta": "clockwise on the displayed world (because y points down)",
            "theta_storage": "continuous/unwrapped radians",
            "x_y_units": "world pixels (floating point)",
            "v_units": "meters per second",
            "w_units": "radians per second",
            "time_units": "seconds",
            "world_scale_m_per_px": 1.0 / cfg.pixels_per_meter,
            "world_scale_px_per_m": cfg.pixels_per_meter,
            "camera_mapping": "u=cx+scale*(cos(theta)*(X-x)+sin(theta)*(Y-y)); "
                              "v=cy+scale*(-sin(theta)*(X-x)+cos(theta)*(Y-y))",
        },
        "fps": cfg.fps,
        "dt_s": cfg.dt,
        "frame_count_per_scenario": cfg.total_frames,
        "frame_timing": {
            "initial_pose_timestamp_s": 0.0,
            "frame_0_timestamp_s": cfg.dt,
            "timestamp_formula": "timestamp_s = (frame_id + 1) / fps",
            "meaning": "end of integration interval; pose has just been updated",
            "execution_order": ["select controls at interval start", "integrate pose",
                                "clip to valid camera center if needed", "render camera frame",
                                "apply lighting, Gaussian noise, motion blur",
                                "write video frame and corresponding Ground Truth"],
        },
        "motion_model": {
            "type": "planar unicycle; exact constant-(v,w) integration per dt",
            "input_linear_speed": "m/s; converted to pixels/s via pixels_per_meter",
            "initial_pose": {"x": cfg.world_size[0] / 2,
                             "y": cfg.world_size[1] / 2, "theta": 0.0},
            "camera_bounds_margin_px": cfg.camera_margin_px,
            "bounds": "camera's entire rotated footprint stays in the world",
        },
        "visual_effects": {
            "noise_distribution": "zero-mean Gaussian per BGR channel",
            "noise_sigma_8bit": cfg.noise_sigma,
            "brightness": "per-scenario multiplier; applied before noise",
            "motion_blur": "horizontal in camera frame; odd kernel length derived "
                           "from abs(v_m_s)*pixels_per_meter*dt*shutter_fraction; max 31",
            "shutter_fraction": cfg.shutter_fraction,
        },
        "random_seeds": {
            "world": cfg.world_seed,
            "noise_base": cfg.noise_seed,
            "noise_per_scenario": {n: cfg.noise_seed + int(n[1:]) for n in SCENARIOS},
        },
        "generation_parameters": asdict(cfg),
        "scenario_control_parameters": SCENARIO_PARAMETERS,
        "scenario_control_duration_s": cfg.total_frames * cfg.dt,
        "video_codec_fourcc": cfg.codec,
        "scenarios": {},
    }
    for name in names:
        sim.reset_pose()
        video_name = f"{name.lower()}_video.mp4"
        gt_name = f"{name.lower()}_gt.json"
        video_path, gt_path = path / video_name, path / gt_name
        writer = cv2.VideoWriter(str(video_path),
                                 cv2.VideoWriter_fourcc(*cfg.codec),
                                 cfg.fps, cfg.cam_resolution)
        if not writer.isOpened():
            raise RuntimeError("Не вдалося відкрити відеокодек mp4v; "
                               "перевірте підтримку OpenCV/FFmpeg.")
        noise_seed = cfg.noise_seed + int(name[1:])
        noise_rng = np.random.default_rng(noise_seed)
        gt_data = []
        try:
            for frame_idx in range(cfg.total_frames):
                interval_start_s = frame_idx * cfg.dt
                v, w, lighting = scenario_controls(
                    name, interval_start_s, cfg.total_frames * cfg.dt)
                frame, gt = sim.step(v, w, lighting=lighting, noise_rng=noise_rng)
                writer.write(frame)
                gt_data.append({"frame_id": frame_idx, **gt})
        finally:
            writer.release()
        _write_json(gt_path, gt_data)
        metadata["scenarios"][name] = {
            "video": video_name,
            "ground_truth": gt_name,
            "world_map": world_path.name,
            "landmarks": landmarks_path.name,
            "noise_seed": noise_seed,
            "frame_count": cfg.total_frames,
            "fps": cfg.fps,
            "duration_s": cfg.total_frames * cfg.dt,
            "boundary_clamps": sim.boundary_clamps,
            "description": {
                "S1": "slow straight movement (v=0.1 m/s, w=0)",
                "S2": "uniform single arc (v=0.3 m/s, w=0.2 rad/s)",
                "S3": "straight / turn at +0.5 rad/s / straight (v=0.6 m/s)",
                "S4": "straight / turn at +0.8 / straight / turn at -0.8 / straight (v=1.0 m/s)",
                "S5": "variable speed, changing direction and brightness (v=0.1...1.0 m/s)",
                "S6": "straight, single acceleration and deceleration 0...0.5 m/s, w=0",
            }[name],
            "travel_distance_m": sum(item["v"] / cfg.fps for item in gt_data),
            "total_heading_change_rad": gt_data[-1]["theta"],
            "turning_frames": sum(abs(item["w"]) > 1e-10 for item in gt_data),
            "min_speed_m_s": min(item["v"] for item in gt_data),
            "max_speed_m_s": max(item["v"] for item in gt_data),
        }
        print(f"{name}: {len(gt_data)} кадрів, GT -> {gt_name}; "
              f"обмежень межі: {sim.boundary_clamps}")

    _save_trajectory_preview(path / "trajectories.png", metadata, path)
    metadata["trajectory_preview"] = "trajectories.png"
    _write_json(path / "dataset_metadata.json", metadata)
    if verify:
        validate_dataset(path)
    return metadata


def _save_trajectory_preview(filename: Path, metadata: dict, root: Path) -> None:
    """Огляд реальних траєкторій із GT: усі 6 сценаріїв на спільній схемі."""
    tile_w, tile_h = 520, 390
    canvas = np.full((tile_h * 2, tile_w * 3, 3), 255, dtype=np.uint8)
    ww, wh = metadata["world_size_px"]["width"], metadata["world_size_px"]["height"]
    styles = {
        "S1": (180, 80, 50), "S2": (60, 150, 30), "S3": (70, 75, 210),
        "S4": (165, 90, 150), "S5": (10, 160, 190), "S6": (50, 80, 90),
    }
    for i, (name, entry) in enumerate(metadata["scenarios"].items()):
        row, col = divmod(i, 3)
        ox, oy = col * tile_w, row * tile_h
        cv2.rectangle(canvas, (ox + 8, oy + 8), (ox + tile_w - 8, oy + tile_h - 8),
                      (210, 210, 210), 1)
        gt = json.loads((root / entry["ground_truth"]).read_text(encoding="utf-8"))
        points = [(ww / 2, wh / 2)] + [(g["x"], g["y"]) for g in gt]
        # Єдиний масштаб оглядових схем: +/- 1100 px від центру світу.
        def proj(x: float, y: float) -> tuple[int, int]:
            return (ox + tile_w // 2 + round((x - ww / 2) * 0.19),
                    oy + tile_h // 2 + round((y - wh / 2) * 0.19))
        # Сірою позначено однаковий орієнтир — початок у центрі кожного поля.
        origin = proj(ww / 2, wh / 2)
        cv2.line(canvas, (ox + 25, origin[1]), (ox + tile_w - 25, origin[1]),
                 (238, 238, 238), 1)
        cv2.line(canvas, (origin[0], oy + 35), (origin[0], oy + tile_h - 25),
                 (238, 238, 238), 1)
        px_pts = np.array([proj(x, y) for x, y in points], dtype=np.int32)
        cv2.polylines(canvas, [px_pts], False, styles[name], 4, cv2.LINE_AA)
        cv2.circle(canvas, px_pts[0], 7, (40, 160, 40), -1, cv2.LINE_AA)
        cv2.circle(canvas, px_pts[-1], 7, (30, 30, 210), -1, cv2.LINE_AA)
        cv2.putText(canvas, name, (ox + 24, oy + 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"v: {entry['min_speed_m_s']:.2f}-{entry['max_speed_m_s']:.2f} m/s",
                    (ox + 24, oy + tile_h - 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.49, (70, 70, 70), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(filename), canvas):
        raise OSError(f"Не вдалося зберегти огляд траєкторій: {filename}")


def validate_dataset(output_dir: str | Path) -> None:
    """Перевіряє структуру, карту, PNG/JSON, усі декодовані кадри та часові мітки."""
    path = Path(output_dir)
    metadata = json.loads((path / "dataset_metadata.json").read_text(encoding="utf-8"))
    cfg = metadata["generation_parameters"]
    for field, sha_field in (("world_map", "world_map_sha256"),
                             ("landmarks", "landmarks_sha256")):
        if _sha256(path / metadata[field]) != metadata[sha_field]:
            raise AssertionError(f"Хеш файлу {field} не збігається.")
    img = cv2.imread(str(path / metadata["world_map"]))
    w, h = cfg["world_size"]
    if img is None or img.shape != (h, w, 3):
        raise AssertionError("Некоректний PNG карти.")
    landmarks = json.loads((path / metadata["landmarks"]).read_text(encoding="utf-8"))
    if len(landmarks) != cfg["marker_count"]:
        raise AssertionError("Некоректна кількість маркерів.")
    fps = float(metadata["fps"])
    expected = int(metadata["frame_count_per_scenario"])
    cw, ch = cfg["cam_resolution"]
    view_width, view_height = cfg.get("camera_view_size_px", cfg["cam_resolution"])
    margin = math.ceil(math.hypot(view_width, view_height) / 2.0) + 2
    for name, entry in metadata["scenarios"].items():
        gt = json.loads((path / entry["ground_truth"]).read_text(encoding="utf-8"))
        if len(gt) != expected:
            raise AssertionError(f"{name}: число записів GT не дорівнює {expected}.")
        for i, item in enumerate(gt):
            if item["frame_id"] != i or not math.isclose(
                item["timestamp_s"], (i + 1) / fps, abs_tol=1e-8
            ):
                raise AssertionError(f"{name}, кадр {i}: невірний ID або timestamp.")
            if not all(math.isfinite(item[k]) for k in
                       ("x", "y", "theta", "v", "w", "lighting")):
                raise AssertionError(f"{name}, кадр {i}: нескінченне число в GT.")
            if not (margin <= item["x"] <= w - 1 - margin and
                    margin <= item["y"] <= h - 1 - margin):
                raise AssertionError(f"{name}, кадр {i}: робот поза допустимою областю.")
        cap = cv2.VideoCapture(str(path / entry["video"]))
        if not cap.isOpened():
            raise AssertionError(f"{name}: не вдалося декодувати MP4.")
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (ch, cw):
                raise AssertionError(f"{name}: невірний розмір відеокадру.")
            decoded += 1
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if decoded != expected:
            raise AssertionError(f"{name}: декодовано {decoded}, GT {expected}.")
        if not math.isclose(video_fps, fps, rel_tol=0.001, abs_tol=0.01):
            raise AssertionError(f"{name}: FPS відео {video_fps}, очікувався {fps}.")
        print(f"Перевірено {name}: декодовано {decoded}, FPS={video_fps:.3f}")


# ---- v4: Geometric variants. Legacy API above is deliberately unchanged. ----

VARIANTS = ("baseline", "affine", "perspective", "dynamic")
DYNAMIC_PHASES = ("none", "affine", "perspective", "affine", "none", "perspective", "none")
IDENTITY_3 = np.eye(3, dtype=np.float64)


@dataclass(frozen=True)
class DistortionConfig:
    """Геометрія: різні профілі S1-S6; абсолютні px або відносні зсуви.

    Відносні зсуви придатні для різних роздільних здатностей і мають
    пріоритет над *_px, якщо не None. Старі аргументи *_px збережено.
    """
    affine_rotation_deg: float = 3.0
    affine_scale: float = 1.02
    affine_translate_x_px: float = 6.0
    affine_translate_y_px: float = -4.0
    affine_shear_x: float = 0.008
    perspective_corner_shift_fraction: float = 0.020
    border_color_bgr: tuple[int, int, int] = (240, 240, 240)
    interpolation: str = "linear"
    affine_translate_x_fraction: float | None = None
    affine_translate_y_fraction: float | None = None
    perspective_orientation: str = "left"  # left / right / up / down

    def validate(self, size: tuple[int, int]) -> None:
        w, h = size
        values = (self.affine_rotation_deg, self.affine_scale,
                  self.affine_translate_x_px, self.affine_translate_y_px,
                  self.affine_shear_x, self.perspective_corner_shift_fraction)
        values += tuple(x for x in (self.affine_translate_x_fraction,
                                     self.affine_translate_y_fraction) if x is not None)
        if not all(math.isfinite(a) for a in values):
            raise ValueError("Параметри спотворення мають бути скінченними.")
        if not -20 <= self.affine_rotation_deg <= 20:
            raise ValueError("Допустимий афінний поворот: -20..20 градусів.")
        if not .8 <= self.affine_scale <= 1.2:
            raise ValueError("Допустимий афінний масштаб: 0.8..1.2.")
        tx = (self.affine_translate_x_fraction * w if self.affine_translate_x_fraction is not None
              else self.affine_translate_x_px)
        ty = (self.affine_translate_y_fraction * h if self.affine_translate_y_fraction is not None
              else self.affine_translate_y_px)
        if abs(tx) > .12*w or abs(ty) > .12*h:
            raise ValueError("Афінний зсув надто великий (>12% габариту).")
        if abs(self.affine_shear_x) > .08:
            raise ValueError("Shear має бути в межах -0.08..0.08.")
        if not .001 <= self.perspective_corner_shift_fraction <= .2:
            raise ValueError("perspective_corner_shift_fraction має бути 0.001..0.2.")
        if self.perspective_orientation not in ("left", "right", "up", "down"):
            raise ValueError("perspective_orientation: left, right, up або down.")
        if self.interpolation != "linear":
            raise ValueError("Наразі підтримується тільки bilinear (linear).")
        if len(self.border_color_bgr) != 3 or any(
            not isinstance(c, int) or not 0 <= c <= 255 for c in self.border_color_bgr
        ):
            raise ValueError("border_color_bgr має містити 3 цілі числа 0..255.")


# КОНФІГУРАЦІЯ ГЕОМЕТРІЇ: значення для КОЖНОГО сценарію незалежно від швидкості.
# Зсуви відносні до ширини/висоти кадру, тому вигляд зберігається при 320x240,
# 640x480, 1280x720. Кути й асиметрія перспективи свідомо посилені.
SCENARIO_DISTORTION_PRESETS: dict[str, dict] = {
    # Помірні, але помітні профілі. Різні для кожного сценарію, проте вже
    # менш агресивні, ніж у v6: менші кути, shear і перспектива.
    "S1": dict(affine_rotation_deg=4.0, affine_scale=1.025,
               affine_translate_x_fraction=.014, affine_translate_y_fraction=-.014,
               affine_shear_x=.010, perspective_corner_shift_fraction=.052,
               perspective_orientation="left"),
    "S2": dict(affine_rotation_deg=-5.0, affine_scale=.982,
               affine_translate_x_fraction=-.018, affine_translate_y_fraction=.012,
               affine_shear_x=-.014, perspective_corner_shift_fraction=.058,
               perspective_orientation="right"),
    "S3": dict(affine_rotation_deg=6.0, affine_scale=1.032,
               affine_translate_x_fraction=.014, affine_translate_y_fraction=.016,
               affine_shear_x=.016, perspective_corner_shift_fraction=.064,
               perspective_orientation="up"),
    "S4": dict(affine_rotation_deg=-6.5, affine_scale=.975,
               affine_translate_x_fraction=-.022, affine_translate_y_fraction=-.016,
               affine_shear_x=-.018, perspective_corner_shift_fraction=.070,
               perspective_orientation="down"),
    "S5": dict(affine_rotation_deg=3.5, affine_scale=1.038,
               affine_translate_x_fraction=.020, affine_translate_y_fraction=-.012,
               affine_shear_x=-.013, perspective_corner_shift_fraction=.061,
               perspective_orientation="left"),
    "S6": dict(affine_rotation_deg=-4.5, affine_scale=.985,
               affine_translate_x_fraction=-.014, affine_translate_y_fraction=.018,
               affine_shear_x=.012, perspective_corner_shift_fraction=.055,
               perspective_orientation="right"),
}


def scenario_distortion_config(name: str, size: tuple[int, int],
                               overrides: dict | None = None) -> DistortionConfig:
    """Обирає незалежний профіль та перевіряє параметри."""
    if name not in SCENARIO_DISTORTION_PRESETS:
        raise ValueError(f"Невідомий сценарій: {name}")
    values = {**SCENARIO_DISTORTION_PRESETS[name], **(overrides or {})}
    allowed = {item.name for item in fields(DistortionConfig)}
    unexpected = set(values) - allowed
    if unexpected:
        raise ValueError(f"Невідомі параметри спотворень: {sorted(unexpected)}")
    result = DistortionConfig(**values)
    result.validate(size)
    return result


def _affine_matrix(size: tuple[int, int], p: DistortionConfig,
                   strength: float = 1.0) -> np.ndarray:
    w, h = size
    cx, cy = (w - 1) / 2, (h - 1) / 2
    rotation = cv2.getRotationMatrix2D((cx, cy),
                                       p.affine_rotation_deg * strength,
                                       1.0 + (p.affine_scale - 1.0) * strength)
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = rotation
    shear = np.array([[1., p.affine_shear_x * strength,
                       -p.affine_shear_x * strength * cy],
                      [0., 1., 0.], [0., 0., 1.]])
    tx = (p.affine_translate_x_fraction * w if p.affine_translate_x_fraction is not None
          else p.affine_translate_x_px)
    ty = (p.affine_translate_y_fraction * h if p.affine_translate_y_fraction is not None
          else p.affine_translate_y_px)
    shift = np.array([[1., 0., tx * strength],
                      [0., 1., ty * strength],
                      [0., 0., 1.]])
    return shift @ shear @ H


def _perspective_matrix(size: tuple[int, int], p: DistortionConfig,
                        strength: float = 1.0) -> np.ndarray:
    w, h = size
    src = np.array([[0., 0.], [w - 1., 0.],
                    [w - 1., h - 1.], [0., h - 1.]], dtype=np.float32)
    sx = p.perspective_corner_shift_fraction * strength * w
    sy = p.perspective_corner_shift_fraction * strength * h
    # Чітко помітна трапецієподібна перспектива; різні напрями нахилу.
    # Чотири набори не є паралелограмами: щонайменше H[2,0] або H[2,1] != 0.
    patterns = {
        # Контрастні трапеції: протилежні ребра НЕ паралельні.
        # У 'left' деформовано ліве ребро, у 'right' — праве.
        # У 'up' вкорочено верхнє ребро, у 'down' — нижнє.
        "left":  [[+1.00, +.80], [0.00, 0.00], [0.00, 0.00], [+.35, -.80]],
        "right": [[0.00, 0.00], [-1.00, +.80], [-.35, -.80], [0.00, 0.00]],
        "up":    [[+.85, +.95], [-.85, +.95], [0.00, 0.00], [0.00, 0.00]],
        "down":  [[0.00, 0.00], [0.00, 0.00], [-.85, -.95], [+.85, -.95]],
    }
    factors = np.asarray(patterns[p.perspective_orientation], dtype=np.float64)
    offsets = (factors * [sx, sy]).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, src + offsets).astype(np.float64)
    return H / H[2, 2]


def _matrix_pair(H: np.ndarray, actual_type: str, size: tuple[int, int]
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Відхиляє вироджені матриці та перевіряє вид перетворення."""
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-10:
        raise ValueError("Некоректна або вироджена матриця спотворення.")
    H = H / H[2, 2]
    if np.linalg.cond(H) > 1e9 or abs(np.linalg.det(H)) < 1e-10:
        raise ValueError("Матриця геометричного спотворення нестійка або необоротна.")
    if actual_type == "none" and not np.allclose(H, IDENTITY_3, atol=1e-12):
        raise ValueError("Для none очікується одинична матриця.")
    if actual_type == "affine" and not np.allclose(H[2], [0, 0, 1], atol=1e-12):
        raise ValueError("Афінна матриця повинна мати останній рядок [0,0,1].")
    if actual_type == "perspective" and np.linalg.norm(H[2, :2]) < 1e-9:
        raise ValueError("Проєктивна матриця не має перспективного компонента.")
    w, h = size
    corners = np.array([[[0., 0.], [w - 1., 0.], [w - 1., h - 1.], [0., h - 1.]]],
                       dtype=np.float64)
    warped = cv2.perspectiveTransform(corners, H)
    if not np.isfinite(warped).all() or np.max(np.abs(warped)) > 10 * max(w, h):
        raise ValueError("Перетворення зміщує пікселі надто далеко від кадру.")
    inv = np.linalg.inv(H)
    if not np.isfinite(inv).all() or not np.allclose(H @ inv, IDENTITY_3, atol=1e-8):
        raise ValueError("Неможливо коректно обчислити обернену матрицю.")
    return H, inv


def distortion_for_frame(variant: str, frame_idx: int, total_frames: int,
                         frame_size: tuple[int, int], settings: DistortionConfig
                         ) -> tuple[str, np.ndarray, np.ndarray]:
    """Повертає тип та матриці (джерело->спотворений кадр; обернена)."""
    if variant not in VARIANTS:
        raise ValueError(f"Невідомий варіант геометрії: {variant}.")
    if not (0 <= frame_idx < total_frames):
        raise ValueError("frame_idx має належати [0, total_frames).")
    settings.validate(frame_size)
    if variant == "baseline":
        kind, strength = "none", 0.
    elif variant == "affine":
        kind, strength = "affine", 1.
    elif variant == "perspective":
        kind, strength = "perspective", 1.
    else:
        if total_frames < len(DYNAMIC_PHASES):
            raise ValueError(f"Для dynamic потрібно щонайменше {len(DYNAMIC_PHASES)} кадрів.")
        phase_float = frame_idx * len(DYNAMIC_PHASES) / total_frames
        phase = min(int(phase_float), len(DYNAMIC_PHASES) - 1)
        kind = DYNAMIC_PHASES[phase]
        # У dynamic змінюється тільки тип спотворення; параметри affine та
        # perspective всередині своїх фаз сталі для всіх кадрів сценарію.
        strength = 1.
    if kind == "none":
        H = IDENTITY_3.copy()
    elif kind == "affine":
        H = _affine_matrix(frame_size, settings, strength)
    else:
        H = _perspective_matrix(frame_size, settings, strength)
    H, inv = _matrix_pair(H, kind, frame_size)
    return kind, H, inv


def distortion_for_camera_frame(variant: str, frame_idx: int, total_frames: int,
                                cfg: SimulatorConfig, settings: DistortionConfig
                                ) -> tuple[str, np.ndarray, np.ndarray]:
    """Однакова геометрична деформація світового огляду за будь-якого вихідного FPS/розміру.

    H_ref діє на координати еталонного поля огляду; перехід C до пікселів
    вихідного відео здійснюємо H_output = C @ H_ref @ C^-1.
    У Ground Truth зберігаємо матриці САМЕ вихідного кадру, як і раніше.
    """
    kind, H_ref, _ = distortion_for_frame(
        variant, frame_idx, total_frames, cfg.camera_view_size_px, settings)
    C = cfg.camera_projection_matrix
    H = C @ H_ref @ np.linalg.inv(C)
    return (kind, *_matrix_pair(H, kind, cfg.cam_resolution))


def apply_distortion(frame: np.ndarray, H: np.ndarray, kind: str,
                     cfg: DistortionConfig) -> np.ndarray:
    if kind == "none":
        return frame.copy()
    height, width = frame.shape[:2]
    return cv2.warpPerspective(
        frame, H, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=cfg.border_color_bgr,
    )


def _make_geometry_metadata(cfg: SimulatorConfig, sim: RobotSimulator,
                            path: Path, distortions: DistortionConfig,
                            variants: tuple[str, ...]) -> dict:
    world_path, landmarks_path = path / "world_map.png", path / "landmarks.json"
    return {
        "schema_version": "4.3",
        "description": "S1-S6, помірні індивідуальні геометричні профілі, фіксовані параметри dynamic та спільні джерельні кадри",
        "software_versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                              "opencv": cv2.__version__},
        "world_map": world_path.name, "world_map_sha256": _sha256(world_path),
        "landmarks": landmarks_path.name, "landmarks_sha256": _sha256(landmarks_path),
        "world_size_px": {"width": cfg.world_size[0], "height": cfg.world_size[1]},
        "camera_size_px": {"width": cfg.cam_resolution[0], "height": cfg.cam_resolution[1]},
        "camera_model": "orthographic top-down; fixed world field of view independent of output resolution; optional post-process distortion",
        "camera_center_uv_px": list(cfg.camera_center_uv_px),
        **camera_metadata(cfg),
        "coordinate_system": {
            "origin": "top-left pixel center of world_map.png", "x_axis": "right", "y_axis": "down",
            "theta_zero": "robot +x (right)",
            "positive_theta": "clockwise on displayed world (y down)",
            "theta_storage": "continuous/unwrapped radians",
            "x_y_units": "world pixels (floating point)",
            "v_units": "meters per second", "w_units": "radians per second",
            "time_units": "seconds", "world_scale_m_per_px": 1 / cfg.pixels_per_meter,
            "world_scale_px_per_m": cfg.pixels_per_meter,
            "camera_mapping": "u=cx+scale*(cos(theta)*(X-x)+sin(theta)*(Y-y)); v=cy+scale*(-sin(theta)*(X-x)+cos(theta)*(Y-y))",
            "distortion_pixel_coordinates": "u right, v down, (0,0) at top-left pixel center",
            "distortion_homogeneous_convention": "[u_prime,v_prime,q]^T = H*[u,v,1]^T; distorted u=u_prime/q, v=v_prime/q",
            "matrix_layout": "row-major nested 3x3 arrays",
        },
        "fps": cfg.fps, "dt_s": cfg.dt, "frame_count_per_scenario": cfg.total_frames,
        "frame_timing": {
            "initial_pose_timestamp_s": 0., "frame_0_timestamp_s": cfg.dt,
            "timestamp_formula": "timestamp_s=(frame_id+1)/fps",
            "meaning": "state at end of integration interval, before write",
            "execution_order": ["scenario controls", "integrate pose", "render source camera frame",
                                "apply lighting/noise/motion blur once", "create four geometric variants",
                                "write corresponding video frames and GT"],
        },
        "motion_model": {
            "type": "planar unicycle; exact constant-(v,w) integration per dt",
            "input_linear_speed": "m/s, converted to world pixels/s",
            "initial_pose": {"x": cfg.world_size[0] / 2, "y": cfg.world_size[1] / 2,
                             "theta": 0.},
            "camera_bounds_margin_px": cfg.camera_margin_px,
            "bounds": "all corners of rotated source camera stay inside world",
        },
        "visual_effects": {
            "noise_distribution": "zero-mean Gaussian per BGR channel",
            "noise_sigma_8bit": cfg.noise_sigma,
            "brightness": "scenario-dependent multiplier before noise",
            "motion_blur": "horizontal within source camera frame, unchanged across variants",
            "shutter_fraction": cfg.shutter_fraction,
        },
        "random_seeds": {
            "world": cfg.world_seed, "noise_base": cfg.noise_seed,
            "noise_per_scenario": {n: cfg.noise_seed + int(n[1:]) for n in SCENARIOS},
        },
        "generation_parameters": asdict(cfg),
        "scenario_control_parameters": SCENARIO_PARAMETERS,
        "scenario_control_duration_s": cfg.total_frames * cfg.dt,
        "video_codec_fourcc": cfg.codec,
        "distortions": {
            "parameters": asdict(distortions),
            "parameter_source": "scenario-specific presets; optional per-scenario JSON overrides",
            "scenario_profiles": {},
            "variants": list(variants),
            "dynamic_phases": list(DYNAMIC_PHASES),
            "dynamic_phase_index": "floor(frame_id*7/total_frames), capped at 6",
            "strength_in_dynamic_non_none": "1.0 (constant per type and scenario)",
            "distortion_matrix_direction": "UNDISTORTED source pixel -> DISTORTED output pixel",
            "correction_matrix_direction": "DISTORTED output pixel -> UNDISTORTED source pixel",
            "perspective_homogeneous_normalization": "divide by the third homogeneous coordinate",
            "applied_after_environmental_effects": True,
            "resolution_invariance": "H_output=C*H_reference*C^-1; C=camera_projection_matrix; "
                                     "reference size=camera_view_size_px",
            "gt_is_evaluation_only": "Do NOT use GT distortion_type/matrices to select/estimate transforms in Android",
        },
        "scenarios": {},
    }


def prepare_geometry_output_directory(path: Path, *, overwrite: bool,
                                      scenario_names: tuple[str, ...]) -> None:
    """Безпечно відхиляє неповні/чужі папки, не змішує режими та старі набори."""
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Каталог {path} не порожній; задайте новий або --overwrite.")
        metadata_file = path / "dataset_metadata.json"
        if not metadata_file.exists():
            raise FileExistsError("--overwrite дозволено лише для наявного v4 набору.")
        old = json.loads(metadata_file.read_text(encoding="utf-8"))
        if old.get("schema_version") not in ("4.0", "4.1", "4.2"):
            raise FileExistsError("Не дозволено замінювати старі/чужі набори через --overwrite.")
        allowed = {"world_map.png", "landmarks.json", "dataset_metadata.json",
                   "trajectories.png", "distortion_preview.png", "distortion_overview.png"}
        for name in SCENARIOS:
            for variant in VARIANTS:
                allowed.update((f"{name.lower()}_{variant}_video.mp4",
                                f"{name.lower()}_{variant}_gt.json"))
        unexpected = {p.name for p in path.iterdir()} - allowed
        if unexpected or any(not p.is_file() for p in path.iterdir()):
            raise FileExistsError(f"Непередбачені файли або папки: {unexpected}.")
        for child in path.iterdir():
            child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def generate_geometry_dataset(
    output_dir: str | Path = "output_data_geometry",
    config: SimulatorConfig | None = None,
    scenarios: Iterable[str] = SCENARIOS,
    variants: Iterable[str] = VARIANTS,
    *,
    distortion_config: DistortionConfig | None = None,
    scenario_profile_overrides: dict[str, dict] | None = None,
    global_profile_overrides: dict | None = None,
    overwrite: bool = False,
    verify: bool = True,
) -> dict:
    """Один вихідний кадр на frame_id; чотири пост-геометричні варіанти."""
    cfg = config or SimulatorConfig()
    cfg.validate()
    dcfg = distortion_config or DistortionConfig()
    dcfg.validate(cfg.camera_view_size_px)
    scenario_profile_overrides = scenario_profile_overrides or {}
    global_profile_overrides = global_profile_overrides or {}
    if set(scenario_profile_overrides) - set(SCENARIOS):
        raise ValueError("JSON профілі мають містити лише S1-S6.")
    names, selected = tuple(scenarios), tuple(variants)
    if not names or len(set(names)) != len(names) or any(s not in SCENARIOS for s in names):
        raise ValueError("Сценарії мають бути унікальними назвами S1..S6.")
    if not selected or len(set(selected)) != len(selected) or any(v not in VARIANTS for v in selected):
        raise ValueError("Варіанти мають бути унікальними: baseline,affine,perspective,dynamic.")
    if "dynamic" in selected and cfg.total_frames < len(DYNAMIC_PHASES):
        raise ValueError("Для dynamic потрібно принаймні 7 кадрів.")
    path = Path(output_dir)
    prepare_geometry_output_directory(path, overwrite=overwrite, scenario_names=names)
    sim = RobotSimulator(cfg)
    world_file, landmarks_file = path / "world_map.png", path / "landmarks.json"
    if not cv2.imwrite(str(world_file), sim.world):
        raise OSError(f"Не вдалося створити карту: {world_file}.")
    _write_json(landmarks_file, sim.landmarks)
    metadata = _make_geometry_metadata(cfg, sim, path, dcfg, selected)
    fourcc = cv2.VideoWriter_fourcc(*cfg.codec)
    for scenario in names:
        # Параметри геометрії не залежать від v/w/lighting і не змінюють рух.
        # Явно наданий старий distortion_config зберігає стару глобальну поведінку.
        if distortion_config is not None:
            scene_cfg = replace(dcfg, **{**global_profile_overrides,
                                **scenario_profile_overrides.get(scenario, {})})
            scene_cfg.validate(cfg.camera_view_size_px)
        else:
            scene_cfg = scenario_distortion_config(
                scenario, cfg.camera_view_size_px,
                {**global_profile_overrides, **scenario_profile_overrides.get(scenario, {})})
        metadata["distortions"]["scenario_profiles"][scenario] = asdict(scene_cfg)
        sim.reset_pose()
        noise_seed = cfg.noise_seed + int(scenario[1:])
        rng = np.random.default_rng(noise_seed)
        writers: dict[str, cv2.VideoWriter] = {}
        records = {variant: [] for variant in selected}
        outputs = {}
        try:
            for variant in selected:
                video = f"{scenario.lower()}_{variant}_video.mp4"
                ground_truth = f"{scenario.lower()}_{variant}_gt.json"
                writer = cv2.VideoWriter(str(path / video), fourcc, cfg.fps, cfg.cam_resolution)
                if not writer.isOpened():
                    raise RuntimeError(f"Не вдалося створити MP4: {video}.")
                writers[variant] = writer
                outputs[variant] = {
                    "video": video, "ground_truth": ground_truth,
                    "frame_count": cfg.total_frames, "fps": cfg.fps,
                    "camera_size_px": list(cfg.cam_resolution), "noise_seed": noise_seed,
                }
            for frame_idx in range(cfg.total_frames):
                t = frame_idx * cfg.dt
                v, w, light = scenario_controls(scenario, t, cfg.total_frames * cfg.dt)
                # Обчислити рух і випадкові ефекти РІВНО ОДИН раз на кадр.
                source_frame, base_gt = sim.step(v, w, lighting=light, noise_rng=rng)
                base_hash = hashlib.sha256(source_frame.tobytes()).hexdigest()
                for variant in selected:
                    kind, H, inv = distortion_for_camera_frame(
                        variant, frame_idx, cfg.total_frames, cfg, scene_cfg)
                    final_frame = apply_distortion(source_frame, H, kind, scene_cfg)
                    writers[variant].write(final_frame)
                    records[variant].append({
                        "frame_id": frame_idx, **base_gt, "variant": variant,
                        "source_frame_sha256": base_hash,
                        "distortion_type": kind,
                        "distortion_matrix": H.tolist(),
                        "correction_matrix": inv.tolist(),
                    })
        finally:
            for writer in writers.values():
                writer.release()
        for variant, rows in records.items():
            _write_json(path / outputs[variant]["ground_truth"], rows)
        baseline_variant = "baseline" if "baseline" in outputs else selected[0]
        metadata["scenarios"][scenario] = {
            # Сумісність з Android-зчитувачами метаданих старої схеми:
            # верхньорівневі video/ground_truth посилаються на перший/базовий варіант.
            "video": outputs[baseline_variant]["video"],
            "ground_truth": outputs[baseline_variant]["ground_truth"],
            "world_map": world_file.name, "landmarks": landmarks_file.name,
            "noise_seed": noise_seed, "frame_count": cfg.total_frames,
            "fps": cfg.fps, "duration_s": cfg.total_frames * cfg.dt,
            "boundary_clamps": sim.boundary_clamps,
            "distortion_parameters": asdict(scene_cfg),
            "variants": outputs,
            "travel_distance_m": sum(row["v"] * cfg.dt for row in records[baseline_variant]),
            "total_heading_change_rad": records[baseline_variant][-1]["theta"],
            "turning_frames": sum(abs(row["w"]) > 1e-10 for row in records[baseline_variant]),
            "min_speed_m_s": min(row["v"] for row in records[baseline_variant]),
            "max_speed_m_s": max(row["v"] for row in records[baseline_variant]),
        }
        print(f"{scenario}: {len(selected)} варіанти x {cfg.total_frames} кадрів; "
              f"boundary_clamps={sim.boundary_clamps}", flush=True)
    _save_trajectory_preview(path / "trajectories.png", metadata, path)
    metadata["trajectory_preview"] = "trajectories.png"
    _write_json(path / "dataset_metadata.json", metadata)
    _save_distortion_preview(path, metadata)
    _save_scenario_distortion_overview(path, metadata)
    metadata["distortion_overview"] = "distortion_overview.png"
    metadata["distortion_preview"] = "distortion_preview.png"
    _write_json(path / "dataset_metadata.json", metadata)
    if verify:
        validate_geometry_dataset(path)
    return metadata


def _save_distortion_preview(path: Path, meta: dict) -> None:
    """Контактний аркуш із кадрами MP4; не підміняє дані або тест."""
    scenario = next(iter(meta["scenarios"].values()))
    size = tuple(meta["generation_parameters"]["cam_resolution"])
    sample_index = min(100, int(meta["frame_count_per_scenario"]) - 1)
    frames = []
    for variant, entry in scenario["variants"].items():
        cap = cv2.VideoCapture(str(path / entry["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, sample_index)
        ok, frame = cap.read()
        cap.release()
        if ok:
            cv2.putText(frame, variant.upper(), (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .75, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, variant.upper(), (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .75, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(frame)
    if frames:
        # Ряд із реальних декодованих кадрів: одна сцена/час, різне перетворення.
        cv2.imwrite(str(path / "distortion_preview.png"), np.concatenate(frames, axis=1))


def _save_scenario_distortion_overview(path: Path, meta: dict) -> None:
    """Контактний аркуш із 6×4 реально декодованих кадрів для порівняння профілів."""
    scenarios = list(meta["scenarios"])
    variants = list(meta["distortions"]["variants"])
    width, height = (320, 240)
    header = 42
    canvas = np.full((header + len(scenarios) * height, len(variants)*width, 3),
                     (245,245,245), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for j, variant in enumerate(variants):
        cv2.putText(canvas, variant.upper(), (j*width + 10, 28), font,
                    .65, (30,30,30), 2, cv2.LINE_AA)
    frame_id = min(round(meta["frame_count_per_scenario"] * .4),
                   meta["frame_count_per_scenario"]-1)
    for i, name in enumerate(scenarios):
        for j, variant in enumerate(variants):
            cap = cv2.VideoCapture(str(path / meta["scenarios"][name]["variants"][variant]["video"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                raise OSError(f"Не вдалося прочитати для огляду: {name}/{variant}")
            frame = cv2.resize(frame, (width,height), interpolation=cv2.INTER_AREA)
            top, left = header+i*height, j*width
            canvas[top:top+height, left:left+width] = frame
            cv2.rectangle(canvas, (left, top), (left+width-1,top+height-1), (80,80,80), 1)
            cv2.putText(canvas, name, (left+8, top+26), font, .75, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(canvas, name, (left+8, top+26), font, .75, (255,255,255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path / "distortion_overview.png"), canvas):
        raise OSError("Помилка збереження distortion_overview.png")


def validate_geometry_dataset(root: str | Path) -> dict:
    """Декодування, синхронність, GT, типи/обернення матриць, динамічні переходи."""
    path = Path(root)
    meta = json.loads((path / "dataset_metadata.json").read_text(encoding="utf-8"))
    if meta.get("schema_version") not in ("4.0", "4.1", "4.2", "4.3"):
        raise AssertionError("Очікуються метадані схеми 4.0, 4.1, 4.2 або 4.3.")
    for file_key, hash_key in (("world_map", "world_map_sha256"),
                               ("landmarks", "landmarks_sha256")):
        if _sha256(path / meta[file_key]) != meta[hash_key]:
            raise AssertionError(f"Не збігається SHA256: {file_key}.")
    w, h = meta["generation_parameters"]["cam_resolution"]
    fps, n = meta["fps"], meta["frame_count_per_scenario"]
    checked_videos = checked_frames = 0
    for name, scenario in meta["scenarios"].items():
        base_rows = None
        dynamic_types = []
        for variant, entry in scenario["variants"].items():
            rows = json.loads((path / entry["ground_truth"]).read_text(encoding="utf-8"))
            if len(rows) != n:
                raise AssertionError(f"{name}/{variant}: кількість GT != {n}")
            for i, row in enumerate(rows):
                if row["frame_id"] != i or not math.isclose(row["timestamp_s"],
                                                            (i+1)/fps, abs_tol=1e-8):
                    raise AssertionError(f"{name}/{variant} {i}: помилка порядку/часу")
                invariant_fields = ("frame_id", "timestamp_s", "x", "y", "theta", "v",
                                    "w", "lighting", "source_frame_sha256")
                if base_rows is not None and any(row[k] != base_rows[i][k]
                                                 for k in invariant_fields):
                    raise AssertionError(f"{name}/{variant} {i}: різні вхідні кадри або рух")
                kind = row["distortion_type"]
                if variant == "dynamic":
                    dynamic_types.append(kind)
                elif kind != {"baseline": "none", "affine": "affine",
                              "perspective": "perspective"}[variant]:
                    raise AssertionError(f"{name}/{variant} {i}: неправильний тип")
                H = np.array(row["distortion_matrix"], dtype=np.float64)
                inv = np.array(row["correction_matrix"], dtype=np.float64)
                if H.shape != (3, 3) or inv.shape != (3, 3) or not np.isfinite(H).all() or not np.isfinite(inv).all():
                    raise AssertionError(f"{name}/{variant} {i}: некоректні матриці")
                if not np.allclose(H @ inv, np.eye(3), atol=1e-8):
                    raise AssertionError(f"{name}/{variant} {i}: погана обернена матриця")
                if kind == "none" and not np.allclose(H, np.eye(3), atol=1e-10):
                    raise AssertionError(f"{name}/{variant} {i}: none без I")
                if kind == "affine" and not np.allclose(H[2], [0,0,1], atol=1e-10):
                    raise AssertionError(f"{name}/{variant} {i}: неафінна матриця")
                if kind == "perspective" and np.linalg.norm(H[2, :2]) < 1e-9:
                    raise AssertionError(f"{name}/{variant} {i}: матриця без перспективи")
            if base_rows is None:
                base_rows = rows
            cap = cv2.VideoCapture(str(path / entry["video"]))
            if not cap.isOpened():
                raise AssertionError(f"{name}/{variant}: неможливо відкрити відео")
            decoded = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape != (h, w, 3):
                        raise AssertionError(f"{name}/{variant}: роздільна здатність відео")
                    decoded += 1
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
            finally:
                cap.release()
            if decoded != n or not math.isclose(actual_fps, fps, rel_tol=.001, abs_tol=.01):
                raise AssertionError(f"{name}/{variant}: кадри={decoded}, fps={actual_fps}")
            checked_videos += 1
            checked_frames += decoded
        if dynamic_types:
            if set(dynamic_types) != {"none", "affine", "perspective"}:
                raise AssertionError(f"{name}/dynamic: бракує одного з типів")
            transitions = list(zip(dynamic_types, dynamic_types[1:]))
            pairs = (("none", "affine"), ("affine", "none"),
                     ("none", "perspective"), ("perspective", "none"),
                     ("affine", "perspective"), ("perspective", "affine"))
            if not all(pair in transitions for pair in pairs):
                raise AssertionError(f"{name}/dynamic: бракує двобічних переходів")
        print(f"Перевірено {name}: {len(scenario['variants'])} MP4; "
              f"{n} синхронних кадрів у кожному", flush=True)
    result = {"checked_videos": checked_videos, "checked_decoded_frames": checked_frames,
              "all_checks_passed": True}
    print("Геометричний набір перевірено:", result, flush=True)
    return result



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output_data_geometry")
    parser.add_argument("--mode", choices=("geometry", "legacy"), default="geometry",
                        help="geometry: 24 варіанти; legacy: старі файли S1-S6 і схема 3.0")
    parser.add_argument("--variants", default="baseline,affine,perspective,dynamic",
                        help="Варіанти для geometry, напр. baseline,dynamic")
    parser.add_argument("--affine-rotation", type=float, default=None)
    parser.add_argument("--affine-scale", type=float, default=None)
    parser.add_argument("--affine-tx", type=float, default=None)
    parser.add_argument("--affine-ty", type=float, default=None)
    parser.add_argument("--affine-shear", type=float, default=None)
    parser.add_argument("--perspective-strength", type=float, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=None,
                        help="Необов'язкове перевизначення кількості кадрів; має пріоритет над --duration.")
    parser.add_argument("--duration", type=float, default=6.0,
                        help="Тривалість у секундах (типово 6); frames=round(duration*fps).")
    parser.add_argument("--pixels-per-meter", type=float, default=100.0,
                        help="Масштаб: скільки пікселів світу відповідає одному метру.")
    parser.add_argument("--world-width", type=int, default=3000)
    parser.add_argument("--world-height", type=int, default=3000)
    parser.add_argument("--resolution", default=None,
                        help="Розмір вихідного кадру: 320x240, 640x480, 1280x960, 1280x720; огляд світу незмінний.")
    parser.add_argument("--scenario-profiles", default=None,
                        help="JSON з параметрами спотворень за S1-S6 (часткові перевизначення).")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--view-width", type=int, default=640,
                        help="Фіксована ширина огляду у пікселях світу (типово 640).")
    parser.add_argument("--view-height", type=int, default=480,
                        help="Фіксована висота огляду у пікселях світу (типово 480).")
    parser.add_argument("--world-seed", type=int, default=42)
    parser.add_argument("--noise-seed", type=int, default=1000)
    parser.add_argument("--landmarks", type=int, default=240)
    parser.add_argument("--marker-radius", type=int, default=42)
    parser.add_argument("--noise-sigma", type=float, default=6.0)
    parser.add_argument("--scenarios", default="S1,S2,S3,S4,S5,S6",
                        help="Наприклад S1,S3,S5; порядок не впливає на шум кожного сценарію.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Замінити лише файли раніше створеного набору у вихідній папці.")
    parser.add_argument("--no-verify", action="store_true",
                        help="Пропустити перевірку декодування відео після генерації.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        raise ValueError("--duration має бути додатною тривалістю.")
    width, height = args.camera_width, args.camera_height
    if args.resolution:
        try:
            width, height = (int(x) for x in args.resolution.lower().split("x"))
        except (ValueError, TypeError) as exc:
            raise ValueError("--resolution: очікується WIDTHxHEIGHT, наприклад 1280x720.") from exc
    frames = args.frames if args.frames is not None else round(args.duration * args.fps)
    if frames <= 0:
        raise ValueError("Некоректна кількість кадрів: перевірте --duration і --fps.")
    cfg = SimulatorConfig(
        world_size=(args.world_width, args.world_height),
        cam_resolution=(width, height),
        camera_view_size_px=(args.view_width, args.view_height),
        fps=args.fps,
        total_frames=frames,
        pixels_per_meter=args.pixels_per_meter,
        world_seed=args.world_seed,
        noise_seed=args.noise_seed,
        marker_count=args.landmarks,
        marker_radius_px=args.marker_radius,
        noise_sigma=args.noise_sigma,
    )
    scenarios = [x.strip().upper() for x in args.scenarios.split(",")]
    if args.mode == "legacy":
        generate_scenario_videos(
            args.output_dir, config=cfg, scenarios=scenarios,
            overwrite=args.overwrite, verify=not args.no_verify,
        )
    else:
        overrides = {}
        cli_to_field = {
            "affine_rotation": "affine_rotation_deg",
            "affine_scale": "affine_scale",
            "affine_tx": "affine_translate_x_px",
            "affine_ty": "affine_translate_y_px",
            "affine_shear": "affine_shear_x",
            "perspective_strength": "perspective_corner_shift_fraction",
        }
        for arg_name, field_name in cli_to_field.items():
            value = getattr(args, arg_name)
            if value is not None:
                overrides[field_name] = value
                # Якщо задано px, вимикаємо відносний зсув тільки цієї осі.
                if arg_name in ("affine_tx", "affine_ty"):
                    overrides["affine_translate_x_fraction" if arg_name == "affine_tx"
                              else "affine_translate_y_fraction"] = None
        profiles = {}
        if args.scenario_profiles:
            profiles = json.loads(Path(args.scenario_profiles).read_text(encoding="utf-8"))
            if not isinstance(profiles, dict) or any(not isinstance(v, dict)
                                                     for v in profiles.values()):
                raise ValueError("Файл профілів має містити JSON {\"S1\": {...}, ...}.")
        generate_geometry_dataset(
            args.output_dir, config=cfg, scenarios=scenarios,
            variants=[x.strip().lower() for x in args.variants.split(",")],
            scenario_profile_overrides=profiles,
            global_profile_overrides=overrides,
            overwrite=args.overwrite, verify=not args.no_verify,
        )
    print("Набір даних створено:", Path(args.output_dir).resolve())


if __name__ == "__main__":
    main()

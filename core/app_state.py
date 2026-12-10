from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class TransformParams:
    mode: str = "linear"
    a: float = 0.0
    b: float = 255.0
    c: float = 0.0
    d: float = 255.0
    gamma: float = 1.0


@dataclass
class SpatialParams:
    filter_type: str = "mean"
    kernel_size: int = 3
    median_ratio: float = 50.0
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    usm_amount: float = 1.5
    gaussian_mean: float = 0.0
    gaussian_std: float = 20.0
    salt_pepper_amount: float = 5.0
    seed: int = 0
    speckle_mean: float = 0.0
    speckle_std: float = 0.1
    uniform_low: float = -20.0
    uniform_high: float = 20.0
    periodic_angle: float = 0.0
    periodic_freq: float = 0.05
    periodic_amplitude: float = 20.0
    periodic_phase: float = 0.0


@dataclass
class MorphologyParams:
    operation: str = "erode"
    shape: str = "rectangle"
    width: int = 3
    height: int = 3


@dataclass
class FrequencyParams:
    filter_type: str = "ideal"
    cutoff: float = 30.0
    pass_type: str = "lowpass"
    order: int = 2
    mode: str = "lowpass"
    band_width: float = 20.0
    notch_radius: float = 8.0
    notch_points: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class GeometryParams:
    transform_type: str = "rotate_cw_90"
    width: int = 640
    height: int = 480
    keep_aspect: bool = False
    interpolation: str = "linear"
    x: int = 0
    y: int = 0
    crop_width: int = 100
    crop_height: int = 100
    angle: float = 0.0
    center_x: float = 0.0
    center_y: float = 0.0
    scale: float = 1.0
    border_mode: str = "constant"
    border_value: int = 0
    rotation_interpolation: str = "linear"
    src_points: tuple[tuple[float, float], ...] = ()
    dst_points: tuple[tuple[float, float], ...] = ()
    output_width: int = 0
    output_height: int = 0


@dataclass
class RestorationParams:
    mode: str = "degradation"
    psf_type: str = "motion"
    size: int = 21
    motion_length: float = 13.0
    motion_angle: float = 45.0
    defocus_radius: float = 5.0
    gaussian_sigma: float = 3.0
    turbulence_strength: float = 0.0025
    diffraction_wavelength: float = 550.0
    diffraction_aperture: float = 2.0
    blind_iterations: int = 50
    blind_update_interval: int = 2
    blind_epsilon: float = 1e-6
    blind_tv_weight: float = 0.02
    blind_l0_weight: float = 0.02
    blind_psf_support: int = 0
    blind_multiscale_levels: int = 3
    blind_initialization: str = "selected_psf"
    blind_sparsity_weight: float = 0.02
    wiener_noise_mode: str = "noise_ratio"
    wiener_noise_ratio: float = 0.01
    wiener_noise_std: float = 5.0


@dataclass
class BinarizationParams:
    method: str = "manual"
    threshold: float = 128.0
    block_size: int = 11
    c: float = 2.0


@dataclass
class EdgeParams:
    method: str = "sobel"
    direction: str = "magnitude"
    low_threshold: float = 50.0
    high_threshold: float = 150.0


@dataclass
class HoughParams:
    mode: str = "lines"
    method: str = "HOUGH_STANDARD"
    rho: float = 1.0
    theta: float = 1.0
    threshold: int = 100
    min_line_length: float = 50.0
    max_line_gap: float = 10.0
    dp: float = 1.0
    min_dist: float = 20.0
    param1: float = 100.0
    param2: float = 30.0
    min_radius: int = 0
    max_radius: int = 0
    color: tuple[int, int, int] = (0, 0, 255)
    thickness: int = 2


@dataclass
class AppState:
    source: Optional[np.ndarray] = None
    gray_source: Optional[np.ndarray] = None
    result: Optional[np.ndarray] = None
    source_path: str = ""
    params: TransformParams = field(default_factory=TransformParams)
    spatial_params: SpatialParams = field(default_factory=SpatialParams)
    morphology_params: MorphologyParams = field(default_factory=MorphologyParams)
    frequency_params: FrequencyParams = field(default_factory=FrequencyParams)
    geometry_params: GeometryParams = field(default_factory=GeometryParams)
    restoration_params: RestorationParams = field(default_factory=RestorationParams)
    binarization_params: BinarizationParams = field(default_factory=BinarizationParams)
    edge_params: EdgeParams = field(default_factory=EdgeParams)
    hough_params: HoughParams = field(default_factory=HoughParams)
    operation_log: list[dict] = field(default_factory=list)
    frequency_data: Optional[np.ndarray] = None
    fft_spectrum_uint8: Optional[np.ndarray] = None
    phase_spectrum_uint8: Optional[np.ndarray] = None
    result_frequency_data: Optional[np.ndarray] = None
    result_fft_spectrum_uint8: Optional[np.ndarray] = None
    result_phase_spectrum_uint8: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.source = None
        self.gray_source = None
        self.result = None
        self.source_path = ""
        self.params = TransformParams()
        self.spatial_params = SpatialParams()
        self.morphology_params = MorphologyParams()
        self.frequency_params = FrequencyParams()
        self.geometry_params = GeometryParams()
        self.restoration_params = RestorationParams()
        self.binarization_params = BinarizationParams()
        self.edge_params = EdgeParams()
        self.hough_params = HoughParams()
        self.operation_log.clear()
        self.clear_frequency_data()

    def clear_frequency_data(self) -> None:
        self.frequency_data = None
        self.fft_spectrum_uint8 = None
        self.phase_spectrum_uint8 = None
        self.result_frequency_data = None
        self.result_fft_spectrum_uint8 = None
        self.result_phase_spectrum_uint8 = None

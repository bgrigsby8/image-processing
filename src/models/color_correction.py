"""
color_correction.py
--------------------
A Viam camera component that color-corrects images from a source camera using
a 3x3 Color Correction Matrix (CCM) fitted from a Calibrite / X-Rite
ColorChecker Classic.

Two ways to get corrected images out of this component:

1. Streaming path - ``get_images`` proxies the source camera, applies the CCM
   to every JPEG/PNG frame, and returns the corrected images (names preserved).
   This is what the control tab, data manager, and vision services use.

2. DoCommand path - the studio RAW workflow, for cameras (the PTP model, or
   the Canon CCAPI module) whose full-resolution stills are exposed through
   DoCommand rather than the streaming ``Images`` method:

       {"capture": {"white_balance": "camera",
                    "output_formats": ["tiff16", "jpeg"]}}
           -> trigger a still on the source camera; if it's a RAW (CR3/NEF/...)
              downloaded to disk, demosaic it to 16-bit *linear*, apply white
              balance + the CCM, and write rendered exports next to it - leaving
              the RAW untouched as the master. Returns the export paths, a JSON
              sidecar path recording the development, and a small base64 JPEG
              preview (the full image stays on disk).

   The source still arrives either inline as ``image_base64`` (small JPEGs from
   CCAPI) or as a downloaded file path in ``saved_to`` - the RAW handoff from
   the PTP model (``download_dir``) or sony-remote (``capture_dir``). Wire that
   component as this model's ``camera`` dependency, on the same machine, so its
   captures land on disk where this model can read them. Every path the source
   hands back is used as returned - absolute, wherever the source keeps its
   stills - and is never re-derived from this model's ``output_dir``, which
   should be a directory of its own (a startup warning fires when it is the
   source's capture directory: exports mixed in with the stills are what a
   directory-diffing capture can hand back in place of the RAW). When the
   source reports its ``file_format`` (sony-remote's ``settings``), a returned
   still whose extension contradicts a RAW format is refused rather than
   developed, and the error is the capture's response so the caller retakes.

       {"capture": {"defer": true}}
       {"capture_result": {"id": "<capture_id>", "wait_sec": 60}}
           -> pipelined capture for rigs that move between shots: ``capture``
              with ``defer`` returns {"capture_id", "status", "camera_path"}
              as soon as the shutter has fired (exposure done - the rig is
              free to move), while the USB download, half-size demosaic, CCM,
              and preview encode continue in the background.
              ``capture_result`` then returns {"source_path", "image_base64",
              ...} (or {"status": "pending"} if not done within ``wait_sec``).
              The result also carries ``sensor_mean_luminance`` and
              ``sensor_highlight_fraction`` - the frame's light level in
              linear sensor units with the exposure trim divided back out
              (see image_io.sensor_light_stats), so a rig can detect a flash
              misfire without knowing how the frame was developed.
              Deferred captures never write exports or a sidecar - run
              ``develop`` on the returned ``source_path`` when the files are
              actually needed. Requires the ptp model (its ``trigger``
              command) as the source camera.

   This is a non-destructive, Capture One-style pipeline: 16-bit linear math,
   no auto-brightness, the original RAW preserved, adjustments recorded in a
   sidecar. See image_io.py for the decode/export details and color-space
   notes, and calibration.py for the ColorChecker detection / CCM math.

   Relevant config attributes: ``output_dir`` (default: next to the source),
   ``output_formats`` (default ["tiff16", "jpeg", "png16", "png8"]),
   ``jpeg_quality`` (95), ``white_balance`` ("camera"), ``exposure_stops`` (0.0 -
   paste the value `calibrate_color` reports to render at the calibrated
   brightness), ``tone`` ("none" - delivery look: "none" is colour-accurate /
   colorimetric, "c1" matches Capture One's brightness, "medium"/"bright" are
   lighter hand-tuned lifts; all applied to luminance only so hue is preserved),
   ``sharpen`` ("none" - capture sharpening: "light"/"medium"/"strong",
   since RAW is soft before sharpening), ``demosaic`` ("DHT" - RAW demosaic
   algorithm, sharper than libraw's stock AHD), ``write_sidecar`` (true),
   ``delete_after_upload`` (false), and ``upload_calibration_shots`` (true:
   ``calibrate_color`` with ``use_capture`` uploads its chart frame to Viam,
   tagged ``calibration``).

   ``capture``, ``develop``, and ``preview`` also take a per-call ``ccm``
   option — a 3x3 nested list applied instead of the configured matrix for
   this call only. The config ``ccm`` stays the default when the option is
   absent.

   Lens distortion + lateral chromatic aberration (see distortion.py): with a
   ``distortion_calibration`` JSON configured (produced by
   ``scripts/calibrate_distortion.py`` from checkerboard ARWs), every
   full-size develop is undistorted right after the demosaic, in the sensor
   frame, before the EXIF rotation, WB, CCM, and export - so the webapp crops
   an already-corrected frame. Related attributes: ``undistort`` (true),
   ``correct_lateral_ca`` (true), ``undistort_interpolation`` ("cubic" |
   "lanczos4" | "linear"), ``strict_calibration_match`` (false: a lens / zoom
   / focus mismatch warns instead of failing), ``cache_undistort_maps``
   (true: ~1.4 GB of remap tables held for the process lifetime at 61 MP).
   ``capture`` / ``develop`` results carry ``undistorted``,
   ``lateral_ca_corrected``, ``calibration`` {path, created_at,
   rms_reprojection_px, sha256} and ``calibration_warnings`` as the audit
   trail. Half-size decodes (deferred-capture previews, ``preview``) and the
   streaming ``get_images`` path are never undistorted. Without the
   attribute the pipeline is byte-identical to a build without this feature.

       {"develop": {"path": "/photos/IMG_0042.CR3"}}
       {"develop": {"paths": ["/photos/a.CR3", "/photos/b.CR3"]}}
           -> develop existing RAW/image file(s) already on disk through the
              same pipeline, with no camera trigger. Takes the same
              white_balance / exposure_stops / output_formats / output_dir
              options as ``capture``. A single ``path`` returns that file's
              result; ``paths`` returns {"developed": [...], "count": N}.

       {"develop": {"path": "/photos/IMG_0042.CR3",
                    "crop": {"x": 0.1, "y": 0.0, "w": 0.6, "h": 1.0},
                    "output_stem": "IMG_0042_crop-2"}}
           -> the cropping path. ``crop`` is normalized to the decoded frame
              (0-1, top-left origin) so a rect an operator drew on the small
              preview applies unchanged to the full-res decode; it's applied
              before the colour math, so it also makes the develop cheaper. The
              RAW master is never touched. ``output_stem`` renames the exports
              and sidecar, which is what lets one RAW be developed twice - an
              uncropped master plus one or more cropped variants - without the
              second pass overwriting the first's files.

       {"preview": {"path": "/photos/IMG_0042.CR3",
                    "crop": {"x": 0.4, "y": 0.4, "w": 0.2, "h": 0.2},
                    "max_dim": 1600}}
           -> a display-only JPEG (base64) of a file on disk, optionally cropped.
              Writes nothing, so it is safe to call repeatedly while an operator
              adjusts a crop. Cropping an already-downsized preview in the browser
              leaves only (preview size x crop fraction) pixels, which looks soft
              for a tight crop; this crops a *fresh* decode instead, so the result
              fills ``max_dim`` however small the region is. Decodes at half
              resolution when that still clears ``max_dim``, full when it doesn't.

       {"delete": {"paths": ["/photos/a.CR3", "/photos/a.jpg"]}}
           -> remove files from this machine's disk: skipped captures the
              operator discarded, or sets already safe in the cloud. Guarded -
              only files inside the configured ``output_dir`` can be deleted.
              For kept shots, prefer ``delete_after_upload`` (config attribute
              or per-``upload`` option), which removes each file only after
              its upload succeeds.

Focus (see sharpness.py and focus_sweep.py):

       {"measure_sharpness": {"path": "/photos/board.ARW", "pattern": "11x8"}}
           -> ISO 12233 slanted-edge MTF50 of a checkerboard (or, with
              ``"pattern": "colorchecker"``, a ColorChecker Classic) frame on
              disk: median over every square edge, in cycles/pixel and LW/PH.
              ``calibrate_color`` reports the same on its chart frame.
       {"focus_sweep": {"pattern": "11x8", "start": 45000, "stop": 65535,
                        "compare": [59142]}}
           -> start a focus sweep on the source camera in the background:
              coarse and fine passes of set_focus_position + capture + MTF50,
              repeat visits to the best position from each side, then the
              ``compare`` positions; focus is restored at the end. Returns
              {"id", "status": "running", "plan", "manifest_path"} at once.
       {"focus_sweep_status": {"wait_sec": 30}}
           -> progress rows, and once done the ``peak`` (best_position,
              usable_range), ``repeat`` scatter and a text ``report``.
       {"focus_sweep_cancel": {}}
           -> stop it (focus is still restored).
       Every ``capture`` / ``capture_result`` also carries a ``focus_check``:
              the lens focus byte the camera wrote into the RAW
              (raw_focus.py) against what the last forwarded
              ``set_focus_position`` should give - ``ok``, ``missed`` (logged
              as a warning) or ``unchecked``. Configured by
              ``raw_focus_table`` / ``raw_focus_tolerance``.
              While a sweep runs, this component refuses ``capture``,
              ``calibrate_color`` and forwarded camera commands other than
              ``get_*``, so nothing else moves the lens or fires the shutter
              through it.

Calibration:

       {"calibrate_color": {}}
           -> grab a live-view frame, auto-detect the ColorChecker (cv2.mcc),
              fit a CCM, and return it. No white balance (no RAW from live view).
       {"calibrate_color": {"use_capture": true}}
           -> trigger a full-resolution RAW still, auto-detect the chart,
              measure white balance from the raw CFA under the neutral patches
              ([r,g,b,g2] for rawpy's user_wb), and fit the CCM under that same
              white balance. Returns both.
       {"calibrate_color": {"path": "/photos/chart.CR3"}}
           -> same, from a RAW already on disk (no camera trigger).

The chart is detected automatically anywhere in frame (cv2.mcc, from
opencv-contrib) - no clicking patch centres. Pass ``patch_centers`` (24 [x,y])
to override detection, or ``compute_wb: false`` to skip white balance.
`calibrate_color` returns the fitted 3x3 ``ccm`` and the 4-value
``white_balance``; copy them into the component's ``ccm`` / ``white_balance``
config attributes to make the calibration persist across restarts.
"""

import asyncio
import base64
import json
import os
import time
from datetime import datetime, timezone
from io import BytesIO
from typing import (
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
from PIL import Image
from typing_extensions import Self

from grpclib.const import Status as GRPCStatus
from grpclib.exceptions import GRPCError, StreamTerminatedError
from viam.app.data_client import DataClient
from viam.components.camera import Camera
from viam.media.utils.pil import pil_to_viam_image, viam_to_pil_image
from viam.rpc.dial import Credentials, DialOptions, _dial_app
from viam.media.video import CameraMimeType, NamedImage, ViamImage
from viam.proto.app.datasync import (
    DataType,
    FileData,
    FileUploadRequest,
    FileUploadResponse,
    UploadMetadata,
)
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, ResourceName, ResponseMetadata
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes, struct_to_dict

from models import dependency_retry
from models.calibration import (
    CCM_FIT_WEIGHTS,
    REFERENCE_SRGB,
    ColorCorrector,
    PatchSampler,
    _fit_ccm,
    _neutral_brightness_report,
    delta_e76,
    detect_colorchecker,
)
from models.distortion import (
    INTERPOLATIONS as UNDISTORT_INTERPOLATIONS,
    CalibrationError,
    CalibrationMismatch,
    DistortionCalibration,
    Undistorter,
    file_sha256,
)
from models.focus_sweep import (
    MANIFEST as FOCUS_SWEEP_MANIFEST,
    Sweeper,
    coarse_positions,
    coerce_pattern,
    frame_rows,
    options_from_command,
    peak_of,
)
from models.focus_sweep import _jsonable as _focus_jsonable
from models.raw_focus import (
    DEFAULT_RAW_FOCUS_TOLERANCE,
    FocusTable,
    check_focus,
    read_raw_focus,
)
from models.sharpness import COLORCHECKER, analyze_raw, measure_linear
from models.image_io import (
    DEFAULT_DEMOSAIC,
    DEMOSAIC_ALGORITHMS,
    EXPORT_FORMATS,
    RAW_EXTS,
    SHARPEN_OPTIONS,
    TONE_OPTIONS,
    compute_raw_wb_multipliers,
    crop_linear,
    export_renditions,
    image_dimensions,
    is_raw,
    linear_to_jpeg_base64,
    linear_to_srgb,
    load_linear_rgb,
    render_raw_for_detection,
    sensor_light_stats,
    srgb_to_linear,
)
# Default delivery set when `output_formats` isn't configured. Override in
# config to trim it (e.g. just ["tiff16", "jpeg"] for a master + proof).
DEFAULT_OUTPUT_FORMATS = ["tiff16", "jpeg", "png16", "png8"]

# app.viam.com rejects gRPC messages over 32 MiB, and the SDK's `file_upload`
# ships the whole file as a single message - too small for a CR3 (~53 MB) or a
# 16-bit TIFF (~250 MB). The FileUpload RPC is client-streaming, so we send
# the file ourselves in chunks safely under that cap.
UPLOAD_CHUNK_BYTES = 1024 * 1024

# Waits (seconds) between tries of one file's upload when it fails with an
# error that may go away on its own (CONSULT-2300: app.viam.com's proxy
# occasionally answers one stream with a 503 / "reset before headers", which
# gRPC reports as UNAVAILABLE, while the next request on the same channel is
# fine). len + 1 tries in total; the DataClient is redialed before the last.
UPLOAD_RETRY_BACKOFF_S = (2.0, 5.0)

def _is_transient_upload_error(exc: BaseException) -> bool:
    """True for upload errors worth retrying: the cloud (or its proxy) said
    UNAVAILABLE, or the stream / connection was reset mid-request. Timeouts,
    missing files and every other gRPC status (INVALID_ARGUMENT, ...) are not:
    retrying them would only repeat the same failure or stall the submit."""
    if isinstance(exc, GRPCError):
        return exc.status == GRPCStatus.UNAVAILABLE
    return isinstance(exc, (StreamTerminatedError, ConnectionResetError))


# ---------------------------------------------------------------------------
# Image <-> base64 / PIL helpers (used on the DoCommand boundary)
# ---------------------------------------------------------------------------

def _base64_to_rgb(image_base64: str) -> np.ndarray:
    """Decode a base64-encoded image (JPEG/PNG) into an (H, W, 3) uint8 RGB array."""
    raw = base64.b64decode(image_base64)
    pil = Image.open(BytesIO(raw)).convert("RGB")
    return np.array(pil)


class SourceFormatMismatch(ValueError):
    """The source camera handed back a file whose extension contradicts its own
    ``file_format`` setting - a developed ``DSC00432.jpg`` from a body set to
    shoot RAW. Decoding it would push an 8-bit JPEG through the 16-bit pipeline
    and deliver it as if it were the RAW, so the capture is refused instead and
    the caller (the webapp) retakes the shot."""


def _file_format_of(meta: Any) -> Optional[str]:
    """``settings.file_format`` from a source response that carries one
    (sony-remote's ``capture`` does), lowercased; None when absent."""
    if isinstance(meta, Mapping):
        settings = meta.get("settings")
        if isinstance(settings, Mapping) and settings.get("file_format"):
            return str(settings["file_format"]).lower()
    return None


def _format_expects_raw(file_format: Optional[str]) -> bool:
    """True for the RAW-producing formats (``raw``, ``raw+jpeg``, ``raw+heif``):
    the primary file such a capture returns must be the RAW."""
    return bool(file_format) and "raw" in str(file_format)


# How sources say "I don't have that DoCommand": ptp and sony-remote raise
# "no recognized command" / "unknown command"; a camera with no do_command at
# all comes back as gRPC UNIMPLEMENTED or NotImplementedError.
_UNKNOWN_COMMAND_MARKERS = (
    "no recognized command",
    "unknown command",
    "unimplemented",
    "not implemented",
)


def _is_unknown_command_error(exc: BaseException) -> bool:
    """True when ``exc`` means the source lacks the command, as opposed to the
    command existing and failing."""
    if isinstance(exc, NotImplementedError):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in _UNKNOWN_COMMAND_MARKERS)


class ColorCorrection(Camera, EasyResource):
    # To enable debug-level logging, either run viam-server with the --debug option,
    # or configure your resource/machine to display debug logs.
    MODEL: ClassVar[Model] = Model(
        ModelFamily("brad-grigsby", "image-processing"), "color-correction"
    )

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        """Create a new instance of this Camera component.

        ``EasyResource.new`` only constructs the instance - it does *not* call
        ``reconfigure``, and viam-server only calls ``reconfigure`` on later
        config changes, not on the initial add. So we must configure here, or
        ``self.camera``/``self.corrector`` won't exist when the first request
        arrives.
        """
        instance = cls(config.name)
        instance.reconfigure(config, dependencies)
        return instance

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        """Validate config and declare the source camera as a required dependency."""
        attrs = struct_to_dict(config.attributes)

        camera = attrs.get("camera")
        if not camera:
            raise ValueError("Missing required attribute `camera` in config")

        ccm = attrs.get("ccm")
        if ccm is not None and np.array(ccm, dtype=np.float32).shape != (3, 3):
            raise ValueError("`ccm` must be a 3x3 matrix")

        formats = attrs.get("output_formats")
        if formats is not None:
            unknown = [f for f in formats if f not in EXPORT_FORMATS]
            if unknown:
                raise ValueError(
                    f"unknown `output_formats` {unknown}; valid: "
                    f"{sorted(EXPORT_FORMATS)}"
                )

        output_dir = attrs.get("output_dir")
        if output_dir is not None and not isinstance(output_dir, str):
            raise ValueError("`output_dir` must be a string path")

        exposure_stops = attrs.get("exposure_stops")
        if exposure_stops is not None and not isinstance(exposure_stops, (int, float)):
            raise ValueError("`exposure_stops` must be a number (stops of exposure)")

        tone = attrs.get("tone")
        if tone is not None and tone not in TONE_OPTIONS:
            raise ValueError(f"`tone` must be one of {list(TONE_OPTIONS)}")

        sharpen = attrs.get("sharpen")
        if sharpen is not None and sharpen not in SHARPEN_OPTIONS:
            raise ValueError(f"`sharpen` must be one of {list(SHARPEN_OPTIONS)}")

        demosaic = attrs.get("demosaic")
        if demosaic is not None and demosaic not in DEMOSAIC_ALGORITHMS:
            raise ValueError(f"`demosaic` must be one of {list(DEMOSAIC_ALGORITHMS)}")

        calibration = attrs.get("distortion_calibration")
        if calibration is not None:
            if not isinstance(calibration, str) or not calibration:
                raise ValueError(
                    "`distortion_calibration` must be the path of a calibration JSON"
                )
            if not os.path.isfile(calibration):
                # Configured but absent is an error, never a silent skip: the
                # operator asked for corrected frames and would get raw ones.
                raise ValueError(
                    f"`distortion_calibration` file not found: {calibration}"
                )
        interpolation = attrs.get("undistort_interpolation")
        if interpolation is not None and interpolation not in UNDISTORT_INTERPOLATIONS:
            raise ValueError(
                f"`undistort_interpolation` must be one of "
                f"{sorted(UNDISTORT_INTERPOLATIONS)}"
            )
        for flag in (
            "undistort", "correct_lateral_ca", "strict_calibration_match",
            "cache_undistort_maps",
        ):
            if flag in attrs and not isinstance(attrs[flag], bool):
                raise ValueError(f"`{flag}` must be true or false")

        FocusTable.from_config(attrs.get("raw_focus_table"))
        tolerance = attrs.get("raw_focus_tolerance")
        if tolerance is not None and (
            not isinstance(tolerance, (int, float)) or tolerance < 0
        ):
            raise ValueError("`raw_focus_tolerance` must be a non-negative number of steps")

        return [str(camera)], []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ):
        """Wire up the source camera and load the CCM from the `ccm` attribute."""
        attrs = struct_to_dict(config.attributes)

        camera = attrs.get("camera")
        source = dependencies.get(Camera.get_resource_name(str(camera)))
        if source is None:
            raise ValueError(f"Could not resolve source camera dependency `{camera}`")
        self.camera: Camera = source

        # The CCM lives inline in the `ccm` config attribute. Run the
        # `calibrate_color` DoCommand to compute one, then copy the returned
        # matrix into this attribute to make the correction persist.
        ccm = attrs.get("ccm")
        if ccm is not None:
            self.corrector = ColorCorrector(np.array(ccm, dtype=np.float32))
        else:
            self.corrector = ColorCorrector.identity()
            self.logger.info("No `ccm` configured; passing images through uncorrected")

        # Studio export settings (used by the `capture` DoCommand RAW pipeline).
        # output_dir defaults to wherever the source file was downloaded.
        self._output_dir: Optional[str] = attrs.get("output_dir") or None
        self._output_formats: List[str] = list(
            attrs.get("output_formats") or DEFAULT_OUTPUT_FORMATS
        )
        self._jpeg_quality: int = int(attrs.get("jpeg_quality", 95))
        self._white_balance = attrs.get("white_balance", "camera")
        # Default exposure compensation (stops) applied at the raw stage, the
        # digital counterpart to flash power. `calibrate_color` reports the
        # offset the chart implied vs. the reference; paste it here (alongside
        # `ccm` / `white_balance`) to render every capture at the calibrated
        # brightness when the flash can't reach the reference optically. Per-call
        # `exposure_stops` on capture/develop still overrides this.
        self._exposure_stops: float = float(attrs.get("exposure_stops", 0.0))
        # Optional delivery "look" layered on the colour-accurate render: "none"
        # (default) is pure colorimetric output; "c1" matches Capture One's
        # brightness, "medium"/"bright" are lighter hand-tuned lifts. The curve
        # is applied to luminance only, so hue/saturation are untouched - only
        # lightness/contrast changes. Applied to every export and the preview.
        self._tone: str = attrs.get("tone") or "none"
        # Capture sharpening ("none"/"light"/"medium"/"strong"): RAW is soft
        # before sharpening, so an unsharpened export looks blurry next to a
        # Capture One / Lightroom render. Default "none" (opt-in). And the
        # demosaic algorithm used to decode RAW (DHT default - sharper than
        # libraw's stock AHD). Both feed every export and the preview.
        self._sharpen: str = attrs.get("sharpen") or "none"
        self._demosaic: str = attrs.get("demosaic") or DEFAULT_DEMOSAIC
        self._write_sidecar: bool = bool(attrs.get("write_sidecar", True))

        # Lens distortion / lateral CA correction, applied in `develop` and
        # `capture` when a calibration file is configured (distortion.py).
        self._configure_undistorter(attrs)

        # Local-disk hygiene, mirroring ptp's `delete_after_download`: once a
        # file is confirmed in the cloud, the local copy is redundant. Files
        # that fail to upload are kept for retry.
        self._delete_after_upload: bool = bool(attrs.get("delete_after_upload", False))

        # The chart frame `calibrate_color` shoots with `use_capture` is the
        # only record of what a calibration measured; without this it sat in
        # the source camera's capture directory until retention deleted it.
        self._upload_calibration_shots: bool = bool(
            attrs.get("upload_calibration_shots", True)
        )

        # The `upload` DoCommand authenticates to the cloud with the API key
        # Viam injects into every module process (VIAM_API_KEY / VIAM_API_KEY_ID),
        # so no credentials are configured here. part_id falls back to the
        # machine's env var. The data client is created lazily and reused.
        self._part_id: Optional[str] = (
            attrs.get("part_id") or os.environ.get("VIAM_MACHINE_PART_ID") or None
        )
        # Dropping the old client without closing its channel leaks the gRPC
        # connection: grpclib complains "Unclosed connection" on stderr when
        # the channel is garbage-collected, which viam-server surfaces as an
        # error log.
        self._close_data_client()
        self._data_client: Optional[DataClient] = None

        # Bound the cloud round-trips so a stuck auth dial or a stalled file
        # transfer surfaces as a clear error / per-file failure (the file is
        # kept for retry) instead of hanging the submit forever. Timeouts are
        # per-file, not per-batch, so a large shoot never trips a single global
        # deadline. The dial only happens on the first upload, which is the
        # usual place a submit silently wedges when the machine can't reach the
        # cloud.
        self._upload_dial_timeout_s: float = float(
            attrs.get("upload_dial_timeout_s", 30.0)
        )
        self._upload_file_timeout_s: float = float(
            attrs.get("upload_file_timeout_s", 180.0)
        )

        # In-flight deferred captures (`capture` with `defer: true`), keyed by
        # the capture_id handed back to the caller. Preserved across
        # reconfigure so a mid-sequence config change doesn't orphan results.
        self._pending_captures: Dict[str, "asyncio.Task"] = getattr(
            self, "_pending_captures", {}
        )
        self._capture_seq: int = getattr(self, "_capture_seq", 0)
        # Background uploads of calibration shots: held so the tasks aren't
        # garbage-collected mid-flight, and preserved across reconfigure.
        self._calibration_uploads: "set[asyncio.Task]" = getattr(
            self, "_calibration_uploads", set()
        )

        # The running (or last) `focus_sweep` job: {id, task, sweeper,
        # started_at}. Preserved across reconfigure like pending captures -
        # a sweep outlives a config change, and its result stays collectable.
        self._focus_sweep: Optional[Dict[str, Any]] = getattr(self, "_focus_sweep", None)

        # The per-shot focus check (raw_focus.py): each RAW's own focus byte
        # against what the last `set_focus_position` forwarded to the source
        # should give. The request outlives a reconfigure - the lens hasn't
        # moved because the config did.
        self._raw_focus_table = FocusTable.from_config(attrs.get("raw_focus_table"))
        self._raw_focus_tolerance: float = float(
            attrs.get("raw_focus_tolerance", DEFAULT_RAW_FOCUS_TOLERANCE)
        )
        self._requested_focus: Optional[int] = getattr(self, "_requested_focus", None)

        # What the wrapped camera says about itself (sony-remote's get_status:
        # model, capture_dir, lens; the ptp model has no such command). Probed
        # in the background at startup so the output_dir / capture_dir clash
        # is flagged before the first shot, and refreshed on every lens check.
        self._source_status: Dict[str, Any] = getattr(self, "_source_status", {})
        self._output_dir_collision_warned: bool = False

        if self._output_dir:
            os.makedirs(self._output_dir, exist_ok=True)
        self._schedule_source_probe()

    def _correct_viam_image(self, image: ViamImage) -> ViamImage:
        """Apply the CCM to a single ViamImage, preserving its mime type.

        Approximation, by design: a CCM calibrated from RAW is strictly valid
        on linear sensor data, but these streamed frames are camera JPEGs that
        already carry in-camera WB and a picture-style tone curve which
        ``srgb_to_linear`` doesn't undo. Good enough for monitoring; the
        colour-accurate path is the RAW capture/develop pipeline.
        """
        pil_image = viam_to_pil_image(image).convert("RGB")
        corrected = self.corrector.apply_to_rgb(np.array(pil_image))
        mime = image.mime_type if image.mime_type == CameraMimeType.PNG else CameraMimeType.JPEG
        return pil_to_viam_image(Image.fromarray(corrected), mime)

    async def get_images(
        self,
        *,
        filter_source_names: Optional[Sequence[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Tuple[Sequence[NamedImage], ResponseMetadata]:
        # kwargs is server-side call context (grpc metadata) that the source
        # camera's client can't accept - forwarding it made every GetImages
        # fail with "'MultiDict' object has no attribute 'proto'". Same rule
        # as do_command's passthrough.
        images, metadata = await self._source_call(
            "get_images",
            lambda: self.camera.get_images(
                filter_source_names=filter_source_names,
                extra=extra,
                timeout=timeout,
            ),
        )

        corrected: List[NamedImage] = []
        for image in images:
            if image.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG):
                viam_img = self._correct_viam_image(image)
                corrected.append(NamedImage(image.name, viam_img.data, viam_img.mime_type))
            else:
                # Pass non-image payloads (e.g. depth) through untouched.
                self.logger.debug(
                    f"Passing through image '{image.name}' with uncorrectable "
                    f"mime type {image.mime_type}"
                )
                corrected.append(image)

        return corrected, metadata

    async def get_point_cloud(
        self,
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Tuple[bytes, str]:
        # Color correction doesn't apply to point clouds; proxy the source.
        return await self._source_call(
            "get_point_cloud",
            lambda: self.camera.get_point_cloud(extra=extra, timeout=timeout),
        )

    async def get_properties(
        self, *, timeout: Optional[float] = None, **kwargs
    ) -> Camera.Properties:
        # Report the source camera's properties; we don't change resolution,
        # mime types, or intrinsics.
        return await self._source_call(
            "get_properties", lambda: self.camera.get_properties(timeout=timeout)
        )

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        resp: Dict[str, ValueTypes] = {}
        self._refuse_during_focus_sweep(command)

        if "calibrate_color" in command:
            resp["calibrate_color"] = await self._calibrate_color(
                command.get("calibrate_color") or {}, timeout
            )

        if "capture" in command:
            resp["capture"] = await self._capture_corrected(
                command.get("capture") or {}, timeout
            )

        if "capture_result" in command:
            resp["capture_result"] = await self._capture_result(
                command.get("capture_result") or {}
            )

        if "develop" in command:
            resp["develop"] = await self._develop(command.get("develop") or {})

        if "preview" in command:
            resp["preview"] = await self._preview(command.get("preview") or {})

        if "upload" in command:
            resp["upload"] = await self._upload(command.get("upload") or {})

        if "delete" in command:
            resp["delete"] = self._delete_local(command.get("delete") or {})

        if "measure_sharpness" in command:
            resp["measure_sharpness"] = await self._measure_sharpness(
                command.get("measure_sharpness") or {}
            )

        if "focus_sweep" in command:
            resp["focus_sweep"] = self._start_focus_sweep(command.get("focus_sweep") or {})

        if "focus_sweep_status" in command:
            resp["focus_sweep_status"] = await self._focus_sweep_status(
                command.get("focus_sweep_status") or {}
            )

        if "focus_sweep_cancel" in command:
            resp["focus_sweep_cancel"] = await self._focus_sweep_cancel(
                command.get("focus_sweep_cancel") or {}
            )

        if not resp:
            # Not one of ours: forward verbatim to the source camera so
            # clients can reach its commands (focus, status, settings)
            # through this wrapper. The source rejects unknown commands
            # itself. Commands both models define (capture, delete) never
            # get here - the branches above claim them first. Only the
            # command and timeout are forwarded: kwargs holds server-side
            # call context (grpc metadata) that a client call can't accept.
            # Focus moves are noted on the way through for the focus check.
            # Short, repeatable commands (set_zoom, get_status, ...) get one
            # retry on a parent-connection error; the rest go exactly once.
            try:
                return await self._source_call(
                    "do_command " + ",".join(sorted(dependency_retry.command_names(command))),
                    lambda: self.camera.do_command(command, timeout=timeout),
                    retry=dependency_retry.is_retry_safe(command),
                )
            finally:
                self._note_focus_command(command)
        return resp

    async def _source_call(
        self,
        what: str,
        call: Callable[[], Awaitable[Any]],
        retry: bool = True,
    ) -> Any:
        """A call to the source camera over the module's parent connection,
        retried once if that connection drops or its reconnect trips over the
        SDK's logging loop (CONSULT-2296/2298). Only for short calls that are
        safe to repeat; see models/dependency_retry.py."""
        return await dependency_retry.call_with_retry(
            call, what=f"source camera {what}", logger=self.logger, retry=retry
        )

    # ------------------------------------------------------------------
    # DoCommand handlers
    # ------------------------------------------------------------------

    def _linear_from_capture_response(
        self,
        capture: Any,
        white_balance: Any,
        exposure_stops: float,
        half_size: bool = False,
        sensor_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        file_format: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[str]]:
        """
        Turn a source camera's ``capture`` DoCommand response into a
        **linear-light** float RGB array (sRGB primaries) plus the source path.
        ``sensor_transform`` (the undistorter hook) only applies to a file on
        disk: an inline JPEG is neither full size nor in the sensor frame.
        ``file_format`` is what the source says it shoots (``_source_file_format``);
        a returned file that contradicts a RAW format is refused before decode.

        Two shapes are supported, in priority order:

        * ``image_base64`` - an inline JPEG/PNG, small enough to ship over gRPC
          (the Canon CCAPI flow). Decoded as 8-bit sRGB and linearized; ``None``
          path since there's no file on disk.
        * ``saved_to`` (or ``path``) - a file the source wrote to disk. This is
          the PTP model's handoff for full-resolution stills, including RAW
          (CR3/NEF/ARW/...). It's demosaiced to 16-bit linear by
          ``image_io.load_linear_rgb`` (applying white balance / exposure at the
          raw stage), with no precision lost before color correction.
        """
        if not isinstance(capture, Mapping):
            raise ValueError("source camera `capture` returned an unexpected response")

        image_b64 = capture.get("image_base64")
        if image_b64:
            rgb8 = _base64_to_rgb(image_b64).astype(np.float32) / 255.0
            return srgb_to_linear(rgb8).astype(np.float32), None

        path = capture.get("saved_to") or capture.get("path")
        if path:
            # The path is used exactly as the source returned it - never
            # rebuilt from output_dir + basename, which only works while the
            # two directories happen to coincide.
            path = str(path)
            self._check_source_format(path, file_format)
            self._log_develop_source(path, "capture")
            try:
                linear = load_linear_rgb(
                    path, white_balance=white_balance,
                    exposure_stops=exposure_stops, half_size=half_size,
                    demosaic=self._demosaic, sensor_transform=sensor_transform,
                )
            except FileNotFoundError:
                raise self._missing_file_error(path) from None
            return linear, path

        raise ValueError(
            f"source camera {self._source_label()} `capture` returned neither an "
            f"`image_base64` field nor a `saved_to` path; it has to write its "
            f"stills to disk on this machine (the ptp model's `download_dir`, "
            f"sony-remote's `capture_dir`) for them to be developed"
        )

    def _corrector_for(self, raw_ccm: Any) -> ColorCorrector:
        """
        Resolve a per-call ``ccm`` option into the corrector to apply: the
        configured ``self.corrector`` when the option is absent, or a one-off
        ``ColorCorrector`` built from the given 3x3 matrix that replaces the
        configured matrix for this call only (the config ``ccm`` is untouched).
        """
        if raw_ccm is None:
            return self.corrector
        try:
            return ColorCorrector(np.array(raw_ccm, dtype=np.float32))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"`ccm` must be a 3x3 nested list of numbers: {exc}"
            ) from exc

    async def _acquire_calibration_source(
        self, opts: Mapping[str, Any], timeout: Optional[float]
    ) -> Tuple[Optional[str], Optional[np.ndarray], Optional[str]]:
        """
        Get the source to calibrate from, as ``(raw_path, rgb8, shot_path)``.

        ``raw_path`` is set when a RAW file is on disk - the path that unlocks
        raw-CFA white balance. Otherwise ``rgb8`` is an 8-bit sRGB frame for
        CCM-only calibration. Exactly one of the two is non-None.

        ``shot_path`` is the file this call had the source camera shoot
        (``use_capture``), so the caller can archive it; None when nothing was
        shot or the still came back inline.

        Resolution order: explicit ``path`` -> ``use_capture`` (trigger a still
        on the source, prefer its ``saved_to`` RAW) -> the streaming frame.
        """
        def _file_to_rgb8(p: str) -> np.ndarray:
            linear = load_linear_rgb(
                str(p), white_balance="camera", demosaic=self._demosaic
            )
            return (linear_to_srgb(linear) * 255.0).clip(0, 255).astype(np.uint8)

        path = opts.get("path")
        if path:
            if is_raw(str(path)):
                return str(path), None, None
            return None, _file_to_rgb8(str(path)), None

        if opts.get("use_capture"):
            capture_opts = opts.get("capture_options", {"af": True})
            source_resp = await self.camera.do_command(
                {"capture": capture_opts}, timeout=timeout
            )
            capture = source_resp.get("capture", source_resp)
            if isinstance(capture, Mapping):
                p = capture.get("saved_to") or capture.get("path")
                if p:
                    self._check_source_format(
                        str(p), await self._source_file_format(capture, timeout)
                    )
                if p and is_raw(str(p)):
                    return str(p), None, str(p)
                if p:
                    return None, _file_to_rgb8(str(p)), str(p)
                b64 = capture.get("image_base64")
                if b64:
                    return None, _base64_to_rgb(b64), None
            raise ValueError(
                "source `capture` returned nothing usable for calibration "
                "(no RAW `saved_to`, file `path`, or inline `image_base64`)"
            )

        images, _ = await self._source_call(
            "get_images", lambda: self.camera.get_images(timeout=timeout)
        )
        for image in images:
            if image.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG):
                return None, np.array(viam_to_pil_image(image).convert("RGB")), None
        raise ValueError("source camera returned no JPEG/PNG image to use")

    async def _calibrate_color(
        self, opts: Mapping[str, Any], timeout: Optional[float]
    ) -> Mapping[str, ValueTypes]:
        """
        Auto-calibrate from a ColorChecker frame: detect the chart (cv2.mcc),
        measure white balance from the raw CFA, and fit a CCM under that same
        white balance. Both are applied to this component immediately and
        returned so they can be copied into the ``ccm`` / ``white_balance``
        config attributes to persist across restarts.

        Options (all optional):
          ``use_capture``    trigger a full-res still on the source (needed for
                             white balance - the RAW must be on disk).
          ``path``           calibrate from a RAW/image file already on disk.
          ``capture_options``forwarded to the source ``capture`` (e.g. {"af": true}).
          ``compute_wb``     derive white balance from the chart (default true).
          ``patch_centers``  24 [x, y] coords to override auto-detection.
          ``radius``         patch sampling half-width in px (default: ~15% of
                             the detected patch size, or 10 with manual centers).
          ``measure_sharpness`` false to skip the focus measurement (default
                             true; RAW sources only).
          ``upload``         archive the chart frame a ``use_capture`` call
                             shot to Viam, in the background (default: the
                             ``upload_calibration_shots`` config attribute,
                             true). ``false`` skips it; an object is passed
                             to ``upload`` (e.g. extra ``tags``, ``name``,
                             ``delete_after_upload``). Files are tagged
                             ``calibration``, plus ``calibration-failed``
                             when the fit raised. Upload problems are logged
                             and never fail the calibration.

        Returns ``ccm`` (pure-colour, ~unity-gain), ``white_balance``
        ([r,g,b,g2] or null), ``exposure_stops`` (the brightness offset the chart
        implied vs. the reference - pass it back as ``exposure_stops`` on
        capture/develop to render at the ColorChecker's nominal brightness),
        ``neutral_brightness`` (as-shot 0-255 sRGB picker readout per neutral
        patch with its reference target - adjust the light power until measured
        matches reference to hit nominal brightness without touching camera
        exposure), and a ``delta_e`` report in CIE delta-E*ab 1976 (mean below
        ~3 is a solid calibration; ``after`` is exposure-normalised, so it
        reflects pure colour accuracy). RAW sources also return
        ``sensor_mean_luminance`` - the chart frame's light level in the same
        sensor units capture_result reports, for use as the scene's calibrated
        reference when checking later captures for underexposure - and
        ``sharpness``: slanted-edge MTF50 on the patch edges (sharpness.py's
        ColorChecker mode) with the RAW's own focus byte, so every
        calibration also records how well the chart plane was in focus.
        A ``use_capture`` call also returns ``shot_path`` (the chart frame on
        disk) and ``shot_upload`` ("started" or "off").
        """
        raw_path, rgb8, shot_path = await self._acquire_calibration_source(opts, timeout)
        upload_opts = self._calibration_upload_opts(opts) if shot_path else None
        try:
            result = self._fit_calibration(raw_path, rgb8, opts)
        except Exception:
            if upload_opts is not None:
                self._start_calibration_upload(shot_path, upload_opts, failed=True)
            raise
        if shot_path:
            result["shot_path"] = shot_path
            result["shot_upload"] = "off"
            if upload_opts is not None:
                self._start_calibration_upload(shot_path, upload_opts, failed=False)
                result["shot_upload"] = "started"
        return result

    def _calibration_upload_opts(
        self, opts: Mapping[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """The ``upload`` options for a calibration shot, or None to skip it."""
        want = opts.get("upload", self._upload_calibration_shots)
        if isinstance(want, Mapping):
            return dict(want)
        return {} if want else None

    def _start_calibration_upload(
        self, path: str, upload_opts: Dict[str, Any], failed: bool
    ) -> None:
        """Upload a calibration shot without holding up the calibration: the
        operator is waiting on the result, the archive copy can trail it."""
        tags = ["calibration"] + (["calibration-failed"] if failed else [])
        tags += [str(t) for t in (upload_opts.get("tags") or []) if str(t) not in tags]
        upload_opts = {**upload_opts, "paths": [path], "tags": tags}

        async def _run() -> None:
            try:
                out = await self._upload(upload_opts)
            except Exception as exc:  # noqa: BLE001 - archival must not fail the caller
                self.logger.error(f"calibration shot {path} was not uploaded: {exc}")
                return
            if out.get("failed"):
                self.logger.error(
                    f"calibration shot {path} was not uploaded: {out['failed']}"
                )
            else:
                self.logger.info(f"calibration shot {path} uploaded (tags {tags})")

        task = asyncio.get_running_loop().create_task(_run())
        self._calibration_uploads.add(task)
        task.add_done_callback(self._calibration_uploads.discard)

    def _fit_calibration(
        self,
        raw_path: Optional[str],
        rgb8: Optional[np.ndarray],
        opts: Mapping[str, Any],
    ) -> Dict[str, ValueTypes]:
        """The measurement half of ``calibrate_color``: detect the chart in
        the acquired frame, measure white balance, and fit the CCM."""
        compute_wb = bool(opts.get("compute_wb", True))
        radius = int(opts["radius"]) if "radius" in opts else None
        manual_centers = opts.get("patch_centers")

        # Image used to *locate* the patches. For a RAW we render it unrotated
        # (user_flip=0) so the centres map straight onto the CFA and the linear
        # CCM render below.
        detect_img = render_raw_for_detection(raw_path) if raw_path else rgb8

        if manual_centers is not None:
            centers = np.array(
                [(int(x), int(y)) for x, y in manual_centers], dtype=np.float32
            )
            neutral_boxes = None
            radius = radius if radius is not None else 10
        else:
            detection = detect_colorchecker(detect_img)
            if detection is None:
                raise ValueError(
                    "could not auto-detect the ColorChecker; ensure the whole "
                    "chart is visible and unobstructed, or pass `patch_centers`"
                )
            if radius is None:
                radius = int(detection["suggested_radius"])
            centers = detection["centers"]
            neutral_boxes = detection["neutral_boxes_norm"]

        # White balance from the raw Bayer/CFA under the neutral patches.
        wb: Optional[List[float]] = None
        wb_note: Optional[str] = None
        if compute_wb:
            if raw_path and neutral_boxes:
                wb = compute_raw_wb_multipliers(raw_path, neutral_boxes)
            elif raw_path:
                wb_note = (
                    "skipped: white balance needs auto-detected neutral patches; "
                    "omit `patch_centers` to enable it"
                )
            else:
                wb_note = (
                    "skipped: raw-CFA white balance needs a RAW capture - set "
                    "`use_capture: true` with a RAW source, or pass a RAW `path`"
                )

        # Fit the CCM on patches developed with the SAME white balance the
        # captures will use, so the matrix and the WB stay consistent.
        reference_linear = srgb_to_linear(REFERENCE_SRGB)
        sensor_mean: Optional[float] = None
        sharpness: Optional[Dict[str, Any]] = None
        if raw_path:
            linear = load_linear_rgb(
                raw_path,
                white_balance=(wb if wb is not None else "camera"),
                user_flip=0,  # match detect_img so `centers` line up
                demosaic=self._demosaic,
            )
            measured_linear = PatchSampler.sample_linear_at_centers(linear, centers, radius)
            # The chart frame is loaded with no exposure trim, so its mean is
            # already in sensor units — the same scale capture_result's
            # sensor_mean_luminance reports. A rig stores this as the scene's
            # calibrated light level and flags later captures that come in
            # well below it (a flash firing at the wrong power looks lit to a
            # misfire check, but not to this comparison).
            sensor_mean, _ = sensor_light_stats(linear, raw_path, 0.0)
            if opts.get("measure_sharpness", True):
                sharpness = self._chart_sharpness(linear, centers, raw_path)
        else:
            measured_linear = PatchSampler.sample_at_centers(
                detect_img, [(int(x), int(y)) for x, y in centers], radius
            )

        # Decouple exposure (a single scalar) from colour (the matrix). The chart
        # is typically exposed below the reference's nominal brightness; fitting
        # the CCM directly makes it absorb that gain (diagonal >> 1), which then
        # brightens *every* developed frame and clips highlights early. Instead we
        # scale the measured patches so the neutral ramp matches the reference
        # luminance, fit the CCM on that (keeping it ~unity-gain, pure colour),
        # and report the implied exposure offset for the caller to dial in via
        # `exposure_stops`. Neutral 8 / 6.5 / 5 / 3.5 - skip the clip-prone white
        # and noisy black ends of the ramp.
        neutral_fit = [19, 20, 21, 22]
        meas_neutral = measured_linear[neutral_fit].reshape(-1)
        ref_neutral = reference_linear[neutral_fit].reshape(-1)
        energy = float(np.dot(meas_neutral, meas_neutral))
        exposure_scale = float(np.dot(meas_neutral, ref_neutral) / energy) if energy > 0 else 1.0
        measured_fit = measured_linear * exposure_scale

        # Weighted fit: ~1/Y per-patch weights so shadow accuracy isn't
        # sacrificed to numerically-large highlight errors, with the
        # out-of-gamut patches (whose targets are clipped approximations)
        # down-weighted. See CCM_FIT_WEIGHTS in calibration.py.
        ccm = _fit_ccm(measured_fit, reference_linear, weights=CCM_FIT_WEIGHTS)
        corrector = ColorCorrector(ccm)

        def _delta_e_stats(values: np.ndarray) -> Dict[str, float]:
            d = delta_e76(np.clip(values, 0, 1), reference_linear)
            return {"mean": float(d.mean()), "max": float(d.max())}

        # "after" is exposure-normalised, so it reflects pure colour accuracy
        # independent of how bright you choose to render (via exposure_stops).
        report = {
            "before": _delta_e_stats(measured_linear),
            "after": _delta_e_stats(measured_fit @ ccm.T),
        }
        exposure_stops = float(np.log2(exposure_scale)) if exposure_scale > 0 else 0.0
        neutral_brightness = _neutral_brightness_report(measured_linear)

        self.corrector = corrector
        if wb is not None:
            # Subsequent capture/develop default to this WB unless overridden.
            self._white_balance = wb

        self.logger.info(
            f"Calibrated CCM (delta-E mean {report['before']['mean']:.1f} -> "
            f"{report['after']['mean']:.1f}, exposure {exposure_stops:+.2f} stops, "
            f"neutral 6.5 as-shot {neutral_brightness['neutral_6_5']['measured']:.0f}"
            f"/{neutral_brightness['neutral_6_5']['reference']:.0f})"
            + (f"; white balance [{', '.join(f'{v:.3f}' for v in wb)}]" if wb else "")
            + (f"; chart MTF50 {sharpness['mtf50']:.3f} cy/px"
               if sharpness and sharpness.get("mtf50") is not None else "")
            + "; copy `ccm`"
            + (" and `white_balance`" if wb else "")
            + " into the component config to persist"
        )
        result: Dict[str, ValueTypes] = {
            "ccm": corrector.ccm.tolist(),
            "white_balance": wb,
            "exposure_stops": exposure_stops,
            "neutral_brightness": neutral_brightness,
            "delta_e": report,
        }
        if sensor_mean is not None:
            result["sensor_mean_luminance"] = sensor_mean
        if sharpness is not None:
            result["sharpness"] = sharpness
        if wb_note:
            result["white_balance_note"] = wb_note
        return result

    def _chart_sharpness(
        self, linear: np.ndarray, centers: np.ndarray, raw_path: str
    ) -> Dict[str, Any]:
        """Focus quality of a calibration frame: MTF50 on the ColorChecker's
        patch edges, measured where calibrate_color already found them, plus
        the lens focus byte from the RAW. Never fails the calibration - a
        problem is reported in ``error``."""
        try:
            result, _ = measure_linear(
                linear, COLORCHECKER, corners=np.asarray(centers, dtype=np.float32),
                path=raw_path,
            )
            out: Dict[str, Any] = result.summary()
        except Exception as exc:  # noqa: BLE001 - calibration must not fail on this
            out = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            raw_focus = read_raw_focus(raw_path)
        except OSError:
            raw_focus = None
        if raw_focus is not None:
            out["focus_position2"] = raw_focus.focus_position2
            out["focal_length_mm"] = raw_focus.focal_length_mm
        return json.loads(json.dumps(out, default=_focus_jsonable))

    async def _capture_corrected(
        self, opts: Mapping[str, Any], timeout: Optional[float]
    ) -> Mapping[str, ValueTypes]:
        """
        Studio capture: trigger a full-resolution still on the source camera,
        develop it through the 16-bit linear pipeline (white balance + CCM),
        and write rendered exports - leaving any RAW original untouched.

        ``opts`` (all optional):
          ``capture_options``  forwarded to the source's ``capture`` (e.g. {"af": true})
          ``white_balance``    "camera" (default) | "auto" | "daylight" | [r,g,b,g2]
          ``exposure_stops``   exposure compensation applied at the raw stage
          ``ccm``              3x3 nested list applied instead of the configured
                               matrix for this call only
          ``tone``             delivery look: "none" (colour-accurate) | "c1"
                               (matches Capture One) | "medium" | "bright"
                               (lighter lifts); luminance-only, hue preserved
          ``sharpen``          capture sharpening: "none" | "light" | "medium"
                               | "strong"
          ``demosaic``         RAW demosaic algorithm (DHT/AHD/AAHD/DCB/VNG/PPG)
          ``output_formats``   subset of tiff16/tiff8/jpeg/png16/png8; pass []
                               to skip exports (preview-only capture - develop
                               the RAW later with the ``develop`` command)
          ``output_dir``       where to write exports (default: next to the source file)
          ``undistort``        override the configured `undistort` for this call
                               (needs a `distortion_calibration`)
          ``defer``            true -> return as soon as the shutter has fired
                               (the rig is free to move); download/decode/preview
                               continue in the background and are fetched with
                               ``capture_result``. Requires a source camera with
                               a ``trigger`` DoCommand (the ptp model). Deferred
                               captures never write exports or a sidecar - run
                               ``develop`` on the RAW for those.

        Returns the written export paths, the sidecar path, and a small base64
        JPEG preview (not the full-res image - that stays on disk). With
        ``defer`` it instead returns {"capture_id", "status": "pending",
        "camera_path"} immediately after the shutter fires.
        """
        if opts.get("defer"):
            return await self._capture_deferred(opts, timeout)

        capture_opts = opts.get("capture_options", {"af": True})
        white_balance = opts.get("white_balance", self._white_balance)
        exposure_stops = float(opts.get("exposure_stops", self._exposure_stops))
        corrector = self._corrector_for(opts.get("ccm"))
        formats = list(opts.get("output_formats", self._output_formats))
        out_dir_override = opts.get("output_dir") or self._output_dir
        tone = opts.get("tone", self._tone)
        sharpen = opts.get("sharpen", self._sharpen)
        # When nothing is being exported, the decode only feeds the preview -
        # a half-resolution demosaic is ~4x faster and indistinguishable there.
        preview_only = not formats
        requested_focus = self._requested_focus

        start = time.perf_counter()
        source_resp = await self.camera.do_command({"capture": capture_opts}, timeout=timeout)
        capture = source_resp.get("capture", source_resp)
        self.logger.debug(
            f"[timing] source camera capture (incl. download): "
            f"{time.perf_counter() - start:.2f}s"
        )

        # What the source shoots, so a still that contradicts it (a developed
        # JPEG from a RAW body) is refused in the decode below instead of
        # being delivered as the master. Also the first sight of where the
        # source keeps its stills - the place output_dir must not be.
        file_format: Optional[str] = None
        if isinstance(capture, Mapping):
            file_format = await self._source_file_format(capture, timeout)
            returned = capture.get("saved_to") or capture.get("path")
            if returned:
                self._warn_if_output_dir_is_capture_dir(
                    os.path.dirname(str(returned)), "the path its `capture` returned"
                )

        # What the source reported about this shot, for the calibration match
        # check: sony-remote's capture carries focus_position (and, once it
        # logs it, zoom_position); the mounted lens comes from get_status.
        source_meta: Dict[str, Any] = {}
        if self._undistort_wanted(opts) and not preview_only and isinstance(capture, Mapping):
            source_meta = {
                key: capture.get(key) for key in ("zoom_position", "focus_position")
            }
            source_meta["lens"] = await self._source_lens(timeout)
        # A preview-only capture decodes at half size, which is not the
        # calibration frame - it is never undistorted.
        transform, undistort_info = self._undistort_plan(
            opts, source_meta, active=not preview_only
        )

        t_decode = time.perf_counter()
        # The decode and develop/export steps are seconds of pure CPU; run them
        # in a worker thread so the event loop keeps serving other requests.
        linear, source_path = await asyncio.to_thread(
            self._linear_from_capture_response,
            capture, white_balance, exposure_stops, preview_only, transform,
            file_format,
        )
        self.logger.debug(
            f"[timing] decode to linear RGB (incl. white balance"
            f"{' + undistort' if undistort_info.get('undistorted') else ''}): "
            f"{time.perf_counter() - t_decode:.2f}s"
        )
        result = await asyncio.to_thread(
            self._develop_one,
            linear, source_path, white_balance, exposure_stops, formats,
            out_dir_override, True, tone, sharpen,
            corrector=corrector, undistort_info=undistort_info,
        )
        if file_format:
            result["source_file_format"] = file_format
        if source_path:
            result["focus_check"] = await self._focus_check(source_path, requested_focus)
        self.logger.debug(
            f"[timing] capture pipeline total: {time.perf_counter() - start:.2f}s"
        )
        return result

    async def _capture_deferred(
        self, opts: Mapping[str, Any], timeout: Optional[float]
    ) -> Mapping[str, ValueTypes]:
        """
        Fire the shutter and return as soon as the exposure is done, so the
        caller can move the rig while the slow parts (USB download, demosaic,
        preview encode) run in a background task. The source's lock serializes
        camera access, so a background download naturally queues ahead of the
        next pose's trigger.
        """
        white_balance = opts.get("white_balance", self._white_balance)
        exposure_stops = float(opts.get("exposure_stops", self._exposure_stops))
        # Resolve (and validate) the per-call `ccm` override before firing the
        # shutter, so a malformed matrix never wastes an exposure.
        corrector = self._corrector_for(opts.get("ccm"))
        tone = opts.get("tone", self._tone)
        sharpen = opts.get("sharpen", self._sharpen)

        start = time.perf_counter()
        try:
            resp = await self.camera.do_command(
                {"trigger": opts.get("capture_options", {})}, timeout=timeout
            )
        except Exception as exc:
            if _is_unknown_command_error(exc):
                raise RuntimeError(
                    f"deferred capture needs a source camera with a `trigger` "
                    f"DoCommand (the ptp or sony-remote model); the source "
                    f"rejected it: {exc}"
                ) from exc
            # The source has `trigger` and it failed (e.g. a capture timeout):
            # pass its own error through rather than blame the config.
            raise RuntimeError(f"source camera `trigger` failed: {exc}") from exc
        trig = resp.get("trigger") or {}
        camera_path = trig.get("path")
        if not camera_path:
            raise ValueError("source camera `trigger` returned no `path`")
        self.logger.debug(
            f"[timing] deferred capture trigger (shutter + settle): "
            f"{time.perf_counter() - start:.2f}s"
        )

        self._capture_seq += 1
        stem = os.path.splitext(os.path.basename(str(camera_path)))[0]
        capture_id = f"{self._capture_seq}-{stem}"
        self._pending_captures[capture_id] = asyncio.create_task(
            self._finish_deferred_capture(
                capture_id, str(camera_path), white_balance, exposure_stops,
                tone, sharpen, corrector, requested_focus=self._requested_focus,
            )
        )
        # Drop completed-and-collected stragglers if a caller never fetched
        # them, so an unattended sequence can't grow the table without bound.
        if len(self._pending_captures) > 64:
            for key in [
                k for k, t in self._pending_captures.items() if t.done()
            ][:-64]:
                self._pending_captures.pop(key, None)

        return {
            "capture_id": capture_id,
            "status": "pending",
            "camera_path": str(camera_path),
        }

    async def _finish_deferred_capture(
        self,
        capture_id: str,
        camera_path: str,
        white_balance: Any,
        exposure_stops: float,
        tone: Optional[str] = None,
        sharpen: Optional[str] = None,
        corrector: Optional[ColorCorrector] = None,
        *,
        requested_focus: Optional[int] = None,
    ) -> Dict[str, ValueTypes]:
        """Background half of a deferred capture: download the still from the
        camera, decode at half size, apply the CCM, and build the preview. No
        exports or sidecar - the RAW on disk is the handoff to ``develop``.
        ``corrector`` is the per-call CCM override the caller resolved before
        the shutter fired; None means the configured matrix.
        ``requested_focus`` is the focus position asked for when it fired."""
        if corrector is None:
            corrector = self.corrector
        start = time.perf_counter()
        resp = await self.camera.do_command({"download": {"path": camera_path}})
        meta = resp.get("download") or {}
        saved = meta.get("saved_to")
        if not saved:
            raise ValueError(
                f"source camera {self._source_label()} did not save "
                f"{camera_path!r} to disk; it has to write stills to a local "
                f"directory (the ptp model's `download_dir`) so deferred "
                f"captures can be developed later"
            )
        # The absolute path the source returned is the handoff - it is what
        # `develop` and `delete` get later, wherever the source keeps stills.
        saved = str(saved)
        # A body set to RAW that hands back a developed JPEG is a bad shot,
        # not a preview: refuse it here so `capture_result` fails with the
        # reason and the webapp retakes the pose.
        file_format = await self._source_file_format(meta, None)
        self._check_source_format(saved, file_format)
        self._warn_if_output_dir_is_capture_dir(
            os.path.dirname(saved), "the path its `download` returned"
        )
        self._log_develop_source(saved, f"deferred capture {capture_id}")
        try:
            linear = await asyncio.to_thread(
                load_linear_rgb, saved,
                white_balance=white_balance, exposure_stops=exposure_stops,
                half_size=True, demosaic=self._demosaic,
            )
        except FileNotFoundError:
            raise self._missing_file_error(saved) from None
        # Measured pre-CCM, with the exposure trim divided back out, so a
        # caller checking for flash misfires (a dark frame the capture itself
        # can't report) reads the light on the sensor, not the develop.
        sensor_mean, sensor_highlights = await asyncio.to_thread(
            sensor_light_stats, linear, saved, exposure_stops
        )
        corrected = await asyncio.to_thread(corrector.apply_to_linear, linear)
        preview = await asyncio.to_thread(
            linear_to_jpeg_base64, corrected, tone=tone, sharpen=sharpen
        )
        self.logger.debug(
            f"[timing] deferred capture {capture_id} background "
            f"(download + decode + preview): {time.perf_counter() - start:.2f}s"
        )
        result: Dict[str, ValueTypes] = {
            "capture_id": capture_id,
            "status": "done",
            "source_path": saved,
            "image_base64": preview,
            "mime_type": CameraMimeType.JPEG.value,
            "ccm_applied": not corrector.is_identity,
            "color_space": "sRGB",
            "sensor_mean_luminance": sensor_mean,
            "sensor_highlight_fraction": sensor_highlights,
            "focus_check": await self._focus_check(saved, requested_focus, capture_id),
        }
        if file_format:
            result["source_file_format"] = file_format
        return result

    async def _capture_result(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Fetch the result of a deferred capture.

        ``opts``:
          ``id``        the capture_id returned by ``capture`` with ``defer`` (required)
          ``wait_sec``  how long to wait for the background work (default 60;
                        0 polls). Returns {"status": "pending"} on timeout -
                        call again to keep waiting.
        """
        capture_id = opts.get("id") or opts.get("capture_id")
        if not capture_id:
            raise ValueError(
                "`capture_result` needs the `id` returned by `capture` with `defer`"
            )
        capture_id = str(capture_id)
        task = self._pending_captures.get(capture_id)
        if task is None:
            raise ValueError(
                f"unknown capture id {capture_id!r}; it may have already been "
                f"collected, or the module restarted since the capture"
            )
        wait_sec = float(opts.get("wait_sec", 60.0))
        try:
            # shield() so a timeout here doesn't cancel the background work.
            result = await asyncio.wait_for(asyncio.shield(task), timeout=wait_sec)
        except asyncio.TimeoutError:
            return {"capture_id": capture_id, "status": "pending"}
        except Exception as exc:
            self._pending_captures.pop(capture_id, None)
            raise RuntimeError(f"deferred capture {capture_id} failed: {exc}") from exc
        self._pending_captures.pop(capture_id, None)
        return result

    async def _develop(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Develop existing image file(s) already on disk - no camera trigger.
        Point this at a RAW (CR3/NEF/ARW/...) or any JPEG/PNG/TIFF and it runs
        the same 16-bit linear pipeline (white balance + CCM) and writes the
        rendered exports + sidecar, leaving the original untouched.

        ``opts``:
          ``path``           a single file path (returns that file's result), OR
          ``paths``          a list of file paths (returns {"developed": [...]})
          ``white_balance``  "camera" (default) | "auto" | "daylight" | [r,g,b,g2]
          ``exposure_stops`` exposure compensation applied at the raw stage
          ``ccm``            3x3 nested list applied instead of the configured
                             matrix for this call only
          ``tone``           delivery look: "none" | "c1" | "medium" | "bright"
          ``sharpen``        capture sharpening: "none"|"light"|"medium"|"strong"
          ``demosaic``       RAW demosaic algorithm (DHT/AHD/AAHD/DCB/VNG/PPG)
          ``output_formats`` subset of tiff16/tiff8/jpeg/png16/png8
          ``output_dir``     where to write exports (default: next to each file)
          ``crop``           {"x","y","w","h"} normalized to the decoded frame
                             (0-1, top-left origin) - exports only this region.
                             Normalized so a rect drawn on a preview applies
                             unchanged to the full-res decode. Omit for the full
                             frame. The source file is never modified.
          ``output_stem``    override the export/sidecar filename stem (default:
                             the source file's). Lets the same source be
                             developed more than once - e.g. an uncropped master
                             plus a cropped variant - without the second pass
                             overwriting the first's exports.
          ``undistort``      override the configured `undistort` for this call
                             (a before/after comparison; needs a configured
                             `distortion_calibration`)
          ``zoom_position`` / ``focus_position`` / ``lens``
                             what the camera reported when this file was shot,
                             for the calibration match check. A `develop` has
                             no capture to read them from, so pass them if you
                             have them; otherwise the match is logged as not
                             checked (size is always checked).
        """
        raw_paths = opts.get("paths")
        single = raw_paths is None
        if single:
            one = opts.get("path")
            if not one:
                raise ValueError(
                    "`develop` needs a `path` (string) or `paths` (list of strings)"
                )
            raw_paths = [one]
        paths = [str(p) for p in raw_paths]

        white_balance = opts.get("white_balance", self._white_balance)
        exposure_stops = float(opts.get("exposure_stops", self._exposure_stops))
        corrector = self._corrector_for(opts.get("ccm"))
        formats = list(opts.get("output_formats", self._output_formats))
        out_dir_override = opts.get("output_dir") or self._output_dir
        tone = opts.get("tone", self._tone)
        sharpen = opts.get("sharpen", self._sharpen)
        crop = self._parse_crop(opts.get("crop"))
        output_stem = opts.get("output_stem")
        output_stem = str(output_stem) if output_stem else None
        if output_stem and len(paths) > 1:
            raise ValueError(
                "`output_stem` names a single set of exports, so it can't be "
                f"used with {len(paths)} `paths` (they would overwrite each "
                "other); develop one path per command instead"
            )

        results: List[Mapping[str, ValueTypes]] = []
        for path in paths:
            t_file = time.perf_counter()
            self._log_develop_source(path, "develop")
            # One plan per file: its info dict is filled in by the hook as the
            # file decodes and lands in that file's result.
            transform, undistort_info = self._undistort_plan(opts)
            # Decode + export are seconds of pure CPU per file; keep them off
            # the event loop so other requests stay responsive mid-batch.
            try:
                linear = await asyncio.to_thread(
                    load_linear_rgb,
                    path, white_balance=white_balance, exposure_stops=exposure_stops,
                    demosaic=self._demosaic, sensor_transform=transform,
                )
            except FileNotFoundError:
                raise self._missing_file_error(path) from None
            results.append(
                await asyncio.to_thread(
                    self._develop_one,
                    linear, path, white_balance, exposure_stops, formats,
                    out_dir_override,
                    # Skip the per-file base64 preview in batch mode to keep the
                    # response small; a single develop still returns its preview.
                    include_preview=single,
                    tone=tone,
                    sharpen=sharpen,
                    crop=crop,
                    output_stem=output_stem,
                    corrector=corrector,
                    undistort_info=undistort_info,
                )
            )
            self.logger.debug(
                f"[timing] develop {os.path.basename(path)} total: "
                f"{time.perf_counter() - t_file:.2f}s"
            )

        if single:
            return results[0]
        return {"developed": results, "count": len(results)}

    async def _preview(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Render a display-only JPEG of a file on disk, optionally cropped. Writes
        nothing — no exports, no sidecar — so it's safe to call repeatedly while an
        operator adjusts a crop.

        The point is resolution: a crop taken from an existing 1024px preview only
        has 1024 x (crop fraction) pixels left, which looks terrible for a tight
        crop. Here the crop comes off a fresh decode of the RAW instead, so the
        returned JPEG fills ``max_dim`` no matter how small the region is.

        ``opts``:
          ``path``           file to render (required)
          ``crop``           {"x","y","w","h"} normalized; omit for the full frame
          ``max_dim``        longest edge of the returned JPEG (default 1024)
          ``ccm``            3x3 nested list applied instead of the configured
                             matrix for this call only
          ``white_balance`` / ``exposure_stops`` / ``tone`` / ``sharpen``
                             as for ``develop``; default to the configured values
                             so the preview matches what a develop would produce
        """
        path = opts.get("path")
        if not path:
            raise ValueError("`preview` needs a `path`")
        path = str(path)
        if not os.path.exists(path):
            raise self._missing_file_error(path)

        crop = self._parse_crop(opts.get("crop"))
        max_dim = int(opts.get("max_dim", 1024))
        if max_dim <= 0:
            raise ValueError(f"`preview` needs a positive `max_dim`, got {max_dim}")
        white_balance = opts.get("white_balance", self._white_balance)
        exposure_stops = float(opts.get("exposure_stops", self._exposure_stops))
        corrector = self._corrector_for(opts.get("ccm"))
        tone = opts.get("tone", self._tone)
        sharpen = opts.get("sharpen", self._sharpen)

        start = time.perf_counter()
        half_size = await asyncio.to_thread(self._half_size_suffices, path, crop, max_dim)
        linear = await asyncio.to_thread(
            load_linear_rgb,
            path, white_balance=white_balance, exposure_stops=exposure_stops,
            half_size=half_size, demosaic=self._demosaic,
        )
        if crop is not None:
            linear = crop_linear(linear, *crop)
        corrected = await asyncio.to_thread(corrector.apply_to_linear, linear)
        image_base64 = await asyncio.to_thread(
            linear_to_jpeg_base64, corrected, max_dim, self._jpeg_quality,
            tone, sharpen,
        )
        self.logger.debug(
            f"[timing] preview {os.path.basename(path)} "
            f"({'half' if half_size else 'full'} decode, "
            f"{corrected.shape[1]}x{corrected.shape[0]} before encode): "
            f"{time.perf_counter() - start:.2f}s"
        )

        result: Dict[str, ValueTypes] = {
            "source_path": path,
            "image_base64": image_base64,
            "mime_type": CameraMimeType.JPEG.value,
            "half_size": half_size,
            "ccm_applied": not corrector.is_identity,
            "color_space": "sRGB",
        }
        if crop is not None:
            result["crop"] = list(crop)
        return result

    def _half_size_suffices(
        self,
        path: str,
        crop: Optional[Tuple[float, float, float, float]],
        max_dim: int,
    ) -> bool:
        """
        Whether a half-resolution demosaic still leaves ``max_dim`` pixels on the
        (cropped or full) frame's long edge. Half size is ~4x faster, so it's the
        default — but a tight crop, or a large ``max_dim`` against a full frame,
        needs the full decode or the preview is soft, which is the whole problem
        this path exists to avoid.

        Errs toward the full decode: an unreadable header, or a RAW whose reported
        orientation is ambiguous, costs time rather than quality.
        """
        try:
            width, height = image_dimensions(path)
        except Exception as exc:  # noqa: BLE001 - a probe failure must not fail the preview
            self.logger.debug(f"could not probe {path} for preview sizing: {exc}")
            return False
        if not width or not height:
            return False
        cw, ch = (crop[2], crop[3]) if crop is not None else (1.0, 1.0)
        # A 90-degree EXIF rotation would pair the crop fractions with the other
        # axis; take the smaller of the two readings so an ambiguous orientation
        # picks the higher-quality decode.
        long_edge = min(
            max(cw * width, ch * height),
            max(cw * height, ch * width),
        )
        return long_edge / 2 >= max_dim

    def _develop_one(
        self,
        linear: np.ndarray,
        source_path: Optional[str],
        white_balance: Any,
        exposure_stops: float,
        formats: Sequence[str],
        out_dir_override: Optional[str],
        include_preview: bool = True,
        tone: Optional[str] = None,
        sharpen: Optional[str] = None,
        crop: Optional[Tuple[float, float, float, float]] = None,
        output_stem: Optional[str] = None,
        corrector: Optional[ColorCorrector] = None,
        undistort_info: Optional[Dict[str, ValueTypes]] = None,
    ) -> Dict[str, ValueTypes]:
        """
        Shared core for ``capture`` and ``develop``: apply the CCM in linear
        light, write the rendered exports (non-destructively) and a sidecar, and
        return the result. ``linear`` is linear-light float RGB (already
        undistorted when a calibration applied - that happens inside the
        decode, see ``_undistort_plan``); ``source_path`` is the originating
        file (or None for an inline base64 capture).

        ``crop`` is a normalized (x, y, w, h) rect applied before the color math;
        ``output_stem`` overrides the export/sidecar filename stem so a cropped
        variant can sit next to the uncropped master without clobbering it;
        ``corrector`` is the per-call CCM override (None means the configured
        matrix); ``undistort_info`` is the distortion audit trail from
        ``_undistort_plan`` (None means no calibration was in play).
        """
        if corrector is None:
            corrector = self.corrector
        if undistort_info is None:
            undistort_info = {"undistorted": False, "lateral_ca_corrected": False}
        if crop is not None:
            linear = crop_linear(linear, *crop)

        t_ccm = time.perf_counter()
        corrected = corrector.apply_to_linear(linear)
        self.logger.debug(
            f"[timing] apply color correction (CCM): {time.perf_counter() - t_ccm:.2f}s"
        )

        # Exports land alongside the source file unless an output_dir is set.
        out_dir = out_dir_override or (
            os.path.dirname(source_path) if source_path else None
        )
        stem = output_stem or (
            os.path.splitext(os.path.basename(source_path))[0]
            if source_path else "capture"
        )
        # A RAW source (.cr3/.nef/...) never collides with our .tif/.jpg/.png
        # exports, so its name is preserved. But if the source is itself a
        # JPEG/PNG/TIFF, a same-name export would overwrite the original - so
        # suffix the exports to keep the pipeline non-destructive. An explicit
        # `output_stem` is the caller's business: they already chose a distinct
        # name, so don't second-guess it.
        if source_path and not output_stem and not is_raw(source_path):
            stem = stem + "_corrected"
        exports: Dict[str, str] = {}
        if out_dir:
            t_export = time.perf_counter()
            exports = export_renditions(
                corrected, out_dir, stem, formats,
                quality=self._jpeg_quality, tone=tone, sharpen=sharpen,
            )
            self.logger.debug(
                f"[timing] export {len(exports)} format(s): "
                f"{time.perf_counter() - t_export:.2f}s"
            )
            self.logger.info(f"exported {list(exports)} for {stem} to {out_dir}")
        else:
            self.logger.warning(
                "no `output_dir` configured and source has no path; "
                "returning a preview only (nothing written to disk)"
            )

        sidecar = None
        if self._write_sidecar and source_path:
            sidecar = self._write_sidecar_file(
                source_path, white_balance, exposure_stops, formats, exports,
                tone, sharpen, crop, corrector=corrector,
                # With a stem override the sidecar has to follow the exports, or
                # a cropped variant would overwrite the master's record.
                dest=(
                    os.path.join(out_dir, stem + ".json")
                    if output_stem and out_dir else None
                ),
                undistort_info=undistort_info,
            )

        result: Dict[str, ValueTypes] = {
            "source_path": source_path,
            "exports": exports,
            "sidecar": sidecar,
            "ccm_applied": not corrector.is_identity,
            "color_space": "sRGB",
        }
        # The distortion audit trail: whether this frame was undistorted / CA
        # corrected, which calibration file did it, and any metadata warnings.
        result.update(undistort_info)
        if crop is not None:
            result["crop"] = list(crop)
        if include_preview:
            # Report what the exports actually cover, so a caller that cropped
            # can confirm the rect landed where it drew it.
            result["width"] = int(corrected.shape[1])
            result["height"] = int(corrected.shape[0])
        if include_preview:
            result["image_base64"] = linear_to_jpeg_base64(
                corrected, tone=tone, sharpen=sharpen
            )
            result["mime_type"] = CameraMimeType.JPEG.value
        return result

    def _write_sidecar_file(
        self,
        source_path: str,
        white_balance: Any,
        exposure_stops: float,
        formats: Sequence[str],
        exports: Mapping[str, str],
        tone: Optional[str] = None,
        sharpen: Optional[str] = None,
        crop: Optional[Tuple[float, float, float, float]] = None,
        dest: Optional[str] = None,
        corrector: Optional[ColorCorrector] = None,
        undistort_info: Optional[Mapping[str, ValueTypes]] = None,
    ) -> str:
        """
        Write a ``<stem>.json`` sidecar next to the (untouched) source file
        recording exactly how it was developed - the non-destructive record that
        lets a capture be reproduced or re-exported later. ``dest`` overrides
        where it lands, for variants that don't share the source's stem;
        ``corrector`` is the per-call CCM override actually applied (None means
        the configured matrix), so the record always names the matrix used.
        """
        if corrector is None:
            corrector = self.corrector
        sidecar_path = dest or (os.path.splitext(source_path)[0] + ".json")
        record = {
            "source": os.path.basename(source_path),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "white_balance": white_balance,
            "exposure_stops": exposure_stops,
            "crop": (
                dict(zip(("x", "y", "w", "h"), crop)) if crop is not None else None
            ),
            "tone": tone or "none",
            "sharpen": sharpen or "none",
            "demosaic": self._demosaic,
            "ccm": corrector.ccm.tolist(),
            "ccm_source": "config" if corrector is self.corrector else "override",
            "ccm_applied": not corrector.is_identity,
            "color_space": "sRGB",
            "output_formats": list(formats),
            "exports": {k: os.path.basename(v) for k, v in exports.items()},
        }
        if undistort_info:
            record["undistorted"] = bool(undistort_info.get("undistorted", False))
            record["lateral_ca_corrected"] = bool(
                undistort_info.get("lateral_ca_corrected", False)
            )
            if undistort_info.get("calibration") is not None:
                record["distortion_calibration"] = undistort_info["calibration"]
                record["calibration_warnings"] = list(
                    undistort_info.get("calibration_warnings") or []
                )
        with open(sidecar_path, "w") as f:
            json.dump(record, f, indent=2)
        return sidecar_path

    # ------------------------------------------------------------------
    # Lens distortion / lateral CA (distortion.py)
    # ------------------------------------------------------------------

    def _configure_undistorter(self, attrs: Mapping[str, Any]) -> None:
        """
        Load and validate the calibration named by ``distortion_calibration``
        and build the ``Undistorter``. A configured file that is missing or
        unparseable is a configuration error - never a silent skip, because
        the operator asked for corrected frames and would quietly get raw
        ones. With nothing configured the develop path is untouched.
        """
        path = attrs.get("distortion_calibration") or None
        self._undistort_enabled: bool = bool(attrs.get("undistort", True))
        self._correct_ca: bool = bool(attrs.get("correct_lateral_ca", True))
        self._undistort_interpolation: str = (
            attrs.get("undistort_interpolation") or "cubic"
        )
        self._strict_calibration_match: bool = bool(
            attrs.get("strict_calibration_match", False)
        )
        self._cache_undistort_maps: bool = bool(attrs.get("cache_undistort_maps", True))

        previous: Optional[Undistorter] = getattr(self, "_undistorter", None)
        previous_key = getattr(self, "_undistorter_key", None)
        self._undistorter: Optional[Undistorter] = None
        self._undistorter_key: Optional[Tuple] = None
        self._calibration: Optional[DistortionCalibration] = None
        self._calibration_path: Optional[str] = None
        self._calibration_sha256: Optional[str] = None
        if not path:
            return

        try:
            calib = DistortionCalibration.load(str(path))
            sha = file_sha256(str(path))
        except (CalibrationError, OSError) as exc:
            raise ValueError(
                f"`distortion_calibration` {path!r} could not be loaded: {exc}"
            ) from exc
        self._calibration = calib
        self._calibration_path = str(path)
        self._calibration_sha256 = sha

        # Keep the previous instance - and its cached maps - when nothing that
        # shapes them changed: a reconfigure for an unrelated attribute must
        # not cost a multi-second, ~1.4 GB map rebuild.
        key = (
            sha, self._undistort_interpolation, self._correct_ca,
            self._cache_undistort_maps,
        )
        if previous is not None and previous_key == key:
            self._undistorter = previous
        else:
            self._undistorter = Undistorter(
                calib,
                interpolation=self._undistort_interpolation,
                correct_ca=self._correct_ca,
                cache_maps=self._cache_undistort_maps,
            )
        self._undistorter_key = key

        cam = calib.camera_meta()
        quality = calib.quality_meta()
        self.logger.info(
            f"distortion calibration {os.path.basename(str(path))}: "
            f"lens {cam.get('lens')!r} zoom={cam.get('zoom_position')} "
            f"focus={cam.get('focus_position')}, "
            f"{calib.image_size[0]}x{calib.image_size[1]} {calib.model}, "
            f"rms {quality.get('rms_reprojection_px')} px "
            f"(holdout {quality.get('holdout_rms_px')} px), "
            f"{quality.get('n_frames_used')} frames, created {calib.meta.get('created_at')}; "
            f"lateral CA {'on' if self._undistorter.corrects_lateral_ca else 'off'}; "
            f"maps {self._undistorter.map_memory_bytes / 1e6:.0f} MB "
            f"{'cached after first use' if self._cache_undistort_maps else 'rebuilt per develop'}"
            + ("" if self._undistort_enabled else "; `undistort` is false - loaded but not applied")
        )

    def _undistort_wanted(self, opts: Mapping[str, Any]) -> bool:
        """Whether this call would undistort: a calibration is loaded and the
        per-call ``undistort`` (or the config default) says so."""
        return self._undistorter is not None and bool(
            opts.get("undistort", self._undistort_enabled)
        )

    async def _source_lens(self, timeout: Optional[float]) -> Optional[str]:
        """
        Best effort: sony-remote's ``get_status`` reports the mounted lens;
        the ptp (Canon) model has no such command. Only asked when a
        calibration is in play, and a failure just leaves the lens unchecked.
        """
        status = await self._refresh_source_status(timeout)
        lens = status.get("lens")
        return str(lens) if lens else None

    def _undistort_plan(
        self,
        opts: Mapping[str, Any],
        source_meta: Optional[Mapping[str, Any]] = None,
        *,
        active: bool = True,
    ) -> Tuple[Optional[Callable[[np.ndarray], np.ndarray]], Dict[str, ValueTypes]]:
        """
        Decide whether a develop gets undistorted and build the sensor-frame
        hook ``load_linear_rgb`` runs right after the demosaic (before the
        EXIF rotation, WB is already in). Returns ``(transform, info)``:
        ``transform`` is None when nothing applies; ``info`` is the audit
        trail merged into the response and sidecar, filled in by the hook as
        the frame decodes.

        The hook runs the match check with the decoded size plus whatever is
        known about the shot - ``source_meta`` from the capture response, or
        ``zoom_position`` / ``focus_position`` / ``lens`` passed in ``opts``.
        A size mismatch is always an error (the maps cannot apply); the rest
        warn, or error under ``strict_calibration_match``. Nothing known ->
        logged as not checked rather than failing.
        """
        info: Dict[str, ValueTypes] = {"undistorted": False, "lateral_ca_corrected": False}
        if self._undistorter is None or self._calibration is None:
            return None, info
        calib = self._calibration
        info["calibration"] = {
            "path": self._calibration_path,
            "created_at": calib.meta.get("created_at"),
            "rms_reprojection_px": calib.quality_meta().get("rms_reprojection_px"),
            "sha256": self._calibration_sha256,
        }
        info["calibration_warnings"] = []
        if not active or not self._undistort_wanted(opts):
            return None, info

        meta: Dict[str, Any] = {
            k: v for k, v in (source_meta or {}).items() if v is not None
        }
        for key in ("zoom_position", "focus_position", "lens"):
            if opts.get(key) is not None:
                meta[key] = opts[key]
        undistorter = self._undistorter
        strict = self._strict_calibration_match
        logger = self.logger

        def _int(value: Any) -> Optional[int]:
            return None if value is None else int(value)

        def transform(img: np.ndarray) -> np.ndarray:
            h, w = img.shape[:2]
            size_problem = calib.check_match(image_size=(w, h))
            if size_problem:
                raise CalibrationMismatch(size_problem[0])
            warnings = calib.check_match(
                image_size=None,
                lens=meta.get("lens"),
                zoom_position=_int(meta.get("zoom_position")),
                focus_position=_int(meta.get("focus_position")),
            )
            if warnings and strict:
                raise CalibrationMismatch(
                    "strict_calibration_match: " + "; ".join(warnings)
                )
            for message in warnings:
                logger.warning(f"distortion calibration mismatch: {message}")
            checked = any(meta.get(k) is not None for k in ("zoom_position", "focus_position", "lens"))
            if not checked:
                logger.info(
                    "distortion calibration metadata not checked for this develop "
                    "(no zoom/focus/lens reported); frame size matched"
                )
            info["calibration_match_checked"] = checked
            info["calibration_warnings"] = list(warnings)
            out = undistorter.apply(img)
            info["undistorted"] = True
            info["lateral_ca_corrected"] = undistorter.corrects_lateral_ca
            return out

        return transform, info

    @staticmethod
    def _parse_crop(
        raw: Any,
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Validate a ``crop`` option into a normalized (x, y, w, h) tuple, or
        ``None`` for "no crop". Accepts the {"x","y","w","h"} mapping the webapp
        sends or a 4-element sequence.

        A crop that covers the whole frame is normalized away to ``None`` so the
        no-op case skips the crop path entirely. Anything malformed raises rather
        than silently developing an unexpected region - a wrong crop is invisible
        in the response but wrong on disk.
        """
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            missing = [k for k in ("x", "y", "w", "h") if k not in raw]
            if missing:
                raise ValueError(
                    f"`crop` is missing {missing}; it needs all of x, y, w, h "
                    "as fractions of the frame (0-1, top-left origin)"
                )
            values = [raw["x"], raw["y"], raw["w"], raw["h"]]
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            if len(raw) != 4:
                raise ValueError(
                    f"`crop` as a list needs exactly 4 values [x, y, w, h], got {len(raw)}"
                )
            values = list(raw)
        else:
            raise ValueError(
                f"`crop` must be an object with x/y/w/h or a 4-element list, "
                f"got {type(raw).__name__}"
            )

        try:
            x, y, w, h = (float(v) for v in values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"`crop` values must be numbers: {exc}") from exc

        if w <= 0 or h <= 0:
            raise ValueError(
                f"`crop` width and height must be positive, got w={w}, h={h}"
            )
        # Tolerate float dust from the browser's normalized rect, but reject a
        # rect that genuinely runs off the frame.
        eps = 1e-6
        if x < -eps or y < -eps or x + w > 1 + eps or y + h > 1 + eps:
            raise ValueError(
                f"`crop` must lie within the frame as fractions of 0-1, got "
                f"x={x}, y={y}, w={w}, h={h}"
            )
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, 1.0 - x), min(h, 1.0 - y)
        if (x, y, w, h) == (0.0, 0.0, 1.0, 1.0):
            return None
        return (x, y, w, h)

    # ------------------------------------------------------------------
    # The wrapped camera: identity, capture directory, file format
    # ------------------------------------------------------------------

    def _schedule_source_probe(self) -> None:
        """Kick off the startup ``get_status`` probe without blocking
        ``reconfigure``. With no running loop (a component built by hand in a
        test) there is nothing to schedule on."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        # Held on self: the loop only keeps a weak reference to a task, so an
        # unreferenced probe could be collected before it runs.
        self._source_probe_task = loop.create_task(self._probe_source_status())

    async def _probe_source_status(self) -> None:
        """Startup: learn the wrapped camera's model and capture directory, and
        warn when this component's ``output_dir`` is that same directory."""
        status = await self._refresh_source_status(timeout=10.0)
        capture_dir = status.get("capture_dir")
        if capture_dir:
            self._warn_if_output_dir_is_capture_dir(str(capture_dir), "its `get_status`")

    async def _refresh_source_status(self, timeout: Optional[float]) -> Dict[str, Any]:
        """Best effort ``get_status`` on the source (sony-remote answers it, the
        ptp model does not). Caches the last good answer; a failure leaves the
        cache alone and returns it."""
        try:
            resp = await self._source_call(
                "get_status",
                lambda: self.camera.do_command({"get_status": {}}, timeout=timeout),
            )
        except Exception as exc:  # noqa: BLE001 - optional metadata
            self.logger.debug(f"source camera get_status unavailable: {exc}")
            return self._source_status
        status = resp.get("get_status", resp) if isinstance(resp, Mapping) else {}
        if isinstance(status, Mapping):
            self._source_status = dict(status)
        return self._source_status

    def _source_label(self) -> str:
        """The wrapped camera as an operator knows it: the component name, plus
        the model its ``get_status`` reported once that has been read."""
        name = getattr(self.camera, "name", None)
        label = f"`{name}`" if name else "the source camera"
        model = self._source_status.get("model")
        return f"{label} ({model})" if model else label

    def _missing_file_error(self, path: str) -> FileNotFoundError:
        """The error for a source file that is no longer on disk, naming the
        two things that remove files behind this component's back."""
        return FileNotFoundError(
            f"{path} is not on disk. It may have been deleted by another "
            f"component's `delete_after_upload`, or pruned by the retention of "
            f"the wrapped camera {self._source_label()} (`retention_max_files` "
            f"removes the oldest stills in its capture directory); if it was "
            f"captured just now, check that the camera and this component "
            f"run on the same machine"
        )

    async def _source_file_format(
        self, meta: Any, timeout: Optional[float]
    ) -> Optional[str]:
        """What the source shoots: ``settings.file_format`` from its response
        when it carries one (sony-remote's ``capture``), else a best-effort
        ``get_settings``. None when the source exposes neither (the ptp model),
        which skips the extension check rather than failing the capture."""
        fmt = _file_format_of(meta)
        if fmt:
            return fmt
        try:
            resp = await self._source_call(
                "get_settings",
                lambda: self.camera.do_command({"get_settings": {}}, timeout=timeout),
            )
        except Exception as exc:  # noqa: BLE001 - optional metadata
            self.logger.debug(
                f"source camera get_settings unavailable; file_format not checked: {exc}"
            )
            return None
        settings = resp.get("get_settings", resp) if isinstance(resp, Mapping) else {}
        fmt = settings.get("file_format") if isinstance(settings, Mapping) else None
        return str(fmt).lower() if fmt else None

    @staticmethod
    def _check_source_format(path: str, file_format: Optional[str]) -> None:
        """Refuse a returned still whose extension contradicts a RAW
        ``file_format`` - the developed JPEG that once came back in place of
        the .ARW. Unknown format: nothing to check against."""
        if not _format_expects_raw(file_format) or is_raw(path):
            return
        ext = os.path.splitext(path)[1]
        raise SourceFormatMismatch(
            f"source camera returned {os.path.basename(path)} but file_format is "
            f"{file_format}: expected a RAW ({', '.join(RAW_EXTS)}), got "
            f"{ext or 'a file without an extension'}; refusing to develop it - "
            f"retake the shot"
        )

    def _log_develop_source(self, path: str, what: str) -> None:
        """One info line per develop naming the source file and its extension,
        so a wrong-format still is visible in the machine log at a glance."""
        ext = os.path.splitext(path)[1].lower()
        self.logger.info(
            f"{what}: developing {path} (extension {ext or 'none'}, "
            f"{'RAW' if is_raw(path) else 'not RAW'})"
        )

    def _warn_if_output_dir_is_capture_dir(self, capture_dir: str, how: str) -> None:
        """Warn (once) when ``output_dir`` is the directory the wrapped camera
        writes its stills to. Exports mixed in with the stills are what its
        retention prunes and what a directory-diffing capture can hand back in
        place of the RAW."""
        if not self._output_dir or self._output_dir_collision_warned or not capture_dir:
            return
        if os.path.realpath(self._output_dir) != os.path.realpath(capture_dir):
            return
        self._output_dir_collision_warned = True
        self.logger.warning(
            f"`output_dir` {self._output_dir} is the wrapped camera "
            f"{self._source_label()}'s capture directory (per {how}): exports "
            f"will land among its stills, where its retention can prune them and "
            f"a capture that finds new files by diffing the directory can return "
            f"an export instead of the RAW; give `output_dir` a directory of its own"
        )

    def _close_data_client(self) -> None:
        """Close the cached cloud channel, if one was ever dialed. Idempotent."""
        # getattr: on the first reconfigure the attribute doesn't exist yet.
        client = getattr(self, "_data_client", None)
        self._data_client = None
        if client is None:
            return
        try:
            client._channel.close()
        except Exception as exc:
            self.logger.debug(f"Closing app.viam.com channel failed: {exc}")

    def _retire_data_client(self) -> None:
        """Stop handing out the cached cloud channel so the next
        ``_get_data_client`` dials a fresh one, but close the old channel only
        later: another upload (a second submit job) may still be streaming on
        it, and closing it now would fail that upload too."""
        client = getattr(self, "_data_client", None)
        self._data_client = None
        if client is None:
            return

        def _close_old() -> None:
            try:
                client._channel.close()
            except Exception as exc:
                self.logger.debug(f"Closing retired app.viam.com channel failed: {exc}")

        # Long enough for any upload already on it to finish or time out.
        asyncio.get_running_loop().call_later(self._upload_file_timeout_s + 30, _close_old)

    async def _get_data_client(self) -> DataClient:
        """
        Lazily build (and cache) a cloud ``DataClient`` from the API key Viam
        injects into the module process (``VIAM_API_KEY`` / ``VIAM_API_KEY_ID``).

        We dial the app channel directly rather than via
        ``ViamClient.create_from_env_vars``: in viam-sdk 0.77.0 that path
        authenticates the channel inside ``_dial_app`` and then authenticates a
        *second* time, which the server rejects with "already authenticated;
        cannot re-authenticate". ``_dial_app`` alone performs the single, correct
        auth, and the resulting channel carries the bearer token we hand to the
        ``DataClient``.
        """
        if self._data_client is not None:
            return self._data_client
        api_key = os.environ.get("VIAM_API_KEY")
        api_key_id = os.environ.get("VIAM_API_KEY_ID")
        if not api_key or not api_key_id:
            raise ValueError(
                "`upload` could not authenticate: VIAM_API_KEY / VIAM_API_KEY_ID "
                "were not present in the module environment. This requires "
                "running on a cloud-connected machine."
            )
        dial_options = DialOptions(
            credentials=Credentials(type="api-key", payload=api_key),
            auth_entity=api_key_id,
        )
        self.logger.info(
            "`upload` authenticating to app.viam.com "
            f"(dial timeout {self._upload_dial_timeout_s:.0f}s)"
        )
        t_dial = time.perf_counter()
        dial_task = asyncio.ensure_future(_dial_app("app.viam.com", dial_options))
        try:
            channel = await asyncio.wait_for(
                dial_task,
                timeout=self._upload_dial_timeout_s,
            )
        except asyncio.TimeoutError as exc:
            # wait_for cancels the dial, but the dial can complete in the race
            # window before the cancel lands; close that channel rather than
            # leak it (grpclib logs "Unclosed connection" to stderr on GC).
            if dial_task.done() and not dial_task.cancelled() and dial_task.exception() is None:
                dial_task.result().close()
            raise TimeoutError(
                f"`upload` timed out after {self._upload_dial_timeout_s:.0f}s "
                "dialing app.viam.com to authenticate — the machine may be "
                "offline or unable to reach the cloud."
            ) from exc
        self.logger.info(
            f"`upload` authenticated in {time.perf_counter() - t_dial:.2f}s"
        )
        metadata = getattr(channel, "_metadata", {})
        self._data_client = DataClient(channel, metadata)
        return self._data_client

    async def _upload(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Upload files already on disk to Viam, tagged for later retrieval.

        The full-resolution captures (CR3 + the rendered TIFF/JPEG exports + the
        JSON sidecar) live on this machine's filesystem; this ships them straight
        to the cloud so they never have to travel back through the browser. The
        webapp passes every path that shares a capture's filename stem, so a
        single selected shot uploads as a complete set under one SKU tag.

        ``opts``:
          ``paths``               list of file paths on disk to upload (required)
          ``tags``                tags to attach to every uploaded file (e.g. SKU)
          ``name``                operator-chosen file name stem (no dir, no
                                  extension) that replaces the camera capture
                                  stem on every file in this set; each file keeps
                                  its full post-stem suffix (``_16.png``,
                                  ``.cr3``, ``.json``, ...). When absent, the
                                  camera's on-disk basename is used.
          ``part_id``             override the configured / env machine part id
          ``component_name``      camera name to associate the data with (optional)
          ``delete_after_upload`` override the config attribute: remove each
                                  local file once its upload succeeds (failed
                                  uploads keep their files for retry)

        A file whose upload fails with UNAVAILABLE or a reset stream is tried
        again (``UPLOAD_RETRY_BACKOFF_S``) before it is reported; each
        ``failed`` entry is ``{"path", "error", "attempts"}``.

        ``uploaded_ids`` in the response maps each uploaded path to its Viam
        binary data id.
        """
        raw_paths = opts.get("paths") or []
        if not raw_paths:
            raise ValueError("`upload` needs a non-empty `paths` list")
        paths = [str(p) for p in raw_paths]
        tags = [str(t) for t in (opts.get("tags") or [])]
        delete_after = bool(opts.get("delete_after_upload", self._delete_after_upload))

        name = opts.get("name")
        name = str(name) if name else None      # falsy/empty -> keep current behavior
        # All paths in one upload call share the capture stem (e.g. "IMG_0042").
        # commonprefix over splitext-stems lands cleanly on the bare stem even
        # when _16 variants and a .json sidecar are mixed in - a basename-level
        # commonprefix would land mid-token on extension-only sets.
        capture_stem = (
            os.path.commonprefix([os.path.splitext(os.path.basename(p))[0] for p in paths])
            if name else None
        )

        part_id = opts.get("part_id") or self._part_id
        if not part_id:
            raise ValueError(
                "no part id available for upload; set `part_id` in config or pass "
                "it in the command (VIAM_MACHINE_PART_ID was not set)"
            )
        component_name = opts.get("component_name") or self.name

        data_client = await self._get_data_client()

        uploaded: List[str] = []
        # Where each file landed in Viam Data: {path: binary data id}. A
        # caller needs the id to do anything further with the cloud copy,
        # such as making a signed download link for it.
        uploaded_ids: Dict[str, str] = {}
        failed: List[Dict[str, Any]] = []
        max_attempts = len(UPLOAD_RETRY_BACKOFF_S) + 1
        for i, path in enumerate(paths):
            attempt = 0
            try:
                size = os.path.getsize(path)
                file_name = (
                    self._renamed_basename(path, name, capture_stem)
                    if name else None
                )
                while True:
                    attempt += 1
                    self.logger.info(
                        f"uploading {os.path.basename(path)} ({size / 1e6:.1f} MB) "
                        f"[{i + 1}/{len(paths)}] (timeout {self._upload_file_timeout_s:.0f}s)"
                        + (f" (try {attempt}/{max_attempts})" if attempt > 1 else "")
                    )
                    t_upload = time.perf_counter()
                    try:
                        # Each try gets its own per-file deadline.
                        binary_data_id = await asyncio.wait_for(
                            self._file_upload_chunked(
                                data_client,
                                path,
                                part_id=str(part_id),
                                component_name=str(component_name),
                                tags=tags or None,
                                file_name=file_name,
                            ),
                            timeout=self._upload_file_timeout_s,
                        )
                        break
                    except Exception as exc:  # noqa: BLE001 - classified below
                        if attempt >= max_attempts or not _is_transient_upload_error(exc):
                            raise
                        wait_s = UPLOAD_RETRY_BACKOFF_S[attempt - 1]
                        self.logger.warning(
                            f"upload of {os.path.basename(path)} failed on try "
                            f"{attempt}/{max_attempts} ({exc}); retrying in {wait_s:.0f}s"
                        )
                        await asyncio.sleep(wait_s)
                        if attempt + 1 == max_attempts:
                            # Last try: in case the channel itself is broken,
                            # redial app.viam.com rather than reuse it. Retire
                            # (not close) the old one: other uploads may share it.
                            self._retire_data_client()
                            data_client = await self._get_data_client()
                self.logger.info(
                    f"[timing] uploaded {os.path.basename(path)} "
                    f"({size / 1e6:.1f} MB) in {time.perf_counter() - t_upload:.2f}s"
                    + (f" on try {attempt}/{max_attempts}" if attempt > 1 else "")
                )
                uploaded.append(path)
                if binary_data_id:
                    uploaded_ids[path] = str(binary_data_id)
            except asyncio.TimeoutError:
                # File kept for retry — a per-file deadline means one stalled
                # transfer can't wedge the whole submit.
                msg = (
                    f"upload timed out after {self._upload_file_timeout_s:.0f}s"
                )
                self.logger.error(f"failed to upload {path}: {msg}")
                failed.append({"path": path, "error": msg, "attempts": max(attempt, 1)})
            except FileNotFoundError:
                # Gone before we got to it: say who is likely to have taken it
                # rather than echoing a bare "No such file".
                msg = str(self._missing_file_error(path))
                self.logger.error(f"failed to upload {path}: {msg}")
                failed.append({"path": path, "error": msg, "attempts": max(attempt, 1)})
            except Exception as exc:  # noqa: BLE001 - report per-file, keep going
                self.logger.error(
                    f"failed to upload {path} after {attempt} tr"
                    f"{'y' if attempt == 1 else 'ies'}: {exc}"
                )
                failed.append({"path": path, "error": str(exc), "attempts": max(attempt, 1)})

        deleted: List[str] = []
        if delete_after:
            for path in uploaded:
                try:
                    os.remove(path)
                    deleted.append(path)
                except OSError as exc:
                    # The upload itself succeeded - don't let a cleanup
                    # hiccup mark the file as failed.
                    self.logger.warning(f"uploaded but could not delete {path}: {exc}")

        self.logger.info(
            f"uploaded {len(uploaded)}/{len(paths)} file(s)"
            + (f" with tags {tags}" if tags else "")
            + (f", deleted {len(deleted)} local cop(ies)" if delete_after else "")
        )
        return {
            "uploaded": uploaded,
            "uploaded_ids": uploaded_ids,
            "count": len(uploaded),
            "failed": failed,
            "deleted": deleted,
        }

    def _delete_local(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Delete files from this machine's disk - the cleanup half of the studio
        flow. Captures the operator skipped (never developed or uploaded) have
        no other exit path and would otherwise accumulate in the download dir
        forever; the webapp sends their paths here at submit time.

        Guarded: only files inside the configured ``output_dir`` - or inside
        the wrapped camera's capture directory, when its ``get_status`` reports
        one - may be deleted, so a caller can't reach arbitrary paths on the
        host. The second root is what lets the webapp discard a RAW the source
        wrote to its own directory when ``output_dir`` is (as it should be) a
        different one. Requires ``output_dir`` to be set (without it there is
        no boundary to enforce).

        ``opts``:
          ``paths``  list of file paths to delete (required)

        Already-missing files are reported in ``missing`` rather than treated
        as errors, so retried cleanups stay idempotent.
        """
        raw_paths = opts.get("paths") or []
        if not raw_paths:
            raise ValueError("`delete` needs a non-empty `paths` list")
        if not self._output_dir:
            raise ValueError(
                "`delete` requires `output_dir` to be configured: it only "
                "removes files inside that directory"
            )
        roots = [os.path.realpath(self._output_dir)]
        capture_dir = self._source_status.get("capture_dir")
        if capture_dir:
            roots.append(os.path.realpath(str(capture_dir)))
        allowed = " or ".join(dict.fromkeys(roots))

        deleted: List[str] = []
        missing: List[str] = []
        failed: List[Dict[str, str]] = []
        for raw in raw_paths:
            path = str(raw)
            # realpath also resolves symlinks, so a link inside output_dir
            # pointing elsewhere can't smuggle a delete outside the boundary.
            real = os.path.realpath(path)
            if not any(os.path.commonpath([real, root]) == root for root in roots):
                self.logger.warning(
                    f"refusing to delete outside output_dir / capture_dir: {path}"
                )
                failed.append(
                    {"path": path, "error": f"outside output_dir {allowed}"}
                )
                continue
            try:
                os.remove(real)
                deleted.append(path)
            except FileNotFoundError:
                missing.append(path)
            except OSError as exc:
                self.logger.error(f"failed to delete {path}: {exc}")
                failed.append({"path": path, "error": str(exc)})

        self.logger.info(
            f"deleted {len(deleted)}/{len(raw_paths)} local file(s)"
            + (f", {len(missing)} already gone" if missing else "")
        )
        return {
            "deleted": deleted,
            "count": len(deleted),
            "missing": missing,
            "failed": failed,
        }

    @staticmethod
    async def _file_upload_chunked(
        data_client: DataClient,
        path: str,
        *,
        part_id: str,
        component_name: str,
        tags: Optional[List[str]],
        file_name: Optional[str] = None,
    ) -> str:
        """
        Stream a file to Viam over the client-streaming FileUpload RPC in
        UPLOAD_CHUNK_BYTES pieces. ``DataClient.file_upload`` sends the whole
        file as one gRPC message, which app.viam.com rejects past 32 MiB -
        silently dropping every CR3 and TIFF from a submit. Chunking also
        keeps a 250 MB TIFF from being held in memory all at once.
        """
        metadata = UploadMetadata(
            part_id=part_id,
            component_type="rdk:component:camera",
            component_name=component_name,
            type=DataType.DATA_TYPE_FILE,
            file_name=file_name or os.path.basename(path),
            file_extension=os.path.splitext(path)[1],  # e.g. ".cr3", ".tif"
            tags=tags,
        )
        async with data_client._data_sync_client.FileUpload.open(  # noqa: SLF001
            metadata=data_client._metadata  # noqa: SLF001
        ) as stream:
            await stream.send_message(FileUploadRequest(metadata=metadata))
            with open(path, "rb") as f:
                chunk = f.read(UPLOAD_CHUNK_BYTES)
                while True:
                    next_chunk = f.read(UPLOAD_CHUNK_BYTES)
                    # An empty file still needs one (empty) FileData message.
                    await stream.send_message(
                        FileUploadRequest(file_contents=FileData(data=chunk)),
                        end=not next_chunk,
                    )
                    if not next_chunk:
                        break
                    chunk = next_chunk
            response: Optional[FileUploadResponse] = await stream.recv_message()
            if not response:
                # Raises the appropriate gRPC error for the failed upload.
                await stream.recv_trailing_metadata()
                raise TypeError("FileUpload response cannot be empty")
            return response.binary_data_id

    # ------------------------------------------------------------------
    # Upload naming
    # ------------------------------------------------------------------

    @staticmethod
    def _renamed_basename(
        path: str, name: Optional[str], capture_stem: Optional[str]
    ) -> str:
        """
        Apply the operator-chosen upload ``name`` to one file of a capture set:
        the shared ``capture_stem`` prefix is swapped for ``name``, preserving
        the file's post-stem suffix (``_16.tif``, ``.json``, ...). With no
        ``name`` the on-disk basename is returned unchanged, so every file in
        one upload set ends up named consistently.
        """
        base = os.path.basename(path)
        if not name or capture_stem is None:
            return base
        return name + base[len(capture_stem):]

    # ------------------------------------------------------------------
    # Focus: sharpness measurement and the focus sweep (sharpness.py,
    # focus_sweep.py)
    # ------------------------------------------------------------------

    # Commands that cannot disturb a running sweep: they neither fire the
    # shutter nor move the lens. (`focus_sweep` itself refuses a second
    # sweep with its own, clearer error.)
    _SWEEP_SAFE_COMMANDS = (
        "focus_sweep", "focus_sweep_status", "focus_sweep_cancel", "measure_sharpness",
        "develop", "preview", "upload", "delete", "capture_result",
    )

    def _focus_sweep_running(self) -> bool:
        job = getattr(self, "_focus_sweep", None)
        return job is not None and not job["task"].done()

    def _refuse_during_focus_sweep(self, command: Mapping[str, Any]) -> None:
        """While a sweep drives the camera, refuse anything else that would:
        a capture would be shot at a sweep focus position, and a focus or
        zoom move would corrupt the sweep. Read-only ``get_*`` commands
        forwarded to the source are let through. Only guards commands that
        come through this component - one sent straight to the source
        camera can't be stopped here."""
        if not self._focus_sweep_running():
            return
        names = [
            str(command.get("command")) if key == "command" else str(key)
            for key in command
        ]
        blocked = [
            n for n in names
            if n not in self._SWEEP_SAFE_COMMANDS and not n.startswith("get_")
        ]
        if blocked:
            raise RuntimeError(
                f"focus sweep {self._focus_sweep['id']} is driving the camera "
                f"(phase: {self._focus_sweep['sweeper'].phase}); {blocked} refused "
                f"until it finishes - poll `focus_sweep_status`, or stop it "
                f"with `focus_sweep_cancel`"
            )

    #: Forwarded commands that move the lens some other way than to a known
    #: position: after one, no shot can be checked until the next
    #: ``set_focus_position``.
    _FOCUS_FORGETTING_COMMANDS = (
        "autofocus_once", "focus_near_far", "home_focus", "set_property_raw",
        "zoom_preset_load", "trace_focus_read",
    )
    # Focus-check defaults until reconfigure sets them from the config.
    _raw_focus_table = FocusTable.from_config(None)
    _raw_focus_tolerance: float = DEFAULT_RAW_FOCUS_TOLERANCE
    _requested_focus: Optional[int] = None

    def _note_focus_command(self, command: Mapping[str, Any]) -> None:
        """Remember the target of a forwarded ``set_focus_position`` - hit or
        miss, it is what the next shots should have been focused at - and
        forget it after anything else that moves focus."""
        names = {str(command["command"])} if "command" in command else set(command)
        if "set_focus_position" in names:
            args = command.get("set_focus_position")
            if not isinstance(args, Mapping):
                args = command
            position = args.get("position")
            self._requested_focus = (
                int(position) if isinstance(position, (int, float)) else None
            )
        elif names & set(self._FOCUS_FORGETTING_COMMANDS):
            self._requested_focus = None

    async def _focus_check(
        self, path: str, requested: Optional[int], label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Check one shot's RAW focus byte against its requested focus
        position (raw_focus.check_focus), warning when it missed."""
        try:
            raw = await asyncio.to_thread(read_raw_focus, path)
        except OSError as exc:
            return {"status": "unchecked", "reason": f"could not read {path}: {exc}",
                    "requested_position": requested}
        check = check_focus(raw, requested, self._raw_focus_table, self._raw_focus_tolerance)
        if check["status"] == "missed":
            self.logger.warning(
                f"{label or os.path.basename(path)}: lens focus in the RAW is "
                f"{check['focus_position2']}, but focus position {requested} should "
                f"give about {check['expected_focus_position2']:.0f} at "
                f"{check['focal_length_mm']:g} mm ({check['delta']:+.0f} steps); "
                f"this shot was likely taken out of focus"
            )
        return check

    async def _measure_sharpness(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Slanted-edge MTF50 of a checkerboard frame already on disk.

        ``opts``:
          ``path``     RAW (or image) file to measure (required)
          ``pattern``  checkerboard inner corners, ``"11x8"`` or ``[11, 8]``,
                       or ``"colorchecker"`` (required)
          ``edges``    true to include every edge's result, not just the summary
        """
        path = opts.get("path")
        if not path:
            raise ValueError("`measure_sharpness` needs a `path`")
        path = str(path)
        if not os.path.exists(path):
            raise self._missing_file_error(path)
        pattern = coerce_pattern(opts.get("pattern"))
        result, _ = await asyncio.to_thread(
            analyze_raw, path, pattern, demosaic=self._demosaic
        )
        out: Dict[str, Any] = result.summary()
        raw_focus = await asyncio.to_thread(read_raw_focus, path)
        if raw_focus is not None:
            out["focus_position2"] = raw_focus.focus_position2
            out["focal_length_mm"] = raw_focus.focal_length_mm
        if opts.get("edges"):
            out["edges"] = [
                {"kind": e.kind, "center": list(e.center), "angle_deg": e.angle_deg,
                 "mtf50": e.mtf50, "error": e.error}
                for e in result.edges
            ]
        return json.loads(json.dumps(out, default=_focus_jsonable))

    def _start_focus_sweep(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Start a focus sweep on the source camera in the background and return
        at once; poll ``focus_sweep_status`` for progress and the result. See
        focus_sweep.py for the phases. Options are the CLI's settings
        (``pattern`` required; ``start``, ``stop``, ``coarse_step``,
        ``fine_step``, ``repeat``, ``compare``, ``approach_margin``,
        ``tolerance``, ``leave_at_best``, ``out_dir``, ``copy_to``, timeouts).
        The manifest goes to ``out_dir``, by default
        ``<output_dir>/focus_sweeps/<timestamp>``.
        """
        if self._focus_sweep_running():
            raise RuntimeError(
                f"focus sweep {self._focus_sweep['id']} is already running; "
                f"poll `focus_sweep_status` or stop it with `focus_sweep_cancel`"
            )
        args = options_from_command(opts)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if args.out_dir is None:
            base = self._output_dir or os.environ.get("VIAM_MODULE_DATA") or os.getcwd()
            args.out_dir = os.path.join(base, "focus_sweeps", stamp)
        sweep_id = f"sweep-{stamp}"
        sweeper = Sweeper(
            args, cam=self.camera,
            log=lambda msg: self.logger.info(f"[{sweep_id}] {msg.strip()}"),
        )

        async def _run() -> int:
            try:
                return await sweeper.execute()
            except Exception as exc:  # noqa: BLE001 - kept for the status call
                self.logger.error(f"[{sweep_id}] focus sweep failed: {exc}")
                raise

        self._focus_sweep = {
            "id": sweep_id,
            "task": asyncio.create_task(_run()),
            "sweeper": sweeper,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return {
            "id": sweep_id,
            "status": "running",
            "out_dir": args.out_dir,
            "manifest_path": os.path.join(args.out_dir, FOCUS_SWEEP_MANIFEST),
            "plan": {
                "coarse": coarse_positions(args.start, args.stop, args.coarse_step),
                "fine_step": args.fine_step,
                "fine_half_span": 2 * args.coarse_step,
                "repeat_each_side": args.repeat,
                "compare": list(args.compare),
            },
        }

    async def _focus_sweep_status(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """
        Progress and, once finished, the result of the current (or last)
        focus sweep. ``wait_sec`` blocks up to that long for it to finish.
        ``status``: running | done | cancelled | failed (or none, when no
        sweep has run since the module started).
        """
        job = getattr(self, "_focus_sweep", None)
        if job is None:
            return {"status": "none"}
        if opts.get("id") and opts["id"] != job["id"]:
            raise ValueError(f"unknown focus sweep id {opts['id']!r}; the last one is {job['id']!r}")
        task, sweeper = job["task"], job["sweeper"]
        wait_sec = float(opts.get("wait_sec", 0) or 0)
        if wait_sec > 0 and not task.done():
            await asyncio.wait({task}, timeout=wait_sec)

        out: Dict[str, Any] = {
            "id": job["id"],
            "started_at": job["started_at"],
            "phase": sweeper.phase,
            "frames": len(sweeper.records),
            "manifest_path": os.path.join(sweeper.args.out_dir, FOCUS_SWEEP_MANIFEST),
            "rows": frame_rows(sweeper.records),
        }
        if not task.done():
            out["status"] = "running"
            peak = peak_of([r for r in sweeper.records if r.get("phase") in ("coarse", "fine")])
            if peak is not None:
                out["best_so_far"] = round(peak.best_position)
        elif task.cancelled() or sweeper.manifest.get("interrupted"):
            out["status"] = "cancelled"
        elif task.exception() is not None:
            out["status"] = "failed"
            out["error"] = f"{type(task.exception()).__name__}: {task.exception()}"
        elif sweeper.manifest.get("aborted"):
            out["status"] = "failed"
            out["error"] = sweeper.manifest["aborted"]
        else:
            out["status"] = "done"
        if task.done():
            out["peak"] = sweeper.manifest.get("peak")
            out["repeat"] = sweeper.manifest.get("repeat")
            out["report"] = sweeper.report_text
        return json.loads(json.dumps(out, default=_focus_jsonable))

    async def _focus_sweep_cancel(self, opts: Mapping[str, Any]) -> Mapping[str, ValueTypes]:
        """Stop the running sweep. It still restores focus and writes its
        manifest; ``wait_sec`` (default 60) waits for that clean-up."""
        if not self._focus_sweep_running():
            return {"status": "not_running"}
        job = self._focus_sweep
        job["task"].cancel()
        await asyncio.wait({job["task"]}, timeout=float(opts.get("wait_sec", 60)))
        return await self._focus_sweep_status({})

    async def get_geometries(
        self, *, extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Sequence[Geometry]:
        return await self._source_call(
            "get_geometries",
            lambda: self.camera.get_geometries(extra=extra, timeout=timeout),
        )

    async def close(self):
        job = getattr(self, "_focus_sweep", None)
        if job is not None and not job["task"].done():
            # Cancelling runs the sweep's own clean-up (focus restored,
            # manifest written); give it a moment to finish that.
            job["task"].cancel()
            await asyncio.wait({job["task"]}, timeout=30)
        uploads = set(getattr(self, "_calibration_uploads", ()))
        if uploads:
            # Let an in-flight calibration-shot upload finish before the data
            # client goes; past the per-file timeout it is abandoned (the file
            # stays on disk).
            await asyncio.wait(uploads, timeout=self._upload_file_timeout_s)
        self._close_data_client()

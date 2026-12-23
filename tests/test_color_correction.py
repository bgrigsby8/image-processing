"""Tests for color correction: the calibration math (CCM fitting, application,
patch sampling, chart orientation) and the ColorCorrection component's
DoCommands (capture / develop / preview / calibrate_color / upload / delete).

No viam-server, no camera hardware, no cloud: the component is built directly
and driven against fake source cameras and a fake upload stream.
"""

import numpy as np
import pytest

from models.calibration import (
    ChartOutOfFrame,
    _oriented_chart_grid,
    _OUT_OF_GAMUT,
    CCM_FIT_WEIGHTS,
    REFERENCE_SRGB,
    ColorCorrector,
    PatchSampler,
    _fit_ccm,
    _neutral_brightness_report,
    _order_corners,
    delta_e76,
)
from models.image_io import linear_to_srgb, srgb_to_linear


# ---------------------------------------------------------------------------
# _fit_ccm
# ---------------------------------------------------------------------------

def test_fit_ccm_recovers_known_matrix():
    """If reference = measured @ A.T exactly, the fit must recover A."""
    rng = np.random.default_rng(42)
    measured = rng.uniform(0.05, 0.9, size=(24, 3)).astype(np.float32)
    a = np.array(
        [[1.2, -0.1, 0.05],
         [-0.08, 1.1, -0.02],
         [0.03, -0.15, 1.3]],
        dtype=np.float32,
    )
    reference = measured @ a.T
    ccm = _fit_ccm(measured, reference)
    assert np.allclose(ccm, a, atol=1e-4)


def test_fit_ccm_identity_when_measured_equals_reference():
    reference = srgb_to_linear(REFERENCE_SRGB)
    ccm = _fit_ccm(reference, reference)
    assert np.allclose(ccm, np.eye(3), atol=1e-4)
    # An exactly-consistent system is exactly solvable under any weighting.
    ccm_w = _fit_ccm(reference, reference, weights=CCM_FIT_WEIGHTS)
    assert np.allclose(ccm_w, np.eye(3), atol=1e-4)


def test_fit_ccm_honors_weights():
    """Rows with (near-)zero weight must not influence the fit: give half the
    patches targets from matrix A and half from matrix B, weight A's half
    heavily, and the fit must land on A."""
    rng = np.random.default_rng(7)
    measured = rng.uniform(0.05, 0.9, size=(24, 3)).astype(np.float32)
    a = np.diag([1.2, 1.0, 0.8]).astype(np.float32)
    b = np.diag([0.7, 1.0, 1.4]).astype(np.float32)
    reference = np.vstack([measured[:12] @ a.T, measured[12:] @ b.T])
    weights = np.array([1000.0] * 12 + [1e-6] * 12)
    ccm = _fit_ccm(measured, reference, weights=weights)
    assert np.allclose(ccm, a, atol=1e-2)


def test_ccm_fit_weights_emphasize_shadows_and_downweight_out_of_gamut():
    assert CCM_FIT_WEIGHTS.shape == (24,)
    assert np.all(CCM_FIT_WEIGHTS > 0)
    # Dark patches carry more weight than bright ones (~1/Y): Black 2 (23)
    # over White 9.5 (18), Dark Skin (0) over Light Skin (1).
    assert CCM_FIT_WEIGHTS[23] > CCM_FIT_WEIGHTS[18]
    assert CCM_FIT_WEIGHTS[0] > CCM_FIT_WEIGHTS[1]
    # Cyan (17) falls outside sRGB on the post-2014 chart (the only patch that
    # does), so its clipped reference target is an approximation and must be
    # down-weighted vs. its Y alone.
    assert _OUT_OF_GAMUT[17]
    assert _OUT_OF_GAMUT.sum() == 1
    assert CCM_FIT_WEIGHTS[17] < CCM_FIT_WEIGHTS[13]  # cyan << similar-Y green


# ---------------------------------------------------------------------------
# delta_e76
# ---------------------------------------------------------------------------

def test_delta_e76_is_zero_for_identical_colors():
    ref = srgb_to_linear(REFERENCE_SRGB)
    assert np.allclose(delta_e76(ref, ref), 0.0, atol=1e-9)


def test_delta_e76_matches_known_lab_values():
    """White (L*=100) vs 18% gray (L*~49.5): a pure-lightness pair with a
    textbook delta-E, exercising the Lab conversion end to end."""
    white = np.array([[1.0, 1.0, 1.0]])
    gray18 = np.array([[0.18, 0.18, 0.18]])
    assert delta_e76(white, gray18)[0] == pytest.approx(50.5, abs=0.2)
    # Symmetric, and neutral pairs have no a*/b* component to inflate it.
    assert delta_e76(gray18, white)[0] == pytest.approx(50.5, abs=0.2)


# ---------------------------------------------------------------------------
# ColorCorrector
# ---------------------------------------------------------------------------

def test_corrector_rejects_bad_shape():
    with pytest.raises(ValueError, match="3x3"):
        ColorCorrector(np.eye(4))


def test_identity_is_noop_passthrough():
    corrector = ColorCorrector.identity()
    assert corrector.is_identity
    img = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    # Identity returns the input object untouched (no gamma round-trip).
    assert corrector.apply_to_rgb(img) is img
    linear = img.astype(np.float32) / 255.0
    assert corrector.apply_to_linear(linear) is linear


def test_apply_to_linear_matches_manual_matmul():
    ccm = np.array(
        [[0.9, 0.1, 0.0],
         [0.0, 1.0, 0.0],
         [0.05, -0.05, 1.0]],
        dtype=np.float32,
    )
    corrector = ColorCorrector(ccm)
    linear = np.random.default_rng(1).uniform(0, 1, (4, 5, 3)).astype(np.float32)
    out = corrector.apply_to_linear(linear)
    expected = (linear.reshape(-1, 3) @ ccm.T).reshape(4, 5, 3)
    assert out.shape == linear.shape
    assert np.allclose(out, expected, atol=1e-6)


def test_apply_to_rgb_round_trips_through_linear():
    """A diagonal gain CCM must scale colors in *linear* light, not sRGB."""
    ccm = np.diag([0.5, 1.0, 1.0]).astype(np.float32)
    corrector = ColorCorrector(ccm)
    img = np.full((4, 4, 3), 188, dtype=np.uint8)
    out = corrector.apply_to_rgb(img)
    expected_r = linear_to_srgb(srgb_to_linear(np.float32(188 / 255.0)) * 0.5) * 255.0
    assert np.allclose(out[..., 0], expected_r, atol=1)
    assert np.allclose(out[..., 1:], 188, atol=1)


def test_apply_to_rgb_clips_to_uint8_range():
    corrector = ColorCorrector(np.diag([3.0, 3.0, 3.0]).astype(np.float32))
    img = np.full((2, 2, 3), 250, dtype=np.uint8)
    out = corrector.apply_to_rgb(img)
    assert out.dtype == np.uint8
    assert out.max() == 255


# ---------------------------------------------------------------------------
# Corner ordering (chart detection geometry)
# ---------------------------------------------------------------------------

def test_order_corners_handles_any_winding():
    tl, tr, br, bl = (10, 20), (200, 25), (205, 150), (8, 145)
    for perm in ([br, tl, bl, tr], [tr, br, tl, bl], [bl, tr, br, tl]):
        ordered = _order_corners(np.array(perm, dtype=np.float32))
        assert np.allclose(ordered, np.array([tl, tr, br, bl], dtype=np.float32))


# ---------------------------------------------------------------------------
# Patch sampling
# ---------------------------------------------------------------------------

def _synthetic_chart(patch_px: int = 60) -> np.ndarray:
    """Render REFERENCE_SRGB as a borderless 4x6 grid filling the frame."""
    rows, cols = 4, 6
    chart8 = (REFERENCE_SRGB * 255.0).round().astype(np.uint8)
    img = np.zeros((rows * patch_px, cols * patch_px, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            img[r * patch_px:(r + 1) * patch_px, c * patch_px:(c + 1) * patch_px] = (
                chart8[r * cols + c]
            )
    return img


def test_sample_at_centers_reads_exact_patches():
    img = _synthetic_chart()
    centers = [(c * 60 + 30, r * 60 + 30) for r in range(4) for c in range(6)]
    measured = PatchSampler.sample_at_centers(img, centers)
    assert measured.shape == (24, 3)
    assert np.allclose(measured, srgb_to_linear(REFERENCE_SRGB), atol=0.005)


def test_sample_at_centers_clamps_at_edges_and_rejects_outside():
    img = _synthetic_chart()
    # A centre closer to the edge than `radius` clamps to the frame instead of
    # wrapping the slice to the far side of the image (patch 0 = Dark Skin).
    measured = PatchSampler.sample_at_centers(img, [(3, 3)], radius=10)
    assert np.allclose(
        measured[0], srgb_to_linear(REFERENCE_SRGB[0]), atol=0.01
    )
    with pytest.raises(ValueError, match="outside"):
        PatchSampler.sample_at_centers(img, [(-50, -50)], radius=10)


def test_sample_linear_at_centers_clamps_at_edges():
    linear = np.random.default_rng(2).uniform(0, 1, (32, 32, 3)).astype(np.float32)
    # Centers at the very corners must not produce empty slices or wrap around.
    samples = PatchSampler.sample_linear_at_centers(linear, [(0, 0), (31, 31)], radius=10)
    assert samples.shape == (2, 3)
    assert np.all(np.isfinite(samples))


def test_calibrate_from_rgb_on_perfect_chart_is_near_identity():
    """A frame-filling chart at exactly the reference colors needs ~no correction."""
    img = _synthetic_chart()
    centers = [(c * 60 + 30, r * 60 + 30) for r in range(4) for c in range(6)]
    corrector = ColorCorrector.calibrate_from_rgb(img, patch_centers=centers)
    assert np.allclose(corrector.ccm, np.eye(3), atol=0.02)


def test_calibrate_from_rgb_corrects_a_cast():
    """Calibrating on a green-tinted chart yields a CCM that undoes the tint."""
    tint = np.diag([0.8, 1.1, 0.9]).astype(np.float32)
    img = _synthetic_chart()
    tinted_linear = srgb_to_linear(img.astype(np.float32) / 255.0) @ tint.T
    tinted = (linear_to_srgb(tinted_linear) * 255.0).round().astype(np.uint8)

    centers = [(c * 60 + 30, r * 60 + 30) for r in range(4) for c in range(6)]
    corrector = ColorCorrector.calibrate_from_rgb(tinted, patch_centers=centers)
    corrected = corrector.apply_to_rgb(tinted)

    ref8 = (REFERENCE_SRGB * 255.0).round()
    sampled = np.array([corrected[y, x] for x, y in centers], dtype=np.float32)
    assert np.abs(sampled - ref8).mean() < 3.0


def test_neutral_brightness_report_at_nominal_matches_reference():
    """Patches measured at exactly the reference colors read back the reference
    0-255 values. Neutral 6.5 lands at ~161 (the real "After November 2014"
    chart's grey isn't exactly 160 - it's derived from the published xyY)."""
    report = _neutral_brightness_report(srgb_to_linear(REFERENCE_SRGB))
    assert set(report) == {
        "white_9_5", "neutral_8", "neutral_6_5", "neutral_5", "neutral_3_5", "black_2"
    }
    for patch in report.values():
        assert patch["measured"] == pytest.approx(patch["reference"], abs=0.5)
    assert report["neutral_6_5"]["reference"] == pytest.approx(161.4, abs=1.0)


def test_reference_srgb_derived_from_after_nov2014_xyy():
    """REFERENCE_SRGB is computed from the published xyY (After Nov 2014) data,
    not the stale pre-2014 sRGB table."""
    srgb = REFERENCE_SRGB * 255.0
    assert REFERENCE_SRGB.shape == (24, 3)
    assert REFERENCE_SRGB.min() >= 0.0 and REFERENCE_SRGB.max() <= 1.0
    # Neutral row (19-23) stays near-neutral (white carries a slight real warm
    # tint), at ~91%-reflectance white (not 255).
    for idx in range(18, 24):
        r, g, b = srgb[idx]
        assert max(r, g, b) - min(r, g, b) < 6.0
    assert srgb[18].mean() == pytest.approx(245, abs=2)   # white ~245, not 255
    # The post-2014 fix: blue patch (13) red channel ~38, NOT the stale 56.
    assert srgb[12, 0] == pytest.approx(38, abs=3)


def test_neutral_brightness_report_tracks_light_power():
    """A one-stop-under chart reads darker than reference on every patch -
    the readout the user watches while dialing flash power."""
    under = srgb_to_linear(REFERENCE_SRGB) * 0.5
    report = _neutral_brightness_report(under)
    for patch in report.values():
        assert patch["measured"] < patch["reference"]
    # Half the linear light on Neutral 6.5 (0.353 linear) lands around sRGB 117.
    assert 110 < report["neutral_6_5"]["measured"] < 125


# ---------------------------------------------------------------------------
# Orientation-robust chart grid (_oriented_chart_grid)
# ---------------------------------------------------------------------------

def _grid_corners(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return np.array([(0, 0), (w, 0), (w, h), (0, h)], dtype=np.float32)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_oriented_grid_resolves_any_90_degree_rotation(k):
    """A chart rotated k*90deg in frame must still map patches in reference order."""
    img = np.ascontiguousarray(np.rot90(_synthetic_chart(), k))
    detection = _oriented_chart_grid(img, _grid_corners(img))
    assert detection is not None
    assert detection["orientation_score"] > 2.0

    centers = [(int(x), int(y)) for x, y in detection["centers"]]
    measured = PatchSampler.sample_at_centers(img, centers)
    assert np.allclose(measured, srgb_to_linear(REFERENCE_SRGB), atol=0.005)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_oriented_grid_neutral_boxes_land_on_grays(k):
    """The WB boxes must cover Neutral 8 / 6.5 regardless of chart rotation."""
    img = np.ascontiguousarray(np.rot90(_synthetic_chart(), k))
    h, w = img.shape[:2]
    detection = _oriented_chart_grid(img, _grid_corners(img))
    assert detection is not None
    for box, expected in zip(detection["neutral_boxes_norm"], ([200] * 3, [160] * 3)):
        x0, y0, x1, y1 = box
        region = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        assert region.size > 0
        assert np.allclose(np.median(region.reshape(-1, 3), axis=0), expected, atol=2)


def test_oriented_grid_survives_white_balance_cast():
    """A strong channel cast (the wrong-WB case) must not confuse orientation."""
    img = _synthetic_chart()
    cast_linear = srgb_to_linear(img.astype(np.float32) / 255.0) * [0.4, 1.0, 2.2]
    cast = (linear_to_srgb(np.clip(cast_linear, 0, 1)) * 255).round().astype(np.uint8)
    cast = np.ascontiguousarray(np.rot90(cast, 1))

    detection = _oriented_chart_grid(cast, _grid_corners(cast))
    assert detection is not None

    upright = _synthetic_chart()
    upright_detection = _oriented_chart_grid(upright, _grid_corners(upright))
    # Same patch (white) must land at the rotated position of the upright one.
    ux, uy = upright_detection["centers"][18]
    rx, ry = detection["centers"][18]
    # rot90(k=1) maps (x, y) -> (y, W-1-x) where W is the original width
    assert abs(rx - uy) < 1.5 and abs(ry - (upright.shape[1] - 1 - ux)) < 1.5


def test_oriented_grid_rejects_chart_cut_off_by_frame_edge():
    """A detected quad past the frame edge (the lens zoomed in too far) must
    fail with a reframing message, not a bare pixel-coordinate error later.
    Reproduces the Nines-Photographer run whose centre landed at y=-329."""
    img = _synthetic_chart()
    h, w = img.shape[:2]
    box = np.array([(0, -0.3 * h), (w, -0.3 * h), (w, 0.7 * h), (0, 0.7 * h)], dtype=np.float32)
    with pytest.raises(ChartOutOfFrame, match="top edge.*zoom out"):
        _oriented_chart_grid(img, box)
    # Cut off on two sides names both.
    box = np.array([(-0.2 * w, 0), (w, 0), (w, 1.2 * h), (-0.2 * w, 1.2 * h)], dtype=np.float32)
    with pytest.raises(ChartOutOfFrame, match="left and bottom edge"):
        _oriented_chart_grid(img, box)


def test_oriented_grid_tolerates_corners_on_the_frame_edge():
    """The detector's quad may sit a hair past the border of a frame-filling
    chart; that is not "cut off"."""
    img = _synthetic_chart()
    h, w = img.shape[:2]
    slop = 0.005 * min(w, h)
    box = np.array([(-slop, -slop), (w + slop, -slop), (w + slop, h + slop), (-slop, h + slop)], dtype=np.float32)
    detection = _oriented_chart_grid(img, box)
    assert detection is not None
    assert detection["orientation_score"] > 2.0


def test_oriented_grid_scorer_does_not_wrap_around_the_frame():
    """Inside the tolerance, a centre whose sampling window crosses the edge
    must clamp rather than wrap to the far side of the image."""
    img = _synthetic_chart()
    h, w = img.shape[:2]
    slop = 0.009 * min(w, h)
    box = np.array([(0, -slop), (w, -slop), (w, h - slop), (0, h - slop)], dtype=np.float32)
    detection = _oriented_chart_grid(img, box)
    assert detection is not None
    centers = [(int(x), int(y)) for x, y in detection["centers"]]
    measured = PatchSampler.sample_at_centers(img, centers)
    assert np.allclose(measured, srgb_to_linear(REFERENCE_SRGB), atol=0.02)


def test_oriented_grid_rejects_non_chart():
    """A quad over random noise has no orientation that matches the reference."""
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 255, size=(240, 360, 3), dtype=np.uint8)
    assert _oriented_chart_grid(noise, _grid_corners(noise)) is None


# ---------------------------------------------------------------------------
# Deferred capture (`capture` with `defer` + `capture_result`): the pipelined
# flow for rigs that move between shots. Exercised against a fake source
# camera - no viam-server, no hardware.
# ---------------------------------------------------------------------------

import asyncio
import base64
import os

from PIL import Image

from grpclib.exceptions import StreamTerminatedError

from models.color_correction import ColorCorrection, SourceFormatMismatch


class _FakeSource:
    """Fake PTP-style source camera: `trigger` hands back an on-camera path,
    `download` "saves" a file that already exists at `saved_path`."""

    def __init__(self, saved_path, supports_trigger=True, saves_to_disk=True,
                 trigger_error=None):
        self.saved_path = saved_path
        self.supports_trigger = supports_trigger
        self.trigger_error = trigger_error
        self.saves_to_disk = saves_to_disk
        self.commands = []

    # No **kwargs on purpose: this is a *client* call, which only takes
    # timeout. Forwarding server-side kwargs (grpc metadata) must TypeError
    # here like it errors against the real SDK.
    async def do_command(self, command, *, timeout=None):
        self.commands.append(command)
        if "trigger" in command:
            if not self.supports_trigger:
                raise ValueError("no recognized command")
            if self.trigger_error is not None:
                raise self.trigger_error
            return {"trigger": {"path": "/store/DCIM/IMG_0042.PNG",
                                "name": "IMG_0042.PNG"}}
        if "download" in command:
            return {"download": {
                "path": command["download"]["path"],
                "name": "IMG_0042.PNG",
                "saved_to": self.saved_path if self.saves_to_disk else None,
            }}
        if "capture" in command:
            return {"capture": {"saved_to": self.saved_path}}
        if "home_focus" in command:
            return {"home_focus": {"emulated": True, "position": 0}}
        raise ValueError("no recognized command")


def _component(source, output_dir=None):
    cc = ColorCorrection("test-cc")
    cc.camera = source
    cc.corrector = ColorCorrector.identity()
    cc._white_balance = "camera"
    cc._exposure_stops = 0.0
    cc._tone = "none"
    cc._sharpen = "none"
    cc._demosaic = "DHT"
    cc._output_formats = ["tiff16", "jpeg"]
    cc._output_dir = output_dir
    cc._jpeg_quality = 95
    cc._write_sidecar = False
    cc._part_id = None
    cc._data_client = None
    cc._delete_after_upload = False
    cc._upload_calibration_shots = False
    cc._calibration_uploads = set()
    cc._upload_dial_timeout_s = 30.0
    cc._upload_file_timeout_s = 180.0
    cc._pending_captures = {}
    cc._capture_seq = 0
    cc._source_status = {}
    cc._output_dir_collision_warned = False
    # No distortion calibration unless a test installs one (_with_calibration).
    cc._undistorter = None
    cc._undistorter_key = None
    cc._calibration = None
    cc._calibration_path = None
    cc._calibration_sha256 = None
    cc._undistort_enabled = True
    cc._correct_ca = True
    cc._undistort_interpolation = "cubic"
    cc._strict_calibration_match = False
    cc._cache_undistort_maps = True
    return cc


def _write_still(tmp_path):
    p = str(tmp_path / "IMG_0042.PNG")
    Image.fromarray(np.full((8, 8, 3), 120, np.uint8)).save(p, format="PNG")
    return p


def test_deferred_capture_round_trip(tmp_path):
    source = _FakeSource(_write_still(tmp_path))
    cc = _component(source, output_dir=str(tmp_path / "out"))

    async def run():
        ticket = (await cc.do_command({"capture": {"defer": True}}))["capture"]
        assert ticket["status"] == "pending"
        assert ticket["camera_path"] == "/store/DCIM/IMG_0042.PNG"
        result = (await cc.do_command(
            {"capture_result": {"id": ticket["capture_id"], "wait_sec": 30}}
        ))["capture_result"]
        return ticket, result

    ticket, result = asyncio.run(run())
    assert result["status"] == "done"
    assert result["source_path"] == source.saved_path
    assert result["image_base64"]  # preview present
    # The sensor light stats ride along for flash-misfire detection: the
    # still is uniform 120 sRGB (~0.188 linear), nowhere near clipping.
    assert result["sensor_mean_luminance"] == pytest.approx(0.188, abs=0.005)
    assert result["sensor_highlight_fraction"] == 0.0
    # Deferred captures hand off the RAW only - no exports, no sidecar.
    assert "exports" not in result
    # The ticket is collected exactly once.
    with pytest.raises(ValueError, match="unknown capture id"):
        asyncio.run(cc._capture_result({"id": ticket["capture_id"]}))


def test_deferred_capture_requires_trigger_support():
    source = _FakeSource(saved_path=None, supports_trigger=False)
    cc = _component(source)
    with pytest.raises(RuntimeError, match="needs a source camera with a `trigger`"):
        asyncio.run(cc.do_command({"capture": {"defer": True}}))


@pytest.mark.parametrize("error", [
    NotImplementedError("do_command"),
    RuntimeError("<Status.UNIMPLEMENTED: 12>, 'Method not found'"),
    ValueError("unknown command 'trigger'. Supported: capture"),
])
def test_deferred_capture_recognizes_other_missing_command_errors(error):
    source = _FakeSource(saved_path=None, trigger_error=error)
    cc = _component(source)
    with pytest.raises(RuntimeError, match="needs a source camera with a `trigger`"):
        asyncio.run(cc.do_command({"capture": {"defer": True}}))


def test_deferred_capture_passes_a_failed_trigger_through():
    """CONSULT-2301: the source has `trigger` and it timed out. The error must
    carry the source's own text, not claim a missing DoCommand."""
    original = RuntimeError(
        "CaptureTimeoutError - [timeout] no file appeared in /home/viam/images "
        "within the capture timeout"
    )
    source = _FakeSource(saved_path=None, trigger_error=original)
    cc = _component(source)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(cc.do_command({"capture": {"defer": True}}))
    message = str(exc.value)
    assert message.startswith("source camera `trigger` failed: ")
    assert str(original) in message
    assert "needs a source camera" not in message
    assert "ptp model" not in message
    assert exc.value.__cause__ is original


def test_deferred_capture_surfaces_background_failure(tmp_path):
    """A source without a download_dir fails in the background task; the
    error must surface on collect, not vanish."""
    source = _FakeSource(saved_path=None, saves_to_disk=False)
    cc = _component(source, output_dir=str(tmp_path / "out"))

    async def run():
        ticket = (await cc.do_command({"capture": {"defer": True}}))["capture"]
        with pytest.raises(RuntimeError, match="download_dir"):
            await cc.do_command(
                {"capture_result": {"id": ticket["capture_id"], "wait_sec": 30}}
            )

    asyncio.run(run())


def test_do_command_passthrough_forwards_to_source():
    """Commands this wrapper doesn't own (focus, status, ...) are forwarded
    verbatim to the source camera and its response returned as-is. Called
    with a `metadata` kwarg the way viam-server calls a component server:
    server-side kwargs must NOT be forwarded into the client call."""
    source = _FakeSource(saved_path=None)
    cc = _component(source)
    resp = asyncio.run(cc.do_command({"home_focus": {}}, metadata=object()))
    assert resp == {"home_focus": {"emulated": True, "position": 0}}
    assert source.commands == [{"home_focus": {}}]


class _StrictStreamSource:
    """A source with the SDK CameraClient's keyword-only get_images signature:
    a server-side kwarg (metadata) forwarded into it raises TypeError, as the
    real client fails on it."""

    async def get_images(self, *, filter_source_names=None, extra=None, timeout=None):
        from viam.media.video import NamedImage

        return [NamedImage("live_view", b"depth", "image/vnd.viam.dep")], "metadata"


def test_get_images_does_not_forward_server_kwargs():
    """Called with a `metadata` kwarg the way viam-server calls a component
    server; forwarding it made every live-view GetImages fail."""
    cc = _component(_StrictStreamSource())
    images, metadata = asyncio.run(cc.get_images(metadata=object()))
    assert [i.name for i in images] == ["live_view"]
    assert metadata == "metadata"


def test_do_command_passthrough_surfaces_source_rejection():
    """A command unknown to both layers fails with the source's error."""
    source = _FakeSource(saved_path=None)
    cc = _component(source)
    with pytest.raises(ValueError, match="no recognized command"):
        asyncio.run(cc.do_command({"definitely_not_a_command": {}}))
    assert source.commands == [{"definitely_not_a_command": {}}]


class _FlakySource:
    """A source whose first `fail` calls die the way calls over a broken
    parent connection do (CONSULT-2296/2298), then answer."""

    def __init__(self, error, fail=1):
        self.error = error
        self.fail = fail
        self.commands = []

    async def do_command(self, command, *, timeout=None):
        self.commands.append(command)
        if len(self.commands) <= self.fail:
            raise self.error
        return {"ok": True}

    async def get_images(self, *, filter_source_names=None, extra=None, timeout=None):
        self.commands.append("get_images")
        if len(self.commands) <= self.fail:
            raise self.error
        return [], "metadata"


_DIFFERENT_LOOP = RuntimeError(
    "<asyncio.locks.Lock object at 0x71a749bbaba0 [locked]> is bound to a different event loop"
)


@pytest.fixture
def _no_retry_delay(monkeypatch):
    from models import dependency_retry

    monkeypatch.setattr(dependency_retry, "RETRY_DELAY_S", 0)


@pytest.mark.parametrize("error", [_DIFFERENT_LOOP, StreamTerminatedError("Connection lost")])
def test_passthrough_set_zoom_is_retried_once_on_parent_connection_error(error, _no_retry_delay):
    source = _FlakySource(error)
    cc = _component(source)
    resp = asyncio.run(cc.do_command({"set_zoom": {"focal_length_mm": 50}}))
    assert resp == {"ok": True}
    assert source.commands == [{"set_zoom": {"focal_length_mm": 50}}] * 2


def test_passthrough_retries_only_once(_no_retry_delay):
    source = _FlakySource(StreamTerminatedError("Connection lost"), fail=2)
    cc = _component(source)
    with pytest.raises(StreamTerminatedError):
        asyncio.run(cc.do_command({"get_status": {}}))
    assert len(source.commands) == 2


@pytest.mark.parametrize("command", [{"trigger": {}}, {"focus_near_far": {"step": 2}}])
def test_passthrough_does_not_retry_commands_unsafe_to_repeat(command, _no_retry_delay):
    """A relative nudge or a shutter release may already have happened when
    the connection dropped; running it again would do it twice."""
    source = _FlakySource(StreamTerminatedError("Connection lost"))
    cc = _component(source)
    with pytest.raises(StreamTerminatedError):
        asyncio.run(cc.do_command(command))
    assert source.commands == [command]


def test_get_images_is_retried_once_on_parent_connection_error(_no_retry_delay):
    source = _FlakySource(_DIFFERENT_LOOP)
    cc = _component(source)
    images, metadata = asyncio.run(cc.get_images())
    assert (images, metadata) == ([], "metadata")
    assert source.commands == ["get_images", "get_images"]


def test_preview_only_capture_skips_exports(tmp_path):
    """`output_formats: []` is the preview-only fast path: no files written,
    preview still returned, RAW path handed back for a later `develop`."""
    source = _FakeSource(_write_still(tmp_path))
    cc = _component(source, output_dir=str(tmp_path / "out"))

    resp = asyncio.run(cc.do_command({"capture": {"output_formats": []}}))
    out = resp["capture"]
    assert out["exports"] == {}
    assert out["image_base64"]
    assert out["source_path"] == source.saved_path


def test_configured_exposure_stops_flows_into_develop(tmp_path, monkeypatch):
    """The `exposure_stops` config default reaches the raw decode when a call
    doesn't override it (the digital counterpart to flash power), and a per-call
    value still wins."""
    import models.color_correction as cc_mod

    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    cc._exposure_stops = 0.87

    seen = {}
    real = cc_mod.load_linear_rgb

    def spy(path, **kwargs):
        seen["exposure_stops"] = kwargs.get("exposure_stops")
        return real(path, **kwargs)

    monkeypatch.setattr(cc_mod, "load_linear_rgb", spy)
    p = _write_still(tmp_path)

    asyncio.run(cc.do_command({"develop": {"path": p}}))
    assert seen["exposure_stops"] == 0.87  # config default applied

    asyncio.run(cc.do_command({"develop": {"path": p, "exposure_stops": 0.0}}))
    assert seen["exposure_stops"] == 0.0  # per-call override wins


def test_configured_tone_flows_into_export(tmp_path, monkeypatch):
    """The `tone` config default reaches the export (and sidecar), and a per-call
    `tone` overrides it."""
    import json

    import models.color_correction as cc_mod

    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    cc._tone = "bright"
    cc._write_sidecar = True

    seen = {}
    real = cc_mod.export_renditions

    def spy(*args, **kwargs):
        seen["tone"] = kwargs.get("tone")
        return real(*args, **kwargs)

    monkeypatch.setattr(cc_mod, "export_renditions", spy)
    p = _write_still(tmp_path)

    out = asyncio.run(cc.do_command({"develop": {"path": p}}))["develop"]
    assert seen["tone"] == "bright"  # config default applied
    # ...and recorded in the sidecar for reproducibility.
    with open(out["sidecar"]) as f:
        assert json.load(f)["tone"] == "bright"

    asyncio.run(cc.do_command({"develop": {"path": p, "tone": "none"}}))
    assert seen["tone"] == "none"  # per-call override wins


# ---------------------------------------------------------------------------
# Chunked file upload: app.viam.com caps gRPC messages at 32 MiB, so `upload`
# must stream files in pieces rather than one message per file (which is what
# the SDK's `file_upload` does, silently dropping every CR3/TIFF). Exercised
# against a fake FileUpload stream - no cloud.
# ---------------------------------------------------------------------------

from types import SimpleNamespace

from viam.proto.app.datasync import FileUploadResponse

from models.color_correction import UPLOAD_CHUNK_BYTES


class _FakeUploadStream:
    """Records every (request, end) pair sent over the FileUpload stream."""

    def __init__(self, sent):
        self.sent = sent

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send_message(self, msg, end=False):
        self.sent.append((msg, end))

    async def recv_message(self):
        return FileUploadResponse(binary_data_id="fake-binary-id")


class _FakeDataClient:
    def __init__(self):
        self.sent = []
        self._metadata = {"authorization": "Bearer fake"}
        self._data_sync_client = SimpleNamespace(
            FileUpload=SimpleNamespace(
                open=lambda metadata=None: _FakeUploadStream(self.sent)
            )
        )


def test_chunked_upload_splits_large_file(tmp_path):
    """A file larger than one chunk goes out as metadata + several FileData
    messages, each under the cap, reassembling to the original bytes."""
    payload = bytes(range(256)) * ((2 * UPLOAD_CHUNK_BYTES + 1234) // 256 + 1)
    path = tmp_path / "big.tif"
    path.write_bytes(payload)

    client = _FakeDataClient()
    binary_id = asyncio.run(
        ColorCorrection._file_upload_chunked(
            client, str(path),
            part_id="part-1", component_name="cc", tags=["sku:123"],
        )
    )

    assert binary_id == "fake-binary-id"
    meta_msg, meta_end = client.sent[0]
    assert meta_msg.metadata.file_name == "big.tif"
    assert meta_msg.metadata.file_extension == ".tif"
    assert list(meta_msg.metadata.tags) == ["sku:123"]
    assert meta_end is False

    chunks = [msg.file_contents.data for msg, _ in client.sent[1:]]
    assert len(chunks) > 1
    assert all(len(c) <= UPLOAD_CHUNK_BYTES for c in chunks)
    assert b"".join(chunks) == payload
    # Only the final message closes the stream.
    ends = [end for _, end in client.sent[1:]]
    assert ends == [False] * (len(ends) - 1) + [True]


def test_chunked_upload_honors_file_name_override(tmp_path):
    """A passed `file_name` becomes the cloud file_name; the extension is still
    derived from the on-disk path, independent of the renamed stem."""
    path = tmp_path / "IMG_0042.cr3"
    path.write_bytes(b"raw")

    client = _FakeDataClient()
    asyncio.run(
        ColorCorrection._file_upload_chunked(
            client, str(path),
            part_id="p", component_name="cc", tags=None,
            file_name="sku-front.cr3",
        )
    )

    meta = client.sent[0][0].metadata
    assert meta.file_name == "sku-front.cr3"
    assert meta.file_extension == ".cr3"


def test_chunked_upload_empty_file_sends_one_chunk(tmp_path):
    """An empty file still sends one (empty) FileData message, matching the
    SDK's behavior, so the stream is closed properly."""
    path = tmp_path / "empty.json"
    path.write_bytes(b"")

    client = _FakeDataClient()
    asyncio.run(
        ColorCorrection._file_upload_chunked(
            client, str(path), part_id="p", component_name="cc", tags=None,
        )
    )

    assert len(client.sent) == 2  # metadata + one empty chunk
    chunk_msg, chunk_end = client.sent[1]
    assert chunk_msg.file_contents.data == b""
    assert chunk_end is True


# ---------------------------------------------------------------------------
# Local-disk cleanup: nothing else in the pipeline ever deletes a local file,
# so the download dir grows by every frame shot. `delete` removes skipped
# captures (guarded to output_dir); `delete_after_upload` removes each file
# once it is confirmed in the cloud.
# ---------------------------------------------------------------------------


def _uploader_component(tmp_path, monkeypatch, fail_paths=()):
    """Component with upload wired to a fake cloud; uploads of `fail_paths` fail.

    Each call records the (path, file_name) forwarded to the chunked uploader on
    ``cc._uploaded_names`` so tests can assert how names were derived.
    """
    cc = _component(_FakeSource(None), output_dir=str(tmp_path))
    cc._part_id = "part-1"
    cc._uploaded_names = []

    async def fake_get_data_client():
        return _FakeDataClient()

    async def fake_upload_chunked(client, path, **kwargs):
        cc._uploaded_names.append((path, kwargs.get("file_name")))
        if path in fail_paths:
            raise RuntimeError("simulated upload failure")
        return f"fake-binary-id-{os.path.basename(path)}"

    monkeypatch.setattr(cc, "_get_data_client", fake_get_data_client)
    monkeypatch.setattr(ColorCorrection, "_file_upload_chunked",
                        staticmethod(fake_upload_chunked))
    return cc


def test_upload_keeps_files_by_default(tmp_path, monkeypatch):
    path = tmp_path / "a.CR3"
    path.write_bytes(b"raw")
    cc = _uploader_component(tmp_path, monkeypatch)

    out = asyncio.run(cc._upload({"paths": [str(path)]}))
    assert out["uploaded"] == [str(path)]
    assert out["deleted"] == []
    assert path.exists()


def test_upload_reports_where_each_file_went_in_viam(tmp_path, monkeypatch):
    """A caller that wants the cloud copy afterwards (a signed download link)
    needs each file's binary data id - and only for files that uploaded."""
    good, bad = tmp_path / "a.ARW", tmp_path / "b.ARW"
    good.write_bytes(b"raw")
    bad.write_bytes(b"raw")
    cc = _uploader_component(tmp_path, monkeypatch, fail_paths={str(bad)})

    out = asyncio.run(cc._upload({"paths": [str(good), str(bad)]}))
    assert out["uploaded_ids"] == {str(good): "fake-binary-id-a.ARW"}


def test_upload_name_replaces_stem_without_collision(tmp_path, monkeypatch):
    """An operator `name` replaces the capture stem on every file in the set,
    keeping the full post-stem suffix - so the default config's `_16.png` and
    `.png` siblings stay distinct rather than both collapsing to one name."""
    names = ["IMG_0042.cr3", "IMG_0042_16.png", "IMG_0042.png", "IMG_0042.json"]
    paths = []
    for n in names:
        p = tmp_path / n
        p.write_bytes(b"x")
        paths.append(str(p))
    cc = _uploader_component(tmp_path, monkeypatch)

    asyncio.run(cc._upload({"paths": paths, "name": "sku-front"}))

    forwarded = {fn for _, fn in cc._uploaded_names}
    assert forwarded == {
        "sku-front.cr3",
        "sku-front_16.png",
        "sku-front.png",
        "sku-front.json",
    }


def test_upload_without_name_forwards_none(tmp_path, monkeypatch):
    """No `name` opt leaves the file_name to the chunked uploader's basename
    fallback (forwarded as None), preserving today's behavior."""
    path = tmp_path / "IMG_0042.cr3"
    path.write_bytes(b"raw")
    cc = _uploader_component(tmp_path, monkeypatch)

    asyncio.run(cc._upload({"paths": [str(path)]}))

    assert cc._uploaded_names == [(str(path), None)]


def test_renamed_basename_swaps_stem_and_keeps_suffix():
    rename = ColorCorrection._renamed_basename
    assert rename("/d/IMG_0042_16.tif", "front", "IMG_0042") == "front_16.tif"
    assert rename("/d/IMG_0042.json", "front", "IMG_0042") == "front.json"
    # No operator name: the on-disk basename passes through.
    assert rename("/d/IMG_0042.jpg", None, None) == "IMG_0042.jpg"
    assert rename("/d/IMG_0042.jpg", "", None) == "IMG_0042.jpg"


def test_delete_after_upload_removes_only_successful(tmp_path, monkeypatch):
    """Uploaded files are deleted; a failed upload keeps its file for retry."""
    ok = tmp_path / "a.CR3"
    bad = tmp_path / "b.CR3"
    ok.write_bytes(b"raw")
    bad.write_bytes(b"raw")
    cc = _uploader_component(tmp_path, monkeypatch, fail_paths=(str(bad),))
    cc._delete_after_upload = True

    out = asyncio.run(cc._upload({"paths": [str(ok), str(bad)]}))
    assert out["uploaded"] == [str(ok)]
    assert out["deleted"] == [str(ok)]
    assert [f["path"] for f in out["failed"]] == [str(bad)]
    assert not ok.exists()
    assert bad.exists()


def test_delete_after_upload_command_overrides_config(tmp_path, monkeypatch):
    path = tmp_path / "a.CR3"
    path.write_bytes(b"raw")
    cc = _uploader_component(tmp_path, monkeypatch)  # config default: keep

    out = asyncio.run(
        cc._upload({"paths": [str(path)], "delete_after_upload": True})
    )
    assert out["deleted"] == [str(path)]
    assert not path.exists()



def test_delete_removes_files_inside_output_dir(tmp_path):
    cc = _component(_FakeSource(None), output_dir=str(tmp_path))
    keep = tmp_path / "keep.CR3"
    drop = tmp_path / "drop.CR3"
    keep.write_bytes(b"raw")
    drop.write_bytes(b"raw")

    out = asyncio.run(cc.do_command({"delete": {"paths": [str(drop)]}}))["delete"]
    assert out["deleted"] == [str(drop)]
    assert out["count"] == 1
    assert not drop.exists()
    assert keep.exists()


def test_delete_missing_file_is_idempotent(tmp_path):
    cc = _component(_FakeSource(None), output_dir=str(tmp_path))
    gone = str(tmp_path / "already-gone.CR3")

    out = asyncio.run(cc.do_command({"delete": {"paths": [gone]}}))["delete"]
    assert out["deleted"] == []
    assert out["missing"] == [gone]
    assert out["failed"] == []


def test_delete_refuses_paths_outside_output_dir(tmp_path):
    """Absolute paths, `..` traversal, and symlinks out of output_dir are all
    refused - the command must not be able to reach the rest of the host."""
    images = tmp_path / "images"
    images.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"important")
    link = images / "sneaky.CR3"
    link.symlink_to(outside)
    cc = _component(_FakeSource(None), output_dir=str(images))

    out = asyncio.run(cc.do_command({"delete": {"paths": [
        str(outside),
        str(images / ".." / "secret.txt"),
        str(link),
    ]}}))["delete"]

    assert out["deleted"] == []
    assert len(out["failed"]) == 3
    assert all("outside output_dir" in f["error"] for f in out["failed"])
    assert outside.exists()


def test_delete_requires_output_dir(tmp_path):
    cc = _component(_FakeSource(None), output_dir=None)
    with pytest.raises(ValueError, match="output_dir"):
        asyncio.run(cc.do_command({"delete": {"paths": ["/anything"]}}))


def test_delete_requires_paths(tmp_path):
    cc = _component(_FakeSource(None), output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="paths"):
        asyncio.run(cc.do_command({"delete": {}}))



# ---------------------------------------------------------------------------
# develop: crop + output_stem
# ---------------------------------------------------------------------------

def _write_still_sized(tmp_path, w, h, name="IMG_0042.PNG"):
    p = str(tmp_path / name)
    Image.fromarray(np.full((h, w, 3), 120, np.uint8)).save(p, format="PNG")
    return p


def test_parse_crop_accepts_mapping_and_sequence():
    from models.color_correction import ColorCorrection as CC

    assert CC._parse_crop({"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}) == (0.1, 0.2, 0.3, 0.4)
    assert CC._parse_crop([0.1, 0.2, 0.3, 0.4]) == (0.1, 0.2, 0.3, 0.4)


def test_parse_crop_normalizes_no_op_and_none():
    from models.color_correction import ColorCorrection as CC

    assert CC._parse_crop(None) is None
    # A full-frame rect is not a crop — skip the crop path entirely.
    assert CC._parse_crop({"x": 0, "y": 0, "w": 1, "h": 1}) is None


def test_parse_crop_rejects_malformed_rects():
    from models.color_correction import ColorCorrection as CC

    with pytest.raises(ValueError, match="missing"):
        CC._parse_crop({"x": 0.1, "y": 0.2, "w": 0.3})
    with pytest.raises(ValueError, match="exactly 4"):
        CC._parse_crop([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="must be positive"):
        CC._parse_crop({"x": 0.1, "y": 0.2, "w": 0.0, "h": 0.4})
    with pytest.raises(ValueError, match="within the frame"):
        CC._parse_crop({"x": 0.8, "y": 0.0, "w": 0.5, "h": 1.0})
    with pytest.raises(ValueError, match="x/y/w/h or a 4-element list"):
        CC._parse_crop("half")


def test_develop_crop_shrinks_the_exports(tmp_path):
    """A crop must change what lands on disk, not just the response — and it must
    leave the source file untouched."""
    out_dir = str(tmp_path / "out")
    cc = _component(_FakeSource(saved_path=None), output_dir=out_dir)
    cc._output_formats = ["jpeg"]
    p = _write_still_sized(tmp_path, 200, 100)
    before = open(p, "rb").read()

    out = asyncio.run(cc.do_command({
        "develop": {"path": p, "crop": {"x": 0.25, "y": 0.0, "w": 0.5, "h": 0.5}},
    }))
    exported = out["develop"]["exports"]["jpeg"]
    with Image.open(exported) as img:
        assert img.size == (100, 50)
    assert out["develop"]["crop"] == [0.25, 0.0, 0.5, 0.5]
    # Non-destructive: the master is byte-identical.
    assert open(p, "rb").read() == before


def test_develop_without_crop_exports_the_full_frame(tmp_path):
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    cc._output_formats = ["jpeg"]
    p = _write_still_sized(tmp_path, 200, 100)

    out = asyncio.run(cc.do_command({"develop": {"path": p}}))
    with Image.open(out["develop"]["exports"]["jpeg"]) as img:
        assert img.size == (200, 100)
    assert "crop" not in out["develop"]


def test_develop_output_stem_keeps_a_cropped_variant_off_the_master(tmp_path):
    """The whole point of `output_stem`: develop one RAW twice (uncropped master
    + cropped variant) and end up with two distinct sets of files on disk."""
    out_dir = str(tmp_path / "out")
    cc = _component(_FakeSource(saved_path=None), output_dir=out_dir)
    cc._output_formats = ["jpeg"]
    cc._write_sidecar = True
    p = _write_still_sized(tmp_path, 200, 100)

    master = asyncio.run(cc.do_command({"develop": {"path": p}}))["develop"]
    variant = asyncio.run(cc.do_command({
        "develop": {
            "path": p,
            "crop": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0},
            "output_stem": "IMG_0042_crop-2",
        },
    }))["develop"]

    assert master["exports"]["jpeg"] != variant["exports"]["jpeg"]
    assert master["sidecar"] != variant["sidecar"]
    assert os.path.basename(variant["exports"]["jpeg"]).startswith("IMG_0042_crop-2")
    # Both survived — the variant didn't clobber the master.
    with Image.open(master["exports"]["jpeg"]) as img:
        assert img.size == (200, 100)
    with Image.open(variant["exports"]["jpeg"]) as img:
        assert img.size == (100, 100)


def test_develop_sidecar_records_the_crop(tmp_path):
    import json

    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    cc._output_formats = ["jpeg"]
    cc._write_sidecar = True
    p = _write_still_sized(tmp_path, 200, 100)

    out = asyncio.run(cc.do_command({
        "develop": {"path": p, "crop": [0.1, 0.2, 0.3, 0.4], "output_stem": "v2"},
    }))
    with open(out["develop"]["sidecar"]) as f:
        record = json.load(f)
    assert record["crop"] == {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}

    # No crop -> recorded as null, so a sidecar always states the region.
    out2 = asyncio.run(cc.do_command({"develop": {"path": p}}))
    with open(out2["develop"]["sidecar"]) as f:
        assert json.load(f)["crop"] is None


def test_develop_output_stem_rejected_for_multiple_paths(tmp_path):
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    a = _write_still_sized(tmp_path, 20, 20, "a.PNG")
    b = _write_still_sized(tmp_path, 20, 20, "b.PNG")

    with pytest.raises(Exception, match="output_stem"):
        asyncio.run(cc.do_command({
            "develop": {"paths": [a, b], "output_stem": "shared"},
        }))


from io import BytesIO

# ---------------------------------------------------------------------------
# preview: cropped previews at full requested resolution
# ---------------------------------------------------------------------------

def test_preview_crop_fills_max_dim_instead_of_shrinking(tmp_path):
    """The bug this command exists for: a tight crop must not come back tiny.

    Cropping a 1024px preview to 10% leaves ~102px. Cropping a fresh decode and
    encoding to max_dim gives the full 1024 back."""
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    p = _write_still_sized(tmp_path, 4000, 4000)

    out = asyncio.run(cc.do_command({
        "preview": {"path": p, "crop": {"x": 0.45, "y": 0.45, "w": 0.1, "h": 0.1},
                    "max_dim": 1024},
    }))["preview"]

    raw = base64.b64decode(out["image_base64"])
    with Image.open(BytesIO(raw)) as img:
        # 10% of 4000 = 400px of source, and max_dim only ever downsizes, so we
        # get the source region at its own size — far more than 1024 * 0.1.
        assert max(img.size) == 400
    assert out["crop"] == [0.45, 0.45, 0.1, 0.1]


def test_preview_downsizes_a_large_crop_to_max_dim(tmp_path):
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    p = _write_still_sized(tmp_path, 4000, 3000)

    out = asyncio.run(cc.do_command({
        "preview": {"path": p, "crop": {"x": 0, "y": 0, "w": 1.0, "h": 0.9},
                    "max_dim": 800},
    }))["preview"]
    with Image.open(BytesIO(base64.b64decode(out["image_base64"]))) as img:
        assert max(img.size) == 800


def test_preview_writes_nothing_to_disk(tmp_path):
    """Safe to call on every crop adjustment: no exports, no sidecar, source intact."""
    out_dir = tmp_path / "out"
    cc = _component(_FakeSource(saved_path=None), output_dir=str(out_dir))
    cc._write_sidecar = True
    p = _write_still_sized(tmp_path, 400, 300)
    before = sorted(os.listdir(tmp_path))
    original = open(p, "rb").read()

    resp = asyncio.run(cc.do_command({"preview": {"path": p}}))["preview"]

    assert "exports" not in resp and "sidecar" not in resp
    assert sorted(os.listdir(tmp_path)) == before
    assert not out_dir.exists()
    assert open(p, "rb").read() == original


def test_preview_full_frame_needs_no_crop(tmp_path):
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    p = _write_still_sized(tmp_path, 400, 300)
    out = asyncio.run(cc.do_command({"preview": {"path": p, "max_dim": 200}}))["preview"]
    assert "crop" not in out
    assert out["mime_type"] == "image/jpeg"
    with Image.open(BytesIO(base64.b64decode(out["image_base64"]))) as img:
        assert img.size == (200, 150)


def test_preview_requires_a_path_and_positive_max_dim(tmp_path):
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    p = _write_still_sized(tmp_path, 100, 100)
    with pytest.raises(Exception, match="needs a `path`"):
        asyncio.run(cc.do_command({"preview": {}}))
    with pytest.raises(Exception, match="positive `max_dim`"):
        asyncio.run(cc.do_command({"preview": {"path": p, "max_dim": 0}}))


def test_half_size_suffices_picks_the_cheaper_decode_only_when_it_can(tmp_path):
    """Half size is 4x faster, so prefer it — but never at the cost of the
    resolution the caller asked for."""
    cc = _component(_FakeSource(saved_path=None))
    p = _write_still_sized(tmp_path, 8000, 6000)

    # Full frame: half of 8000 is 4000 — plenty for a 1024 request...
    assert cc._half_size_suffices(p, None, 1024) is True
    # ...but short of a 4096 one, which needs the full decode.
    assert cc._half_size_suffices(p, None, 4096) is False
    # Half of a 50% crop is 2000px — clears a 1024 request.
    assert cc._half_size_suffices(p, (0.0, 0.0, 0.5, 0.5), 1024) is True
    # Half of a 10% crop is 400px — does not, so decode full.
    assert cc._half_size_suffices(p, (0.0, 0.0, 0.1, 0.1), 1024) is False
    # A missing file can't be probed: prefer quality over speed.
    assert cc._half_size_suffices(str(tmp_path / "nope.CR3"), (0, 0, 0.5, 0.5), 512) is False


def test_preview_honors_the_crop_region(tmp_path):
    """The returned pixels must be the requested region, not just the right size."""
    # Left half black, right half white.
    arr = np.zeros((200, 400, 3), np.uint8)
    arr[:, 200:] = 255
    p = str(tmp_path / "halves.PNG")
    Image.fromarray(arr).save(p, format="PNG")
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))

    left = asyncio.run(cc.do_command({
        "preview": {"path": p, "crop": {"x": 0, "y": 0, "w": 0.4, "h": 1.0}, "max_dim": 64},
    }))["preview"]
    right = asyncio.run(cc.do_command({
        "preview": {"path": p, "crop": {"x": 0.6, "y": 0, "w": 0.4, "h": 1.0}, "max_dim": 64},
    }))["preview"]

    def mean(res):
        with Image.open(BytesIO(base64.b64decode(res["image_base64"]))) as img:
            return np.asarray(img.convert("L"), dtype=float).mean()

    assert mean(left) < 40    # dark half
    assert mean(right) > 215  # light half


# ---------------------------------------------------------------------------
# Per-call `ccm` override: capture/develop/preview take a 3x3 `ccm` option
# applied instead of the configured matrix for that call only. The sidecar
# records the matrix actually applied and where it came from.
# ---------------------------------------------------------------------------

# Halves red in linear light — visibly different from the identity config.
_HALF_RED_CCM = [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _jpeg_channel_means(image_base64):
    with Image.open(BytesIO(base64.b64decode(image_base64))) as img:
        return np.asarray(img.convert("RGB"), dtype=float).reshape(-1, 3).mean(axis=0)


def test_develop_per_call_ccm_overrides_config(tmp_path):
    """A per-call `ccm` changes the developed pixels, and the sidecar records
    the override matrix (not the config's) so the develop stays reproducible."""
    import json

    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    cc._output_formats = ["jpeg"]
    cc._write_sidecar = True
    p = _write_still(tmp_path)  # solid gray 120

    out = asyncio.run(cc.do_command({
        "develop": {"path": p, "ccm": _HALF_RED_CCM},
    }))["develop"]

    r, g, _ = _jpeg_channel_means(out["image_base64"])
    assert r < g - 20  # red visibly halved, green untouched
    assert out["ccm_applied"] is True  # override applied despite identity config
    with open(out["sidecar"]) as f:
        record = json.load(f)
    assert record["ccm"] == _HALF_RED_CCM
    assert record["ccm_source"] == "override"
    # The configured corrector is untouched for later calls.
    assert cc.corrector.is_identity


def test_develop_without_ccm_uses_the_config_matrix(tmp_path):
    """No per-call `ccm`: the configured matrix develops the frame and the
    sidecar says so."""
    import json

    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    cc.corrector = ColorCorrector(np.array(_HALF_RED_CCM, dtype=np.float32))
    cc._output_formats = ["jpeg"]
    cc._write_sidecar = True
    p = _write_still(tmp_path)

    out = asyncio.run(cc.do_command({"develop": {"path": p}}))["develop"]

    r, g, _ = _jpeg_channel_means(out["image_base64"])
    assert r < g - 20  # config matrix still applied
    with open(out["sidecar"]) as f:
        record = json.load(f)
    assert record["ccm"] == _HALF_RED_CCM
    assert record["ccm_source"] == "config"


def test_preview_per_call_ccm_overrides_config(tmp_path):
    """`preview` honors a per-call `ccm`, so an operator can proof a candidate
    matrix without touching the config — and without writing anything."""
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    p = _write_still(tmp_path)

    plain = asyncio.run(cc.do_command({"preview": {"path": p}}))["preview"]
    tinted = asyncio.run(cc.do_command({
        "preview": {"path": p, "ccm": _HALF_RED_CCM},
    }))["preview"]

    assert plain["ccm_applied"] is False
    assert tinted["ccm_applied"] is True
    r0, g0, _ = _jpeg_channel_means(plain["image_base64"])
    r1, g1, _ = _jpeg_channel_means(tinted["image_base64"])
    assert abs(r0 - g0) < 3  # identity config: still neutral gray
    assert r1 < g1 - 20      # override halved red for this call only


def test_per_call_ccm_rejects_malformed_matrices(tmp_path):
    """Anything that isn't a 3x3 grid of numbers fails with an error naming
    `ccm`, before any pixels are touched."""
    cc = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out"))
    p = _write_still(tmp_path)

    for bad in (
        [[1, 0], [0, 1]],                 # 2x2
        [1, 0, 0, 0, 1, 0, 0, 0, 1],      # flat 9-list, not nested
        [["a", "b", "c"]] * 3,            # non-numeric
    ):
        with pytest.raises(ValueError, match="ccm"):
            asyncio.run(cc.do_command({"develop": {"path": p, "ccm": bad}}))


def test_deferred_capture_validates_ccm_before_the_shutter(tmp_path):
    """A malformed per-call `ccm` fails a deferred capture up front - the
    shutter never fires, so a bad matrix can't waste an exposure."""
    source = _FakeSource(_write_still(tmp_path))
    cc = _component(source, output_dir=str(tmp_path / "out"))

    with pytest.raises(ValueError, match="ccm"):
        asyncio.run(cc.do_command({"capture": {"defer": True, "ccm": [[1.0]]}}))
    assert source.commands == []  # no trigger sent


def test_deferred_capture_applies_per_call_ccm(tmp_path):
    """The override resolved at trigger time reaches the background develop in
    `_finish_deferred_capture` (download + decode + preview)."""
    source = _FakeSource(_write_still(tmp_path))
    cc = _component(source, output_dir=str(tmp_path / "out"))

    async def run():
        ticket = (await cc.do_command(
            {"capture": {"defer": True, "ccm": _HALF_RED_CCM}}
        ))["capture"]
        return (await cc.do_command(
            {"capture_result": {"id": ticket["capture_id"], "wait_sec": 30}}
        ))["capture_result"]

    result = asyncio.run(run())
    assert result["status"] == "done"
    assert result["ccm_applied"] is True  # override applied despite identity config
    r, g, _ = _jpeg_channel_means(result["image_base64"])
    assert r < g - 20


# ---------------------------------------------------------------------------
# calibrate_color: the sensor-mean reference for underexposure checks
# ---------------------------------------------------------------------------


def _synthetic_chart_linear():
    """A 40x60 linear frame holding the 24 reference patches as 10x10 tiles in
    ColorChecker order, plus the [x, y] centre of each tile."""
    reference_linear = srgb_to_linear(REFERENCE_SRGB).astype(np.float32)
    linear = np.zeros((40, 60, 3), dtype=np.float32)
    centers = []
    for i in range(24):
        r, c = divmod(i, 6)
        linear[r * 10:(r + 1) * 10, c * 10:(c + 1) * 10] = reference_linear[i]
        centers.append([c * 10 + 5, r * 10 + 5])
    return linear, centers


def test_calibrate_color_reports_sensor_mean_for_raw(monkeypatch):
    """A RAW calibration returns the chart frame's sensor mean luminance - the
    reference a rig compares later captures against for underexposure. The
    frame is loaded with no exposure trim, so the mean is already in sensor
    units."""
    import models.color_correction as cc_mod

    linear, centers = _synthetic_chart_linear()
    monkeypatch.setattr(cc_mod, "load_linear_rgb", lambda path, **kw: linear)
    monkeypatch.setattr(
        cc_mod, "render_raw_for_detection",
        lambda path: (linear_to_srgb(linear) * 255).astype(np.uint8),
    )

    cc = _component(_FakeSource(saved_path=None))
    out = asyncio.run(cc.do_command({"calibrate_color": {
        "path": "/photos/chart.CR3",
        "patch_centers": centers,
        "compute_wb": False,
        "radius": 3,
    }}))["calibrate_color"]

    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    expected = float(np.mean(linear @ luma))
    assert out["sensor_mean_luminance"] == pytest.approx(expected, rel=1e-4)
    # A perfect chart needs no exposure push - sanity that the mocked pipeline
    # measured what it should have.
    assert out["exposure_stops"] == pytest.approx(0.0, abs=0.01)


def test_calibrate_color_no_sensor_mean_without_raw(tmp_path):
    """A non-RAW calibration source has no sensor-units frame, so the field is
    absent rather than misleading."""
    linear, centers = _synthetic_chart_linear()
    p = str(tmp_path / "chart.png")
    Image.fromarray(
        (linear_to_srgb(linear) * 255).clip(0, 255).astype(np.uint8)
    ).save(p, format="PNG")

    cc = _component(_FakeSource(saved_path=None))
    out = asyncio.run(cc.do_command({"calibrate_color": {
        "path": p,
        "patch_centers": centers,
        "compute_wb": False,
        "radius": 3,
    }}))["calibrate_color"]

    assert "sensor_mean_luminance" not in out


# ---------------------------------------------------------------------------
# Lens distortion / lateral CA integration (distortion.py). A small synthetic
# calibration (200x100 "sensor frame", heavy barrel) stands in for the real
# file; the develop path is exercised end to end on PNG stills of that size.
# ---------------------------------------------------------------------------

import json as _json

from google.protobuf.struct_pb2 import Struct
from viam.components.camera import Camera
from viam.proto.app.robot import ComponentConfig

from models.distortion import CalibrationMismatch, DistortionCalibration, LateralCA, Undistorter

_CAL_W, _CAL_H = 200, 100


def _synthetic_calibration(tmp_path, name="cal.json", with_ca=True, **camera):
    """Write a calibration JSON for a 200x100 frame with strong barrel."""
    k = np.array([[150.0, 0.0, 100.0], [0.0, 150.0, 50.0], [0.0, 0.0, 1.0]])
    dist = np.array([-0.25, 0.05, 0.0, 0.0, 0.0])
    ca = LateralCA(r_norm=float(np.hypot(_CAL_W, _CAL_H) / 2), coeffs_r=(0.004, 0.0, 0.0),
                   coeffs_b=(-0.003, 0.0, 0.0)) if with_ca else None
    meta = {
        "created_at": "2026-09-10T15:42:00Z",
        "camera": {"lens": "FE PZ 16-35mm F4 G", "zoom_position": 0, "focus_position": 1234, **camera},
        "quality": {"rms_reprojection_px": 0.38, "holdout_rms_px": 0.42, "n_frames_used": 31},
    }
    calib = DistortionCalibration((_CAL_W, _CAL_H), k, dist, ca, meta)
    path = str(tmp_path / name)
    calib.save(path)
    return path, calib


def _with_calibration(cc, path, **attrs):
    """Install a calibration on a test component the way reconfigure would."""
    cc._configure_undistorter({"distortion_calibration": path, **attrs})
    return cc


def _patterned_still(tmp_path, name="DSC00042.PNG"):
    """A 200x100 still with a sharp grid so undistortion visibly moves pixels."""
    img = np.full((_CAL_H, _CAL_W, 3), 230, np.uint8)
    img[:, ::20] = 20
    img[::20, :] = 20
    p = str(tmp_path / name)
    Image.fromarray(img).save(p, format="PNG")
    return p


def _component_config(**attrs):
    cfg = ComponentConfig(name="cc")
    struct = Struct()
    struct.update({"camera": "cam", **attrs})
    cfg.attributes.CopyFrom(struct)
    return cfg


def test_validate_config_checks_distortion_attributes(tmp_path):
    path, _ = _synthetic_calibration(tmp_path)
    ColorCorrection.validate_config(_component_config(
        distortion_calibration=path, undistort=True, correct_lateral_ca=False,
        undistort_interpolation="lanczos4", strict_calibration_match=True,
        cache_undistort_maps=False,
    ))
    with pytest.raises(ValueError, match="file not found"):
        ColorCorrection.validate_config(_component_config(distortion_calibration=str(tmp_path / "nope.json")))
    with pytest.raises(ValueError, match="path of a calibration JSON"):
        ColorCorrection.validate_config(_component_config(distortion_calibration=""))
    with pytest.raises(ValueError, match="undistort_interpolation"):
        ColorCorrection.validate_config(_component_config(distortion_calibration=path, undistort_interpolation="nearest"))
    with pytest.raises(ValueError, match="`undistort` must be true or false"):
        ColorCorrection.validate_config(_component_config(distortion_calibration=path, undistort="yes"))


def test_reconfigure_loads_calibration_and_rejects_a_bad_file(tmp_path):
    path, calib = _synthetic_calibration(tmp_path)
    source = _FakeSource(saved_path=None)
    deps = {Camera.get_resource_name("cam"): source}
    cc = ColorCorrection("test-cc")
    cc.reconfigure(_component_config(distortion_calibration=path, output_dir=str(tmp_path / "out")), deps)
    assert cc._calibration is not None and cc._calibration.image_size == (_CAL_W, _CAL_H)
    assert cc._undistorter is not None and cc._undistorter.corrects_lateral_ca
    assert cc._calibration_sha256 and len(cc._calibration_sha256) == 64

    # An unrelated reconfigure keeps the same Undistorter (and its map cache).
    first = cc._undistorter
    cc.reconfigure(_component_config(distortion_calibration=path, output_dir=str(tmp_path / "out"), jpeg_quality=80), deps)
    assert cc._undistorter is first
    # Changing something that shapes the maps rebuilds it.
    cc.reconfigure(_component_config(distortion_calibration=path, output_dir=str(tmp_path / "out"), correct_lateral_ca=False), deps)
    assert cc._undistorter is not first and not cc._undistorter.corrects_lateral_ca

    # Dropping the attribute returns to the plain pipeline.
    cc.reconfigure(_component_config(output_dir=str(tmp_path / "out")), deps)
    assert cc._undistorter is None and cc._calibration is None

    junk = tmp_path / "junk.json"
    junk.write_text("{not json")
    with pytest.raises(ValueError, match="could not be loaded"):
        cc.reconfigure(_component_config(distortion_calibration=str(junk)), deps)
    with pytest.raises(ValueError, match="could not be loaded"):
        cc.reconfigure(_component_config(distortion_calibration=str(tmp_path / "missing.json")), deps)


def test_develop_undistorts_and_reports_the_calibration(tmp_path):
    path, calib = _synthetic_calibration(tmp_path)
    out_dir = str(tmp_path / "out")
    cc = _with_calibration(_component(_FakeSource(saved_path=None), output_dir=out_dir), path)
    cc._output_formats = ["png8"]
    cc._write_sidecar = True
    still = _patterned_still(tmp_path)

    out = asyncio.run(cc.do_command({"develop": {"path": still}}))["develop"]
    assert out["undistorted"] is True
    assert out["lateral_ca_corrected"] is True
    assert out["calibration"]["path"] == path
    assert out["calibration"]["created_at"] == "2026-09-10T15:42:00Z"
    assert out["calibration"]["rms_reprojection_px"] == 0.38
    assert out["calibration"]["sha256"] == cc._calibration_sha256
    assert out["calibration_warnings"] == []
    assert out["calibration_match_checked"] is False   # a bare develop has no capture metadata
    assert out["width"] == _CAL_W and out["height"] == _CAL_H

    # The pixels really moved: compare with the same develop undistorted off.
    corrected = np.array(Image.open(out["exports"]["png8"]))
    off = asyncio.run(cc.do_command({"develop": {"path": still, "undistort": False, "output_stem": "off"}}))["develop"]
    assert off["undistorted"] is False and "calibration" in off
    plain = np.array(Image.open(off["exports"]["png8"]))
    assert plain.shape == corrected.shape
    assert not np.array_equal(plain, corrected)
    expected = Undistorter(calib).apply(
        srgb_to_linear(plain.astype(np.float32) / 255.0).astype(np.float32)
    )
    assert np.abs(linear_to_srgb(expected) * 255.0 - corrected).max() <= 1.5

    # The sidecar carries the same audit trail.
    with open(out["sidecar"]) as f:
        record = _json.load(f)
    assert record["undistorted"] is True and record["lateral_ca_corrected"] is True
    assert record["distortion_calibration"]["sha256"] == cc._calibration_sha256
    assert record["calibration_warnings"] == []


def test_develop_without_calibration_is_the_plain_pipeline(tmp_path):
    """No `distortion_calibration`: identical bytes to the pre-feature path,
    and the response only says so (no calibration block)."""
    still = _patterned_still(tmp_path)
    plain = _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "plain"))
    plain._output_formats = ["png8"]
    out = asyncio.run(plain.do_command({"develop": {"path": still}}))["develop"]
    assert out["undistorted"] is False and out["lateral_ca_corrected"] is False
    assert "calibration" not in out and "calibration_warnings" not in out

    # A calibration configured but `undistort: false` writes the same bytes.
    path, _ = _synthetic_calibration(tmp_path)
    disabled = _with_calibration(
        _component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "disabled")),
        path, undistort=False,
    )
    disabled._output_formats = ["png8"]
    out2 = asyncio.run(disabled.do_command({"develop": {"path": still}}))["develop"]
    assert out2["undistorted"] is False and out2["calibration"]["path"] == path
    assert open(out["exports"]["png8"], "rb").read() == open(out2["exports"]["png8"], "rb").read()


def test_develop_size_mismatch_is_a_hard_error(tmp_path):
    path, _ = _synthetic_calibration(tmp_path)
    cc = _with_calibration(_component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out")), path)
    small = _write_still(tmp_path)          # 8x8, not the 200x100 calibration frame
    with pytest.raises(CalibrationMismatch, match="does not match the calibration"):
        asyncio.run(cc.do_command({"develop": {"path": small}}))


def test_develop_metadata_mismatch_warns_or_errors_under_strict(tmp_path):
    path, _ = _synthetic_calibration(tmp_path)
    cc = _with_calibration(_component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out")), path)
    cc._output_formats = []
    still = _patterned_still(tmp_path)

    out = asyncio.run(cc.do_command({"develop": {
        "path": still, "zoom_position": 3, "focus_position": 1234, "lens": "FE 24-70mm F2.8 GM",
    }}))["develop"]
    assert out["undistorted"] is True and out["calibration_match_checked"] is True
    assert len(out["calibration_warnings"]) == 2
    assert any("zoom_position 3" in w for w in out["calibration_warnings"])
    assert any("lens" in w for w in out["calibration_warnings"])

    matching = asyncio.run(cc.do_command({"develop": {
        "path": still, "zoom_position": 0, "focus_position": 1234, "lens": "fe pz 16-35mm f4 g",
    }}))["develop"]
    assert matching["calibration_warnings"] == [] and matching["calibration_match_checked"] is True

    cc._strict_calibration_match = True
    with pytest.raises(CalibrationMismatch, match="strict_calibration_match.*zoom_position 3"):
        asyncio.run(cc.do_command({"develop": {"path": still, "zoom_position": 3}}))


class _SonyLikeSource(_FakeSource):
    """sony-remote shape: `capture` reports focus_position, `get_status` the
    mounted lens."""

    def __init__(self, saved_path, focus_position=1234, lens="FE PZ 16-35mm F4 G"):
        super().__init__(saved_path)
        self.focus_position = focus_position
        self.lens = lens

    async def do_command(self, command, *, timeout=None):
        if "capture" in command:
            self.commands.append(command)
            return {"capture": {"saved_to": self.saved_path, "path": self.saved_path,
                                "focus_position": self.focus_position}}
        if "get_status" in command:
            self.commands.append(command)
            return {"connected": True, "lens": self.lens, "model": "ILCE-7RM5"}
        return await super().do_command(command, timeout=timeout)


def test_capture_feeds_source_metadata_into_the_match_check(tmp_path):
    path, _ = _synthetic_calibration(tmp_path)
    still = _patterned_still(tmp_path)
    source = _SonyLikeSource(still, focus_position=1300)
    cc = _with_calibration(_component(source, output_dir=str(tmp_path / "out")), path)
    cc._output_formats = ["jpeg"]

    out = asyncio.run(cc.do_command({"capture": {}}))["capture"]
    assert out["undistorted"] is True and out["calibration_match_checked"] is True
    assert len(out["calibration_warnings"]) == 1 and "focus_position 1300" in out["calibration_warnings"][0]
    assert any("get_status" in c for c in source.commands)

    # A matching camera: clean.
    source.focus_position = 1234
    out = asyncio.run(cc.do_command({"capture": {}}))["capture"]
    assert out["calibration_warnings"] == []

    # A ptp-style source without get_status still develops; lens goes unchecked.
    plain_source = _FakeSource(still)
    cc2 = _with_calibration(_component(plain_source, output_dir=str(tmp_path / "out2")), path)
    cc2._output_formats = ["jpeg"]
    out = asyncio.run(cc2.do_command({"capture": {}}))["capture"]
    assert out["undistorted"] is True and out["calibration_warnings"] == []
    assert out["calibration_match_checked"] is False


def test_preview_only_capture_and_deferred_preview_are_not_undistorted(tmp_path):
    """Half-size decodes are not the calibration frame; they are left alone
    (and must not trip the size check)."""
    path, _ = _synthetic_calibration(tmp_path)
    still = _patterned_still(tmp_path)
    source = _SonyLikeSource(still)
    cc = _with_calibration(_component(source, output_dir=str(tmp_path / "out")), path)

    out = asyncio.run(cc.do_command({"capture": {"output_formats": []}}))["capture"]
    assert out["undistorted"] is False and out["calibration"]["path"] == path
    assert not any("get_status" in c for c in source.commands)

    async def run():
        ticket = (await cc.do_command({"capture": {"defer": True}}))["capture"]
        return (await cc.do_command({"capture_result": {"id": ticket["capture_id"], "wait_sec": 10}}))["capture_result"]

    result = asyncio.run(run())
    assert result["status"] == "done" and "undistorted" not in result


def test_batch_develop_reports_per_file(tmp_path):
    path, _ = _synthetic_calibration(tmp_path)
    cc = _with_calibration(_component(_FakeSource(saved_path=None), output_dir=str(tmp_path / "out")), path)
    cc._output_formats = []
    a = _patterned_still(tmp_path, "a.PNG")
    b = _patterned_still(tmp_path, "b.PNG")
    out = asyncio.run(cc.do_command({"develop": {"paths": [a, b]}}))["develop"]
    assert out["count"] == 2
    assert all(r["undistorted"] is True for r in out["developed"])


# ---------------------------------------------------------------------------
# Hardening after the DSC00432.jpg incident: a RAW body handed back a developed
# JPEG, which was decoded and delivered as the master. The source's returned
# path is now validated against its file_format, used as returned (never
# rebuilt from output_dir), and a missing file names who likely removed it.
# ---------------------------------------------------------------------------


class _FakeLogger:
    """Collects (level, message) so a test can assert on what was logged."""

    def __init__(self):
        self.records = []

    def __getattr__(self, level):
        if level not in ("debug", "info", "warning", "warn", "error", "exception"):
            raise AttributeError(level)

        def log(msg, *args, **kwargs):
            self.records.append((level, str(msg)))

        return log

    def messages(self, level):
        return [m for lvl, m in self.records if lvl == level]


class _RawBodySource(_FakeSource):
    """sony-remote shape: `capture` carries `settings.file_format`, `trigger`
    already saves to the host, `download` is a no-op describe, and
    `get_settings` / `get_status` answer flat. `saved_path` is whatever file
    the body hands back - in the incident, a developed JPEG."""

    def __init__(self, saved_path, file_format="raw", settings_on_capture=True,
                 model="ILCE-7RM5", capture_dir="/tmp/sony-remote"):
        super().__init__(saved_path)
        self.file_format = file_format
        self.settings_on_capture = settings_on_capture
        self.model = model
        self.capture_dir = capture_dir

    async def do_command(self, command, *, timeout=None):
        self.commands.append(command)
        if "capture" in command:
            cap = {"path": self.saved_path, "saved_to": self.saved_path,
                   "name": os.path.basename(self.saved_path)}
            if self.settings_on_capture:
                cap["settings"] = {"iso": 100, "file_format": self.file_format}
            return {"capture": cap}
        if "trigger" in command:
            return {"trigger": {"path": self.saved_path, "saved_to": self.saved_path,
                                "name": os.path.basename(self.saved_path)}}
        if "download" in command:
            return {"download": {"path": self.saved_path, "saved_to": self.saved_path}}
        if "get_settings" in command:
            return {"iso": 100, "file_format": self.file_format}
        if "get_status" in command:
            return {"connected": True, "model": self.model, "lens": "FE PZ 16-35mm F4 G",
                    "capture_dir": self.capture_dir}
        raise ValueError("no recognized command")


def _write_jpeg(tmp_path, name="DSC00432.jpg"):
    p = str(tmp_path / name)
    Image.fromarray(np.full((8, 8, 3), 120, np.uint8)).save(p, format="JPEG")
    return p


@pytest.mark.parametrize("file_format", ["raw", "raw+jpeg", "RAW+HEIF"])
def test_capture_refuses_a_jpeg_from_a_raw_body(tmp_path, file_format):
    """The incident: file_format says RAW, the returned still is a .jpg. It is
    refused before decode, with the reason as the capture's error, and nothing
    is exported."""
    jpg = _write_jpeg(tmp_path)
    source = _RawBodySource(jpg, file_format=file_format)
    out_dir = tmp_path / "out"
    cc = _component(source, output_dir=str(out_dir))

    with pytest.raises(SourceFormatMismatch,
                       match=r"returned DSC00432\.jpg but file_format is raw"):
        asyncio.run(cc.do_command({"capture": {}}))
    assert not out_dir.exists() or not any(out_dir.iterdir())


def test_capture_file_format_falls_back_to_get_settings(tmp_path):
    """A source whose capture response has no `settings` block is asked
    `get_settings`; the check still fires."""
    jpg = _write_jpeg(tmp_path)
    source = _RawBodySource(jpg, settings_on_capture=False)
    cc = _component(source, output_dir=str(tmp_path / "out"))

    with pytest.raises(SourceFormatMismatch, match="file_format is raw"):
        asyncio.run(cc.do_command({"capture": {}}))
    assert any("get_settings" in c for c in source.commands)


def test_capture_accepts_a_jpeg_when_the_body_shoots_jpeg(tmp_path):
    """No false positive: a body set to jpeg legitimately returns a .jpg, and
    the format it reported rides along in the response."""
    jpg = _write_jpeg(tmp_path)
    cc = _component(_RawBodySource(jpg, file_format="jpeg"), output_dir=str(tmp_path / "out"))
    cc._output_formats = ["jpeg"]

    out = asyncio.run(cc.do_command({"capture": {}}))["capture"]
    assert out["source_path"] == jpg
    assert out["source_file_format"] == "jpeg"
    assert out["exports"]


def test_capture_without_a_reported_format_is_not_checked(tmp_path):
    """The ptp model exposes neither `settings` nor `get_settings`; its PNG
    still develops as before."""
    png = _write_still(tmp_path)
    cc = _component(_FakeSource(png), output_dir=str(tmp_path / "out"))
    cc._output_formats = ["jpeg"]
    out = asyncio.run(cc.do_command({"capture": {}}))["capture"]
    assert out["source_path"] == png
    assert "source_file_format" not in out


def test_deferred_capture_refuses_a_jpeg_from_a_raw_body(tmp_path):
    """Same check on the pipelined path: the background task fails, and the
    reason surfaces on `capture_result` so the webapp retakes the pose."""
    jpg = _write_jpeg(tmp_path)
    source = _RawBodySource(jpg)
    cc = _component(source, output_dir=str(tmp_path / "out"))

    async def run():
        ticket = (await cc.do_command({"capture": {"defer": True}}))["capture"]
        assert ticket["status"] == "pending"
        with pytest.raises(RuntimeError,
                           match=r"returned DSC00432\.jpg but file_format is raw"):
            await cc.do_command(
                {"capture_result": {"id": ticket["capture_id"], "wait_sec": 30}}
            )

    asyncio.run(run())
    # The deferred `download` carries no settings, so the format came from get_settings.
    assert any("get_settings" in c for c in source.commands)


def test_deferred_capture_reports_the_source_format_when_it_matches(tmp_path):
    png = _write_still(tmp_path)
    cc = _component(_RawBodySource(png, file_format="jpeg"), output_dir=str(tmp_path / "out"))

    async def run():
        ticket = (await cc.do_command({"capture": {"defer": True}}))["capture"]
        return (await cc.do_command(
            {"capture_result": {"id": ticket["capture_id"], "wait_sec": 30}}
        ))["capture_result"]

    result = asyncio.run(run())
    assert result["status"] == "done"
    assert result["source_path"] == png
    assert result["source_file_format"] == "jpeg"


def test_calibrate_use_capture_refuses_a_jpeg_from_a_raw_body(tmp_path):
    jpg = _write_jpeg(tmp_path)
    cc = _component(_RawBodySource(jpg), output_dir=str(tmp_path / "out"))
    with pytest.raises(SourceFormatMismatch, match="file_format is raw"):
        asyncio.run(cc._acquire_calibration_source({"use_capture": True}, None))


def test_missing_file_error_names_the_wrapped_camera(tmp_path):
    """The old message blamed the PTP camera's download_dir whatever the source
    was. It now names the wrapped camera and the two things that remove files
    behind this component's back."""
    source = _RawBodySource(None, model="ILCE-7RM5")
    source.name = "sony"
    cc = _component(source, output_dir=str(tmp_path / "out"))
    asyncio.run(cc._refresh_source_status(None))
    gone = str(tmp_path / "DSC00432.ARW")

    for command in ({"develop": {"path": gone}}, {"preview": {"path": gone}}):
        with pytest.raises(FileNotFoundError) as info:
            asyncio.run(cc.do_command(command))
        msg = str(info.value)
        assert gone in msg
        assert "`sony` (ILCE-7RM5)" in msg
        assert "delete_after_upload" in msg and "retention" in msg
        assert "PTP" not in msg and "download_dir" not in msg


def test_missing_file_error_without_get_status_still_names_the_component(tmp_path):
    source = _FakeSource(None)
    source.name = "ptp"
    cc = _component(source, output_dir=str(tmp_path / "out"))
    with pytest.raises(FileNotFoundError, match=r"wrapped camera `ptp`"):
        asyncio.run(cc.do_command({"develop": {"path": str(tmp_path / "IMG_0001.CR3")}}))


def test_upload_reports_a_missing_file_with_the_retention_hint(tmp_path, monkeypatch):
    present = tmp_path / "a.CR3"
    present.write_bytes(b"raw")
    gone = str(tmp_path / "b.CR3")
    cc = _uploader_component(tmp_path, monkeypatch)

    out = asyncio.run(cc._upload({"paths": [str(present), gone]}))
    assert out["uploaded"] == [str(present)]
    assert len(out["failed"]) == 1 and out["failed"][0]["path"] == gone
    assert "retention" in out["failed"][0]["error"]
    assert "delete_after_upload" in out["failed"][0]["error"]


def test_startup_probe_warns_when_output_dir_is_the_source_capture_dir(tmp_path):
    """Exports written into the source's capture directory are what a
    directory-diffing capture hands back in place of the RAW."""
    shared = tmp_path / "stills"
    shared.mkdir()
    cc = _component(_RawBodySource(None, capture_dir=str(shared)), output_dir=str(shared))
    cc.logger = _FakeLogger()

    asyncio.run(cc._probe_source_status())
    warnings = cc.logger.messages("warning")
    assert len(warnings) == 1
    assert "capture directory" in warnings[0] and str(shared) in warnings[0]
    assert cc._source_status["model"] == "ILCE-7RM5"

    # Once is enough, however many captures follow.
    asyncio.run(cc._probe_source_status())
    assert len(cc.logger.messages("warning")) == 1


def test_startup_probe_is_quiet_for_a_separate_output_dir(tmp_path):
    cc = _component(_RawBodySource(None, capture_dir=str(tmp_path / "stills")),
                    output_dir=str(tmp_path / "exports"))
    cc.logger = _FakeLogger()
    asyncio.run(cc._probe_source_status())
    assert cc.logger.messages("warning") == []

    # A source without get_status (ptp): nothing to compare, no noise.
    cc2 = _component(_FakeSource(None), output_dir=str(tmp_path / "exports"))
    cc2.logger = _FakeLogger()
    asyncio.run(cc2._probe_source_status())
    assert cc2.logger.messages("warning") == []
    assert cc2._source_status == {}


def test_capture_warns_when_the_returned_still_lives_in_output_dir(tmp_path):
    """The runtime version of the same check, for a source whose get_status
    does not say where it writes: the returned path itself shows it."""
    png = _write_still(tmp_path)          # lives in tmp_path
    cc = _component(_FakeSource(png), output_dir=str(tmp_path))
    cc._output_formats = []
    cc.logger = _FakeLogger()
    asyncio.run(cc.do_command({"capture": {}}))
    warnings = cc.logger.messages("warning")
    assert len(warnings) == 1 and "capture directory" in warnings[0]


def test_develop_logs_the_source_path_and_extension(tmp_path):
    png = _write_still(tmp_path)
    cc = _component(_FakeSource(None), output_dir=str(tmp_path / "out"))
    cc._output_formats = []
    cc.logger = _FakeLogger()
    asyncio.run(cc.do_command({"develop": {"path": png}}))
    lines = [m for m in cc.logger.messages("info") if m.startswith("develop: developing ")]
    assert len(lines) == 1
    assert png in lines[0] and "extension .png" in lines[0] and "not RAW" in lines[0]


def test_capture_logs_the_source_path_and_extension(tmp_path):
    png = _write_still(tmp_path)
    cc = _component(_FakeSource(png), output_dir=str(tmp_path / "out"))
    cc._output_formats = []
    cc.logger = _FakeLogger()
    asyncio.run(cc.do_command({"capture": {}}))
    assert any(m.startswith("capture: developing ") and png in m and "extension .png" in m
               for m in cc.logger.messages("info"))


def test_delete_allows_the_source_capture_dir_alongside_output_dir(tmp_path):
    """The webapp discards a dark RAW by the path the source returned. With
    output_dir a separate directory (as it should be), that RAW lives in the
    source's capture_dir, which is inside the delete boundary once known."""
    stills = tmp_path / "stills"
    stills.mkdir()
    exports = tmp_path / "exports"
    exports.mkdir()
    raw = stills / "DSC00432.ARW"
    raw.write_bytes(b"raw")
    elsewhere = tmp_path / "elsewhere.ARW"
    elsewhere.write_bytes(b"raw")

    cc = _component(_RawBodySource(None, capture_dir=str(stills)), output_dir=str(exports))
    # Before the source has been asked, only output_dir is deletable.
    out = asyncio.run(cc.do_command({"delete": {"paths": [str(raw)]}}))["delete"]
    assert out["deleted"] == [] and out["failed"][0]["path"] == str(raw)
    assert raw.exists()

    asyncio.run(cc._refresh_source_status(None))
    out = asyncio.run(cc.do_command(
        {"delete": {"paths": [str(raw), str(elsewhere)]}}
    ))["delete"]
    assert out["deleted"] == [str(raw)]
    assert not raw.exists()
    assert [f["path"] for f in out["failed"]] == [str(elsewhere)]
    assert elsewhere.exists()


# ---------------------------------------------------------------------------
# CONSULT-2300: a one-off UNAVAILABLE from app.viam.com's proxy (Envoy 503,
# "reset before headers") dropped one file of a set. Transient errors are now
# retried with backoff (and a redialed DataClient before the last try);
# permanent ones are not.
# ---------------------------------------------------------------------------


def _flaky_uploader(tmp_path, monkeypatch, errors_for):
    """Uploader whose chunked upload raises ``errors_for(path, attempt)`` when
    that returns an exception, and succeeds otherwise. Records each attempt on
    ``cc._attempts`` and stubs out the backoff sleeps and channel close."""
    from models import color_correction as cc_mod

    cc = _component(_FakeSource(None), output_dir=str(tmp_path))
    cc._part_id = "part-1"
    cc._attempts = []
    cc._sleeps = []
    cc._closes = 0

    async def fake_get_data_client():
        return _FakeDataClient()

    async def fake_upload_chunked(client, path, **kwargs):
        n = sum(1 for p in cc._attempts if p == path) + 1
        cc._attempts.append(path)
        exc = errors_for(path, n)
        if exc is not None:
            raise exc
        return "fake-binary-id"

    async def fake_sleep(s):
        cc._sleeps.append(s)

    def fake_close():
        cc._closes += 1

    monkeypatch.setattr(cc, "_get_data_client", fake_get_data_client)
    monkeypatch.setattr(cc, "_retire_data_client", fake_close)
    monkeypatch.setattr(ColorCorrection, "_file_upload_chunked",
                        staticmethod(fake_upload_chunked))
    monkeypatch.setattr(cc_mod.asyncio, "sleep", fake_sleep)
    return cc


def _unavailable():
    from grpclib.const import Status
    from grpclib.exceptions import GRPCError

    return GRPCError(
        Status.UNAVAILABLE,
        "upstream connect error or disconnect/reset before headers. "
        "reset reason: protocol error",
    )


def test_upload_retries_a_transient_unavailable(tmp_path, monkeypatch):
    """The ticket's repro: one UNAVAILABLE on one path, then success."""
    ok = tmp_path / "DSC00359.ARW"
    png = tmp_path / "DSC00359_16.png"
    ok.write_bytes(b"raw")
    png.write_bytes(b"png")
    cc = _flaky_uploader(
        tmp_path, monkeypatch,
        lambda p, n: _unavailable() if p == str(png) and n == 1 else None,
    )

    out = asyncio.run(cc._upload({"paths": [str(ok), str(png)]}))

    assert out["uploaded"] == [str(ok), str(png)]
    assert out["failed"] == []
    assert cc._attempts.count(str(png)) == 2
    assert cc._sleeps == [2.0]


def test_upload_reports_attempts_when_unavailable_persists(tmp_path, monkeypatch):
    png = tmp_path / "DSC00359_16.png"
    png.write_bytes(b"png")
    cc = _flaky_uploader(tmp_path, monkeypatch, lambda p, n: _unavailable())

    out = asyncio.run(cc._upload({"paths": [str(png)]}))

    assert out["uploaded"] == []
    assert len(out["failed"]) == 1
    entry = out["failed"][0]
    assert entry["path"] == str(png)
    assert entry["attempts"] == 3
    assert "UNAVAILABLE" in entry["error"] or "reset before headers" in entry["error"]
    assert cc._attempts.count(str(png)) == 3
    assert cc._sleeps == [2.0, 5.0]
    # The channel is redialed once, before the final try.
    assert cc._closes == 1
    assert png.exists()


def test_upload_retries_a_stream_terminated_error(tmp_path, monkeypatch):
    from grpclib.exceptions import StreamTerminatedError

    png = tmp_path / "a_16.png"
    png.write_bytes(b"png")
    cc = _flaky_uploader(
        tmp_path, monkeypatch,
        lambda p, n: StreamTerminatedError("Connection lost") if n == 1 else None,
    )

    out = asyncio.run(cc._upload({"paths": [str(png)]}))
    assert out["uploaded"] == [str(png)]
    assert cc._attempts.count(str(png)) == 2


def test_upload_does_not_retry_invalid_argument(tmp_path, monkeypatch):
    from grpclib.const import Status
    from grpclib.exceptions import GRPCError

    png = tmp_path / "a_16.png"
    png.write_bytes(b"png")
    cc = _flaky_uploader(
        tmp_path, monkeypatch,
        lambda p, n: GRPCError(Status.INVALID_ARGUMENT, "bad metadata"),
    )

    out = asyncio.run(cc._upload({"paths": [str(png)]}))
    assert [f["path"] for f in out["failed"]] == [str(png)]
    assert out["failed"][0]["attempts"] == 1
    assert cc._attempts == [str(png)]
    assert cc._sleeps == []
    assert cc._closes == 0


def test_upload_does_not_retry_a_missing_file(tmp_path, monkeypatch):
    gone = tmp_path / "gone_16.png"   # never written
    cc = _flaky_uploader(tmp_path, monkeypatch, lambda p, n: _unavailable())

    out = asyncio.run(cc._upload({"paths": [str(gone)]}))
    assert [f["path"] for f in out["failed"]] == [str(gone)]
    assert out["failed"][0]["attempts"] == 1
    assert cc._attempts == []      # getsize fails before any upload try
    assert cc._sleeps == []


def test_upload_does_not_retry_a_timeout(tmp_path, monkeypatch):
    png = tmp_path / "a_16.png"
    png.write_bytes(b"png")
    cc = _flaky_uploader(
        tmp_path, monkeypatch, lambda p, n: asyncio.TimeoutError()
    )

    out = asyncio.run(cc._upload({"paths": [str(png)]}))
    assert out["failed"][0]["attempts"] == 1
    assert "timed out" in out["failed"][0]["error"]
    assert cc._attempts == [str(png)]


def test_retire_data_client_closes_the_old_channel_only_later(tmp_path):
    """Redialing for a retry must not cut off another upload still streaming
    on the shared channel: the old channel is closed after a delay."""
    cc = _component(_FakeSource(None), output_dir=str(tmp_path))
    cc._upload_file_timeout_s = 0.01

    class _Chan:
        closed = 0

        def close(self):
            self.closed += 1

    class _Client:
        _channel = _Chan()

    old = _Client()
    cc._data_client = old

    async def run():
        cc._retire_data_client()
        assert cc._data_client is None
        assert old._channel.closed == 0  # still usable by in-flight uploads
        await asyncio.sleep(0)
        return old._channel.closed

    # The close is scheduled with call_later(timeout + 30 s). Rather than wait
    # that out, find the timer on the loop and fire it by hand.
    loop = asyncio.new_event_loop()
    try:
        assert loop.run_until_complete(run()) == 0
        later = [h for h in loop._scheduled if not h.cancelled()]
        assert len(later) == 1 and later[0].when() - loop.time() > 25
        later[0]._run()
        assert old._channel.closed == 1
    finally:
        loop.close()

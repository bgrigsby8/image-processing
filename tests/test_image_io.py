"""Tests for image_io: decode, transfer functions, WB option parsing, exports."""

import base64
import os
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from models.image_io import (
    EXPORT_FORMATS,
    SENSOR_FRAME_KWARGS,
    apply_orientation,
    crop_linear,
    image_dimensions,
    TONE_OPTIONS,
    _TONE_CURVES,
    _encode_srgb,
    _rawpy_wb_kwargs,
    applied_exposure_shift,
    apply_tone_curve,
    export_renditions,
    is_raw,
    linear_to_jpeg_base64,
    linear_to_srgb,
    load_linear_rgb,
    sensor_frame_record,
    sensor_light_stats,
    srgb_to_linear,
)


# ---------------------------------------------------------------------------
# sRGB transfer functions
# ---------------------------------------------------------------------------

def test_srgb_round_trip():
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


def test_srgb_known_values():
    # 0 and 1 are fixed points; mid-grey 0.5 sRGB is ~0.2140 linear.
    assert srgb_to_linear(np.float32(0.0)) == 0.0
    assert np.isclose(srgb_to_linear(np.float32(1.0)), 1.0, atol=1e-6)
    assert np.isclose(srgb_to_linear(np.float32(0.5)), 0.21404, atol=1e-4)


def test_linear_to_srgb_clips_out_of_range():
    out = linear_to_srgb(np.array([-0.5, 2.0], dtype=np.float32))
    assert out.min() >= 0.0 and out.max() <= 1.0


# ---------------------------------------------------------------------------
# RAW detection / white-balance option parsing
# ---------------------------------------------------------------------------

def test_is_raw():
    assert is_raw("/photos/IMG_0042.CR3")
    assert is_raw("shot.nef")
    assert not is_raw("shot.jpg")
    assert not is_raw("shot.tiff")


@pytest.mark.parametrize(
    "option,expected",
    [
        ("camera", {"use_camera_wb": True}),
        ("as-shot", {"use_camera_wb": True}),
        ("auto", {"use_auto_wb": True}),
        ("daylight", {}),
        ("none", {}),
        (None, {}),
        ([2.0, 1.0, 1.5, 1.0], {"user_wb": [2.0, 1.0, 1.5, 1.0]}),
    ],
)
def test_rawpy_wb_kwargs(option, expected):
    assert _rawpy_wb_kwargs(option) == expected


def test_rawpy_wb_kwargs_rejects_bad_input():
    with pytest.raises(ValueError):
        _rawpy_wb_kwargs("tungsten")
    with pytest.raises(ValueError):
        _rawpy_wb_kwargs([1.0, 2.0, 3.0])  # needs 4 multipliers


# ---------------------------------------------------------------------------
# load_linear_rgb (non-RAW path — regression for the stranded PIL fallback)
# ---------------------------------------------------------------------------

def _write_solid(tmp_path, name, value, fmt):
    p = str(tmp_path / name)
    Image.fromarray(np.full((8, 8, 3), value, np.uint8)).save(p, format=fmt)
    return p


def test_load_linear_rgb_png(tmp_path):
    """A solid sRGB PNG decodes to its exact linearized value."""
    p = _write_solid(tmp_path, "grey.png", 188, "PNG")
    out = load_linear_rgb(p)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    assert out.shape == (8, 8, 3)
    expected = srgb_to_linear(np.float32(188 / 255.0))
    assert np.allclose(out, expected, atol=1e-4)


def test_load_linear_rgb_jpeg(tmp_path):
    p = _write_solid(tmp_path, "grey.jpg", 128, "JPEG")
    out = load_linear_rgb(p)
    assert out is not None  # the original bug: non-RAW returned None
    assert out.shape == (8, 8, 3)
    # JPEG is lossy; just require the value to be near the encoded grey.
    expected = srgb_to_linear(np.float32(128 / 255.0))
    assert np.allclose(out, expected, atol=0.02)


def test_load_linear_rgb_missing_file():
    with pytest.raises(FileNotFoundError):
        load_linear_rgb("/nonexistent/IMG_0001.CR3")


# ---------------------------------------------------------------------------
# Sensor light stats (flash-misfire measurement)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "path,stops,expected",
    [
        # The trim is a RAW-stage concept: non-RAW inputs never carry it.
        ("shot.png", 1.93, 1.0),
        ("shot.jpg", -1.0, 1.0),
        # A zero trim sets no exp_shift at all.
        ("IMG_0042.CR3", 0.0, 1.0),
        ("IMG_0042.CR3", 1.93, 2.0 ** 1.93),
        # libraw clamps exp_shift to [0.25, 8]; the reported shift must match
        # what was actually baked in, not the request.
        ("IMG_0042.CR3", 4.0, 8.0),
        ("IMG_0042.CR3", -3.0, 0.25),
    ],
)
def test_applied_exposure_shift(path, stops, expected):
    assert applied_exposure_shift(path, stops) == pytest.approx(expected)


def test_sensor_light_stats_divides_out_the_trim():
    """The mean must report the light on the sensor: the same loaded pixels
    under a bigger trim mean proportionally less light."""
    linear = np.full((4, 4, 3), 0.04, dtype=np.float32)
    mean_untrimmed, _ = sensor_light_stats(linear, "IMG_0042.CR3", 0.0)
    mean_trimmed, _ = sensor_light_stats(linear, "IMG_0042.CR3", 2.0)
    assert mean_untrimmed == pytest.approx(0.04, abs=1e-6)
    assert mean_trimmed == pytest.approx(0.01, abs=1e-6)
    # Non-RAW: no trim was applied, so nothing is divided out.
    mean_png, _ = sensor_light_stats(linear, "shot.png", 2.0)
    assert mean_png == pytest.approx(0.04, abs=1e-6)


def test_sensor_light_stats_counts_clipping_speculars_post_trim():
    """Speculars clip at ~1.0 in the loaded frame whatever the trim did, so
    the fraction is measured on the loaded pixels, not the divided-out ones."""
    linear = np.full((10, 10, 3), 0.002, dtype=np.float32)
    linear[0, :2] = 1.0  # 2 of 100 pixels are clipped speculars
    mean, highlights = sensor_light_stats(linear, "IMG_0042.CR3", 1.93)
    assert highlights == pytest.approx(0.02)
    assert mean < 0.02  # the speculars barely move the divided-out mean
    # A bright grey below the clip line is not a specular.
    grey = np.full((10, 10, 3), 0.8, dtype=np.float32)
    assert sensor_light_stats(grey, "IMG_0042.CR3", 1.93)[1] == 0.0


# ---------------------------------------------------------------------------
# Encode / export
# ---------------------------------------------------------------------------

def test_encode_srgb_bit_depths():
    linear = np.full((2, 2, 3), 1.0, dtype=np.float32)
    out16 = _encode_srgb(linear, 16)
    out8 = _encode_srgb(linear, 8)
    assert out16.dtype == np.uint16 and out16.max() == 65535
    assert out8.dtype == np.uint8 and out8.max() == 255


def test_export_renditions_writes_all_formats(tmp_path):
    linear = np.full((16, 16, 3), srgb_to_linear(np.float32(0.5)), dtype=np.float32)
    written = export_renditions(linear, str(tmp_path), "shot", list(EXPORT_FORMATS))

    assert set(written) == set(EXPORT_FORMATS)
    for fmt, path in written.items():
        assert path.endswith(str(EXPORT_FORMATS[fmt]["suffix"]))

    # 8-bit formats round-trip through PIL at the encoded grey value.
    for fmt in ("tiff8", "png8"):
        arr = np.array(Image.open(written[fmt]))
        assert arr.dtype == np.uint8
        assert np.allclose(arr, 128, atol=1)

    # 16-bit TIFF master keeps full precision.
    import tifffile

    arr16 = tifffile.imread(written["tiff16"])
    assert arr16.dtype == np.uint16
    assert np.allclose(arr16, round(0.5 * 65535), atol=130)  # within ~0.2%

    # 16-bit PNG reads back uint16 at the same grey.
    import cv2

    png16 = cv2.imread(written["png16"], cv2.IMREAD_UNCHANGED)
    assert png16.dtype == np.uint16
    assert np.allclose(png16, round(0.5 * 65535), atol=130)

    # It is written via cv2, which wants BGR: a pure-red frame must land with
    # red in the red channel (cv2 reads it back as B, G, R).
    red = np.zeros((4, 4, 3), dtype=np.float32)
    red[..., 0] = 1.0
    red_path = export_renditions(red, str(tmp_path), "red", ["png16"])["png16"]
    assert cv2.imread(red_path, cv2.IMREAD_UNCHANGED)[0, 0].tolist() == [0, 0, 65535]


def test_export_renditions_rejects_unknown_format(tmp_path):
    linear = np.zeros((4, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="unknown export format"):
        export_renditions(linear, str(tmp_path), "shot", ["webp"])


def test_16bit_suffixes_do_not_collide_with_8bit():
    assert EXPORT_FORMATS["tiff16"]["suffix"] != EXPORT_FORMATS["tiff8"]["suffix"]
    assert EXPORT_FORMATS["png16"]["suffix"] != EXPORT_FORMATS["png8"]["suffix"]


def test_linear_to_jpeg_base64_downsizes():
    linear = np.full((2048, 1024, 3), 0.2, dtype=np.float32)
    b64 = linear_to_jpeg_base64(linear, max_dim=256)
    img = Image.open(BytesIO(base64.b64decode(b64)))
    assert img.format == "JPEG"
    assert max(img.size) <= 256
    # Aspect ratio preserved (2:1).
    assert img.size[1] == 256 and img.size[0] == 128


def test_linear_to_jpeg_base64_stride_keeps_values():
    """The pre-gamma stride downsample is a pure speed move - a solid frame
    must come out at the same encoded value (and size) as the slow path."""
    value = srgb_to_linear(np.float32(150 / 255.0))
    linear = np.full((1200, 900, 3), value, dtype=np.float32)
    b64 = linear_to_jpeg_base64(linear, max_dim=128)
    img = Image.open(BytesIO(base64.b64decode(b64)))
    assert img.size == (96, 128)  # 4:3 preserved through stride + thumbnail
    arr = np.array(img.convert("RGB"))
    assert np.allclose(arr, 150, atol=2)  # JPEG-lossy tolerance


def test_linear_to_jpeg_base64_no_stride_on_small_input():
    """Inputs already near the target size must not be stride-sampled away."""
    linear = np.full((300, 200, 3), 0.5, dtype=np.float32)
    b64 = linear_to_jpeg_base64(linear, max_dim=256)
    img = Image.open(BytesIO(base64.b64decode(b64)))
    # stride must stay 1 here; only thumbnail() shrinks (300 -> 256 exactly).
    assert img.size[1] == 256 and 170 <= img.size[0] <= 171


# ---------------------------------------------------------------------------
# RAW decode options (rawpy faked - no real CR3 in unit tests)
# ---------------------------------------------------------------------------

class _FakeRawpy:
    """Stands in for the rawpy module: records postprocess kwargs."""

    class ColorSpace:
        sRGB = "srgb"

    class DemosaicAlgorithm:
        class _Algo:
            isSupported = True
        DHT = _Algo()
        AHD = _Algo()

    def __init__(self, flip=0, frame=None):
        self.postprocess_kwargs = None
        self.flip = flip
        # The "sensor frame" the fake demosaics to (HxWx3 uint16).
        self.frame = (
            frame if frame is not None
            else np.arange(4 * 6 * 3, dtype=np.uint16).reshape(4, 6, 3)
        )

    def imread(self, path):
        fake = self

        class _Sizes:
            flip = fake.flip

        class _Raw:
            sizes = _Sizes()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def postprocess(self, **kwargs):
                fake.postprocess_kwargs = kwargs
                return fake.frame.copy()

        return _Raw()


def test_load_linear_rgb_half_size_passthrough(tmp_path, monkeypatch):
    import models.image_io as image_io

    fake = _FakeRawpy()
    monkeypatch.setattr(image_io, "rawpy", fake)
    raw_path = tmp_path / "IMG_0042.CR3"
    raw_path.write_bytes(b"not really a raw")

    load_linear_rgb(str(raw_path), half_size=True)
    assert fake.postprocess_kwargs["half_size"] is True
    # half_size bins the CFA, so no demosaic algorithm is requested.
    assert "demosaic_algorithm" not in fake.postprocess_kwargs

    load_linear_rgb(str(raw_path))
    assert "half_size" not in fake.postprocess_kwargs
    # full-size decode requests the configured demosaic algorithm.
    assert fake.postprocess_kwargs["demosaic_algorithm"] is _FakeRawpy.DemosaicAlgorithm.DHT


# ---------------------------------------------------------------------------
# Sensor frame: RAW is demosaiced with user_flip=0 and rotated afterwards, so a
# sensor_transform (the distortion undistorter) always sees the frame the
# calibration was measured in, whatever the camera's orientation sensor said.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flip, k", [(0, 0), (3, 2), (5, 1), (6, -1)])
def test_apply_orientation_reproduces_libraw_flip_codes(flip, k):
    img = np.arange(4 * 6 * 3, dtype=np.float32).reshape(4, 6, 3)
    out = apply_orientation(img, flip)
    assert np.array_equal(out, np.rot90(img, k))
    assert out.flags["C_CONTIGUOUS"]


def test_apply_orientation_rejects_unknown_flip():
    with pytest.raises(ValueError, match="unknown libraw flip"):
        apply_orientation(np.zeros((2, 2, 3), np.float32), 7)


def test_raw_decode_always_asks_libraw_for_the_sensor_frame(tmp_path, monkeypatch):
    """Whatever orientation the file carries, libraw is asked for user_flip=0
    and the rotation is done here - and the result still matches what libraw's
    own rotation would have produced (rot90 by the flip code)."""
    import models.image_io as image_io

    fake = _FakeRawpy(flip=6)
    monkeypatch.setattr(image_io, "rawpy", fake)
    raw_path = tmp_path / "IMG_0042.CR3"
    raw_path.write_bytes(b"not really a raw")

    out = load_linear_rgb(str(raw_path))
    assert fake.postprocess_kwargs["user_flip"] == 0
    expected = np.rot90(fake.frame.astype(np.float32) / 65535.0, -1)
    assert out.shape == (6, 4, 3)
    assert np.array_equal(out, expected)

    # An explicit user_flip wins over the file's orientation.
    out0 = load_linear_rgb(str(raw_path), user_flip=0)
    assert fake.postprocess_kwargs["user_flip"] == 0
    assert out0.shape == (4, 6, 3)
    assert np.array_equal(out0, fake.frame.astype(np.float32) / 65535.0)


def test_sensor_transform_runs_in_the_unrotated_frame(tmp_path, monkeypatch):
    import models.image_io as image_io

    fake = _FakeRawpy(flip=5)
    monkeypatch.setattr(image_io, "rawpy", fake)
    raw_path = tmp_path / "IMG_0042.CR3"
    raw_path.write_bytes(b"not really a raw")

    seen = {}

    def transform(img):
        seen["shape"] = img.shape
        return img * 0.5

    out = load_linear_rgb(str(raw_path), sensor_transform=transform)
    # The hook saw the sensor frame (4x6), not the rotated 6x4 result...
    assert seen["shape"] == (4, 6, 3)
    # ...and its output is what got rotated.
    expected = np.rot90(fake.frame.astype(np.float32) / 65535.0 * 0.5, 1)
    assert np.array_equal(out, expected)


def test_sensor_transform_applies_to_non_raw_inputs_too(tmp_path):
    p = str(tmp_path / "still.png")
    Image.fromarray(np.full((8, 10, 3), 128, np.uint8)).save(p)
    out = load_linear_rgb(p, sensor_transform=lambda img: img[:4, :5])
    assert out.shape == (4, 5, 3)


def test_sensor_frame_record_names_the_geometry_params():
    record = sensor_frame_record()
    assert record["user_flip"] == 0
    assert record["half_size"] is False
    assert "libraw_version" in record and "rawpy_version" in record
    assert SENSOR_FRAME_KWARGS == {"user_flip": 0, "half_size": False}


_REAL_CR3 = os.path.join(os.path.dirname(__file__), "..", "raw.CR3")


@pytest.mark.skipif(not os.path.exists(_REAL_CR3), reason="needs the local raw.CR3 (gitignored)")
def test_explicit_rotation_is_byte_identical_to_libraw_rotating(monkeypatch):
    """On a real flip=6 file, decoding in the sensor frame and rotating here
    must reproduce libraw's own EXIF rotation exactly - the no-calibration
    pipeline stays byte-identical to the pre-hook behaviour."""
    import rawpy

    with rawpy.imread(_REAL_CR3) as raw:
        assert raw.sizes.flip != 0, "this check needs a rotated file"
        libraw = raw.postprocess(
            output_bps=16, gamma=(1, 1), no_auto_bright=True,
            output_color=rawpy.ColorSpace.sRGB, use_camera_wb=True, half_size=True,
        )
    ours = load_linear_rgb(_REAL_CR3, half_size=True)
    assert ours.shape == libraw.shape
    assert np.array_equal(ours, libraw.astype(np.float32) / 65535.0)


# ---------------------------------------------------------------------------
# Delivery tone curves
# ---------------------------------------------------------------------------

def test_tone_none_is_identity():
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    assert np.array_equal(apply_tone_curve(x, "none"), x)
    assert np.array_equal(apply_tone_curve(x, None), x)


def _gray(values):
    """Stack scalar/1-D sRGB values into neutral RGB triples - the tone curve
    now reads luma, so it needs a colour (..., 3) input."""
    v = np.atleast_1d(np.asarray(values, np.float32))
    return np.stack([v, v, v], axis=-1)


def test_tone_curves_pass_through_their_anchors():
    # On a neutral patch the luminance-only curve must reproduce the measured
    # ColorChecker mapping at the anchor points (that's what makes "c1" match
    # Capture One); R=G=B in => R=G=B out at the anchor value.
    for tone in ("c1", "c1-match", "bright", "medium"):
        xs, ys = _TONE_CURVES[tone]
        got = apply_tone_curve(_gray(np.asarray(xs, np.float32) / 255.0), tone) * 255.0
        assert np.allclose(got[..., 0], ys, atol=0.5), (tone, got[..., 0], ys)
        # neutral in, neutral out - for the per-channel curve too
        assert np.allclose(got[..., 0], got[..., 1]) and np.allclose(got[..., 1], got[..., 2])


def test_c1_match_is_per_channel_and_listed():
    # c1-match reproduces Capture One's per-channel film curve, so a saturated
    # colour's channels are curved independently: the result equals the curve
    # applied to each channel, not a luminance-scaled copy of the input.
    assert "c1-match" in TONE_OPTIONS
    color = np.array([[0.6, 0.3, 0.15]], np.float32)
    out = apply_tone_curve(color, "c1-match")[0]
    per_channel = np.array([apply_tone_curve(_gray(c), "c1-match")[0, 0] for c in color[0]])
    assert np.allclose(out, per_channel, atol=1e-5), (out, per_channel)
    ratio_in = color[0] / color[0].max()
    assert not np.allclose(ratio_in, out / out.max(), atol=0.02)  # hue is *not* preserved, by design
    # The fitted knots: mid-grey (ColorChecker neutral 6.5 as this pipeline
    # renders it at the as-shot exposure) lands where Capture One puts it.
    mid = float(apply_tone_curve(_gray(134.2 / 255.0), "c1-match")[0, 0]) * 255.0
    assert abs(mid - 204.9) < 0.5


def test_tone_curve_preserves_hue():
    # The whole point of luminance-only application: a saturated colour keeps its
    # channel ratios (hue/saturation) - only its brightness changes.
    color = np.array([[0.6, 0.3, 0.15]], np.float32)  # an orange
    out = apply_tone_curve(color, "c1")[0]
    ratio_in = color[0] / color[0].max()
    ratio_out = out / out.max()
    assert np.allclose(ratio_in, ratio_out, atol=0.02), (ratio_in, ratio_out)


def test_tone_curves_are_monotonic_and_lift_midtones():
    ramp = _gray(np.linspace(0.0, 1.0, 4000, dtype=np.float32))
    for tone in ("c1", "c1-match", "bright", "medium"):
        out = apply_tone_curve(ramp, tone)[..., 0]
        # Monotone (Fritsch-Carlson) => no tonal inversion / overshoot.
        assert (np.diff(out) >= -1e-6).all()
        assert out.min() >= 0.0 and out.max() <= 1.0
        # Mid-grey is lifted above the colour-accurate value (the whole point).
        mid = float(apply_tone_curve(_gray(160 / 255.0), tone)[0, 0]) * 255.0
        assert mid > 165
    # "bright" lifts more than "medium" at mid-grey.
    g = _gray(160 / 255.0)
    assert apply_tone_curve(g, "bright")[0, 0] > apply_tone_curve(g, "medium")[0, 0]
    # "c1" is an S-curve: it lifts mid-grey (asserted above) but *deepens* the
    # shadows - a deep shadow comes out darker than it went in.
    shadow = _gray(53 / 255.0)
    assert apply_tone_curve(shadow, "c1")[0, 0] < shadow[0, 0]


def test_tone_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown tone"):
        apply_tone_curve(np.zeros((2, 2), np.float32), "punchy")


def test_export_applies_tone_curve(tmp_path):
    # A flat mid-grey frame exports brighter under "bright" than under "none".
    mid = np.full((4, 4, 3), srgb_to_linear(np.float32(160 / 255.0)), dtype=np.float32)
    none = export_renditions(mid, str(tmp_path / "n"), "g", ["tiff8"], tone="none")
    bright = export_renditions(mid, str(tmp_path / "b"), "g", ["tiff8"], tone="bright")
    from PIL import Image as _Image
    n = np.array(_Image.open(none["tiff8"]))
    b = np.array(_Image.open(bright["tiff8"]))
    assert round(float(n.mean())) == 160          # accurate: unchanged
    assert float(b.mean()) > 195                   # lifted toward Capture One's ~200


# ---------------------------------------------------------------------------
# Capture sharpening / demosaic selection
# ---------------------------------------------------------------------------

from models.image_io import (  # noqa: E402
    DEMOSAIC_ALGORITHMS,
    SHARPEN_OPTIONS,
    _demosaic_algorithm,
    apply_sharpen,
)


def test_sharpen_none_is_identity():
    img = np.random.default_rng(0).uniform(0, 1, (16, 16, 3)).astype(np.float32)
    assert np.array_equal(apply_sharpen(img, "none"), img)
    assert np.array_equal(apply_sharpen(img, None), img)


def test_sharpen_overshoots_at_an_edge():
    """Unsharp mask must add halo overshoot at a step edge (values pushed past
    both sides), and stronger presets overshoot more."""
    img = np.full((8, 16, 3), 0.3, dtype=np.float32)
    img[:, 8:] = 0.6
    prev_over = 0.0
    for preset in ("light", "medium", "strong"):
        out = apply_sharpen(img, preset)
        assert out.max() > 0.6 and out.min() < 0.3        # halo on both sides
        over = float(out.max() - 0.6)
        assert over > prev_over                            # monotonic with strength
        prev_over = over
        assert out.min() >= 0.0 and out.max() <= 1.0       # stays in range


def test_sharpen_rejects_unknown():
    with pytest.raises(ValueError, match="unknown sharpen"):
        apply_sharpen(np.zeros((4, 4, 3), np.float32), "extra-crispy")


def test_sharpen_is_luminance_only_no_chroma_shift():
    """A neutral (grey) ramp must stay neutral after sharpening - the luma-only
    unsharp mask adds the same detail to R, G, B, so no colour fringing."""
    grey = np.linspace(0.2, 0.8, 16, dtype=np.float32)
    img = np.repeat(np.stack([grey, grey, grey], -1)[None], 8, 0)
    out = apply_sharpen(img, "strong")
    assert np.allclose(out[..., 0], out[..., 1]) and np.allclose(out[..., 1], out[..., 2])

    # A coloured edge whose channels step in different directions: the detail
    # added is one luma signal, the same on R, G and B. (Sharpening each
    # channel on its own would also keep the grey ramp above neutral.)
    edge = np.empty((8, 16, 3), dtype=np.float32)
    edge[:, :8] = (0.6, 0.3, 0.4)
    edge[:, 8:] = (0.3, 0.5, 0.4)
    added = apply_sharpen(edge, "strong") - edge
    assert np.abs(added).max() > 0.01                      # the edge was sharpened
    assert np.allclose(added[..., 0], added[..., 1], atol=1e-6)
    assert np.allclose(added[..., 1], added[..., 2], atol=1e-6)


def test_demosaic_algorithm_resolves_and_validates():
    # Real rawpy here: the supported defaults resolve; junk and GPL-only names raise.
    for name in DEMOSAIC_ALGORITHMS:
        assert _demosaic_algorithm(name) is not None
    with pytest.raises(ValueError, match="unknown demosaic"):
        _demosaic_algorithm("AMAZE")   # excluded (needs GPL pack)
    with pytest.raises(ValueError, match="unknown demosaic"):
        _demosaic_algorithm("nope")
    assert "none" in SHARPEN_OPTIONS and "DHT" in DEMOSAIC_ALGORITHMS


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def test_crop_linear_takes_the_normalized_region():
    # Distinct value per pixel so the crop's origin is unambiguous.
    img = np.arange(100 * 200 * 3, dtype=np.float32).reshape(100, 200, 3)
    out = crop_linear(img, 0.25, 0.5, 0.5, 0.25)
    # x: 0.25..0.75 of 200 = 50..150; y: 0.5..0.75 of 100 = 50..75
    assert out.shape == (25, 100, 3)
    assert np.array_equal(out, img[50:75, 50:150])


def test_crop_linear_full_frame_returns_input_untouched():
    img = np.zeros((10, 10, 3), np.float32)
    assert crop_linear(img, 0.0, 0.0, 1.0, 1.0) is img


def test_crop_linear_is_resolution_independent():
    """The same normalized rect must select the same region of a preview-sized
    and a full-sized decode - that's what lets the operator crop on the preview."""
    small = np.zeros((50, 100, 3), np.float32)
    large = np.zeros((500, 1000, 3), np.float32)
    rect = (0.1, 0.2, 0.4, 0.5)
    s, l = crop_linear(small, *rect), crop_linear(large, *rect)
    assert s.shape[0] / small.shape[0] == pytest.approx(l.shape[0] / large.shape[0])
    assert s.shape[1] / small.shape[1] == pytest.approx(l.shape[1] / large.shape[1])


def test_crop_linear_clamps_degenerate_rect_to_one_pixel():
    img = np.zeros((10, 10, 3), np.float32)
    out = crop_linear(img, 0.999, 0.999, 0.0005, 0.0005)
    assert out.shape[0] >= 1 and out.shape[1] >= 1


def test_crop_linear_preserves_channels_and_dtype():
    img = np.random.rand(20, 30, 3).astype(np.float32)
    out = crop_linear(img, 0.0, 0.0, 0.5, 0.5)
    assert out.shape == (10, 15, 3) and out.dtype == np.float32


def test_image_dimensions_reads_a_header_without_decoding(tmp_path):
    p = str(tmp_path / "wide.png")
    Image.fromarray(np.zeros((300, 700, 3), np.uint8)).save(p)
    assert image_dimensions(p) == (700, 300)


def test_image_dimensions_matches_what_load_linear_rgb_returns(tmp_path):
    """The sizing decision in `preview` only holds if the probe agrees with the
    decode about which axis is which."""
    p = str(tmp_path / "tall.png")
    Image.fromarray(np.zeros((400, 150, 3), np.uint8)).save(p)
    w, h = image_dimensions(p)
    decoded = load_linear_rgb(p)
    assert (w, h) == (decoded.shape[1], decoded.shape[0])

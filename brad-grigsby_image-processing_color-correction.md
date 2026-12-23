# Model brad-grigsby:image-processing:color-correction

A camera component that wraps another (source) camera and applies a 3×3 Color
Correction Matrix (CCM) to its images. The CCM is fitted from a photo of a
Calibrite / X-Rite **ColorChecker Classic** (24 patches), so colors come out
consistent under your lighting.

It works two ways:

- **Streaming** — `get_images` proxies the source camera and color-corrects
  every JPEG/PNG frame (names preserved). Used by the control tab, data
  manager, and vision services.
- **DoCommand** — a studio-grade RAW developer. `capture` triggers a still on
  the source camera (e.g. the `ptp` model), and `develop` processes RAW/image
  files already on disk. Both run the same pipeline:

  - RAW (CR3/NEF/ARW/RAF/DNG/…) is demosaiced to **16-bit linear** with
    [rawpy](https://pypi.org/project/rawpy/) (auto-brightness off, white balance
    applied at the raw stage), so no tonal precision is lost before correction.
  - White balance and the CCM are applied in **linear light**.
  - The result is written out as rendered exports (16-bit TIFF, JPEG, etc.),
    tagged with an sRGB ICC profile.
  - It's **non-destructive**: the original RAW is never modified. The
    adjustments are recorded in a `<name>.json` sidecar next to it, the way
    Capture One / Lightroom keep edits separate from the negative.

> **Color space:** output is sRGB, because the CCM is fitted against sRGB
> ColorChecker references. True wide-gamut output (ProPhoto, etc.) would need the
> calibration reworked against wide-gamut references.

## Requirements

The RAW pipeline needs native libraries (`rawpy` bundling LibRaw, `tifffile`,
`opencv-python-headless`). These install from `requirements.txt` as prebuilt
wheels on `linux/amd64`, `linux/arm64`, and `darwin/arm64`. See the
[module README](README.md#system-requirements) for the minimal/headless cases
where a system package (`libraw-dev`, `libglib2.0-0`) is needed — `setup.sh`
installs those automatically on Debian/Ubuntu.

## Configuration

```json
{
  "camera": "my-ptp-cam",
  "ccm": [
    [1.16, -0.08, -0.04],
    [-0.10, 1.28, -0.10],
    [0.00, 0.02, 0.72]
  ],
  "output_dir": "/photos/exports",
  "output_formats": ["tiff16", "jpeg"]
}
```

### Attributes

| Name             | Type         | Inclusion | Description                                                                             |
|------------------|--------------|-----------|-----------------------------------------------------------------------------------------|
| `camera`         | string       | Required  | Source camera to wrap; declared as a dependency. Required even for `develop`.           |
| `ccm`            | 3×3 array    | Optional  | Color correction matrix from `calibrate_color`. Omit to pass images through unchanged.  |
| `output_dir`     | string       | Optional  | Where `capture`/`develop` write exports. Default: next to the source file. Give it a directory of its own — **not** the source camera's `capture_dir` / `download_dir`: exports mixed in with the stills get pruned by the camera's retention, and a camera that finds its new still by diffing the directory can hand back an export instead of the RAW. A warning is logged at startup (and on the first capture) when the two coincide. |
| `output_formats` | string[]     | Optional  | Any of `tiff16`/`tiff8`/`jpeg`/`png16`/`png8`. Default: all four.                       |
| `jpeg_quality`   | int          | Optional  | JPEG export quality. Default `95`.                                                      |
| `white_balance`  | string/array | Optional  | RAW white balance: `camera` (default), `auto`, `daylight`, or `[r,g,b,g2]` multipliers. |
| `exposure_stops` | number       | Optional  | Default exposure compensation (stops) applied at the raw stage. Paste the value `calibrate_color` reports to render captures at the calibrated reference brightness. Default `0`. A per-call `exposure_stops` overrides it. |
| `tone`           | string       | Optional  | Delivery "look" applied on export: `none` (default — colour-accurate / colorimetric output), `medium`, `bright`, or `c1` (Capture One-style midtone lifts, applied to luminance only so the CCM keeps hue accurate), or `c1-match` (a per-channel curve fitted against a Capture One default export of the same A7R V RAW — closest to what a photographer sees in C1, at the cost of C1's hue twist on saturated colours; see below). Applied to every export and the preview; recorded in the sidecar. A per-call `tone` overrides it. |
| `sharpen`        | string       | Optional  | Capture sharpening (luminance unsharp mask): `none` (default), `light`, `medium`, `strong`. RAW is soft before sharpening, so an unsharpened export looks blurry next to a Capture One / Lightroom render. Applied to every export and the preview; recorded in the sidecar. A per-call `sharpen` overrides it. |
| `demosaic`       | string       | Optional  | RAW demosaic algorithm: `DHT` (default — sharper than libraw's stock AHD), or `AHD`/`AAHD`/`DCB`/`VNG`/`PPG`. (AMAZE/LMMSE need GPL demosaic packs not bundled in the libraw wheels.) A per-call `demosaic` overrides it. |
| `write_sidecar`  | boolean      | Optional  | Write a `<name>.json` sidecar recording the development. Default `true`.                |
| `part_id`        | string       | Optional  | Machine part to attach `upload`s to. Defaults to `VIAM_MACHINE_PART_ID` from the env.   |
| `delete_after_upload` | boolean | Optional  | Remove each local file once its `upload` succeeds (failed uploads keep their files for retry). Default `false`. |
| `upload_calibration_shots` | boolean | Optional  | Upload the chart frame `calibrate_color` shoots with `use_capture` to Viam, tagged `calibration` (plus `calibration-failed` when the fit failed). Runs in the background after the result returns; follows `delete_after_upload`. Default `true`. |
| `upload_dial_timeout_s` | number | Optional  | Deadline for authenticating to app.viam.com on the first `upload`. Default `30`. |
| `upload_file_timeout_s` | number | Optional  | Per-file deadline for an `upload` transfer (a stalled file fails on its own rather than wedging the submit). Default `180`. |
| `distortion_calibration` | string | Optional | Path of a lens distortion + lateral CA calibration JSON from `scripts/calibrate_distortion.py` (see the [module README](README.md#lens-distortion-calibration) and [`calibration/README.md`](calibration/README.md)). Every full-size `develop`/`capture` is undistorted right after the demosaic, before the EXIF rotation, WB, CCM, and export. A configured file that is missing or invalid is a configuration error. Absent: the pipeline is unchanged. |
| `undistort`      | boolean      | Optional  | Apply the calibration. Default `true` when `distortion_calibration` is set; `false` loads and validates it without applying (for A/B comparison). A per-call `undistort` overrides it. |
| `correct_lateral_ca` | boolean  | Optional  | Also remap R and B by the calibration's lateral CA model (G is the reference). Default `true`; moot for a file without a `lateral_ca` block. |
| `undistort_interpolation` | string | Optional | Resampling filter on the 16-bit linear data: `cubic` (default), `lanczos4`, or `linear`. |
| `strict_calibration_match` | boolean | Optional | A lens / `zoom_position` / `focus_position` mismatch between the calibration and what the source camera reported fails the develop instead of warning. Default `false`. A frame-size mismatch is always an error. |
| `raw_focus_table` | object | Optional | For the per-shot focus check: focal length in mm -> list of `[follow-focus position, FocusPosition2]` pairs measured on your lens. Default: the rig's FE PZ 16-35mm F4 G at 16 and 35 mm. See [Focus check on every shot](#focus-check-on-every-shot). |
| `raw_focus_tolerance` | number | Optional | How many `FocusPosition2` steps a shot may be off and still pass the focus check. Default `3`. |
| `cache_undistort_maps` | boolean | Optional | Keep the remap tables in memory after the first develop (~1.4 GB at 61 MP with CA, ~0.5 GB without; a few seconds to rebuild). Default `true`; set `false` on a memory-constrained rig PC. |

If no `ccm` is given, the component passes images through unchanged (identity
matrix); the RAW develop still runs (demosaic + export) but applies no color
correction. To get a matrix, run `calibrate_color` and copy the returned `ccm`
into this attribute.

### Export file naming

Exports are written to `output_dir` (or next to the source) as
`<stem><suffix>`: `tiff16` → `_16.tif`, `tiff8` → `.tif`, `jpeg` → `.jpg`,
`png16` → `_16.png`, `png8` → `.png`. When the **source itself** is a JPEG/PNG/
TIFF (not a RAW), exports get a `_corrected` suffix so the original is never
overwritten.

## DoCommand

### Calibrate

Place the ColorChecker Classic in frame, then fit a CCM. With `use_capture:
true` it calibrates from a full-resolution still via the source camera's
`capture` command; otherwise it uses the source's live/streaming frame. The
fitted matrix is applied immediately and returned — copy it into the `ccm`
config attribute to persist it across restarts.

```json
{
  "calibrate_color": {
    "use_capture": true
  }
}
```

Options: `use_capture` (bool), `capture_options` (object forwarded to the source
capture, default `{"af": true}`), `white_balance` (used when developing the RAW
for calibration), `patch_centers` (24 `[x, y]` pixel coords in ColorChecker
order — use this when the chart does not fill the frame), `radius` (int, patch
sampling radius), `upload` (`false` to skip archiving the chart frame, or an
object of `upload` options such as extra `tags`; default
`upload_calibration_shots`).

Returns the fitted `ccm`, the measured `white_balance`, and `exposure_stops` —
copy all three into the matching config attributes to persist the calibration.
`exposure_stops` is the brightness offset the chart implied vs. the reference;
setting it renders captures at the calibrated brightness without re-shooting (use
it when the flash can't reach the reference optically). Also returns a `delta_e`
quality report (mean/max color error before vs. after) and a `neutral_brightness`
readout (measured vs. reference per grey patch). RAW sources also return
`sensor_mean_luminance` — the chart frame's light level in the same sensor
units deferred captures report, for use as the scene's calibrated reference
when checking later captures for underexposure (a flash at the wrong power
looks lit to a misfire check, but not next to this reference).

### Capture a corrected still

Triggers a full-resolution still on the source camera, develops it through the
pipeline, and writes the exports + sidecar. Returns a small base64 JPEG
**preview** (the full-resolution image stays on disk).

```json
{
  "capture": {
    "capture_options": { "af": true },
    "white_balance": "camera",
    "exposure_stops": 0,
    "output_formats": ["tiff16", "jpeg"]
  }
}
```

Options (all optional): `capture_options` (forwarded to the source's `capture`),
`white_balance`, `exposure_stops` (exposure compensation applied at the raw
stage), `tone` (delivery look: `none`/`medium`/`bright`/`c1`/`c1-match`), `sharpen` (capture
sharpening: `none`/`light`/`medium`/`strong`), `demosaic` (RAW demosaic
algorithm), `output_formats`, `output_dir`, `undistort` (apply the configured
distortion calibration; a per-call `false` gives an uncorrected frame to
compare against). Each overrides the config default for this call.

With a `distortion_calibration` configured, the capture also runs the
calibration match check: the source's `capture` response is read for
`zoom_position` / `focus_position` (sony-remote reports `focus_position`
today) and its `get_status` for the mounted `lens`. A mismatch is logged and
returned in `calibration_warnings` (or fails the capture under
`strict_calibration_match`); a source without those commands (the ptp model)
is developed with the match logged as not checked. A frame whose size differs
from the calibration's `image_size` is always an error.

The still the source returns is used by the absolute path it reports
(`saved_to` / `path`), wherever the source keeps its files — it is never
re-derived from `output_dir`. When the source also reports what it shoots
(sony-remote's `settings.file_format` on the capture response, or its
`get_settings`), a returned file that contradicts a RAW format — a developed
`DSC00432.jpg` from a body set to `raw` — is **refused before decode**: the
capture fails with `source camera returned DSC00432.jpg but file_format is
raw ...` (on the deferred path, `capture_result` fails with it) so the caller
can retake instead of shipping an 8-bit JPEG as the master. The format the
source reported is echoed as `source_file_format`. A source that exposes
neither (the ptp model) is not checked. Every develop logs the source path and
its extension at info level.

> **Sharpness:** RAW captures are soft before sharpening — every developer
> (Capture One, Lightroom) applies a default capture sharpen, so an unsharpened
> export looks blurry next to theirs. Set `sharpen: medium` to match. The
> `demosaic` default (`DHT`) is also sharper than libraw's stock AHD.

> **Accurate vs. the Capture One look:** with `tone: none` (default) the pipeline
> is colorimetric — a mid-grey card lands on its true sRGB value (~160), which
> looks darker than Capture One because C1 applies a default tone curve that lifts
> midtones (mid-grey ~200). Set `tone: bright` to reproduce that lift (or `medium`
> for roughly half). The CCM is untouched, so hue stays accurate — only
> lightness/contrast changes.
>
> `tone: c1-match` goes further: it is fitted (2026-09-23, A7R V) so that this
> pipeline's render of a RAW at the **as-shot exposure** (`exposure_stops: 0`)
> lands on Capture One's default export of the same RAW — the six ColorChecker
> neutrals within 1.3 dE, all 24 patches at 6.8 dE mean (the residual is C1's
> colour profile lifting dark blues and purples, which no tone curve reaches).
> It is applied per channel, as C1 does, so saturated colours pick up C1's hue
> and saturation shift. Two things follow: it is only a C1 match when the
> develop is not also exposure-trimmed — a calibration `exposure_stops` on top
> renders that much brighter than C1 would — and it is a look, not an accurate
> rendering; `none` remains the colorimetric reference.

Returns:

```json
{
  "source_path": "/photos/IMG_0042.CR3",
  "exports": { "tiff16": "/photos/IMG_0042_16.tif", "jpeg": "/photos/IMG_0042.jpg" },
  "sidecar": "/photos/IMG_0042.json",
  "ccm_applied": true,
  "color_space": "sRGB",
  "undistorted": true,
  "lateral_ca_corrected": true,
  "calibration": {
    "path": "/opt/nines/calibration/a7rv-selp1635g-16mm-f8.json",
    "created_at": "2026-09-10T15:42:00Z",
    "rms_reprojection_px": 0.38,
    "sha256": "…"
  },
  "calibration_warnings": [],
  "calibration_match_checked": true,
  "image_base64": "<downsized JPEG preview>",
  "mime_type": "image/jpeg"
}
```

`undistorted` / `lateral_ca_corrected` are always present (`false` with no
calibration configured, for a preview-only capture, or with `undistort:
false`); `calibration`, `calibration_warnings`, and `calibration_match_checked`
appear whenever a calibration is configured. The same fields are written to
the sidecar, so an export can always be traced to the calibration that shaped
it.

### Develop existing files (no camera)

Point at a RAW or image file already on disk — no camera trigger needed. Takes
the same options as `capture`.

```json
{ "develop": { "path": "/photos/IMG_0042.CR3" } }
```

Batch several files at once with `paths`:

```json
{ "develop": { "paths": ["/photos/a.CR3", "/photos/b.CR3"], "output_dir": "/exports" } }
```

A single `path` returns the same shape as `capture` (including a preview). A
`paths` list returns `{"developed": [ ...per-file results... ], "count": N}`
with previews omitted to keep the response small.

A `develop` has no capture response to read camera metadata from, so with a
`distortion_calibration` configured the match check only sees the frame size
unless you pass what the camera reported when the file was shot:
`zoom_position`, `focus_position`, and/or `lens`. Without them the develop
proceeds and logs that the metadata match was not checked
(`calibration_match_checked: false`).

```json
{ "develop": { "path": "/photos/DSC00042.ARW", "zoom_position": 0, "focus_position": 1234 } }
```

### Upload to Viam

Uploads files already on disk straight to the Viam cloud, tagged for retrieval —
so full-resolution RAW/TIFF/JPEG never have to travel back through a browser to
be saved. Pass every path you want stored together (e.g. all the files sharing a
capture's stem) and a tag like the SKU.

```json
{
  "upload": {
    "paths": ["/photos/IMG_0042.CR3", "/photos/IMG_0042_16.tif", "/photos/IMG_0042.jpg"],
    "tags": ["sku:ABC123", "ABC123"]
  }
}
```

Options: `paths` (required), `tags`, `name` (operator-chosen stem replacing the
capture stem on every file), `part_id` (override the configured/env part id),
`component_name` (camera to associate the data with; defaults to this
component's name), `delete_after_upload` (override the config attribute).
Authentication uses the `VIAM_API_KEY` /
`VIAM_API_KEY_ID` that Viam injects into the module process — no credentials
need configuring, but the machine must be cloud-connected. Returns
`{"uploaded": [...paths], "uploaded_ids": {path: binary data id}, "count": N,
"failed": [{"path", "error"}], "deleted": [...paths]}` — a failed file is
reported but does not abort the others, and is never deleted locally.
`uploaded_ids` says where each uploaded file landed in Viam Data, for a caller
that needs the cloud copy afterwards (for example to make a signed download
link for it).

### Delete local files

Removes files from the machine's disk — skipped captures that were never
uploaded, or sets already confirmed in the cloud. Nothing else in the pipeline
deletes local files, so without this (or `delete_after_upload`) the download
directory grows by every frame ever shot.

```json
{ "delete": { "paths": ["/photos/IMG_0041.CR3"] } }
```

Guarded: requires `output_dir` to be configured, and only files inside it — or
inside the wrapped camera's capture directory, when its `get_status` reports a
`capture_dir` (sony-remote does) — can be deleted (symlinks are resolved before
the check). The second root is what lets a RAW be discarded by the path the
source returned while `output_dir` is a separate directory. Returns
`{"deleted": [...], "count": N, "missing": [...], "failed": [{"path",
"error"}]}` — already-missing files land in `missing`, so retrying a cleanup
is harmless.

A `develop`, `preview`, or `upload` of a file that is no longer on disk fails
naming the wrapped camera (component name and reported model) and the two
things that remove files behind this component's back: another component's
`delete_after_upload`, and the camera's own retention
(`retention_max_files`).

### Focus: measure sharpness and sweep for best focus

Sharpness is ISO 12233 slanted-edge MTF50, measured on every square edge of
a checkerboard, or on the patch edges of a ColorChecker Classic (`"pattern":
"colorchecker"`). Turn the board or chart ~5° so the edges are slanted.

The ColorChecker works, with two limits. Each patch edge meets a thin black
border, so the measurement only reaches to the middle of that border: very
blurry frames read sharper than they are (the ranking stays right, so a sweep
still finds its peak). And the patches must be at least ~100 px apart in the
photo; at the outfit spot (2.6 m, 35 mm) they are ~150 px. Dark patches
blend into the border and are skipped, leaving ~80 of the 96 edges.

`measure_sharpness` scores a frame already on disk:

```json
{ "measure_sharpness": { "path": "/home/viam/images/DSC00300.ARW", "pattern": "11x8" } }
```

It returns `mtf50` (median over usable edges, cycles/pixel), `mtf50_lw_ph`,
`mtf50_iqr`, separate vertical and horizontal medians, and
`edges_used`/`edges_total`. Pass `"edges": true` for every edge's result.

`focus_sweep` finds the sharpest focus position. It drives the wrapped
camera (`set_focus_position` + `capture`) in the background and returns at
once:

```json
{ "focus_sweep": { "pattern": "11x8", "start": 45000, "stop": 65535,
                   "coarse_step": 2000, "fine_step": 400, "repeat": 3,
                   "compare": [59142] } }
```

The sweep runs four phases:

1. **Coarse:** the whole range.
2. **Fine:** a finer pass around the coarse peak.
3. **Repeat:** returns to the best position from each side, which shows
   whether focus survives the movie-mode to stills-mode switch.
4. **Compare:** one frame at each `compare` position.

Focus is put back where it started at the end, unless you pass
`"leave_at_best": true`.

Each capture waits `settle_s` (default 3) after the focus move. A capture
straight after the camera switches from movie mode back to stills can produce
no file. A failed capture is retried `capture_retries` times (default 1). If a
frame still fails, it is recorded with its error and the sweep moves on. After
`max_failures` failed frames in a row (default 3), the sweep stops with status
`failed`.

Other options: `approach_margin`, `tolerance`,
`out_dir` (default `<output_dir>/focus_sweeps/<timestamp>`), `copy_to`,
`focus_timeout_s`, `capture_timeout_s`. Unknown options are refused.

Poll for progress and the result:

```json
{ "focus_sweep_status": { "wait_sec": 30 } }
```

`status` is `running`, `done`, `cancelled` or `failed`. The response always
has `rows` (one per frame: target, read-back, MTF50, path) and shows
`best_so_far` while running. Once finished it adds `peak` (`best_position`,
`peak_mtf50`, and `usable_range`, the positions within 85 % of peak), the
`repeat` scatter, and a text `report`. The full record is written to
`manifest_path`.

`{ "focus_sweep_cancel": {} }` stops a sweep. Focus is still restored.

Each sweep row and `measure_sharpness` also report `focus_position2`, the
lens's own focus reading from the RAW (see below).

`calibrate_color` measures the same on its chart frame: a RAW calibration
returns `sharpness` (MTF50, edges used, and `focus_position2`), so every
color calibration also records how well the chart plane was in focus. It
never fails the calibration; problems show up in `sharpness.error`. Pass
`"measure_sharpness": false` to skip it.

While a sweep runs, this component refuses `capture`, `calibrate_color` and
any forwarded camera command except `get_*`. Commands sent straight to the
camera component are not blocked, so pause the webapp first.

### Focus check on every shot

Sony bodies write the lens's focus position at the moment of exposure into
each RAW: a private MakerNote byte that ExifTool calls `FocusPosition2`
(0-255, 255 = infinity, larger = farther). The camera writes it, so it is
true even when the camera's focus read-back over USB is late or wrong.

This component remembers the `position` of the last `set_focus_position`
forwarded through it to the camera. Every `capture` result (and every
deferred `capture_result`) then carries a `focus_check`:

```json
{ "status": "missed", "requested_position": 50000, "focus_position2": 176,
  "expected_focus_position2": 158.4, "delta": 17.6, "focal_length_mm": 35.0 }
```

`status` is `ok`, `missed` (more than `raw_focus_tolerance` steps off; also
logged as a warning) or `unchecked` with a `reason`: not a Sony RAW, no
`set_focus_position` since another focus command (`home_focus`,
`focus_near_far`, `autofocus_once`, ...) moved the lens, or no
`raw_focus_table` entry for the shot's focal length.

`FocusPosition2` is not in the camera's follow-focus units, and its scale
changes with zoom, so `raw_focus_table` maps one to the other per focal
length. To measure a new lens: at each zoom, move focus to a few positions
across the range, read `get_focus_position` twice (trust the second), take a
photo, and read its `FocusPosition2` (`measure_sharpness`, or
`exiftool -FocusPosition2`).

The check catches a focus move that missed. It does not tell you whether the
product is inside the sharp zone; that is what the focus sweep is for.

## Typical workflows

**Live capture (with the `ptp` or `sony-remote` model):**

1. Configure the source component to write stills to disk (`ptp`'s
   `download_dir`, `sony-remote`'s `capture_dir`), and configure
   `color-correction` with `camera` pointing at it and an `output_dir` of its
   own. Both must run on the same machine (shared filesystem).
2. Frame the ColorChecker and run `calibrate_color` (`use_capture: true`) once;
   check the returned `delta_e.after.mean` is low (a few units).
3. Copy the returned `ccm` into the `ccm` config attribute and save.
4. Run `capture` to shoot, develop, and export in one step.

**Develop a folder of existing RAWs:**

1. Configure `ccm` (and `output_dir` if you don't want exports next to the
   originals).
2. Call `develop` with `paths` listing the CR3 files. Each gets its exports +
   sidecar; the RAWs are left untouched.

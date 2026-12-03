# Known issues

## Previous tracking overlays can briefly appear in a new conversion

- **Trigger** — Start a second conversion in the same TRex session, before the new conversion has produced its first tracking data.
- **What you may see** — Outlines, trails, or identity markers from the preceding recording may briefly appear in the conversion preview, including while the new background is being calculated.
- **Impact** — Cosmetic. The overlays clear when the preview receives tracking data for the new recording. The transient display does not affect the converted PV or saved tracks.

## Conversion preview can show a `null` frame counter

- **Trigger** — Start a conversion from a single MP4 and watch the status panel while TRex calculates the background.
- **What you may see** — The frame counter briefly shows `null` before the first frame arrives.
- **Impact** — Cosmetic. The conversion uses the selected source and saves to the expected PV path.

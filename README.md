# Restaurant Table-Occupancy Tracker

Copyright (C) 2026 Jordan

Detects people in video with Ultralytics YOLO pose, tracks them with ByteTrack,
and estimates occupancy and guest counts for configured table zones.

## Setup

Requires Python 3.14 or newer and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
```

Provide an input video at `resources/videos/videoplayback.mp4` and the pose
weights named by `MODEL` in `script.py` (`yolo26n-pose.pt`). Run the tracker:

```powershell
uv run python script.py
```

The annotated video is written to `outputs/output.mp4`, and completed table
visits are written to `visits.csv`. Both are local outputs and are excluded
from version control.

Table polygons are configured in `TABLES` in `script.py`. `pick_tables.py`
offers a mouse-based way to draw polygons and saves them to `tables.json`;
copy the generated mapping into `TABLES` to use those polygons in the tracker.
The tracker currently reads its table zones from `script.py`, not from
`tables.json`.

## Privacy and demo media

The third-party demo video and any media derived from it are not included in
this repository. Video files, model weights, generated output, and cache files
are excluded by `.gitignore`. Use only footage you are authorized to process
and share; generated videos and visit logs may contain sensitive information.

## Credits and licenses

This project is licensed under the GNU Affero General Public License, version 3
(AGPL-3.0); see [LICENSE](LICENSE). Ultralytics is AGPL-3.0. Distributing this
application with Ultralytics generally requires complying with AGPL-3.0 for
the combined work, including applicable source-availability obligations.
Contact Ultralytics about a separate commercial license if you need different
distribution terms.

Installed package metadata reports these direct dependencies:

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — AGPL-3.0.
- [lapx](https://github.com/rathaROG/lapx) — MIT.

Other components used by the project:

- [OpenCV](https://github.com/opencv/opencv) — Apache-2.0 (OpenCV Python
  package metadata).
- [NumPy](https://github.com/numpy/numpy) — BSD-3-Clause; its installed
  metadata also lists 0BSD, MIT, Zlib, and CC0-1.0 for bundled components.
- [ByteTrack](https://github.com/ifzhang/ByteTrack) — the upstream project is
  MIT-licensed. This project uses the tracker distributed with Ultralytics;
  that bundled implementation is distributed as part of the AGPL-3.0
  Ultralytics package.
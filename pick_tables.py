import json
from pathlib import Path

import cv2
import numpy as np

VIDEO_PATH = str(Path(__file__).parent / "resources" / "videos" / "videoplayback.mp4")
OUTPUT_JSON = "tables.json"


def grab_frame(video_path):
    """Return the first frame of the video."""
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read video {video_path}")
    return frame


def main():
    frame = grab_frame(VIDEO_PATH)
    tables = {}
    current = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x, y))

    win = "pick tables"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        view = frame.copy()

        # Finished tables in green
        for name, pts in tables.items():
            cv2.polylines(view, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
            cv2.putText(view, name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

        # In-progress table in red
        for p in current:
            cv2.circle(view, p, 4, (0, 0, 255), -1)
        if len(current) > 1:
            cv2.polylines(view, [np.array(current, np.int32)], False, (0, 0, 255), 2)

        cv2.putText(view,
                    f"Table T{len(tables) + 1}: click corners | ENTER=finish | U=undo | ESC=save & quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF

        if k == 13 and len(current) >= 3:          # ENTER
            tables[f"T{len(tables) + 1}"] = list(current)
            current.clear()
        elif k in (ord("u"), ord("U")) and current:  # undo last point
            current.pop()
        elif k == 27:                               # ESC
            break

    cv2.destroyAllWindows()

    if current:
        print(f"Note: {len(current)} unfinished corner(s) were discarded "
              "(press Enter to finish a table, U to undo, ESC to save and quit).")
    if not tables:
        raise SystemExit("No tables were drawn - nothing saved.")

    with open(OUTPUT_JSON, "w") as f:
        json.dump({k: [list(map(int, p)) for p in v] for k, v in tables.items()}, f, indent=2)
    print(f"Saved {len(tables)} tables to {OUTPUT_JSON}\n")

    print("TABLES = {")
    for name, pts in tables.items():
        print(f'    "{name}": [{", ".join(f"({int(x)}, {int(y)})" for x, y in pts)}],')
    print("}")


if __name__ == "__main__":
    main()
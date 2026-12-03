# Import ALL Required Libraries
import csv
import os
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

# -------------------------------------------------------
# SETTINGS - edit here
# -------------------------------------------------------
BASE = Path(__file__).parent
VIDEO_PATH = str(BASE / "resources" / "videos" / "videoplayback.mp4")  # input video
OUTPUT_PATH = str(BASE / "outputs" / "output.mp4")                     # output video
CSV_PATH = str(BASE / "visits.csv")                                    # output CSV
SHOW = True                    # show a live preview window (press q to stop)
MODEL = "yolo26n-pose.pt"      # pose model (must be a *-pose model for keypoints)
CONF = 0.25                    # confidence threshold for YOLO
OCCUPY_SEC = 2.0               # seconds of presence before a table counts as occupied
FREE_SEC = 3.0                 # seconds of absence before a table counts as free
WINDOW_SEC = 2.0               # window used to smooth the guest count
STILL_SEC = 1.0                # window used to smooth seated pose + movement
MOVE_PX = 60                   # movement (pixels) within STILL_SEC that counts as "moving"
IMGSZ = 960                    # YOLO inference image size

TABLES = {
    "T1": [(143, 209), (217, 215), (180, 264), (99, 245)],
    "T2": [(229, 220), (206, 256), (302, 269), (310, 225)],
    "T3": [(366, 273), (480, 266), (540, 347), (397, 358)],
    "T4": [(170, 289), (280, 343), (257, 359), (115, 357)],
    "T5": [(28, 271), (130, 308), (58, 359), (3, 319)],
    "T6": [(470, 225), (384, 245), (399, 266), (508, 251)],
    "T7": [(434, 201), (458, 219), (386, 224), (389, 217)],
}

# Keypoint indices in the YOLO pose model
L_SH, R_SH = 5, 6
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

FONT = cv2.FONT_HERSHEY_SIMPLEX


# -------------------------------------------------------
# Helper functions
# -------------------------------------------------------
def seated_vote(box, kpts, kconf, min_conf=0.4):
    """
    One-frame vote: True = seated, False = not seated, None = unknown.

    Best signal: thigh length (hip->knee, vertical) divided by torso length
    (shoulder->hip).  seated ~0.0-0.25, standing/walking ~0.6-0.9.
    Bounding-box aspect ratio is only a fallback when keypoints are missing.
    """
    def ymean(ids):
        ys = [kpts[i][1] for i in ids if kconf[i] > min_conf]
        return float(np.mean(ys)) if ys else None

    sh = ymean((L_SH, R_SH))
    hip = ymean((L_HIP, R_HIP))
    knee = ymean((L_KNEE, R_KNEE))
    ank = ymean((L_ANKLE, R_ANKLE))

    if sh is not None and hip is not None and hip - sh > 8:
        torso = hip - sh
        if knee is not None:
            return (knee - hip) / torso < 0.45
        if ank is not None:
            return (ank - hip) / torso < 1.2

    # Fallback: knees/ankles not detected (crowded)
    x1, y1, x2, y2 = box
    aspect = (y2 - y1) / max(1.0, (x2 - x1))
    return True if aspect < 1.6 else None


def dedup(boxes, confs, iou_thr=0.7):
    """Return indices of boxes to keep. Drops near-identical boxes of the same
    person (IoU above iou_thr), keeping the one with the highest confidence."""
    order = np.argsort(-confs)
    keep = []
    for i in order:
        ok = True
        for j in keep:
            ix1, iy1 = max(boxes[i][0], boxes[j][0]), max(boxes[i][1], boxes[j][1])
            ix2, iy2 = min(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            a = (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
            b = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])
            if inter / max(1e-6, a + b - inter) > iou_thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


class TableState:
    def __init__(self, name, polygon, fps, occupy_s, free_s, window_s):
        self.name = name
        self.poly = np.array(polygon, np.int32)               # table zone polygon
        self.occupy_f = max(1, int(fps * occupy_s))           # frames to become occupied
        self.free_f = max(1, int(fps * free_s))               # frames to become free
        self.hist = deque(maxlen=max(3, int(window_s * fps)))  # recent seated counts
        self.occupied = False
        self.guests = 0          # guest count shown on screen
        self.pos_run = 0         # consecutive frames with people
        self.neg_run = 0         # consecutive frames without people
        self.start_frame = 0     # frame when current visit began
        self.peak = 0            # most guests seen during current visit

    def contains(self, pt):
        """True if the point (x, y) is inside (or on the edge of) the table zone."""
        return cv2.pointPolygonTest(self.poly, (float(pt[0]), float(pt[1])), False) >= 0

    def update(self, raw_count, frame_idx):
        """Feed this table's current seated count and the frame index.
        Returns (table, start_frame, end_frame, peak_guests) if a visit ended, else None."""
        self.hist.append(raw_count)
        freq = Counter(self.hist)
        need = 0.35 * len(self.hist)
        # Highest count seen in at least 35% of the window; otherwise the mode
        stable = max((v for v, n in freq.items() if n >= need),
                     default=freq.most_common(1)[0][0])

        finished = None
        if raw_count > 0:
            self.pos_run += 1
            self.neg_run = 0
        else:
            self.neg_run += 1
            self.pos_run = 0

        if not self.occupied and self.pos_run >= self.occupy_f:
            self.occupied = True
            self.start_frame = frame_idx - self.pos_run + 1  # first frame of presence
            self.peak = 0
        elif self.occupied and self.neg_run >= self.free_f:
            finished = (self.name, self.start_frame, frame_idx - self.neg_run + 1, self.peak)  # first frame of absence
            self.occupied, self.guests, self.start_frame = False, 0, 0

        if self.occupied:
            self.guests = max(stable, 1)
            self.peak = max(self.peak, self.guests)
        return finished


def to_np(x: Any):
    """Torch tensor (or array) -> numpy array."""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def fmt(seconds):
    """Seconds -> 'MM:SS' text."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


# -------------------------------------------------------
# Main loop
# -------------------------------------------------------
def main():
    # ---- open input video and create the output writer
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
    writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter.fourcc(*"mp4v"), fps, (W, H))

    # ---- load model and set up one TableState per zone
    model = YOLO(MODEL)
    tables = [TableState(n, p, fps, OCCUPY_SEC, FREE_SEC, WINDOW_SEC)
              for n, p in TABLES.items()]
    visits = []      # finished visits
    trails = {}      # track id -> recent centers (movement)
    vote_hist = {}   # track id -> recent seated/standing votes
    frame_idx = 0
    hist_len = max(1, int(STILL_SEC * fps))

    # ---- process the video frame by frame
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results: Any = model.track(frame, persist=True, classes=[0], conf=CONF, iou=0.4,
                                   imgsz=IMGSZ, tracker="bytetrack.yaml", verbose=False)
        res: Any = results[0]

        people = []  # (center, ignored, box, track_id)

        if res.boxes is not None and len(res.boxes):
            boxes = to_np(res.boxes.xyxy)
            confs = to_np(res.boxes.conf)
            if res.boxes.id is not None:
                ids = to_np(res.boxes.id).astype(int).tolist()
            else:
                ids = list(range(-1, -len(boxes) - 1, -1))  # unique placeholders
            if res.keypoints is not None:
                kp = to_np(res.keypoints.xy)
                kc = (to_np(res.keypoints.conf)
                      if res.keypoints.conf is not None else np.ones(kp.shape[:2]))
            else:  # not a pose model: no keypoints, seated_vote uses its fallback
                kp = np.zeros((len(boxes), 17, 2))
                kc = np.zeros((len(boxes), 17))

            for n in dedup(boxes, confs):
                b, i, k, c = boxes[n], ids[n], kp[n], kc[n]
                center = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

                # smooth the seated/standing decision over ~1 s per person
                votes = vote_hist.setdefault(i, deque(maxlen=hist_len))
                v = seated_vote(b, k, c)
                if v is not None:
                    votes.append(v)
                seated_pose = (sum(votes) / len(votes) > 0.5) if votes else False

                # moving people are ignored (walking past a table)
                trail = trails.setdefault(i, deque(maxlen=hist_len))
                trail.append(center)
                moving = np.hypot(center[0] - trail[0][0], center[1] - trail[0][1]) > MOVE_PX

                ignored = (not seated_pose) or moving
                people.append((center, ignored, b, i))

        # ---- per-table counting (once per frame, even when nobody is detected)
        for t in tables:
            seated = [p for p in people if not p[1] and t.contains(p[0])]
            done = t.update(len(seated), frame_idx)
            if done:
                name, sf, ef, peak = done
                visits.append((name, round(sf / fps, 1), round(ef / fps, 1),
                               round((ef - sf) / fps, 1), peak))

        # ---- draw people
        for center, ignored, b, i in people:
            col = (0, 165, 255) if ignored else (255, 200, 0)  # orange = ignored
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            cv2.putText(frame, f"{'ignored' if ignored else 'seated'} #{i}",
                        (int(b[0]), int(b[1]) - 6), FONT, 0.45, col, 1)

        # ---- draw tables
        for t in tables:
            col = (0, 0, 255) if t.occupied else (0, 200, 0)
            cv2.polylines(frame, [t.poly], True, col, 2)
            x, y = int(t.poly[0][0]), int(t.poly[0][1])
            label = f"{t.name} FREE"
            if t.occupied:
                label = (f"{t.name} {t.guests} guest{'s' if t.guests != 1 else ''} "
                         f"{fmt((frame_idx - t.start_frame) / fps)}")
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
            cv2.rectangle(frame, (x, y - th - 8), (x + tw + 6, y), col, -1)
            cv2.putText(frame, label, (x + 3, y - 5), FONT, 0.6, (255, 255, 255), 2)

        # ---- summary bar
        occ = sum(t.occupied for t in tables)
        guests = sum(t.guests for t in tables)
        cv2.rectangle(frame, (0, 0), (430, 34), (0, 0, 0), -1)
        cv2.putText(frame, f"Occupied {occ}/{len(tables)}  Guests {guests}  t={fmt(frame_idx / fps)}",
                    (8, 24), FONT, 0.7, (255, 255, 255), 2)

        writer.write(frame)  # save annotated frame
        if SHOW:
            cv2.imshow("restaurant", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1

    # ---- finish: close visits for tables still occupied at the end
    for t in tables:
        if t.occupied:
            visits.append((t.name, round(t.start_frame / fps, 1), round(frame_idx / fps, 1),
                           round((frame_idx - t.start_frame) / fps, 1), t.peak))
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # ---- write visit log
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "start_s", "end_s", "duration_s", "max_guests"])
        w.writerows(visits)

    print(f"Done -> {OUTPUT_PATH}, {CSV_PATH}")
    for v in visits:
        print("  visit:", v)


if __name__ == "__main__":
    main()
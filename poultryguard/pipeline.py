"""Per-frame orchestrator.

Implements the end-to-end PDF pipeline for one frame:

    Camera -> Detection -> Tracking -> Movement/Behaviour -> Abnormal/Immobility
    -> Posture classification -> Suspected mortality -> Zone localisation
    -> Automatic documentation (snapshot + DB case) -> (vet workflow downstream)

Returns an annotated frame plus structured telemetry the Streamlit UI renders.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import time
import numpy as np

from . import config, draw, reporting, vet
from .detector import Detector, Detection, build_detector
from .posture import PostureClassifier
from .behavior import BehaviorTracker, median_neighbour_spacing
from .mortality import MortalityEngine, MortState
from .zones import ZoneMap
from .database import DB


@dataclass
class FrameResult:
    annotated: np.ndarray
    count: int
    suspected: int
    abnormal: int
    assessments: list = field(default_factory=list)   # BirdAssessment
    new_case_ids: list = field(default_factory=list)
    fps: float = 0.0


class Pipeline:
    def __init__(self, settings: config.Settings | None = None,
                 db: DB | None = None, detector: Detector | None = None):
        self.s = settings or config.DEFAULTS
        self.db = db or DB()
        self.detector = detector or build_detector(self.s)
        self.posture = PostureClassifier(self.s)
        self.behavior = BehaviorTracker(self.s)
        self.mortality = MortalityEngine(self.s)
        self._zone = None
        # rolling buffer of recent frames (down-scaled) for automatic VIDEO capture
        self._clip_fps = max(5, int(self.s.fps_assumed))
        self._frame_buf = deque(maxlen=self._clip_fps * 4)   # ~4 s of footage
        import supervision as sv
        self._sv = sv
        self.tracker = sv.ByteTrack(
            track_activation_threshold=self.s.track_activation_threshold,
            minimum_matching_threshold=self.s.minimum_matching_threshold,
            lost_track_buffer=self.s.lost_track_buffer,
            frame_rate=int(self.s.fps_assumed),
        )

    def _ensure_zone(self, frame):
        if self._zone is None:
            h, w = frame.shape[:2]
            self._zone = ZoneMap(w, h, self.s)
        return self._zone

    def reset_tracks(self):
        self.tracker.reset()
        self.behavior.tracks.clear()
        self.mortality.reported.clear()
        self._frame_buf.clear()
        self._demo_pending = False

    def request_demo_event(self):
        """Force the next frame to escalate one tracked bird to suspected
        mortality, so the case -> documentation -> vet workflow can be
        demonstrated on any live feed. The underlying immobility logic is
        unchanged and still fires on genuinely motionless birds."""
        self._demo_pending = True

    # ---------------------------------------------------------------- frame
    def process_frame(self, frame: np.ndarray, now: float | None = None) -> FrameResult:
        t0 = time.time()
        now = now if now is not None else t0
        zone = self._ensure_zone(frame)
        sv = self._sv

        dets: list[Detection] = self.detector.detect(frame)

        # Keep ByteTrack activation threshold aligned with runtime confidence
        act_th = min(self.s.track_activation_threshold, self.s.conf)
        self.tracker.track_activation_threshold = act_th
        if hasattr(self.tracker, "det_thresh"):
            self.tracker.det_thresh = act_th

        # -> supervision Detections for tracking
        if dets:
            xyxy = np.array([d.xyxy for d in dets], dtype=float)
            conf = np.array([d.conf for d in dets], dtype=float)
            cls = np.array([1 if d.is_dead else 0 for d in dets], dtype=int)
        else:
            xyxy = np.zeros((0, 4)); conf = np.zeros((0,)); cls = np.zeros((0,), dtype=int)
        sd = sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)
        sd = self.tracker.update_with_detections(sd)

        tracked = []     # (track_id, centroid)
        meta = {}        # track_id -> (box, is_dead)
        for i in range(len(sd)):
            tid = int(sd.tracker_id[i]) if sd.tracker_id is not None else -1
            if tid < 0:
                continue
            x1, y1, x2, y2 = sd.xyxy[i]
            c = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            tracked.append((tid, c))
            meta[tid] = ((x1, y1, x2, y2), bool(sd.class_id[i]) if sd.class_id is not None else False)

        # buffer a down-scaled frame + tracked boxes for automatic video capture
        try:
            import cv2
            h0, w0 = frame.shape[:2]
            if w0 > 640:
                scale = 640.0 / w0
                fb = cv2.resize(frame, (640, int(h0 * scale)))
            else:
                scale = 1.0
                fb = frame.copy()
            scaled_boxes = {
                t_id: (bx[0] * scale, bx[1] * scale, bx[2] * scale, bx[3] * scale)
                for t_id, (bx, _) in meta.items()
            }
            self._frame_buf.append((fb, scaled_boxes))
        except Exception:
            pass

        centroids = [c for _, c in tracked]
        med = median_neighbour_spacing(centroids)
        self.behavior.update(tracked, now, med)

        annotated = frame.copy()
        draw.draw_zone_grid(annotated, zone)

        forced_tid = None
        if getattr(self, "_demo_pending", False) and tracked:
            forced_tid = tracked[0][0]
            self._demo_pending = False

        assessments = []
        new_cases = []
        suspected = abnormal = 0
        for tid, c in tracked:
            box, is_dead = meta[tid]
            st = self.behavior.tracks.get(tid)
            immobile_s = st.immobile_seconds(now) if st else 0.0
            moving = (st.still_since is None) if st else True
            iso = self.behavior.isolation_score(tid, tracked, med)
            pr = self.posture.predict(frame, box, moving)
            if tid == forced_tid:               # demo injection (clearly flagged)
                pr.label, pr.confidence = "lying_chest", 0.60
                pr.profile.update({"body": "prostrate", "legs": "stretched",
                                   "head": "curled", "wings": "open"})
                pr.profile["demo_injected"] = True
                immobile_s = self.s.suspected_seconds + 2.0
                moving = False
            z = zone.zone_of(c)
            a = self.mortality.assess(tid, immobile_s, pr.label, pr.confidence,
                                      iso, z, is_dead_class=is_dead)
            a.posture_conf = pr.confidence
            assessments.append((a, pr, box))

            if a.state == MortState.SUSPECTED or a.state == MortState.REPORTED:
                suspected += 1
            elif a.state == MortState.ABNORMAL:
                abnormal += 1

            draw.draw_bird(annotated, box, tid, a.state.value,
                           posture=pr.label if a.state != MortState.NORMAL else None,
                           score=a.score if a.state != MortState.NORMAL else None)

            # automatic documentation + case registration
            if self.mortality.should_open_case(a):
                cid = self._open_case(frame, a, pr, box, zone)
                new_cases.append(cid)

        # Draw & count any valid detections not yet assigned an active ByteTrack ID
        # (prevents sudden count drops on low-FPS feeds or newly seen stationary birds)
        tracked_boxes = [bx for bx, _ in meta.values()]
        untracked_boxes = []
        for d in dets:
            dx1, dy1, dx2, dy2 = d.xyxy
            d_area = max(1.0, (dx2 - dx1) * (dy2 - dy1))
            matched = False
            for tx1, ty1, tx2, ty2 in tracked_boxes:
                ix1, iy1 = max(dx1, tx1), max(dy1, ty1)
                ix2, iy2 = min(dx2, tx2), min(dy2, ty2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = d_area + max(1.0, (tx2 - tx1) * (ty2 - ty1)) - inter
                if inter / max(1.0, union) >= 0.30:
                    matched = True
                    break
            if not matched:
                untracked_boxes.append(d.xyxy)
                try:
                    import cv2
                    cv2.rectangle(annotated, (int(dx1), int(dy1)), (int(dx2), int(dy2)), draw.GREEN, 1)
                except Exception:
                    pass

        count = len(tracked) + len(untracked_boxes)
        draw.draw_counter(annotated, count, dead=suspected,
                          extra=f"{self.s.farm_id}/{self.s.house_id} age {self.s.flock_age_days}d")
        if suspected:
            draw.banner(annotated, f"SUSPECTED MORTALITY x{suspected} - case(s) opened, vet alert ready")

        dt = max(1e-3, time.time() - t0)
        return FrameResult(annotated=annotated, count=count, suspected=suspected,
                           abnormal=abnormal,
                           assessments=[a for (a, _, _) in assessments],
                           new_case_ids=new_cases, fps=1.0 / dt)

    # ---------------------------------------------------------------- case
    @staticmethod
    def _write_h264_clip(cp, frames, ww: int, hh: int, fps: float) -> str:
        """Encode evidence clip in browser-playable H.264 (fallback to mp4v)."""
        ew, eh = ww & ~1, hh & ~1
        if ew < 2 or eh < 2:
            return ""
        try:
            from fractions import Fraction
            import av

            rate = max(1, int(round(fps)))
            out_c = av.open(str(cp), mode="w", options={"movflags": "+faststart"})
            out_s = out_c.add_stream("libx264", rate=rate)
            out_s.width = ew
            out_s.height = eh
            out_s.pix_fmt = "yuv420p"
            tb = Fraction(1, rate)
            idx = 0
            for f in frames:
                if f.shape[:2] != (hh, ww):
                    continue
                vf = av.VideoFrame.from_ndarray(
                    np.ascontiguousarray(f[:eh, :ew]), format="bgr24"
                ).reformat(width=ew, height=eh, format="yuv420p")
                vf.pts = idx
                vf.time_base = tb
                for pkt in out_s.encode(vf):
                    out_c.mux(pkt)
                idx += 1
            for pkt in out_s.encode():
                out_c.mux(pkt)
            out_c.close()
            return str(cp)
        except Exception:
            import cv2
            for codec in ("avc1", "mp4v"):
                vw = cv2.VideoWriter(str(cp), cv2.VideoWriter_fourcc(*codec), fps, (ww, hh))
                if vw.isOpened():
                    for f in frames:
                        if f.shape[:2] == (hh, ww):
                            vw.write(f)
                    vw.release()
                    return str(cp)
                vw.release()
            return ""

    def _open_case(self, frame, a, pr, box, zone) -> int:
        ts = datetime.now()
        chick_ref = f"{a.track_id:03d}"
        snap_dir = config.CASES_DIR
        snap_path = snap_dir / f"case_{ts.strftime('%Y%m%d_%H%M%S')}_bird{chick_ref}.jpg"
        # crop with margin for the evidence image
        try:
            import cv2
            x1, y1, x2, y2 = [int(v) for v in box]
            pad = 30
            h, w = frame.shape[:2]
            crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
            ann = crop.copy()
            cv2.rectangle(ann, (pad if x1 - pad > 0 else x1, pad if y1 - pad > 0 else y1),
                          (ann.shape[1] - pad, ann.shape[0] - pad), (0, 0, 255), 2)
            cv2.imwrite(str(snap_path), ann)
        except Exception:
            snap_path = ""

        # --- automatic VIDEO capture: short clip from the rolling buffer ---
        clip_path = ""
        try:
            if len(self._frame_buf) >= 3:
                import cv2
                cp = snap_dir / f"case_{ts.strftime('%Y%m%d_%H%M%S')}_bird{chick_ref}.mp4"
                buf_items = list(self._frame_buf)
                hh, ww = buf_items[-1][0].shape[:2]
                h0, w0 = frame.shape[:2]
                sx, sy = ww / max(1, w0), hh / max(1, h0)
                fallback_box = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
                frames = []
                for fb, tid_boxes in buf_items:
                    if fb.shape[:2] != (hh, ww):
                        continue
                    f_ann = fb.copy()
                    bx1, by1, bx2, by2 = tid_boxes.get(a.track_id, fallback_box)
                    rx1 = max(0, min(ww - 1, int(round(bx1))))
                    ry1 = max(0, min(hh - 1, int(round(by1))))
                    rx2 = max(0, min(ww - 1, int(round(bx2))))
                    ry2 = max(0, min(hh - 1, int(round(by2))))
                    if rx2 > rx1 and ry2 > ry1:
                        cv2.rectangle(f_ann, (rx1, ry1), (rx2, ry2), draw.RED, 2)
                        cv2.putText(
                            f_ann, f"#{chick_ref}", (rx1, max(14, ry1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, draw.RED, 2, cv2.LINE_AA,
                        )
                    frames.append(f_ann)
                if len(frames) >= 3:
                    clip_path = self._write_h264_clip(cp, frames, ww, hh, float(self._clip_fps))
        except Exception:
            clip_path = ""

        premortality = self.behavior.premortality_timeline(a.track_id, time.time())
        cid = self.db.add_case(
            chick_ref=chick_ref, farm_id=self.s.farm_id, house_id=self.s.house_id,
            zone=a.zone, status="open", age_days=self.s.flock_age_days,
            detected_time=ts.strftime("%H:%M:%S"), posture=pr.label,
            posture_profile=pr.profile, immobile_s=a.immobile_s, isolation=a.isolation,
            score=a.score, reason=a.reason, snapshot_path=str(snap_path),
            clip_path=clip_path, premortality=premortality,
        )
        # --- AI health alert + auto-generated case report saved to disk ---
        self.db.add_action(cid, "alert",
                           f"AI health alert: suspected mortality (score {a.score}) at Zone {a.zone}, "
                           f"{ts.strftime('%H:%M:%S')}", vet_name="PoultryGuard AI")
        try:
            report_md = reporting.build_case_report(self.db.get_case(cid), self.db.actions_for(cid))
            rp = snap_dir / f"case_{ts.strftime('%Y%m%d_%H%M%S')}_bird{chick_ref}_report.md"
            rp.write_text(report_md, encoding="utf-8")
            self.db.update_case(cid, report_path=str(rp))
        except Exception:
            pass
        # --- automatic veterinary dispatch (no manual click needed) ---
        if getattr(self.s, "auto_notify_vet", True):
            try:
                vet.notify_vet(self.db, cid)
            except Exception:
                pass
        if getattr(self.s, "auto_book_visit", False):
            try:
                vet.book_visit(self.db, cid, vet.next_slots()[0])
            except Exception:
                pass
        return cid

"""
analyze_signals.py — full pipeline for CVVRS hand-signal compliance analysis.

Combines:
  - OSD timestamp extraction via Tesseract OCR (auto, with manual fallback)
  - GPS log loading, stop-interval detection, and video time alignment
  - Signal-coordinate mapping to expected time windows
  - ALP-focused half-neck-line signal detection
  - 8-second cooldown, 0.7-second sustain, stops excluded
  - Full annotated video output with signal count (top-right)
  - Timestamps file with wall-clock times

Usage:
    python analyze_signals.py \
        --video     cab.mp4 \
        --gps       Test_GDR_TO_MAS.xlsx \
        --signals   "Test_signal_coordinates_GDR-MAS_UP.xlsx" \
        --out_video annotated.mp4 \
        --out_timestamps signals.txt

    # If Tesseract is not installed, add:
        --video-start "2026-01-30 11:18:36"
"""
from __future__ import annotations
import argparse, os, re, statistics, sys, time, urllib.request
from collections import Counter
from datetime import datetime, timedelta

import cv2
import numpy as np
import pandas as pd

import mediapipe as mp
from mediapipe.tasks import python as mptp
from mediapipe.tasks.python import vision

# ─── optional Tesseract ───────────────────────────────────────────────────────
try:
    import pytesseract
    _TESS_OK = True
except ImportError:
    _TESS_OK = False

# ─── pose landmark indices ────────────────────────────────────────────────────
NOSE                       = 0
L_SHOULDER, R_SHOULDER     = 11, 12
L_ELBOW,    R_ELBOW        = 13, 14
L_WRIST,    R_WRIST        = 15, 16
L_PINKY,    R_PINKY        = 17, 18
L_INDEX,    R_INDEX        = 19, 20
L_THUMB,    R_THUMB        = 21, 22

SKELETON = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
]
HAND_L = [L_WRIST, L_PINKY, L_INDEX, L_THUMB]
HAND_R = [R_WRIST, R_PINKY, R_INDEX, R_THUMB]
MIN_VIS = 0.4

# ─── MediaPipe model ─────────────────────────────────────────────────────────
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

def _ensure_model() -> str:
    d = os.path.expanduser("~/.cache/cvvrs")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "pose_landmarker_full.task")
    if not os.path.exists(p):
        print("[model] downloading pose model …")
        urllib.request.urlretrieve(MODEL_URL, p)
        print(f"[model] saved {os.path.getsize(p)//1024} KB")
    return p

# ─── OSD OCR ─────────────────────────────────────────────────────────────────
_OSD = (45, 80, 25, 430)          # y0, y1, x0, x1 crop box
_WL  = '0123456789-: FriMonTueWedhSatu'
_TR  = re.compile(r'(\d{1,2})\s*:\s*(\d{1,2})(?:\s*:?\s*(\d{1,2}))?')
_DR  = re.compile(r'\b(0?[1-9]|1[0-2])\s*-\s*(0?[1-9]|[12]\d|3[01])\s*-\s*(20\d{2})\b')

def _ocr_frame(frame):
    """Return (date_tuple_or_None, time_tuple_or_None) from one video frame."""
    y0, y1, x0, x1 = _OSD
    if frame.shape[0] < y1 or frame.shape[1] < x1:
        return None, None
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = (gray > 200).astype(np.uint8) * 255
    big  = cv2.resize(mask, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    big  = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
    try:
        txt = pytesseract.image_to_string(
            255 - big, config=f'--psm 7 -c tessedit_char_whitelist="{_WL}"').strip()
    except Exception:
        return None, None
    dm = _DR.search(txt)
    tm = _TR.search(txt)
    date_t = (int(dm[1]), int(dm[2]), int(dm[3])) if dm else None
    time_t = None
    if tm:
        hh, mm = int(tm[1]), int(tm[2])
        ss = int(tm[3]) if (tm[3] not in (None, '')) else None
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            time_t = (hh, mm, ss)
    return date_t, time_t

def infer_video_start(video_path: str, n=60, min_agree=5):
    """Return (datetime_or_None, n_agreeing, message)."""
    if not _TESS_OK:
        return None, 0, "pytesseract not installed"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, 0, "cannot open video"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, nfr - 1, min(n, nfr), dtype=int)
    candidates, date_votes = [], Counter()
    try:
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok: continue
            dt, tt = _ocr_frame(frame)
            if dt: date_votes[dt] += 1
            if tt:
                hh, mm, ss = tt
                obs = hh * 3600 + mm * 60 + (ss or 0)
                candidates.append((float(obs - fi / fps), ss is not None))
    except pytesseract.TesseractNotFoundError:
        cap.release()
        return (None, 0,
                "Tesseract binary not found. Install from "
                "https://github.com/UB-Mannheim/tesseract/wiki "
                "or pass --video-start manually.")
    cap.release()
    if not candidates or not date_votes:
        return None, 0, "no readable timestamps in OSD"
    vals = sorted(c[0] for c in candidates)
    best, best_n = 0, []
    for anchor in vals:
        cluster = [v for v in vals if abs(v - anchor) <= 90]
        if len(cluster) > len(best_n):
            best = anchor; best_n = cluster
    if len(best_n) < min_agree:
        return None, len(best_n), f"only {len(best_n)} reads agree (need {min_agree})"
    ss_vals = [c[0] for c in candidates if c[1] and abs(c[0] - best) <= 90]
    refined = statistics.median(ss_vals if len(ss_vals) >= 3 else best_n)
    mm_d, dd, yyyy = date_votes.most_common(1)[0][0]
    refined = max(0.0, min(refined, 86399.0))
    h, m, s = int(refined) // 3600, (int(refined) % 3600) // 60, int(refined) % 60
    try:
        dt = datetime(yyyy, mm_d, dd, h, m, s)
        return dt, len(best_n), f"OSD-OCR: {dt.isoformat()} ({len(best_n)} reads)"
    except ValueError as e:
        return None, len(best_n), f"date error: {e}"

# ─── GPS helpers ─────────────────────────────────────────────────────────────
def load_gps(path: str) -> pd.DataFrame:
    df = pd.read_excel(path).rename(columns={
        'Logging Time': 'time', 'Latitude': 'lat',
        'Longitude': 'lon', 'Speed': 'speed_kmph',
        'last/cur stationCode': 'station'})
    if not np.issubdtype(df['time'].dtype, np.datetime64):
        df['time'] = pd.to_datetime(df['time'].astype(float), unit='D',
                                     origin=pd.Timestamp('1899-12-30'))
    return (df[['time', 'lat', 'lon', 'speed_kmph', 'station']]
            .dropna(subset=['time', 'lat', 'lon'])
            .sort_values('time').reset_index(drop=True))

def load_signals(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, header=0)
    if 'LATITUDE_RC' not in df.columns:
        df = pd.read_excel(path, header=1)
    return df.rename(columns={'LATITUDE_RC': 'lat', 'LONGITUDE_RC': 'lon',
                               'SIG_CODE': 'sig_code', 'STATION': 'station'})

def detect_stops(gps: pd.DataFrame, spd_thr=3.0, min_sec=30) -> list:
    """Return list of (start_gps_time, end_gps_time) Timestamps."""
    out, in_stop, start_t = [], False, None
    for _, row in gps.iterrows():
        stopped = row['speed_kmph'] < spd_thr
        if stopped and not in_stop:
            in_stop, start_t = True, row['time']
        elif not stopped and in_stop:
            if (row['time'] - start_t).total_seconds() >= min_sec:
                out.append((start_t, row['time']))
            in_stop = False
    if in_stop and (gps['time'].iloc[-1] - start_t).total_seconds() >= min_sec:
        out.append((start_t, gps['time'].iloc[-1]))
    return out

def gps_to_vid(gps_t, video_start: datetime) -> float:
    return (gps_t.to_pydatetime() - video_start).total_seconds()

def _hav(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    d = np.sin(np.radians(lat2-lat1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(d))

def compute_signal_windows(gps: pd.DataFrame, sigs: pd.DataFrame,
                            video_start: datetime, pre=45, post=15):
    """Return list of (window_start_vid_sec, window_end_vid_sec, sig_code)."""
    glat, glon = gps['lat'].values, gps['lon'].values
    gt = gps['time'].values
    out = []
    for _, s in sigs.iterrows():
        d = _hav(glat, glon, float(s['lat']), float(s['lon']))
        j = int(np.argmin(d))
        if float(d[j]) > 200:
            continue
        t_gps = pd.Timestamp(gt[j])
        t_vid = gps_to_vid(t_gps, video_start)
        out.append((t_vid - pre, t_vid + post, str(s['sig_code'])))
    return out

# ─── pose / signal criterion ─────────────────────────────────────────────────
def _lm_arr(pose_lm_list):
    return np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in pose_lm_list])

def pick_alp(pose_arrays: list):
    """ALP = detected person with the largest mean-shoulder y (closest to camera)."""
    if not pose_arrays:
        return None
    return max(pose_arrays, key=lambda lm: (lm[L_SHOULDER,1] + lm[R_SHOULDER,1]) / 2)

def neck_line_y(lm):
    if min(lm[L_SHOULDER,3], lm[R_SHOULDER,3], lm[NOSE,3]) < MIN_VIS:
        return None
    return float((lm[L_SHOULDER,1] + lm[R_SHOULDER,1]) / 2 + lm[NOSE,1]) / 2

def hand_above(lm, idxs, line_y):
    vis = [i for i in idxs if lm[i,3] >= MIN_VIS]
    return bool(vis) and sum(1 for i in vis if lm[i,1] < line_y) > len(vis) / 2

def is_signal(lm):
    ly = neck_line_y(lm)
    if ly is None:
        return None, False
    return ly, (hand_above(lm, HAND_L, ly) or hand_above(lm, HAND_R, ly))

# ─── rendering ───────────────────────────────────────────────────────────────
def draw_alp(frame, lm, line_y, active):
    H, W = frame.shape[:2]
    col = (0, 200, 0) if active else (0, 165, 255)
    pts = {}
    for idx in [NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                L_WRIST, R_WRIST, L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB]:
        x, y, _, v = lm[idx]
        if v >= 0.3:
            pts[idx] = (int(x*W), int(y*H))
    for a, b in SKELETON:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], col, 2)
    for p in pts.values():
        cv2.circle(frame, p, 4, col, -1)
        cv2.circle(frame, p, 4, (255,255,255), 1)
    for idx in HAND_L + HAND_R:
        if idx in pts:
            cv2.circle(frame, pts[idx], 8, (255,255,0), 2)
    if line_y and L_SHOULDER in pts and R_SHOULDER in pts:
        y_px = int(line_y * H)
        xl = max(0, min(pts[L_SHOULDER][0], pts[R_SHOULDER][0]) - 80)
        xr = min(W, max(pts[L_SHOULDER][0], pts[R_SHOULDER][0]) + 80)
        cv2.line(frame, (xl, y_px), (xr, y_px), (0, 0, 255), 2)

def draw_hud(frame, t_sec, signal_on, stopped, in_zone, zone_name, count):
    H, W = frame.shape[:2]
    # top-left: time + state
    cv2.rectangle(frame, (10,10), (300, 100), (0,0,0), -1)
    cv2.putText(frame, f"t = {t_sec:7.2f}s", (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
    if stopped:
        txt, col = "STOPPED", (0, 165, 255)
    elif signal_on:
        txt, col = "SIGNAL",  (0, 200, 0)
    else:
        txt, col = "----",    (130,130,130)
    cv2.putText(frame, txt, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)

    # expected-zone ribbon
    if in_zone:
        cv2.rectangle(frame, (0, H-36), (W, H), (0,80,160), -1)
        cv2.putText(frame, f"EXPECTED: {zone_name}", (12, H-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

    # top-right: signal count
    txt_c = f"Signals: {count}"
    (tw, _), _ = cv2.getTextSize(txt_c, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cx = W - tw - 20
    cv2.rectangle(frame, (cx-10, 10), (W-10, 55), (0,0,0), -1)
    cv2.putText(frame, txt_c, (cx, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)

# ─── main ────────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser("analyze_signals")
    ap.add_argument("--video",           required=True)
    ap.add_argument("--gps",             required=True)
    ap.add_argument("--signals",         required=True)
    ap.add_argument("--out_video",       required=True)
    ap.add_argument("--out_timestamps",  required=True)
    ap.add_argument("--video-start",     default=None,
                    help="'YYYY-MM-DD HH:MM:SS' — skip OCR if provided")
    ap.add_argument("--sample-sec",      type=float, default=0.2)
    ap.add_argument("--min-sustain-sec", type=float, default=0.7)
    ap.add_argument("--cooldown-sec",    type=float, default=8.0)
    ap.add_argument("--stop-speed",      type=float, default=3.0,
                    help="km/h below which train is considered stopped (default 3)")
    args = ap.parse_args(argv)

    # ── 1. video start time ─────────────────────────────────────────────────
    print("=" * 60)
    if args.video_start:
        video_start = datetime.fromisoformat(args.video_start.replace(' ','T'))
        print(f"[time] manual override: {video_start.isoformat()}")
    else:
        dt, n, msg = infer_video_start(args.video)
        if dt is None:
            sys.exit(f"\n[time] OSD-OCR failed: {msg}\n"
                     "Rerun with --video-start 'YYYY-MM-DD HH:MM:SS'\n"
                     "(read the timestamp burned in the video's top-left corner)")
        video_start = dt
        print(f"[time] {msg}")

    # ── 2. GPS ──────────────────────────────────────────────────────────────
    print("[gps]  loading …")
    gps = load_gps(args.gps)
    print(f"       {len(gps)} rows  "
          f"{gps['time'].iloc[0].strftime('%H:%M:%S')} – "
          f"{gps['time'].iloc[-1].strftime('%H:%M:%S')}")

    stops_gps = detect_stops(gps, spd_thr=args.stop_speed)
    stops_vid = [(gps_to_vid(s, video_start), gps_to_vid(e, video_start))
                 for s, e in stops_gps]
    print(f"       {len(stops_gps)} stop interval(s) found:")
    for (gs, ge), (vs, ve) in zip(stops_gps, stops_vid):
        print(f"         GPS {gs.strftime('%H:%M:%S')}–{ge.strftime('%H:%M:%S')}  "
              f"→  video {max(vs,0):.0f}s – {max(ve,0):.0f}s")

    # ── 3. signal windows ───────────────────────────────────────────────────
    print("[sigs] loading …")
    sigs = load_signals(args.signals)
    print(f"       {len(sigs)} signal locations")
    windows = compute_signal_windows(gps, sigs, video_start)
    print(f"       {len(windows)} windows map to this video clip")

    def current_zone(t):
        for ws, we, sc in windows:
            if ws <= t <= we:
                return sc
        return None

    # ── 4. video I/O setup ──────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {args.video}")
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nfr  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps * args.sample_sec)))
    sustain = max(1, int(round(args.min_sustain_sec / args.sample_sec)))
    cooldown_fr = int(args.cooldown_sec * fps)
    vid_end = video_start + timedelta(seconds=nfr/fps)
    print(f"[vid]  {W}x{H} @ {fps:.1f}fps  {nfr}fr ({nfr/fps:.1f}s)")
    print(f"       sample every {step}fr | sustain {sustain} samples "
          f"({args.min_sustain_sec:.1f}s) | cooldown {args.cooldown_sec:.0f}s")
    print("=" * 60)

    out = cv2.VideoWriter(args.out_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W,H))

    # ── 5. MediaPipe ────────────────────────────────────────────────────────
    lm_opts = vision.PoseLandmarkerOptions(
        base_options=mptp.BaseOptions(model_asset_path=_ensure_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    lander = vision.PoseLandmarker.create_from_options(lm_opts)

    # ── 6. state ────────────────────────────────────────────────────────────
    consec, sig_on      = 0, False
    run_start           = None
    last_sig_end_fr     = -10**9
    signal_count        = 0
    signal_runs         = []
    last_t_ms           = -1

    # render cache
    r_lm        = None   # last ALP landmarks array
    r_line_y    = None   # last neck-line y
    r_sig_flag  = False  # last raw signal flag
    r_stopped   = False  # last stop flag

    t_wall = time.time()
    fi = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_sec = fi / fps

        if fi % step == 0:
            # ── stop check
            r_stopped = any(vs <= t_sec <= ve for vs, ve in stops_vid)

            if not r_stopped:
                # ── pose
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t_ms = max(last_t_ms + 1, int(t_sec * 1000))
                last_t_ms = t_ms
                res = lander.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)
                arrs = [_lm_arr(p) for p in res.pose_landmarks]
                alp = pick_alp(arrs)
                if alp is not None:
                    r_lm = alp
                    r_line_y, r_sig_flag = is_signal(alp)
                else:
                    r_sig_flag = False
            else:
                r_sig_flag = False

            # ── state machine
            in_cd = (fi - last_sig_end_fr) < cooldown_fr
            if r_sig_flag and not r_stopped and not in_cd:
                consec += 1
                if consec >= sustain and not sig_on:
                    sig_on        = True
                    run_start     = max(0.0, t_sec - (sustain - 1) * args.sample_sec)
                    signal_count += 1
            else:
                if sig_on:
                    signal_runs.append((run_start, t_sec - args.sample_sec))
                    last_sig_end_fr = fi
                    sig_on = False
                consec = 0

        # ── render
        if r_lm is not None:
            draw_alp(frame, r_lm, r_line_y, sig_on)
        zone = current_zone(t_sec)
        draw_hud(frame, t_sec, sig_on, r_stopped,
                 zone is not None, zone or "", signal_count)
        out.write(frame)

        fi += 1
        if fi % (int(fps) * 10) == 0:
            pct = 100 * fi / nfr
            print(f"  {fi:>6}/{nfr}  ({pct:5.1f}%)   signals so far: {signal_count}")

    # close any open run
    if sig_on:
        signal_runs.append((run_start, (fi - 1) / fps))

    cap.release()
    out.release()
    lander.close()

    # ── 7. output ────────────────────────────────────────────────────────────
    with open(args.out_timestamps, 'w') as f:
        f.write("# n, start_sec, end_sec, duration_sec, wall_start\n")
        for i, (s, e) in enumerate(signal_runs, 1):
            wall = (video_start + timedelta(seconds=s)).strftime('%H:%M:%S')
            f.write(f"{i:3d}, {s:8.2f}, {e:8.2f}, {e-s:6.2f}, {wall}\n")

    elapsed = time.time() - t_wall
    print(f"\n{'='*60}")
    print(f"Finished in {elapsed:.1f}s.   Total signals detected: {signal_count}")
    for i, (s, e) in enumerate(signal_runs, 1):
        wall = (video_start + timedelta(seconds=s)).strftime('%H:%M:%S')
        print(f"  {i:>3d}.  {s:7.2f}s → {e:7.2f}s  ({e-s:.2f}s)  [{wall}]")
    print(f"\n  Annotated video  →  {args.out_video}")
    print(f"  Timestamps file  →  {args.out_timestamps}")


if __name__ == "__main__":
    main()

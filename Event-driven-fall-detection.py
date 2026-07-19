#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
camera_fall_picam.py
Final integrated Eldercare fall-detection script (Pi3-ready)
Updated: live overlay of posture metrics during burst + decision logic + 10s cooldown.
"""

import os, re, json, time, csv, threading, queue, math, requests
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np, cv2
from gpiozero import MotionSensor
from picamera2 import Picamera2

# --------------------------
# CONFIGURATION
# --------------------------
PIR_GPIO = 17
PIR_MOTION_MIN = 1.0
PIR_NOMOTION_REQUIRED = 15.0
GRACE_MOTION_DROP = 0.30
BURST_SECONDS = 5.0
MAX_INFER_FRAMES = 5

MIC_ENABLE_DEFAULT = True
MIC_DEVICE_INDEX = None
MIC_SAMPLE_RATE_CANDIDATES = (16000, 32000, 44100, 48000)
MIC_FRAME_MS = 1000
MIC_DISTRESS_DBFS = -45.0
MIC_RECOGNIZE_MIN_SECS = 1.0
MIC_DEBUG = False
KEYWORDS = ["help","help me","me","oh","oh my","oh my god","ah","ah!","ohh","ohh!","god"]

POSE_ENABLE_DEFAULT = True
TFLITE_MODEL_PATH = "movenet_singlepose_lightning.tflite"
POSE_CONF_MIN = 0.15
TORSO_FALL_DEG1 = 75.0       # torso threshold for fall
TORSO_FALL_DEG2 = 60.0       # kept for compatibility (not used now)
ASPECT_MIN = 1.25            # kept for compatibility (not used now)
HANDS_FACE_NEAR_FLOOR = 0.30
REQUIRE_NEAR_FLOOR = True
RECOVERY_MOVE_SEC = 5.0
COOLDOWN_SEC = 10.0   # 10-second cooldown as requested
FRAME_W, FRAME_H = 480, 360

DATA_DIR = Path("data")
EVENTS = DATA_DIR / "events"
LOGS_DIR = DATA_DIR / "logs"
LOG_FILE = LOGS_DIR / "events.csv"

SMTP_USER=os.getenv("SMTP_USER",""); SMTP_PASS=os.getenv("SMTP_PASS",""); SMTP_TO=os.getenv("SMTP_TO","")
TG_BOT_TOKEN=os.getenv("TG_BOT_TOKEN",""); TG_CHAT_ID=os.getenv("TG_CHAT_ID","")
FAVORIOT_APIKEY=os.getenv("FAVORIOT_APIKEY",""); FAVORIOT_DEVICE_ID=os.getenv("FAVORIOT_DEVICE_ID","")
NOTE_HIGH="Please check the person’s safety immediately and assist; call emergency services if required."
NOTE_MEDIUM="Possible distress detected — please check the person and surroundings."

# --------------------------
# Global locks and queues
# --------------------------
system_busy = threading.Event()
trigger_queue = queue.Queue()  # mic → main thread camera queue

# --------------------------
# Logging helpers
# --------------------------
def ensure_dirs():
    EVENTS.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="") as f:
            csv.writer(f).writerow(["timestamp","priority","source","reason","motion_s","quiet_s","mic_text","level_dbfs","snapshot"])

def log_event_console(priority, source, reason, motion_s=0.0, quiet_s=0.0, mic_text="", level_dbfs=None, snapshot=""):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lvl = f"{level_dbfs:.1f} dBFS" if level_dbfs is not None else ""
    print(f"[LOG] {ts} | {priority} | {source} | {reason} | motion={motion_s:.2f}s quiet={quiet_s:.2f}s | mic_text=\"{mic_text}\" | level={lvl} | snapshot={snapshot}")
    with LOG_FILE.open("a", newline="") as f:
        csv.writer(f).writerow([ts, priority, source, reason, f"{motion_s:.2f}", f"{quiet_s:.2f}", mic_text or "", lvl, snapshot or ""])

# --------------------------
# Notification helpers (use environment vars on Pi)
# --------------------------
def _format_time(ts=None): return (ts or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")

def _notif_medium_mic(keyword, level_dbfs, snapshot_path=None):
    t=_format_time()
    msg=[f"⚠️ Distress Alert Detected! 🗣️ \"{keyword}\"",f"📍 Source: Microphone  🕒 {t}"]
    if snapshot_path: msg.append("📸 Snapshot captured — please check immediately.")
    msg.append(""); msg.append(NOTE_MEDIUM)
    return "\n".join(msg),f"Distress:{keyword}",t

def _notif_high_fall(torso_deg,aspect_ratio,snapshot_path=None):
    t=_format_time()
    msg=[f"🚨 Fall Detected! 📍 Source:PIR+Camera 🕒 {t}",f"🧍 Torso Angle:{int(torso_deg)}° AR={aspect_ratio:.2f}"]
    if snapshot_path: msg.append("📸 Snapshot attached")
    msg.append(""); msg.append(NOTE_HIGH)
    return "\n".join(msg),"Fall Detected",t

def send_email(subject, body, attachment_path=None):
    if not (SMTP_USER and SMTP_PASS and SMTP_TO): return
    try:
        import smtplib
        from email.mime.text import MIMEText
        from email.mime.multipart import MIMEMultipart
        from email.mime.image import MIMEImage
        msg=MIMEMultipart(); msg["From"]=SMTP_USER; msg["To"]=SMTP_TO; msg["Subject"]=subject
        msg.attach(MIMEText(body,"plain"))
        if attachment_path and Path(attachment_path).exists():
            with open(attachment_path,"rb") as f:
                img=MIMEImage(f.read())
                img.add_header("Content-Disposition","attachment",filename=Path(attachment_path).name)
                msg.attach(img)
        with smtplib.SMTP_SSL("smtp.gmail.com",465) as s:
            s.login(SMTP_USER,SMTP_PASS)
            s.send_message(msg)
        print("[MAIL] sent")
    except Exception as e:
        print("[MAIL] error:",e)

def send_telegram(text, photo_path=None):
    if not (TG_BOT_TOKEN and TG_CHAT_ID): return
    try:
        base=f"https://api.telegram.org/bot{TG_BOT_TOKEN}"
        if photo_path and Path(photo_path).exists():
            with open(photo_path,"rb") as f:
                requests.post(f"{base}/sendPhoto",data={"chat_id":TG_CHAT_ID,"caption":text},files={"photo":f})
        else:
            requests.post(f"{base}/sendMessage",data={"chat_id":TG_CHAT_ID,"text":text})
    except Exception as e:
        print("[TG] error:",e)

def send_favoriot(priority,title,body):
    if not (FAVORIOT_APIKEY and FAVORIOT_DEVICE_ID): return
    try:
        requests.post("https://apiv2.favoriot.com/v2/streams",
                      headers={"Content-Type":"application/json","apikey":FAVORIOT_APIKEY},
                      data=json.dumps({"device_developer_id":FAVORIOT_DEVICE_ID,
                                       "data":{"priority":priority,"title":title,"message":body,"ts":datetime.now().isoformat()}}))
    except Exception as e:
        print("[FAVORIOT] error:",e)

# --------------------------
# Camera helpers
# --------------------------
class with_camera:
    def __enter__(self):
        # Use create_preview_configuration for broader compatibility
        self.cam = Picamera2()
        try:
            config = self.cam.create_preview_configuration({"size": (FRAME_W, FRAME_H), "format": "RGB888"})
            self.cam.configure(config)
        except Exception:
            # fallback to older style if available
            try:
                self.cam.preview_configuration.main.size = (FRAME_W, FRAME_H)
                self.cam.preview_configuration.main.format = "RGB888"
                self.cam.configure("preview")
            except Exception:
                pass
        self.cam.start()
        time.sleep(0.08)
        return self.cam
    def __exit__(self,*_):
        try:self.cam.stop();self.cam.close()
        except:pass

def pixelate(img,scale=0.25):
    small=cv2.resize(img,(0,0),fx=scale,fy=scale)
    return cv2.resize(small,(img.shape[1],img.shape[0]))

def capture_snapshot(cam,label):
    frame=cam.capture_array()
    bgr=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
    snap=pixelate(bgr)
    ts=datetime.now().strftime("%Y%m%d_%H%M%S")
    path=EVENTS/f"{label}_{ts}.jpg"
    cv2.imwrite(str(path),snap)
    return str(path),bgr

@dataclass
class PostureResult:
    is_fall:bool; torso_deg:float; aspect_ratio:float; hands_face_near_floor:bool

# --------------------------
# Pose estimator (MoveNet)
# --------------------------
class PoseEstimator:
    def __init__(self):
        self.enabled=False; self.input_size=192
        if not (POSE_ENABLE_DEFAULT and Path(TFLITE_MODEL_PATH).exists()):
            print("[POSE] model missing or disabled → posture OFF"); return
        try:
            from tflite_runtime.interpreter import Interpreter
        except Exception:
            try:
                from tensorflow.lite.python.interpreter import Interpreter
            except Exception as e:
                print("[POSE] runtime error:", e); return
        # robust interpreter init (num_threads may not be accepted on some builds)
        try:
            self.interp = Interpreter(model_path=TFLITE_MODEL_PATH, num_threads=1)
        except TypeError:
            self.interp = Interpreter(model_path=TFLITE_MODEL_PATH)
        self.interp.allocate_tensors()
        det = self.interp.get_input_details()[0]
        self.in_idx = det["index"]
        self.out_idx = self.interp.get_output_details()[0]["index"]
        # dtype may be np.uint8 for quantized models
        self.input_dtype = det.get("dtype", np.float32)
        q = det.get("quantization", (1.0, 0))
        self.in_scale, self.in_zp = float(q[0]), int(q[1])
        self.enabled=True
        print(f"[POSE] MoveNet ready (dtype={self.input_dtype}, scale={self.in_scale}, zp={self.in_zp})")

    def _pre(self,bgr):
        img = cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(self.input_size,self.input_size))
        # Correct preprocessing for quantized (UINT8) and float models
        if self.input_dtype == np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
            return img[None,...]
        else:
            img = img.astype(np.float32)
            if np.max(img) > 1.0:
                img = img / 255.0
            return img[None,...]

    def infer(self,bgr):
        if not self.enabled: return None
        try:
            self.interp.set_tensor(self.in_idx,self._pre(bgr))
            self.interp.invoke()
            arr = np.array(self.interp.get_tensor(self.out_idx))
            # normalize common MoveNet output shapes to (17,3)
            if arr.ndim == 4:
                # typical shape (1,1,17,3)
                if arr.shape[0] == 1 and arr.shape[1] == 1:
                    arr = arr[0,0,:,:]
                else:
                    arr = arr.reshape(arr.shape[-2], arr.shape[-1])
            elif arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            return arr.reshape(-1,3)
        except Exception as e:
            print("[POSE] infer error:", e); return None

# --------------------------
# compute_posture with refined standing/sitting logic
# --------------------------
def compute_posture(bgr,keypoints):
    h,w = bgr.shape[:2]

    def kp(i):
        try:
            y,x,s = keypoints[i]
            return np.array([x*w, y*h]), float(s)
        except Exception:
            return np.array([0,0]), 0.0

    # Person presence safeguard
    PERSON_MIN_KP_COUNT = 5
    PERSON_KP_CONF = 0.30
    try:
        confs = np.array([kp_i[2] for kp_i in keypoints])
        valid_count = int(np.sum(confs >= PERSON_KP_CONF))
        if valid_count < PERSON_MIN_KP_COUNT:
            return PostureResult(False, 0.0, 0.0, False)
    except Exception:
        return PostureResult(False, 0.0, 0.0, False)

    # ---- keypoints we care about ----
    nose,cn      = kp(0)
    eye_l,ce1    = kp(1)
    eye_r,ce2    = kp(2)
    ear_l,ce3    = kp(3)
    ear_r,ce4    = kp(4)
    sh_l,c1      = kp(5)
    sh_r,c2      = kp(6)
    hip_l,c3     = kp(11)
    hip_r,c4     = kp(12)
    lw,cw        = kp(9)   # kept for compatibility (not used in near-floor)
    rw,cw2       = kp(10)

    if min(c1,c2,c3,c4) < POSE_CONF_MIN:
        return PostureResult(False, 0.0, 0.0, False)

    # --- TORSO ANGLE: 0° standing, 90° flat ---
    mid_sh  = 0.5*(sh_l + sh_r)
    mid_hip = 0.5*(hip_l + hip_r)
    v       = mid_sh - mid_hip  # [x,y] in pixels
    norm_v  = float(np.linalg.norm(v))
    if norm_v < 1e-6:
        torso_deg = 0.0
    else:
        cos_theta = abs(v[1]) / norm_v
        cos_theta = max(-1.0, min(1.0, cos_theta))
        torso_deg = math.degrees(math.acos(cos_theta))

    # --- ASPECT FEATURE ---
    ys = [sh_l[1],sh_r[1],hip_l[1],hip_r[1]]
    xs = [sh_l[0],sh_r[0],hip_l[0],hip_r[0]]
    bbox_h = max(20, max(ys) - min(ys))
    bbox_w = max(20, max(xs) - min(xs))
    raw_aspect = max(bbox_h/bbox_w, bbox_w/bbox_h)

    if torso_deg < 5.0:
        aspect = 0.0   # standing → aspect 0 as you requested
    else:
        aspect = raw_aspect

    # --- Near-floor check: ENTIRE HEAD (nose, eyes, ears) + shoulders ---
    floor_y_abs = h*(1.0 - HANDS_FACE_NEAR_FLOOR)
    hip_y_ref   = min(hip_l[1], hip_r[1]) + 0.10*h

    head_and_shoulders = [
        (nose,cn),
        (eye_l,ce1),
        (eye_r,ce2),
        (ear_l,ce3),
        (ear_r,ce4),
        (sh_l,c1),
        (sh_r,c2),
    ]

    near_floor = any(
        c >= POSE_CONF_MIN and (p[1] >= floor_y_abs or p[1] >= hip_y_ref)
        for p,c in head_and_shoulders
    )

    # --- Fall rule (avoid sitting false positives) ---
    # Only fall when:
    #  - torso ≥ 75°
    #  - AND aspect ≥ 1.2
    #  - AND (head OR shoulders) near floor
    torso_ok  = (torso_deg >= TORSO_FALL_DEG1)   # 75°
    aspect_ok = (aspect    >= 1.20)              # 1.2

    base_fall = torso_ok and aspect_ok
    is_fall   = base_fall and (near_floor if REQUIRE_NEAR_FLOOR else True)

    return PostureResult(is_fall, torso_deg, aspect, near_floor)

# --------------------------
# Microphone watcher (thread-safe trigger)
# --------------------------
class MicEvent:
    def __init__(self,kind="",peak_dbfs=-120.0,recognized_text=""):
        self.kind=kind; self.peak_dbfs=peak_dbfs; self.recognized_text=recognized_text; self.when=time.time()

def _clean_text_for_match(s:str)->str:
    s=s.upper(); s=re.sub(r"[^\w\s]"," ",s); s=re.sub(r"\s+"," ",s).strip(); return s

class MicWatcher(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.enabled=False; self.device_index=MIC_DEVICE_INDEX; self.sample_rate=None
        self.stop_flag=threading.Event(); self._last_recognize_time=0.0
        if not MIC_ENABLE_DEFAULT: return
        try:
            import speech_recognition as sr, sounddevice as sd
            self.sr,self.sd=sr,sd
        except Exception as e:
            print("[MIC] deps missing:",e); return
        if self.device_index is None:
            try:
                for i,d in enumerate(self.sd.query_devices()):
                    if d.get("max_input_channels",0)>0: self.device_index=i; break
            except Exception: pass
        if self.device_index is None: print("[MIC] no input device → disabled"); return
        for sr_cand in MIC_SAMPLE_RATE_CANDIDATES:
            try:
                with self.sd.InputStream(device=self.device_index,channels=1,samplerate=sr_cand,dtype="float32"): pass
                self.sample_rate=sr_cand; break
            except Exception: continue
        if self.sample_rate is None: print("[MIC] no valid rate → disabled"); return
        print(f"[MIC] using device {self.device_index} @ {self.sample_rate}Hz")
        self.enabled=True; self.recognizer=self.sr.Recognizer()
        self._keywords=tuple([_clean_text_for_match(k) for k in KEYWORDS])

    def _dbfs(self,samples):
        if samples is None or samples.size==0: return -120.0
        rms=math.sqrt(float(np.mean(np.square(samples)+1e-12)))
        return 20.0*math.log10(max(rms,1e-9))

    def _float_to_pcm(self,arr):
        if arr is None or arr.size==0: return b""
        ints=(np.clip(arr,-1.0,1.0)*32767.0).astype(np.int16); return ints.tobytes()

    def _recognize_async(self,pcm_bytes,sr_rate,peak_db):
        def worker():
            try:
                audio=self.sr.AudioData(pcm_bytes,sr_rate,2)
                try: text=self.recognizer.recognize_google(audio)
                except self.sr.UnknownValueError: return
                except self.sr.RequestError: return
                cleaned=_clean_text_for_match(text)
                for kw in self._keywords:
                    if kw and (kw in cleaned.split() or kw in cleaned):
                        if time.time()-self._last_recognize_time>=MIC_RECOGNIZE_MIN_SECS:
                            self._last_recognize_time=time.time()
                            evt=MicEvent("help",peak_db,text)
                            trigger_queue.put_nowait(evt)  # push to main thread
                            print(f'[MIC] Heard: "{text}" → TRIGGER')
                            return
                print(f'[MIC] Heard: "{text}" (no match)')
            except Exception: return
        threading.Thread(target=worker,daemon=True).start()

    def run(self):
        if not self.enabled: return
        import sounddevice as sd
        frame_len=int(self.sample_rate*(MIC_FRAME_MS/1000.0))
        with sd.InputStream(device=self.device_index,channels=1,samplerate=self.sample_rate,dtype="float32") as stream:
            print(f"[MIC] listening @ {self.sample_rate}Hz")
            while not self.stop_flag.is_set():
                try: buf,_=stream.read(frame_len)
                except Exception: time.sleep(0.05); continue
                if buf is None or buf.size==0: continue
                audio=buf[:,0].astype(np.float32); db=self._dbfs(audio)
                if MIC_DEBUG: print(f"[MIC] level:{db:.1f} dBFS")
                if db>=MIC_DISTRESS_DBFS:
                    self._recognize_async(self._float_to_pcm(audio),self.sample_rate,db)
                else: time.sleep(0.01)
    def stop(self): self.stop_flag.set()

# --------------------------
# Camera burst (headless-safe) with live overlay
# --------------------------
def run_camera_burst(pose,trigger_reason,mic_evt=None):
    """
    Capture a BURST_SECONDS preview while running MoveNet inference up to MAX_INFER_FRAMES times.
    Draw live overlay showing torso angle, aspect ratio, hand/face near-floor flag, and a posture label.
    Returns: best_pr, best_kp, snap_path.
    """
    best_pr=PostureResult(False,0.0,0.0,False); best_kp=None; snap_path=""; headless=False
    # show_no_person_until controls brief display of the "No person detected" warning
    show_no_person_until = 0.0
    NO_PERSON_WARN_SEC = 1.5  # show warning briefly (1–2s)
    PERSON_MIN_KP_COUNT = 5   # require at least this many keypoints with good confidence
    PERSON_KP_CONF = 0.30     # per-keypoint confidence threshold for person detection

    print(f"[CAMERA] burst started (trigger={trigger_reason})")
    try:
        with with_camera() as cam:
            snap_path,_=capture_snapshot(cam,"burst")
            start=time.monotonic()
            infer_interval=BURST_SECONDS/max(1,MAX_INFER_FRAMES)
            next_infer_t=start
            # create window
            try:
                win_title = "Posture Analysis (Press Q to Quit)"
                cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(win_title, FRAME_W, FRAME_H)
                try:
                    cv2.moveWindow(win_title, 100, 100)
                except Exception:
                    pass
                cv2.waitKey(1)
            except Exception:
                headless=True; print("[CAMERA] headless mode — GUI not available")

            # default overlay values
            disp_torso = 0.0
            disp_aspect = 0.0
            disp_hands = False
            disp_face = False
            disp_label = "Analyzing..."
            disp_label_color = (255,255,255)

            while True:
                now=time.monotonic()
                if now-start>=BURST_SECONDS: break
                frame_rgb=cam.capture_array(); bgr=cv2.cvtColor(frame_rgb,cv2.COLOR_RGB2BGR)

                person_detected = False
                latest_kps = None

                if pose and pose.enabled and now>=next_infer_t:
                    kps = pose.infer(bgr)
                    next_infer_t += infer_interval
                    if kps is not None:
                        latest_kps = np.array(kps).reshape(-1,3)
                        # count keypoints above PERSON_KP_CONF
                        confs = latest_kps[:,2]
                        good_count = int(np.sum(confs >= PERSON_KP_CONF))
                        # ensure core torso joints (shoulders & hips) have at least POSE_CONF_MIN
                        try:
                            sh_l_conf = latest_kps[5,2]; sh_r_conf = latest_kps[6,2]
                            hip_l_conf = latest_kps[11,2]; hip_r_conf = latest_kps[12,2]
                        except Exception:
                            sh_l_conf = sh_r_conf = hip_l_conf = hip_r_conf = 0.0

                        if good_count >= PERSON_MIN_KP_COUNT and \
                           min(sh_l_conf, sh_r_conf, hip_l_conf, hip_r_conf) >= POSE_CONF_MIN:
                            person_detected = True
                        else:
                            person_detected = False

                        # If person detected, compute posture for display/decision
                        if person_detected:
                            pr = compute_posture(bgr, latest_kps)
                            # choose best: fall flag first, then torso angle
                            if (int(pr.is_fall), pr.torso_deg) > (int(best_pr.is_fall), best_pr.torso_deg):
                                best_pr, best_kp = pr, latest_kps
                            # set display values from latest inference (so overlay updates live)
                            disp_torso = pr.torso_deg
                            disp_aspect = pr.aspect_ratio
                            disp_hands = pr.hands_face_near_floor
                            disp_face = pr.hands_face_near_floor
                            if pr.is_fall:
                                disp_label = "🔴 Possible fall detected!"
                                disp_label_color = (0,0,255)  # red
                            else:
                                disp_label = "🟢 Normal posture"
                                disp_label_color = (0,200,0)  # green
                        else:
                            if now > show_no_person_until:
                                show_no_person_until = now + NO_PERSON_WARN_SEC

                # --- Skeleton drawing (your sample style) ---
                if best_kp is not None and person_detected:
                    try:
                        pts = np.array(best_kp).reshape(-1,3)  # (y, x, s) normalized

                        # joints (yellow dots)
                        for (y,x,s) in pts:
                            if s >= POSE_CONF_MIN:
                                cx, cy = int(x*FRAME_W), int(y*FRAME_H)
                                cv2.circle(bgr, (cx,cy), 3, (0,255,255), -1, lineType=cv2.LINE_AA)

                        # skeleton edges (yellow lines)
                        EDGES = [
                            (5,6),            # shoulders
                            (11,12),          # hips
                            (5,7), (7,9),     # left arm
                            (6,8), (8,10),    # right arm
                            (11,13), (13,15), # left leg
                            (12,14), (14,16)  # right leg
                        ]
                        for a,b in EDGES:
                            if a < len(pts) and b < len(pts):
                                ya,xa,sa = pts[a]
                                yb,xb,sb = pts[b]
                                if sa >= POSE_CONF_MIN and sb >= POSE_CONF_MIN:
                                    pa = (int(xa*FRAME_W), int(ya*FRAME_H))
                                    pb = (int(xb*FRAME_W), int(yb*FRAME_H))
                                    cv2.line(bgr, pa, pb, (0,255,255), 3, cv2.LINE_AA)

                        # torso guide (blue vertical + pelvis)
                        sh_l = pts[5]; sh_r = pts[6]
                        hip_l = pts[11]; hip_r = pts[12]
                        if min(sh_l[2], sh_r[2], hip_l[2], hip_r[2]) >= POSE_CONF_MIN:
                            mid_sh_y = 0.5*(sh_l[0] + sh_r[0])
                            mid_sh_x = 0.5*(sh_l[1] + sh_r[1])
                            mid_hip_y = 0.5*(hip_l[0] + hip_r[0])
                            mid_hip_x = 0.5*(hip_l[1] + hip_r[1])

                            p_sh  = (int(mid_sh_x*FRAME_W),  int(mid_sh_y*FRAME_H))
                            p_hip = (int(mid_hip_x*FRAME_W), int(mid_hip_y*FRAME_H))
                            cv2.line(bgr, p_sh, p_hip, (255,0,0), 3, cv2.LINE_AA)  # blue torso

                            hip_l_p = (int(hip_l[1]*FRAME_W), int(hip_l[0]*FRAME_H))
                            hip_r_p = (int(hip_r[1]*FRAME_W), int(hip_r[0]*FRAME_H))
                            cv2.line(bgr, hip_l_p, hip_r_p, (255,0,0), 3, cv2.LINE_AA)  # blue pelvis
                    except Exception:
                        pass

                # build overlay text lines (always show values)
                torso_text = f"torso_angle = {disp_torso:.1f}°"
                aspect_text = f"aspect = {disp_aspect:.2f}"
                hands_text = f"near_floor = {str(bool(disp_hands))}"   # now represents head/shoulder near-floor
                face_text = ""  # left for spacing
                x0, y0 = 12, 20
                line_h = 20
                overlay_h = 5*line_h + 10
                cv2.rectangle(bgr, (6,6), (300, 6 + overlay_h), (0,0,0), -1)
                cv2.putText(bgr, torso_text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(bgr, aspect_text, (x0, y0+line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(bgr, hands_text, (x0, y0+2*line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(bgr, face_text, (x0, y0+3*line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(bgr, disp_label, (x0, y0+4*line_h+4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, disp_label_color, 2, cv2.LINE_AA)

                try:
                    cv2.putText(bgr, f"Trigger: {trigger_reason}", (8, FRAME_H - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1, cv2.LINE_AA)
                except Exception:
                    pass

                if now <= show_no_person_until:
                    warn_text = "⚠️ No person detected"
                    tw, th = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(bgr, (6, overlay_h + 14),
                                  (12 + tw + 4, overlay_h + 14 + th + 6),
                                  (0, 200, 200), -1)
                    cv2.putText(bgr, warn_text, (10, overlay_h + 14 + th),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)

                if not headless:
                    try:
                        cv2.imshow(win_title, bgr)
                        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                            break
                    except Exception:
                        headless=True; print("[CAMERA] switched to headless mid-run")
                else:
                    time.sleep(0.05)

            if not headless:
                try:
                    cv2.destroyWindow(win_title)
                except Exception:
                    try: cv2.destroyAllWindows()
                    except Exception: pass
    except Exception as e:
        print("[CAMERA] error:",e)

    print(f"[CAMERA] burst completed (snapshot={snap_path})")
    return best_pr,best_kp,snap_path

# --------------------------
# PIR helper and main loop
# --------------------------
def wait_continuous(sensor,target,threshold,label):
    """
    Wait until sensor.value == target continuously for 'threshold' seconds.
    Periodically checks trigger_queue so mic events can interrupt PIR waiting.
    """
    while sensor.value!=target:
        if not trigger_queue.empty():
            return None
        time.sleep(0.02)
    t0=time.monotonic()
    while True:
        if not trigger_queue.empty():
            return None
        if sensor.value==target and (time.monotonic()-t0)>=threshold:
            print(f"[{label}] OK {time.monotonic()-t0:.1f}s ≥ {threshold:.1f}s")
            return time.monotonic()-t0
        if sensor.value!=target: t0=time.monotonic()
        time.sleep(0.05)

def main():
    ensure_dirs()
    pir=MotionSensor(PIR_GPIO,queue_len=1,sample_rate=100)
    mic=MicWatcher()
    if mic.enabled: mic.start()
    pose=PoseEstimator()
    print("[INFO] System ready. Waiting for PIR or MIC triggers.\n")

    try:
        while True:
            # MIC-triggered path
            try:
                evt=trigger_queue.get(timeout=0.1)
                if evt:
                    system_busy.set()
                    print(f"[MIC] accepted: {evt.recognized_text}")
                    best_pr,best_kp,snap = run_camera_burst(pose,f"mic:{evt.kind}",evt)

                    final_pr = best_pr
                    motion_s = 0.0
                    quiet_s = 0.0
                    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    if final_pr.is_fall and (quiet_s >= PIR_NOMOTION_REQUIRED or (evt and evt.kind in ("distress","thud","help"))):
                        reason = (f"Fall detected – torso={final_pr.torso_deg:.0f}°, AR={final_pr.aspect_ratio:.2f}, "
                                  f"near_floor={'Yes' if final_pr.hands_face_near_floor else 'No'}")
                        body = (f"🚨 Fall Detected – HIGH Priority\n📅 Time: {ts_str}\n📝 Reason: {reason}\n\nNote: {NOTE_HIGH}")
                        log_event_console("HIGH","MIC",reason,motion_s,quiet_s,evt.recognized_text,evt.peak_dbfs,snap)
                        send_email("🚨 Fall Detected", body, snap)
                        send_telegram(body, snap)
                        send_favoriot("HIGH","Fall Detected",body)
                        print("[HIGH]", reason)
                        print(f"[COOLDOWN] {COOLDOWN_SEC}s camera OFF")
                        time.sleep(COOLDOWN_SEC)
                        print("[SYS] Back to monitoring…\n")
                        system_busy.clear()
                        continue

                    if evt and not final_pr.is_fall:
                        title = "⚠️ Distress detected – MEDIUM Priority"
                        reason = f"Distress detected (voice) – '{evt.recognized_text}'"
                        body = (f"{title}\n📅 Time: {ts_str}\n📝 Reason: {reason}\n\nNote: {NOTE_MEDIUM}")
                        log_event_console("MEDIUM","MIC",reason,motion_s,quiet_s,evt.recognized_text,evt.peak_dbfs,snap)
                        send_email(title, body, snap)
                        send_telegram(body, snap)
                        send_favoriot("MEDIUM", title, body)
                        print("[MEDIUM]", reason)
                        print("[SYS] Back to monitoring…\n")
                        system_busy.clear()
                        continue

                    reason = f"No fall posture. torso={final_pr.torso_deg:.0f}° AR={final_pr.aspect_ratio:.2f}"
                    log_event_console("INFO","MIC",reason,motion_s,quiet_s,evt.recognized_text,evt.peak_dbfs,snap)
                    print("[INFO]", reason)
                    print("[SYS] Back to monitoring…\n")
                    system_busy.clear()
                    continue
            except queue.Empty:
                pass

            # PIR-triggered path
            motion_s = wait_continuous(pir,True,PIR_MOTION_MIN,"MOTION")
            if motion_s is None:
                continue
            quiet_s = wait_continuous(pir,False,PIR_NOMOTION_REQUIRED,"QUIET")
            if quiet_s is None:
                continue

            system_busy.set()
            best_pr,best_kp,snap_path = run_camera_burst(pose,f"pir motion={motion_s:.1f}s quiet={quiet_s:.1f}s")

            mic_evt = None
            try:
                mic_evt = trigger_queue.get_nowait()
            except queue.Empty:
                mic_evt = None

            final_pr = best_pr
            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if final_pr.is_fall and (quiet_s >= PIR_NOMOTION_REQUIRED or (mic_evt and mic_evt.kind in ("distress","thud","help"))):
                reason = (f"Fall detected – torso={final_pr.torso_deg:.0f}°, AR={final_pr.aspect_ratio:.2f}, "
                          f"near_floor={'Yes' if final_pr.hands_face_near_floor else 'No'}")
                body = (f"🚨 Fall Detected – HIGH Priority\n📅 Time: {ts_str}\n📝 Reason: {reason}\n\nNote: {NOTE_HIGH}")
                log_event_console("HIGH","PIR",reason,motion_s,quiet_s,
                                  mic_evt.recognized_text if mic_evt else "",
                                  mic_evt.peak_dbfs if mic_evt else None,
                                  snap_path)
                send_email("🚨 Fall Detected", body, snap_path)
                send_telegram(body, snap_path)
                send_favoriot("HIGH","Fall Detected",body)
                print("[HIGH]", reason)
                print(f"[COOLDOWN] {COOLDOWN_SEC}s camera OFF")
                time.sleep(COOLDOWN_SEC)
                print("[SYS] Back to monitoring…\n")
                system_busy.clear()
                continue

            if mic_evt and not final_pr.is_fall:
                if mic_evt.kind in ("distress","help"):
                    title = "⚠️ Distress detected – MEDIUM Priority"
                    reason = "Distress detected (sustained human voice)"
                    body = (f"{title}\n📅 Time: {ts_str}\n📝 Reason: {reason}\n\nNote: {NOTE_MEDIUM}")
                    log_event_console("MEDIUM","PIR_MIC",reason,motion_s,quiet_s,mic_evt.recognized_text,mic_evt.peak_dbfs,snap_path)
                    send_email(title, body, snap_path)
                    send_telegram(body, snap_path)
                    send_favoriot("MEDIUM", title, body)
                    print("[MEDIUM]", reason)
                    print("[SYS] Back to monitoring…\n")
                    system_busy.clear()
                    continue
                elif mic_evt.kind == "thud":
                    title = "⚠️ Impact detected – MEDIUM Priority"
                    reason = "Impact sound (thud) detected with recent PIR motion"
                    body = (f"{title}\n📅 Time: {ts_str}\n📝 Reason: {reason}\n\nNote: {NOTE_MEDIUM}")
                    log_event_console("MEDIUM","PIR_MIC",reason,motion_s,quiet_s,mic_evt.recognized_text,mic_evt.peak_dbfs,snap_path)
                    send_email(title, body, snap_path)
                    send_telegram(body, snap_path)
                    send_favoriot("MEDIUM", title, body)
                    print("[MEDIUM]", reason)
                    print("[SYS] Back to monitoring…\n")
                    system_busy.clear()
                    continue

            reason = f"No fall posture. torso={final_pr.torso_deg:.0f}° AR={final_pr.aspect_ratio:.2f}"
            log_event_console("INFO","PIR",reason,motion_s,quiet_s,"",None,snap_path)
            print("[INFO] (no alert)", reason)
            print("[SYS] Back to monitoring…\n")
            system_busy.clear()
    except KeyboardInterrupt:
        print("\n[SYS] stopped by user.")
    finally:
        if mic and mic.enabled: mic.stop()
        time.sleep(0.2)

# --------------------------
# Run entry point
# --------------------------
if __name__ == "__main__":
    main()

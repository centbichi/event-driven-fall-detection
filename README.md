# Event-Driven, Privacy-Preserving, Edge-Based Multimodal Fall Detection for Elderly Care

Python implementation of the event-driven multimodal fall detection system described in:

> S. Y. Abubakar, R. B. A. Rashid, and Z. A. Mohamud, "Event-Driven, Privacy-Preserving, Edge-Based Multimodal Fall Detection for Elderly Care," submitted to *TELKOMNIKA (Telecommunication Computing Electronics and Control)*.

The system integrates vision-based posture analysis, PIR motion sensing, and audio distress detection on a Raspberry Pi 4 edge device. A low-power PIR sensor and microphone monitor the environment continuously while the camera stays off; the camera activates only when a potential event is detected, and a rule-based multimodal fusion module confirms falls and issues alerts via Email, Telegram, and the Favoriot IoT platform.

## Hardware requirements

| Component | Model |
|---|---|
| Edge device | Raspberry Pi 4 |
| Camera module | Pi Camera (IMX219) |
| Motion sensor | PIR sensor (HC-SR501) |
| Audio sensor | USB microphone / sound sensor |

## Software requirements

- Python 3.9
- OpenCV
- TensorFlow Lite (MoveNet Lightning pose estimation model)
- SpeechRecognition (Google Speech Recognition backend)
- sounddevice
- gpiozero
- Picamera2
- NumPy
- smtplib, requests (standard library / included with Python)

Install dependencies:
```bash
pip install opencv-python tflite-runtime SpeechRecognition sounddevice gpiozero picamera2 numpy requests
```

## System overview

The system operates through five sequential states: **Idle → Triggered → Verification → Alert/Cooldown → Idle**.

- **Idle**: PIR sensor and microphone monitor continuously; camera is off.
- **Triggered**: A motion event, an impact sound above threshold, or a recognized distress keyword activates the camera for a short verification window.
- **Verification**: The camera captures frames for skeletal posture analysis (torso angle, body aspect ratio, floor proximity) while the audio module evaluates acoustic cues.
- **Alert**: A confirmed fall triggers an immediate HIGH-priority notification (Email + Telegram + Favoriot). Unconfirmed events are classified as MEDIUM (audio-only) or INFO (PIR-only) priority.
- **Cooldown**: A 10-second window suppresses repeated alerts before returning to Idle.

### Key parameters (see Tables 2–3 in the paper)

| Parameter | Value |
|---|---|
| Inactivity duration | 15 s |
| Camera verification window | 5 s |
| Impact/thud threshold | ≈ −45 dBFS |
| Cooldown period | 10 s |
| Torso angle threshold (θ_th) | 75° |
| Body aspect ratio threshold (AR_th) | 1.2 |
| Floor proximity threshold (d_th) | 0.30 |
| Distress keywords | "help", "help me", "oh my God", "oh", "ah" |

### Fall detection logic

A fall is flagged when either:
- Torso angle ≥ 75° **and** NearFloor condition is met, OR
- Body aspect ratio ≥ 1.2 **and** NearFloor condition is met

## Configuration

Before running, update the following in `Event-driven-fall-detection.py`:
- Gmail SMTP credentials (for email alerts)
- Telegram Bot API token and chat ID
- Favoriot API credentials (device ID and API key), if IoT logging is used
- GPIO pin assignment for the PIR sensor (default: GPIO 17)

## Running

```bash
python Event-driven-fall-detection.py
```

The system will start in Idle state and print status messages to the console as it monitors for triggers, activates verification, and dispatches alerts.

## Notes on reproducibility

- All thresholds above were empirically calibrated on the experimental hardware setup described in Section 2.3 of the paper and should be regarded as a starting point rather than statistically optimized values; recalibration may be needed for different camera placements or environments.
- The evaluation reported in the paper (50 trials: standing, sitting, kneeling, forward fall, backward fall) was conducted with a single volunteer in a controlled indoor environment; see Section 3.7 (Discussion and Limitations) for details.

## License

[Add your preferred license here, e.g., MIT]

## Citation

If you use this code, please cite the associated paper (details above).

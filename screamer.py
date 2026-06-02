import sys
import os
import cv2
import numpy as np
import threading
import time
import json
import shutil
from pathlib import Path

# Import the new precision detector
try:
    from phone_detector import PhoneDetector
    _DETECTOR_AVAILABLE = True
except ImportError:
    _DETECTOR_AVAILABLE = False
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QListWidget, QListWidgetItem,
    QFrame, QSlider, QMessageBox, QSystemTrayIcon, QMenu, QGraphicsDropShadowEffect
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QThread, QPropertyAnimation, QEasingCurve, QRect
from PyQt6.QtGui import QPixmap, QImage, QIcon, QColor, QFont, QPainter, QLinearGradient, QPalette, QAction
import pygame

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = BASE_DIR / "assets"
SOUNDS_DIR = ASSETS_DIR / "sounds"
CONFIG_FILE = BASE_DIR / "config.json"
SOUNDS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Default Config ───────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "selected_sound": "builtin_scream",
    "volume": 80,
    "delay_seconds": 5,
    "custom_sounds": []
}

def load_config():
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            data = json.load(f)
            for k, v in DEFAULT_CONFIG.items():
                data.setdefault(k, v)
            return data
    return DEFAULT_CONFIG.copy()

def save_config(cfg):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

# ─── Sound Engine ─────────────────────────────────────────────────────────────
class SoundEngine:
    def __init__(self):
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        self._playing = False
        self._channel = None

    def play(self, sound_id: str, volume: float, custom_sounds: list):
        self.stop()
        self._playing = True
        path = self._resolve(sound_id, custom_sounds)
        if path and Path(path).exists():
            try:
                snd = pygame.mixer.Sound(path)
                snd.set_volume(volume / 100.0)
                self._channel = snd.play(loops=-1)
            except Exception as e:
                print(f"Sound error: {e}")
        else:
            self._play_beep(volume)

    def _play_beep(self, volume):
        """Fallback beep using numpy if no sound file"""
        try:
            sample_rate = 44100
            duration = 0.5
            freq = 880
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            wave = (np.sin(2 * np.pi * freq * t) * (volume / 100.0) * 32767).astype(np.int16)
            stereo = np.column_stack([wave, wave])
            snd = pygame.sndarray.make_sound(stereo)
            self._channel = snd.play(loops=-1)
        except Exception as e:
            print(f"Beep error: {e}")

    def stop(self):
        self._playing = False
        if self._channel:
            try:
                self._channel.stop()
            except:
                pass
            self._channel = None
        pygame.mixer.stop()

    def _resolve(self, sound_id: str, custom_sounds: list) -> str | None:
        if sound_id.startswith("builtin_"):
            name = sound_id[len("builtin_"):]
            p = SOUNDS_DIR / f"{name}.wav"
            return str(p) if p.exists() else None
        for s in custom_sounds:
            if s.get("id") == sound_id:
                return s.get("path")
        return None

# ─── Phone Detection Thread ───────────────────────────────────────────────────
class DetectionWorker(QObject):
    phone_detected = pyqtSignal(bool)
    frame_ready    = pyqtSignal(QImage)
    error          = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._running = False
        self._cap     = None
        self._last_emit = False
        # Use the new precision detector if available, fallback to simple
        if _DETECTOR_AVAILABLE:
            self._detector = PhoneDetector()
        else:
            self._detector = None

    def start_detection(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop_detection(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None

    def _loop(self):
        self._cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # CAP_DSHOW = faster on Windows
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(0)               # fallback
        if not self._cap.isOpened():
            self.error.emit("Cannot open camera. Please check that no other app is using it.")
            return

        # Higher resolution = better shape detail for phone detection
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, 24)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always get the latest frame

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)   # mirror so it feels natural

            # ── Run detection ──────────────────────────────────────────────
            if self._detector is not None:
                is_detected, display = self._detector.detect(frame)
            else:
                # Minimal fallback (should never happen if phone_detector.py present)
                display = frame.copy()
                is_detected = False

            # ── Push frame to UI ───────────────────────────────────────────
            rgb   = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            hf, wf, ch = rgb.shape
            img   = QImage(rgb.data, wf, hf, ch * wf, QImage.Format.Format_RGB888)
            self.frame_ready.emit(img.copy())

            # ── Emit detection signal only on state change ─────────────────
            if is_detected != self._last_emit:
                self._last_emit = is_detected
                self.phone_detected.emit(is_detected)

            time.sleep(0.033)   # ~30 fps cap — keeps CPU happy

        if self._cap:
            self._cap.release()

# ─── Main Window ──────────────────────────────────────────────────────────────
class ScreamerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.config = load_config()
        self.sound_engine = SoundEngine()
        self.worker = None
        self.active = False
        self.phone_in_frame = False
        self.alert_timer = None      # countdown before screaming
        self.alert_firing = False    # currently screaming
        self.countdown_val = 0

        self._build_ui()
        self._setup_tray()

        # Pulse animation timer
        self._pulse_timer = QTimer()
        self._pulse_timer.timeout.connect(self._pulse_status)
        self._pulse_state = False

    # ── UI Build ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.setWindowTitle("Screamer")
        self.setFixedSize(920, 660)
        self.setStyleSheet(self._stylesheet())

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Left panel ──
        left = QFrame()
        left.setObjectName("leftPanel")
        left.setFixedWidth(320)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(24, 30, 24, 24)
        lv.setSpacing(18)

        # Logo
        logo_row = QHBoxLayout()
        icon_lbl = QLabel("📢")
        icon_lbl.setStyleSheet("font-size: 32px;")
        title_lbl = QLabel("SCREAMER")
        title_lbl.setObjectName("appTitle")
        logo_row.addWidget(icon_lbl)
        logo_row.addWidget(title_lbl)
        logo_row.addStretch()
        lv.addLayout(logo_row)

        subtitle = QLabel("Phone-Free Focus Guardian")
        subtitle.setObjectName("subtitle")
        lv.addWidget(subtitle)

        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine); sep.setObjectName("sep")
        lv.addWidget(sep)

        # Status
        self.status_lbl = QLabel("● INACTIVE")
        self.status_lbl.setObjectName("statusOff")
        lv.addWidget(self.status_lbl)

        # Big toggle button
        self.toggle_btn = QPushButton("ACTIVATE")
        self.toggle_btn.setObjectName("toggleBtn")
        self.toggle_btn.setFixedHeight(54)
        self.toggle_btn.clicked.connect(self._toggle_active)
        lv.addWidget(self.toggle_btn)

        # Alert status
        self.alert_lbl = QLabel("")
        self.alert_lbl.setObjectName("alertLbl")
        self.alert_lbl.setWordWrap(True)
        lv.addWidget(self.alert_lbl)

        sep2 = QFrame(); sep2.setFrameShape(QFrame.Shape.HLine); sep2.setObjectName("sep")
        lv.addWidget(sep2)

        # Volume
        vol_row = QHBoxLayout()
        vol_row.addWidget(QLabel("🔊  Volume"))
        self.vol_val = QLabel(f"{self.config['volume']}%")
        self.vol_val.setObjectName("valLbl")
        vol_row.addStretch()
        vol_row.addWidget(self.vol_val)
        lv.addLayout(vol_row)

        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(self.config["volume"])
        self.vol_slider.valueChanged.connect(self._on_volume)
        lv.addWidget(self.vol_slider)

        # Delay
        delay_row = QHBoxLayout()
        delay_row.addWidget(QLabel("⏱  Alert Delay"))
        self.delay_val = QLabel(f"{self.config['delay_seconds']}s")
        self.delay_val.setObjectName("valLbl")
        delay_row.addStretch()
        delay_row.addWidget(self.delay_val)
        lv.addLayout(delay_row)

        self.delay_slider = QSlider(Qt.Orientation.Horizontal)
        self.delay_slider.setRange(1, 15)
        self.delay_slider.setValue(self.config["delay_seconds"])
        self.delay_slider.valueChanged.connect(self._on_delay)
        lv.addWidget(self.delay_slider)

        sep3 = QFrame(); sep3.setFrameShape(QFrame.Shape.HLine); sep3.setObjectName("sep")
        lv.addWidget(sep3)

        # Sounds
        lv.addWidget(QLabel("🎵  Alert Sound"))
        self.sound_list = QListWidget()
        self.sound_list.setFixedHeight(130)
        self.sound_list.setObjectName("soundList")
        self._populate_sounds()
        self.sound_list.currentRowChanged.connect(self._on_sound_select)
        lv.addWidget(self.sound_list)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+ Upload Sound")
        add_btn.setObjectName("smallBtn")
        add_btn.clicked.connect(self._upload_sound)
        test_btn = QPushButton("▶ Test")
        test_btn.setObjectName("smallBtn")
        test_btn.clicked.connect(self._test_sound)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(test_btn)
        lv.addLayout(btn_row)

        lv.addStretch()

        # ── Right panel (camera) ──
        right = QFrame()
        right.setObjectName("rightPanel")
        rv = QVBoxLayout(right)
        rv.setContentsMargins(24, 30, 24, 24)
        rv.setSpacing(12)

        cam_title = QLabel("Camera Feed")
        cam_title.setObjectName("camTitle")
        rv.addWidget(cam_title)

        self.cam_lbl = QLabel()
        self.cam_lbl.setObjectName("camView")
        self.cam_lbl.setFixedSize(548, 412)
        self.cam_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_lbl.setText("Camera inactive\nActivate Screamer to start")
        rv.addWidget(self.cam_lbl)

        info = QLabel("Detection uses motion & shape analysis to spot your phone in real-time.")
        info.setObjectName("infoLbl")
        info.setWordWrap(True)
        rv.addWidget(info)
        rv.addStretch()

        root.addWidget(left)
        root.addWidget(right)

    def _populate_sounds(self):
        self.sound_list.clear()
        builtins = [
            ("builtin_alarm",  "🚨  Alarm Siren"),
            ("builtin_beep",   "📳  Triple Beep"),
            ("builtin_scream", "😱  Air Horn"),
        ]
        for sid, name in builtins:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, sid)
            self.sound_list.addItem(item)

        for cs in self.config.get("custom_sounds", []):
            item = QListWidgetItem(f"🎵  {cs['name']}")
            item.setData(Qt.ItemDataRole.UserRole, cs["id"])
            self.sound_list.addItem(item)

        # Select current
        sel = self.config.get("selected_sound", "builtin_scream")
        for i in range(self.sound_list.count()):
            if self.sound_list.item(i).data(Qt.ItemDataRole.UserRole) == sel:
                self.sound_list.setCurrentRow(i)
                break
        if self.sound_list.currentRow() < 0:
            self.sound_list.setCurrentRow(0)

    def _setup_tray(self):
        self.tray = QSystemTrayIcon(self)
        self.tray.setToolTip("Screamer")
        tray_menu = QMenu()
        show_action = QAction("Show", self)
        show_action.triggered.connect(self.show)
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self._quit_app)
        tray_menu.addAction(show_action)
        tray_menu.addSeparator()
        tray_menu.addAction(quit_action)
        self.tray.setContextMenu(tray_menu)
        self.tray.activated.connect(lambda r: self.show() if r == QSystemTrayIcon.ActivationReason.DoubleClick else None)
        self.tray.show()

    # ── Slots ─────────────────────────────────────────────────────────────────
    def _toggle_active(self):
        if not self.active:
            self._start()
        else:
            self._stop()

    def _start(self):
        self.active = True
        self.toggle_btn.setText("DEACTIVATE")
        self.toggle_btn.setObjectName("toggleBtnOn")
        self.toggle_btn.setStyleSheet("")  # force refresh
        self.toggle_btn.setStyleSheet(self._stylesheet())
        self.status_lbl.setText("● ACTIVE — Watching...")
        self.status_lbl.setObjectName("statusOn")
        self.status_lbl.setStyleSheet("")
        self.status_lbl.setStyleSheet(self._stylesheet())
        self._pulse_timer.start(800)

        self.worker = DetectionWorker()
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.phone_detected.connect(self._on_phone_detected)
        self.worker.error.connect(self._on_error)
        self.worker.start_detection()

    def _stop(self):
        self.active = False
        self._pulse_timer.stop()
        self._cancel_alert()
        self.sound_engine.stop()
        if self.worker:
            self.worker.stop_detection()
            self.worker = None
        self.toggle_btn.setText("ACTIVATE")
        self.toggle_btn.setObjectName("toggleBtn")
        self.toggle_btn.setStyleSheet("")
        self.toggle_btn.setStyleSheet(self._stylesheet())
        self.status_lbl.setText("● INACTIVE")
        self.status_lbl.setObjectName("statusOff")
        self.status_lbl.setStyleSheet("")
        self.status_lbl.setStyleSheet(self._stylesheet())
        self.alert_lbl.setText("")
        self.cam_lbl.setText("Camera inactive\nActivate Screamer to start")
        self.cam_lbl.setPixmap(QPixmap())

    def _on_frame(self, img: QImage):
        pix = QPixmap.fromImage(img).scaled(
            548, 412, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.cam_lbl.setPixmap(pix)

    def _on_phone_detected(self, detected: bool):
        self.phone_in_frame = detected
        if detected:
            if not self.alert_firing and self.alert_timer is None:
                self._start_countdown()
        else:
            self._cancel_alert()
            self.sound_engine.stop()
            self.alert_lbl.setText("")

    def _start_countdown(self):
        self.countdown_val = self.config["delay_seconds"]
        self.alert_lbl.setText(f"⚠ Phone detected! Screaming in {self.countdown_val}s...")
        self.alert_timer = QTimer()
        self.alert_timer.timeout.connect(self._countdown_tick)
        self.alert_timer.start(1000)

    def _countdown_tick(self):
        self.countdown_val -= 1
        if self.countdown_val > 0:
            self.alert_lbl.setText(f"⚠ Phone detected! Screaming in {self.countdown_val}s...")
        else:
            self.alert_timer.stop()
            self.alert_timer = None
            if self.phone_in_frame:
                self._fire_alert()
            else:
                self.alert_lbl.setText("")

    def _fire_alert(self):
        self.alert_firing = True
        self.alert_lbl.setText("🔊 SCREAMING! Put your phone down!")
        sel = self.config.get("selected_sound", "builtin_scream")
        self.sound_engine.play(sel, self.config["volume"], self.config.get("custom_sounds", []))

    def _cancel_alert(self):
        if self.alert_timer:
            self.alert_timer.stop()
            self.alert_timer = None
        self.alert_firing = False
        self.countdown_val = 0

    def _on_error(self, msg: str):
        QMessageBox.critical(self, "Camera Error", msg)
        self._stop()

    def _on_volume(self, val):
        self.config["volume"] = val
        self.vol_val.setText(f"{val}%")
        save_config(self.config)

    def _on_delay(self, val):
        self.config["delay_seconds"] = val
        self.delay_val.setText(f"{val}s")
        save_config(self.config)

    def _on_sound_select(self, row):
        if row >= 0:
            item = self.sound_list.item(row)
            self.config["selected_sound"] = item.data(Qt.ItemDataRole.UserRole)
            save_config(self.config)

    def _upload_sound(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Sound File", "",
            "Audio Files (*.mp3 *.wav *.ogg *.flac);;All Files (*)")
        if not path:
            return
        src = Path(path)
        dst = SOUNDS_DIR / src.name
        shutil.copy2(src, dst)
        sound_id = f"custom_{int(time.time())}"
        entry = {"id": sound_id, "name": src.stem, "path": str(dst)}
        self.config.setdefault("custom_sounds", []).append(entry)
        save_config(self.config)
        self._populate_sounds()
        # Select new
        for i in range(self.sound_list.count()):
            if self.sound_list.item(i).data(Qt.ItemDataRole.UserRole) == sound_id:
                self.sound_list.setCurrentRow(i)
                break

    def _test_sound(self):
        sel = self.config.get("selected_sound", "builtin_scream")
        self.sound_engine.play(sel, self.config["volume"], self.config.get("custom_sounds", []))
        QTimer.singleShot(3000, self.sound_engine.stop)

    def _pulse_status(self):
        self._pulse_state = not self._pulse_state
        if self.active and not self.alert_firing:
            c = "#00e676" if self._pulse_state else "#00c853"
            self.status_lbl.setStyleSheet(f"color: {c}; font-size: 13px; font-weight: 700;")

    def _quit_app(self):
        self._stop()
        QApplication.quit()

    def closeEvent(self, event):
        event.ignore()
        self.hide()
        self.tray.showMessage("Screamer", "Still running in background. Right-click tray to quit.",
                              QSystemTrayIcon.MessageIcon.Information, 2000)

    # ── Stylesheet ────────────────────────────────────────────────────────────
    def _stylesheet(self):
        return """
        QMainWindow, QWidget { background: #0d0d0f; color: #e8e8e8; font-family: 'Segoe UI', Arial, sans-serif; }

        #leftPanel {
            background: #13131a;
            border-right: 1px solid #1e1e2e;
        }
        #rightPanel { background: #0d0d0f; }

        #appTitle {
            font-size: 22px;
            font-weight: 900;
            color: #ff3c5a;
            letter-spacing: 3px;
        }
        #subtitle { color: #666; font-size: 11px; }

        #sep { color: #1e1e2e; background: #1e1e2e; max-height: 1px; }

        #statusOff { color: #555; font-size: 13px; font-weight: 700; }
        #statusOn  { color: #00e676; font-size: 13px; font-weight: 700; }

        #toggleBtn {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #ff3c5a, stop:1 #ff6b35);
            color: white;
            font-size: 15px;
            font-weight: 900;
            letter-spacing: 2px;
            border: none;
            border-radius: 8px;
        }
        #toggleBtn:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #ff1a3a, stop:1 #ff5520); }

        #toggleBtnOn {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1a1a2e, stop:1 #16213e);
            color: #00e676;
            font-size: 15px;
            font-weight: 900;
            letter-spacing: 2px;
            border: 1px solid #00e676;
            border-radius: 8px;
        }
        #toggleBtnOn:hover { background: #1e2a1e; }

        #alertLbl { color: #ff3c5a; font-size: 12px; font-weight: 600; min-height: 32px; }

        QLabel { color: #ccc; font-size: 12px; }
        #valLbl { color: #ff6b35; font-weight: 700; }

        QSlider::groove:horizontal {
            background: #1e1e2e; border-radius: 3px; height: 6px;
        }
        QSlider::handle:horizontal {
            background: #ff3c5a; border-radius: 7px;
            width: 14px; height: 14px; margin: -4px 0;
        }
        QSlider::sub-page:horizontal { background: #ff3c5a; border-radius: 3px; }

        #soundList {
            background: #0d0d0f;
            border: 1px solid #1e1e2e;
            border-radius: 6px;
            color: #ccc;
            font-size: 12px;
        }
        #soundList::item { padding: 6px 10px; }
        #soundList::item:selected { background: #1e1e2e; color: #ff6b35; }
        #soundList::item:hover { background: #151520; }

        #smallBtn {
            background: #1a1a2e;
            color: #aaa;
            border: 1px solid #2a2a3e;
            border-radius: 5px;
            padding: 6px 10px;
            font-size: 11px;
        }
        #smallBtn:hover { background: #222235; color: #fff; }

        #camTitle { color: #666; font-size: 11px; letter-spacing: 2px; text-transform: uppercase; }

        #camView {
            background: #080810;
            border: 1px solid #1e1e2e;
            border-radius: 10px;
            color: #333;
            font-size: 14px;
        }
        #infoLbl { color: #333; font-size: 10px; }
        """

# ─── Entry point ──────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Screamer")
    app.setQuitOnLastWindowClosed(False)
    win = ScreamerWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()

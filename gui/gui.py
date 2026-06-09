"""
=============================================================================
  gui/gui.py  –  Biometric Security System GUI  (v2 – fixed registration)
=============================================================================

DEĞİŞİKLİKLER (v2):
  • Kayıt akışı tamamen yeniden yazıldı – artık GUI donmuyor
  • Frame sayacı eklendi (her 15 frame'de 1 örnek → kullanıcı hareket edebilir)
  • Kayıt sırasında kamera görüntüsü ve overlay canlı güncelleniyor
  • face_recognition kurulu değilse açık uyarı mesajı gösteriliyor
  • Liveness blink sayacı kamera görüntüsü üzerinde büyük yazıyla gösteriliyor
  • Tüm time.sleep() kaldırıldı (GUI'yi donduruyordu)
=============================================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
import time
import datetime
import numpy as np
from utils import load_haar_cascade

try:
    from PIL import Image, ImageTk
    PIL_OK = True
except ImportError:
    PIL_OK = False
    print("[GUI] Pillow yok – pip install Pillow")

# ── Renk paleti ────────────────────────────────────────────────────────────
BG_DARK    = "#0D1117"
BG_PANEL   = "#161B22"
BG_CARD    = "#21262D"
COL_GREEN  = "#00FF9C"
COL_YELLOW = "#FFD700"
COL_RED    = "#FF4444"
COL_BLUE   = "#58A6FF"
COL_TEXT   = "#E6EDF3"
COL_MUTED  = "#8B949E"
COL_BORDER = "#30363D"

FONT_TITLE  = ("Courier New", 13, "bold")
FONT_LABEL  = ("Courier New", 10)
FONT_VALUE  = ("Courier New", 10, "bold")
FONT_SMALL  = ("Courier New",  8)
FONT_BIG    = ("Courier New", 16, "bold")

FRAME_INTERVAL_MS  = 40     # ~25 FPS
AUTH_COOLDOWN_SEC  = 3.0
REG_FRAME_INTERVAL = 15     # Her 15 frame'de 1 örnek al (GUI donmaz)
CAM_VIEW_W = 960
CAM_VIEW_H = 720


class BiometricGUI:
    def __init__(
        self,
        face_auth,
        user_register,
        blink_detector,
        head_detector,
        anti_spoof,
        glasses_detector,
        mask_detector,
        log_manager,
        camera_index: int = 0,
    ):
        self.face_auth        = face_auth
        self.user_register    = user_register
        self.blink_detector   = blink_detector
        self.head_detector    = head_detector
        self.anti_spoof       = anti_spoof
        self.glasses_detector = glasses_detector
        self.mask_detector    = mask_detector
        self.log_manager      = log_manager
        self.camera_index     = camera_index

        # ── Durum değişkenleri ─────────────────────────────────────────
        self.cap              = None
        self.running          = False
        self.blink_state      = None
        self.head_state       = None
        self.last_auth_time   = 0.0
        self.last_face_conf   = None

        # Kayıt durumu
        self.registering      = False
        self.reg_name         = ""
        self.reg_samples      = 0
        self.reg_frame_count  = 0   # ← YENİ: frame sayacı (sleep yok)
        self.REG_TOTAL        = 5

        # face_recognition durumu
        try:
            import face_recognition
            self.fr_ok = True
        except Exception as exc:
            self.fr_ok = False
            print(f"[GUI] face_recognition unavailable ({exc}) - DEMO mode")

        self.root = tk.Tk()
        self.root.title("Biometric Security System")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1280x720")
        self.root.minsize(1180, 664)
        self.root.resizable(True, True)
        self._build_ui()

        # face_recognition yoksa açılışta uyar
        if not self.fr_ok:
            self.root.after(500, self._warn_no_fr)

    # =====================================================================
    # UI kurulumu
    # =====================================================================

    def _warn_no_fr(self):
        messagebox.showwarning(
            "face_recognition kurulu değil",
            "face_recognition kütüphanesi bulunamadı.\n\n"
            "Sistem DEMO modunda çalışıyor:\n"
            "• Kayıt yapılır ama gerçek yüz encodingı kaydedilmez\n"
            "• Tanıma her zaman DEMO_USER döndürür\n\n"
            "Gerçek yüz tanıma için:\n"
            "pip install face-recognition\n\n"
            "Windows için önce dlib wheel'ini kur:\n"
            "pip install https://github.com/jloh02/dlib/releases/"
            "download/v19.22/dlib-19.22.0-cp310-cp310-win_amd64.whl"
        )

    def _build_ui(self):
        self.root.rowconfigure(1, weight=1)
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, minsize=340)

        # Header
        hdr = tk.Frame(self.root, bg=BG_PANEL, pady=8)
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        mode_tag = "  [DEMO]" if not self.fr_ok else ""
        tk.Label(hdr, text=f"⬡  BIOMETRIC SECURITY SYSTEM{mode_tag}",
                 font=("Courier New", 13, "bold"),
                 bg=BG_PANEL,
                 fg=COL_YELLOW if not self.fr_ok else COL_GREEN).pack(side="left", padx=20)
        self._lbl_clock = tk.Label(hdr, text="", font=FONT_LABEL,
                                   bg=BG_PANEL, fg=COL_MUTED)
        self._lbl_clock.pack(side="right", padx=20)
        self._update_clock()

        # Kamera alanı
        cam_frame = tk.Frame(self.root, bg=BG_DARK, padx=10, pady=10)
        cam_frame.grid(row=1, column=0, sticky="nsew")
        cam_frame.rowconfigure(0, weight=1)
        cam_frame.columnconfigure(0, weight=1)
        self._cam_label = tk.Label(cam_frame, bg="black")
        self._cam_label.grid(row=0, column=0, sticky="nsew")
        self._lbl_result = tk.Label(cam_frame, text="BAŞLATMAK İÇİN ▶ START CAMERA",
                                    font=FONT_BIG, bg=BG_DARK, fg=COL_MUTED, pady=6)
        self._lbl_result.grid(row=1, column=0, sticky="ew")

        # Sağ panel
        right = tk.Frame(self.root, bg=BG_DARK, padx=8, pady=8)
        right.grid(row=1, column=1, sticky="nsew")
        self._build_status_card(right)
        self._build_score_card(right)
        self._build_liveness_card(right)
        self._build_detection_card(right)
        self._build_control_card(right)
        self._build_log_card(right)

    def _build_status_card(self, p):
        c = self._card(p, "◈  KİMLİK DOĞRULAMA")
        for label, attr in [("Kullanıcı","_lbl_user"),("Güven","_lbl_conf"),
                             ("Mesafe","_lbl_dist"),("Başarısız","_lbl_fail")]:
            self._kv_row(c, label, attr)

    def _build_liveness_card(self, p):
        c = self._card(p, "◈  CANLILIK TESPİTİ")
        for label, attr in [("Göz kırpma","_lbl_blink"),("Baş hareketi","_lbl_head"),
                             ("Anti-spoof","_lbl_spoof"),("Canlılık","_lbl_live")]:
            self._kv_row(c, label, attr)

    def _build_score_card(self, p):
        c = self._card(p, "SECURITY SCORE")
        self._kv_row(c, "Toplam", "_lbl_score", "0%")
        self._kv_row(c, "Yuz", "_lbl_score_face", "0%")
        self._kv_row(c, "Canlilik", "_lbl_score_live", "0%")
        self._kv_row(c, "Risk", "_lbl_score_risk", "Bekliyor")

    def _build_detection_card(self, p):
        c = self._card(p, "◈  AKSESUAR TESPİTİ")
        for label, attr in [("Gözlük","_lbl_glasses"),("Maske","_lbl_mask"),
                             ("Ceza","_lbl_penalty")]:
            self._kv_row(c, label, attr)

    def _build_control_card(self, p):
        c = self._card(p, "◈  KONTROLLER")
        btn = dict(font=FONT_LABEL, relief="flat", cursor="hand2", padx=8, pady=4, bd=0)

        self._btn_camera = tk.Button(c, text="▶  Start Camera",
                                     bg=COL_GREEN, fg=BG_DARK,
                                     command=self._toggle_camera, **btn)
        self._btn_camera.pack(fill="x", pady=3)

        tk.Button(c, text="✚  Register User", bg=COL_BLUE, fg=BG_DARK,
                  command=self._start_registration, **btn).pack(fill="x", pady=3)

        tk.Button(c, text="🗑  Remove User", bg=COL_YELLOW, fg=BG_DARK,
                  command=self._remove_user, **btn).pack(fill="x", pady=3)

        tk.Button(c, text="↺  Reset Liveness", bg=BG_CARD, fg=COL_TEXT,
                  command=self._reset_liveness, **btn).pack(fill="x", pady=3)

        tk.Button(c, text="📊  FAR / FRR Stats", bg=BG_CARD, fg=COL_TEXT,
                  command=self._show_stats, **btn).pack(fill="x", pady=3)

        tk.Button(c, text="✕  Çıkış", bg=COL_RED, fg="white",
                  command=self._quit, **btn).pack(fill="x", pady=3)

        self._lbl_reg_status = tk.Label(c, text="", font=FONT_SMALL,
                                        bg=BG_PANEL, fg=COL_YELLOW, wraplength=200)
        self._lbl_reg_status.pack(fill="x", pady=4)

        self._reg_progress = ttk.Progressbar(c, orient="horizontal",
                                              length=200, mode="determinate")
        self._reg_progress.pack(fill="x")

    def _build_log_card(self, p):
        c = self._card(p, "◈  SON GİRİŞLER")
        self._log_text = tk.Text(c, height=9, width=34, bg=BG_DARK, fg=COL_MUTED,
                                 font=("Courier New", 8), relief="flat", state="disabled")
        self._log_text.pack(fill="both")

    def _card(self, parent, title):
        outer = tk.Frame(parent, bg=BG_PANEL, padx=8, pady=6, relief="flat", bd=1)
        outer.pack(fill="x", pady=4)
        tk.Label(outer, text=title, font=("Courier New", 8, "bold"),
                 bg=BG_PANEL, fg=COL_BLUE).pack(anchor="w")
        tk.Frame(outer, bg=COL_BORDER, height=1).pack(fill="x", pady=3)
        return outer

    def _kv_row(self, parent, key, attr_name, default="—"):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=f"{key}:", font=FONT_SMALL,
                 bg=BG_PANEL, fg=COL_MUTED, width=12, anchor="w").pack(side="left")
        lbl = tk.Label(row, text=default, font=FONT_SMALL,
                       bg=BG_PANEL, fg=COL_TEXT, anchor="w")
        lbl.pack(side="left", fill="x", expand=True)
        setattr(self, attr_name, lbl)
        return lbl

    # =====================================================================
    # Kamera döngüsü
    # =====================================================================

    def _toggle_camera(self):
        if self.running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            messagebox.showerror("Kamera Hatası",
                                 f"Kamera {self.camera_index} açılamıyor.\n"
                                 "config.py içinde CAMERA_INDEX değerini değiştir (0,1,2…)")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True
        self._reset_liveness()
        self._btn_camera.configure(text="■  Stop Camera", bg=COL_RED)
        self._update_result("KAMERA AKTİF – TARAMA BAŞLADI", COL_YELLOW)
        self._loop()

    def _stop_camera(self):
        self.running = False
        self.registering = False
        self.last_face_conf = None
        if self.cap:
            self.cap.release()
        self._btn_camera.configure(text="▶  Start Camera", bg=COL_GREEN)
        self._update_result("KAMERA DURDURULDU", COL_MUTED)
        self._lbl_reg_status.configure(text="")
        self._reg_progress["value"] = 0
        if PIL_OK:
            w, h = self._camera_view_size()
            blank = Image.new("RGB", (w, h), color=(13, 17, 23))
            photo = ImageTk.PhotoImage(blank)
            self._cam_label.configure(image=photo)
            self._cam_label.image = photo

    def _loop(self):
        """Ana kamera döngüsü – Tkinter after() ile çalışır, GUI'yi bloklamaz."""
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(FRAME_INTERVAL_MS, self._loop)
            return

        frame = cv2.flip(frame, 1)  # ayna görüntü

        # Pipeline
        if self.registering:
            self._handle_registration(frame)
        else:
            self._pipeline(frame)

        # Kamera görüntüsünü göster
        if PIL_OK:
            photo = ImageTk.PhotoImage(self._render_camera_frame(frame))
            self._cam_label.configure(image=photo)
            self._cam_label.image = photo

        self.root.after(FRAME_INTERVAL_MS, self._loop)

    # =====================================================================
    # Kimlik doğrulama pipeline
    # =====================================================================

    def _pipeline(self, frame):
        # Lockout kontrolü
        if self.log_manager.is_locked_out():
            secs = self.log_manager.lockout_remaining()
            self._update_result(f"⛔  KİLİTLENDİ – {secs}s kaldı", COL_RED)
            self._put_text(frame, f"LOCKED OUT: {secs}s", (20, 240),
                           (0, 68, 255), scale=1.2)
            return

        # 1. Anti-spoofing
        spoof = self.anti_spoof.analyse(frame)
        self._lbl_spoof.configure(
            text=f"{spoof.confidence:.2f}",
            fg=COL_GREEN if spoof.is_real else COL_RED)

        # 2. Gözlük
        glasses = self.glasses_detector.detect(frame)
        gname   = glasses.glasses_type.name
        self._lbl_glasses.configure(
            text=gname, fg=COL_YELLOW if glasses.should_warn else COL_TEXT)

        # 3. Maske
        mask = self.mask_detector.detect(frame)
        self._lbl_mask.configure(
            text=mask.status.name, fg=COL_YELLOW if mask.should_warn else COL_TEXT)

        penalty = glasses.auth_penalty + mask.auth_penalty
        self._lbl_penalty.configure(
            text=f"−{penalty:.0%}", fg=COL_RED if penalty > 0.1 else COL_TEXT)

        # 4. Göz kırpma
        self.blink_state = self.blink_detector.process(frame, self.blink_state)
        blink_ok = self.blink_state.passed
        self._lbl_blink.configure(
            text="✓ GEÇTI" if blink_ok else f"Kırpma: {self.blink_state.blink_count}/2",
            fg=COL_GREEN if blink_ok else COL_YELLOW)

        # 5. Baş hareketi
        self.head_state = self.head_detector.process(frame, self.head_state)
        head_ok = self.head_state.passed
        self._lbl_head.configure(
            text="✓ GEÇTI" if head_ok else self.head_state.direction,
            fg=COL_GREEN if head_ok else COL_YELLOW)

        liveness_ok = blink_ok and head_ok and spoof.is_real
        self._lbl_live.configure(
            text="✓ CANLI" if liveness_ok else "⏳ Kontrol…",
            fg=COL_GREEN if liveness_ok else COL_YELLOW)
        self._update_security_score(self.last_face_conf, liveness_ok, spoof.confidence, penalty)

        # Frame üzeri talimatlar (büyük, okunaklı)
        if not blink_ok:
            kalan = 2 - self.blink_state.blink_count
            self._put_text(frame,
                           f"LUTFEN {kalan}x GOZ KIRP",
                           (20, 440), (0, 215, 255), scale=0.8)
            self._put_text(frame,
                           f"EAR={self.blink_state.last_ear:.2f}",
                           (20, 465), (100, 180, 255), scale=0.55)
        elif not head_ok:
            direction_tr = {
                "turn LEFT":  "SOLA DON",
                "turn RIGHT": "SAGA DON",
                "turn LEFT/RIGHT": "BASINI SAGA VEYA SOLA CEVIR",
                "nod UP":     "YUKARI BAK",
                "nod DOWN":   "ASAGI BAK",
            }.get(self.head_state.direction, self.head_state.direction)
            self._put_text(frame, direction_tr, (20, 440), (0, 215, 255), scale=0.9)
        elif not spoof.is_real:
            self._put_text(frame, f"SPOOF? skor={spoof.confidence:.2f}",
                           (20, 440), (0, 68, 255), scale=0.7)

        # 6. Yüz tanıma (liveness geçince)
        now = time.time()
        if liveness_ok and (now - self.last_auth_time) > AUTH_COOLDOWN_SEC:
            self.last_auth_time = now
            results = self.face_auth.authenticate(frame)

            if not results:
                self.last_face_conf = None
                self._update_result("YÜZ BULUNAMADI", COL_MUTED)
                self._lbl_user.configure(text="—")
                return

            result = results[0]
            adj_conf = max(0.0, result.confidence - penalty)
            self.last_face_conf = adj_conf
            granted  = result.granted and adj_conf > (1 - self.face_auth.threshold)
            score = self._update_security_score(
                adj_conf, liveness_ok, spoof.confidence, penalty)

            self._lbl_user.configure(text=result.name, fg=COL_TEXT)
            self._lbl_conf.configure(
                text=f"{adj_conf:.2%}",
                fg=COL_GREEN if adj_conf > 0.6 else COL_RED)
            self._lbl_dist.configure(text=f"{result.distance:.4f}")
            self._lbl_fail.configure(
                text=str(self.log_manager.get_failed_streak()),
                fg=COL_RED if self.log_manager.get_failed_streak() >= 3 else COL_TEXT)

            if granted:
                self._update_result(f"✓  ERİŞİM VERİLDİ  –  {result.name}", COL_GREEN)
                self._draw_face_box(frame, result.face_location, (0, 255, 150), result.name)
            else:
                self._update_result("✗  ERİŞİM REDDEDİLDİ", COL_RED)
                if result.face_location:
                    self._draw_face_box(frame, result.face_location, (68, 68, 255), "DENIED")

            self.log_manager.log_attempt(
                username=result.name, granted=granted,
                confidence=adj_conf, liveness_pass=liveness_ok,
                spoof_score=spoof.confidence, glasses=gname,
                mask_detected=mask.should_warn,
                notes=f"score={score:.0%}; penalty={penalty:.0%}")
            self._refresh_log()

    # =====================================================================
    # KAYIT AKIŞI – düzeltildi
    # =====================================================================

    def _start_registration(self):
        if not self.running:
            messagebox.showwarning("Kamera Kapalı",
                                   "Önce ▶ Start Camera'ya bas.")
            return

        name = simpledialog.askstring(
            "Kullanıcı Kaydet",
            "Kaydedilecek kişinin adını gir:",
            parent=self.root)
        if not name or not name.strip():
            return
        name = name.strip()

        if self.user_register.user_exists(name):
            if not messagebox.askyesno("Mevcut kullanıcı",
                                       f"'{name}' zaten kayıtlı. Üzerine yaz?"):
                return

        # Kayıt modunu başlat
        self.registering     = True
        self.reg_name        = name
        self.reg_samples     = 0
        self.reg_frame_count = 0
        self.blink_state     = self.blink_detector.new_challenge()
        self.head_state      = self.head_detector.new_challenge()
        self.anti_spoof.reset()
        self._reg_progress["value"] = 0
        self._lbl_reg_status.configure(
            text=f"Kaydediliyor: {name}\n"
                 f"Kameraya bak – {self.REG_TOTAL} örnek alınacak")
        self._update_result(f"KAYIT MODU: {name}", COL_BLUE)

    def _handle_registration(self, frame):
        """
        Her frame çağrılır. time.sleep() yok → GUI donmaz.
        Her REG_FRAME_INTERVAL frame'de bir örnek almayı dener.
        """
        # Tamamlandı mı?
        if self.reg_samples >= self.REG_TOTAL:
            self.registering = False
            self._reg_progress["value"] = 100
            self._lbl_reg_status.configure(
                text=f"✓ '{self.reg_name}' kaydedildi!")
            self._update_result(f"✓ KAYIT TAMAMLANDI: {self.reg_name}", COL_GREEN)
            self.log_manager.register_user(self.reg_name)
            self.anti_spoof.reset()
            self._reset_liveness()
            messagebox.showinfo("Kayıt Başarılı",
                                f"'{self.reg_name}' sisteme eklendi!\n"
                                f"Artık kimlik doğrulama yapabilirsin.")
            return

        # Frame sayacını artır
        self.reg_frame_count += 1

        # Kamera görüntüsüne rehber çiz
        kalan_frame = REG_FRAME_INTERVAL - (self.reg_frame_count % REG_FRAME_INTERVAL)
        self._put_text(frame,
            f"KAYIT: {self.reg_name}  [{self.reg_samples}/{self.REG_TOTAL}]",
            (10, 30), (255, 166, 88), scale=0.7)
        self._put_text(frame,
            "Kameraya duz bak, yuzunu ortala",
            (10, 58), (200, 200, 200), scale=0.55)

        # Yüzü yeşil dikdörtgenle vurgula (rehber)
        gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_casc = load_haar_cascade("haarcascade_frontalface_default.xml")
        faces = (
            face_casc.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
            if face_casc is not None else []
        )
        face_found = len(faces) > 0
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 150), 2)
            cv2.putText(frame, "YUZ BULUNDU", (x, y-8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, (0, 255, 150), 1)

        if not face_found:
            self._put_text(frame, "YUZ BULUNAMADI – daha yakin gel",
                           (10, 90), (68, 68, 255), scale=0.6)

        # Progress bar güncelle (sürekli)
        quality = self.user_register.assess_quality(frame)
        q_col = (0, 255, 150) if quality.ok else (0, 215, 255)
        self._put_text(
            frame,
            f"KALITE {quality.score:.0%}: {quality.message}",
            (10, 92 if face_found else 120),
            q_col,
            scale=0.55,
        )

        spoof = self.anti_spoof.analyse(frame)
        self.blink_state = self.blink_detector.process(frame, self.blink_state)
        self.head_state = self.head_detector.process(frame, self.head_state)
        reg_live_ok = (
            self.blink_state.passed
            and self.head_state.passed
            and spoof.is_real
            and spoof.confidence >= 0.60
        )
        live_msg = (
            f"KAYIT GUVENLIK: blink {self.blink_state.blink_count}/2 | "
            f"head {'OK' if self.head_state.passed else 'WAIT'} | "
            f"spoof {spoof.confidence:.2f}"
        )
        self._put_text(
            frame,
            live_msg,
            (10, 150),
            (0, 255, 150) if reg_live_ok else (0, 215, 255),
            scale=0.50,
        )

        pct = int(self.reg_samples / self.REG_TOTAL * 100)
        self._reg_progress["value"] = pct
        self._lbl_reg_status.configure(
            text=f"Ornek {self.reg_samples}/{self.REG_TOTAL}\n"
                 f"{'●' * self.reg_samples}{'○' * (self.REG_TOTAL - self.reg_samples)}")

        # REG_FRAME_INTERVAL frame'de bir → örnek al
        if self.reg_frame_count % REG_FRAME_INTERVAL == 0 and reg_live_ok:
            def cb(msg):
                print(f"[Kayit] {msg}")
                self._lbl_reg_status.configure(text=msg)

            try:
                ok = self.user_register.register_from_frame(
                    frame, self.reg_name, self.reg_samples, cb)
            except Exception as exc:
                print(f"[Kayit] Capture error: {exc}")
                self._lbl_reg_status.configure(text=f"Capture error: {exc}")
                ok = False

            if ok:
                self.reg_samples += 1
                # Flash efekti (sample alındı bildirimi)
                self._put_text(frame, f"✓ ORNEK {self.reg_samples} ALINDI!",
                               (10, 120), (0, 255, 150), scale=0.7)
            else:
                # Yüz bulunamadıysa sayacı sıfırla (tekrar dene)
                self._put_text(frame, "Yuz bulunamadi – tekrar deniyor",
                               (10, 120), (68, 68, 255), scale=0.6)

    # =====================================================================
    # Diğer kontroller
    # =====================================================================

    def _remove_user(self):
        users = self.face_auth.get_registered_users()
        if not users:
            messagebox.showinfo("Kullanıcı Yok", "Kayıtlı kullanıcı bulunamadı.")
            return
        name = simpledialog.askstring(
            "Kullanıcı Sil",
            "Silinecek kullanıcı adı:\n" + "\n".join(f"• {u}" for u in users),
            parent=self.root)
        if name and self.face_auth.remove_user(name.strip()):
            messagebox.showinfo("Silindi", f"'{name}' silindi.")
        elif name:
            messagebox.showerror("Hata", f"'{name}' bulunamadı.")

    def _reset_liveness(self):
        self.blink_state = self.blink_detector.new_challenge()
        self.head_state  = self.head_detector.new_challenge()
        self.anti_spoof.reset()
        self.last_face_conf = None
        for attr, val in [("_lbl_live","—"), ("_lbl_blink","—"), ("_lbl_head","—")]:
            getattr(self, attr).configure(text=val, fg=COL_MUTED)

    def _show_stats(self):
        stats = self.log_manager.compute_far_frr()
        msg = (
            f"Kimlik Doğrulama İstatistikleri\n"
            f"{'─'*38}\n"
            f"FAR (Yanlış Kabul Oranı)  : {stats['FAR']:.2%}\n"
            f"FRR (Yanlış Red Oranı)    : {stats['FRR']:.2%}\n\n"
            f"Gerçek denemeler  : {stats['genuine_total']}\n"
            f"  Reddedilen (FRR): {stats['genuine_rejected']}\n\n"
            f"Saldırı denemeleri: {stats['impostor_total']}\n"
            f"  Kabul edilen(FAR): {stats['impostor_accepted']}\n\n"
            f"Eşik değeri (threshold): {self.face_auth.threshold:.2f}\n"
        )
        messagebox.showinfo("FAR / FRR İstatistikleri", msg)

    def _quit(self):
        self._stop_camera()
        self.root.destroy()

    # =====================================================================
    # Çizim yardımcıları
    # =====================================================================

    @staticmethod
    def _put_text(frame, text, pos, color_bgr, scale=0.6):
        """Kamera frame'ine okunaklı metin yaz (arka plan ile)."""
        font      = cv2.FONT_HERSHEY_DUPLEX
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x, y = pos
        # Siyah arka plan (okunabilirlik için)
        cv2.rectangle(frame, (x-2, y-th-4), (x+tw+4, y+4),
                      (10, 10, 10), cv2.FILLED)
        cv2.putText(frame, text, (x, y), font, scale, color_bgr, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_face_box(frame, location, color_bgr, label):
        if location is None:
            return
        top, right, bottom, left = location
        cv2.rectangle(frame, (left, top), (right, bottom), color_bgr, 2)
        cv2.rectangle(frame, (left, bottom-22), (right, bottom), color_bgr, cv2.FILLED)
        cv2.putText(frame, label, (left+4, bottom-6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (15, 15, 15), 1)

    def _camera_view_size(self):
        w = max(CAM_VIEW_W, self._cam_label.winfo_width())
        h = max(CAM_VIEW_H, self._cam_label.winfo_height())
        return w, h

    def _render_camera_frame(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        src = Image.fromarray(img_rgb)
        box_w, box_h = self._camera_view_size()
        src_w, src_h = src.size
        scale = min(box_w / src_w, box_h / src_h)
        new_w = max(1, int(src_w * scale))
        new_h = max(1, int(src_h * scale))
        resized = src.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (box_w, box_h), color=(0, 0, 0))
        x = (box_w - new_w) // 2
        y = (box_h - new_h) // 2
        canvas.paste(resized, (x, y))
        return canvas

    def _update_result(self, text, colour):
        self._lbl_result.configure(text=text, fg=colour)

    def _update_security_score(self, face_conf, liveness_ok, spoof_conf, penalty):
        face_score = 0.0 if face_conf is None else max(0.0, min(1.0, face_conf))
        live_score = 1.0 if liveness_ok else 0.0
        spoof_score = max(0.0, min(1.0, spoof_conf))
        penalty_score = max(0.0, min(1.0, penalty))
        score = (
            face_score * 0.40
            + live_score * 0.30
            + spoof_score * 0.25
            + (1.0 - penalty_score) * 0.05
        )
        if score >= 0.75:
            colour, risk = COL_GREEN, "Dusuk"
        elif score >= 0.50:
            colour, risk = COL_YELLOW, "Orta"
        else:
            colour, risk = COL_RED, "Yuksek"

        self._lbl_score.configure(text=f"{score:.0%}", fg=colour)
        self._lbl_score_face.configure(text=f"{face_score:.0%}", fg=COL_TEXT)
        self._lbl_score_live.configure(text=f"{live_score:.0%}", fg=COL_TEXT)
        self._lbl_score_risk.configure(text=risk, fg=colour)
        return score

    def _update_clock(self):
        now = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        self._lbl_clock.configure(text=now)
        self.root.after(1000, self._update_clock)

    def _refresh_log(self):
        rows = self.log_manager.get_recent_attempts(5)
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        for r in rows:
            status = "GRANTED" if r["granted"] else "DENIED"
            ts = r["timestamp"][11:16]
            user = r["username"][:18]
            live = "live ok" if r["liveness_pass"] else "live fail"
            accessories = []
            if r["glasses"] and r["glasses"] != "NONE":
                accessories.append(r["glasses"].lower())
            if r["mask_detected"]:
                accessories.append("mask")
            acc = ", ".join(accessories) if accessories else "no accessory"
            score_note = (r["notes"] or "").split(";")[0].replace("score=", "score ")
            line = (
                f"{status} {ts}  {user}\n"
                f"  conf {r['confidence']:.0%} | {live} | {acc}"
            )
            if score_note:
                line += f" | {score_note}"
            line += "\n"
            self._log_text.insert("end", line)
        self._log_text.configure(state="disabled")

    # =====================================================================
    # Başlat
    # =====================================================================

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._quit)
        self.root.mainloop()

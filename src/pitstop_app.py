import time
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk
from ultralytics import YOLO

MODEL_PATH = r"D:\Учёба\4 курс\ПИС\best3.pt"
OUTPUT_DIR = Path(r"D:\Учёба\4 курс\ПИС\video_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
DETECT_CONF = 0.10   
IMGSZ = 1280         
CAR_CLASS = None     

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# логика подсчета времени
def compute_pit_time(df, fps, zone, min_conf=0.25, still_speed=0.15,
                     max_gap_s=1.0, smooth_s=0.3, speed_window_s=0.4,
                     min_stop_s=1.0, merge_gap_s=0.5):
    d = df.copy().sort_values("frame").reset_index(drop=True)

    bad = d["conf"] < min_conf
    d.loc[bad, ["x1", "y1", "x2", "y2"]] = np.nan
    coverage = float(d["x1"].notna().mean())

    def empty():
        for c in ("cx_s", "cy_s"):
            d[c] = np.nan
        return {"time_s": None, "start_frame": None, "end_frame": None,
                "coverage": coverage, "debug": d}

    if d["x1"].notna().sum() < 5:
        return empty()

    d["cx"] = (d.x1 + d.x2) / 2
    d["cy"] = (d.y1 + d.y2) / 2
    d["size"] = np.maximum(d.x2 - d.x1, d.y2 - d.y1)
    med_size = d["size"].median()

    jump = np.hypot(d.cx.diff(), d.cy.diff()) > 0.5 * med_size
    d.loc[jump.fillna(False), ["cx", "cy", "size"]] = np.nan

    gap = int(max_gap_s * fps)
    for c in ("cx", "cy", "size"):
        d[c] = d[c].interpolate(limit=gap, limit_area="inside")
    present = d["cx"].notna()

    w = max(3, int(smooth_s * fps) | 1)
    for c in ("cx", "cy", "size"):
        d[c + "_s"] = (d[c].rolling(w, center=True, min_periods=1).median()
                            .rolling(w, center=True, min_periods=1).mean())

    k = max(1, int(speed_window_s * fps / 2))
    dist = np.hypot(d.cx_s.shift(-k) - d.cx_s.shift(k),
                    d.cy_s.shift(-k) - d.cy_s.shift(k))
    d["speed"] = dist / (2 * k / fps) / med_size

    zx1, zy1, zx2, zy2 = zone
    in_zone = d.cx_s.between(zx1, zx2) & d.cy_s.between(zy1, zy2)
    still = (present & in_zone & (d.speed < still_speed)).to_numpy()

    still = _close_gaps(still, int(merge_gap_s * fps))

    best = _longest_run(still)
    if best is None or (best[1] - best[0]) / fps < min_stop_s:
        r = empty()
        r["debug"] = d
        return r
    s, e = best
    s = max(0, s - k)                
    e = min(len(d) - 1, e + k)
    return {"time_s": (e - s) / fps, "start_frame": int(d.frame[s]),
            "end_frame": int(d.frame[e]), "coverage": coverage, "debug": d}

def _close_gaps(mask, max_gap):
    m = mask.copy()
    n, i = len(m), 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    return m

def _longest_run(mask):
    best, i, n = None, 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if best is None or (j - i) > (best[1] - best[0]):
                best = (i, j)
            i = j
        else:
            i += 1
    return best

# приложение
class F1PitStopApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("F1 Pit Stop Analyzer")
        self.geometry("1250x850")
        self.minsize(1050, 720)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.cap = None
        self.video_path = None
        self.fps = 30.0
        self.total = 0
        self.cur_frame = None      
        self.cur_idx = 0
        self.is_playing = False
        self.is_busy = False       

        self.zone = None           
        self.drag_zone = None
        self.draw_mode = False
        self._drag_start = None

        self.dets = None         
        self.result = None
        self.arr = None

        self.conf = 0.25
        self.still_speed = 0.15
        self.manual_start = None
        self.scale, self.ox, self.oy = 1.0, 0, 0

        self._build_sidebar()
        self._build_main_area()
        self._load_model()

    # интерфейс
    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=280, corner_radius=0)
        sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_propagate(False)
        sb.grid_columnconfigure(0, weight=1)
        self.sidebar = sb

        ctk.CTkLabel(sb, text="🏎  F1 Pit Stop", font=ctk.CTkFont(size=22, weight="bold")
                     ).grid(row=0, column=0, padx=20, pady=(22, 2))
        dev = "GPU (CUDA)" if self.device == "cuda" else "CPU (медленно)"
        ctk.CTkLabel(sb, text=f"Работает на: {dev}", font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="cyan" if self.device == "cuda" else "orange"
                     ).grid(row=1, column=0, padx=20, pady=(0, 14))

        self.btn_load = ctk.CTkButton(sb, text="1. Загрузить видео", height=38,
                                      command=self.load_media)
        self.btn_load.grid(row=2, column=0, padx=20, pady=5, sticky="ew")

        self.btn_zone = ctk.CTkButton(sb, text="2. Задать зону пит-бокса", height=38,
                                      state="disabled", fg_color="transparent",
                                      border_width=2, command=self.toggle_zone_mode)
        self.btn_zone.grid(row=3, column=0, padx=20, pady=5, sticky="ew")

        self.btn_analyze = ctk.CTkButton(sb, text="3. Найти пит-стоп", height=42,
                                         state="disabled", command=self.analyze_video,
                                         font=ctk.CTkFont(size=14, weight="bold"))
        self.btn_analyze.grid(row=4, column=0, padx=20, pady=5, sticky="ew")

        self.btn_play = ctk.CTkButton(sb, text="4. Воспроизвести", height=38,
                                      state="disabled", fg_color="transparent",
                                      border_width=2, command=self.toggle_play)
        self.btn_play.grid(row=5, column=0, padx=20, pady=5, sticky="ew")

        self.btn_save_video = ctk.CTkButton(sb, text="Сохранить видео с результатом", height=34,
                                            state="disabled", fg_color="transparent",
                                            border_width=1, command=self.save_video)
        self.btn_save_video.grid(row=6, column=0, padx=20, pady=(5, 14), sticky="ew")

        ctk.CTkLabel(sb, text="Настройки (пересчёт сразу)", text_color="gray",
                     font=ctk.CTkFont(size=11)).grid(row=7, column=0, padx=20, sticky="w")

        ctk.CTkLabel(sb, text="Уверенность модели", font=ctk.CTkFont(size=12, weight="bold")
                     ).grid(row=8, column=0, padx=20, pady=(6, 0), sticky="w")
        self.conf_slider = ctk.CTkSlider(sb, from_=0.05, to=0.95, number_of_steps=18,
                                         command=self._on_param_change)
        self.conf_slider.set(self.conf)
        self.conf_slider.grid(row=9, column=0, padx=20, sticky="ew")
        self.lbl_conf = ctk.CTkLabel(sb, text="", text_color="cyan", anchor="w")
        self.lbl_conf.grid(row=10, column=0, padx=20, sticky="w")

        ctk.CTkLabel(sb, text="Допуск на движение", font=ctk.CTkFont(size=12, weight="bold")
                     ).grid(row=11, column=0, padx=20, pady=(6, 0), sticky="w")
        self.still_slider = ctk.CTkSlider(sb, from_=0.05, to=0.50, number_of_steps=9,
                                          command=self._on_param_change)
        self.still_slider.set(self.still_speed)
        self.still_slider.grid(row=12, column=0, padx=20, sticky="ew")
        self.lbl_still = ctk.CTkLabel(sb, text="", text_color="cyan", anchor="w",
                                      wraplength=240, justify="left")
        self.lbl_still.grid(row=13, column=0, padx=20, sticky="w")
        self._refresh_param_labels()

        self.btn_timer = ctk.CTkButton(sb, text="⏱ Ручной замер: старт", height=36,
                                       fg_color="#8B0000", hover_color="#A52A2A",
                                       command=self.toggle_manual_timer)
        self.btn_timer.grid(row=14, column=0, padx=20, pady=(16, 4), sticky="ew")
        ctk.CTkLabel(sb, text="(запасной вариант: считает по времени видео, не по часам)",
                     text_color="gray", font=ctk.CTkFont(size=10), wraplength=240,
                     justify="left").grid(row=15, column=0, padx=20, sticky="w")

        self.lbl_status = ctk.CTkLabel(sb, text="Статус: загрузка модели...", text_color="gray",
                                       wraplength=240, justify="left")
        self.lbl_status.grid(row=16, column=0, padx=20, pady=(14, 0), sticky="w")
        self.lbl_file = ctk.CTkLabel(sb, text="", text_color="gray", wraplength=240,
                                     justify="left")
        self.lbl_file.grid(row=17, column=0, padx=20, pady=(6, 0), sticky="w")

    def _build_main_area(self):
        self.main = ctk.CTkFrame(self, corner_radius=0, fg_color="#181818")
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_rowconfigure(0, weight=1)
        self.main.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(self.main, bg="black", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=15, pady=(15, 6), sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.render())
        self.canvas.bind("<ButtonPress-1>", self._mouse_down)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)
        self.canvas.create_text(10, 10, anchor="nw", fill="#777", font=("Arial", 14),
                                text="Здесь появится видео.\nНажми «1. Загрузить видео».")

        self.seek = ctk.CTkSlider(self.main, from_=0, to=1, number_of_steps=1,
                                  command=self.on_seek)
        self.seek.set(0)
        self.seek.grid(row=1, column=0, padx=15, pady=(0, 4), sticky="ew")

        self.progress = ctk.CTkProgressBar(self.main, height=6)
        self.progress.grid(row=2, column=0, padx=15, pady=(0, 8), sticky="ew")
        self.progress.set(0)

        card = ctk.CTkFrame(self.main, fg_color="#222222", corner_radius=10)
        card.grid(row=3, column=0, padx=15, pady=(0, 15), sticky="ew")
        card.grid_columnconfigure(0, weight=1)
        self.lbl_big = ctk.CTkLabel(card, text="Результат появится здесь",
                                    font=ctk.CTkFont(size=30, weight="bold"), text_color="gray")
        self.lbl_big.grid(row=0, column=0, padx=18, pady=(12, 0), sticky="w")
        self.lbl_detail = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=14),
                                       justify="left", anchor="w", wraplength=880)
        self.lbl_detail.grid(row=1, column=0, padx=18, pady=(2, 0), sticky="w")
        self.lbl_hint = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=12), text_color="gray",
                                     justify="left", anchor="w", wraplength=880)
        self.lbl_hint.grid(row=2, column=0, padx=18, pady=(2, 0), sticky="w")
        self.lbl_manual = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=13),
                                       text_color="#E0B040", anchor="w")
        self.lbl_manual.grid(row=3, column=0, padx=18, pady=(2, 10), sticky="w")

    def set_status(self, text, color="gray"):
        self.after(0, lambda: self.lbl_status.configure(text=f"Статус: {text}", text_color=color))

    def _refresh_param_labels(self):
        self.lbl_conf.configure(text=f"{self.conf:.2f}  (выше = строже к ложным боксам)")
        self.lbl_still.configure(
            text=f"{self.still_speed:.2f}  (выше = болид легче считается «стоящим»)")

    def _update_buttons(self):
        have = self.cap is not None
        idle = not self.is_busy
        self.btn_zone.configure(state="normal" if have and idle else "disabled")
        self.btn_analyze.configure(
            state="normal" if have and idle and self.model is not None else "disabled")
        self.btn_play.configure(state="normal" if have and idle else "disabled")
        self.btn_save_video.configure(
            state="normal" if self.result is not None and idle else "disabled")

    def _load_model(self):
        def load():
            try:
                if not Path(MODEL_PATH).exists():
                    self.set_status("Модель не найдена - проверь MODEL_PATH", "red")
                    return
                self.model = YOLO(MODEL_PATH)
                self.model.to(self.device)
                self.set_status("Модель готова", "green")
                self.after(0, self._update_buttons)
            except Exception as e:
                msg = str(e)
                self.set_status(f"Ошибка модели: {msg}", "red")
        threading.Thread(target=load, daemon=True).start()

    def load_media(self):
        path = filedialog.askopenfilename(filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        if Path(path).suffix.lower() not in VIDEO_EXTS:
            return
        self.is_playing = False
        if self.cap:
            self.cap.release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Ошибка", "Не удалось открыть видео")
            return
        self.cap = cap
        self.video_path = path
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.lbl_file.configure(
            text=f"{Path(path).name}\n{self.total} кадров, {self.fps:.0f} fps, "
                 f"{self.total / self.fps:.1f} с")

        ok, frame = cap.read()
        if not ok:
            messagebox.showerror("Ошибка", "Не удалось прочитать первый кадр")
            return
        h, w = frame.shape[:2]
        self.zone = (int(.20 * w), int(.25 * h), int(.80 * w), int(.75 * h))  # по умолчанию
        self.cur_frame, self.cur_idx = frame, 0
        self.dets = self.result = self.arr = None
        self.manual_start = None
        self.btn_timer.configure(text="⏱ Ручной замер: старт")
        self.lbl_manual.configure(text="")
        self.seek.configure(to=max(self.total - 1, 1), number_of_steps=max(self.total - 1, 1))
        self.seek.set(0)
        self.progress.set(0)
        self._show_result()
        self._update_buttons()
        self.set_status("Видео загружено. Проверь жёлтую зону (кнопка 2) и жми «3»", "cyan")
        self.render()

    def draw_overlay(self, frame, idx):
        f = frame.copy()
        z = self.drag_zone or self.zone
        if z:
            cv2.rectangle(f, (z[0], z[1]), (z[2], z[3]), (0, 215, 255), 3)
        r = self.result
        if r is None or self.arr is None or not (0 <= idx < len(self.arr["x1"])):
            return f

        a = self.arr
        if not np.isnan(a["x1"][idx]):      # бокс, который нашла модель
            cv2.rectangle(f, (int(a["x1"][idx]), int(a["y1"][idx])),
                          (int(a["x2"][idx]), int(a["y2"][idx])), (255, 255, 255), 2)
        if not np.isnan(a["cx_s"][idx]):    # сглаженный центр (по нему считается время)
            cv2.circle(f, (int(a["cx_s"][idx]), int(a["cy_s"][idx])), 12, (0, 220, 0), -1)

        s, e = r["start_frame"], r["end_frame"]
        if s is None:
            text, col = "NO PIT STOP FOUND", (170, 170, 170)
        elif idx < s:
            text, col = "WAITING FOR CAR TO STOP", (210, 210, 210)
        elif idx <= e:
            text, col = f"PIT STOP: {(idx - s) / self.fps:.2f} s", (0, 140, 255)
        else:
            text, col = f"PIT STOP: {r['time_s']:.2f} s", (0, 210, 0)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
        cv2.rectangle(f, (20, 20), (50 + tw, 60 + th), (0, 0, 0), -1)
        cv2.putText(f, text, (35, 40 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4)
        return f

    def render(self):
        if self.cur_frame is None:
            return
        frame = self.draw_overlay(self.cur_frame, self.cur_idx)
        h, w = frame.shape[:2]
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        self.scale = min(cw / w, ch / h)
        nw, nh = int(w * self.scale), int(h * self.scale)
        img = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
        self.imgtk = ImageTk.PhotoImage(Image.fromarray(img))
        self.ox, self.oy = (cw - nw) // 2, (ch - nh) // 2
        self.canvas.delete("all")
        self.canvas.create_image(self.ox, self.oy, anchor="nw", image=self.imgtk)

    def toggle_zone_mode(self):
        self.draw_mode = not self.draw_mode
        if self.draw_mode:
            self.is_playing = False
            self.btn_play.configure(text="4. Воспроизвести")
            self.btn_zone.configure(text="Рисуй мышкой на видео... (отмена)", fg_color="#7A5C00")
            self.set_status("Зажми левую кнопку и обведи место, где болид стоит на пит-стопе",
                            "yellow")
        else:
            self.btn_zone.configure(text="2. Задать зону пит-бокса", fg_color="transparent")

    def _to_video(self, ex, ey):
        if self.cur_frame is None or self.scale <= 0:
            return 0, 0
        h, w = self.cur_frame.shape[:2]
        x = int(np.clip((ex - self.ox) / self.scale, 0, w - 1))
        y = int(np.clip((ey - self.oy) / self.scale, 0, h - 1))
        return x, y

    def _mouse_down(self, ev):
        if self.draw_mode:
            self._drag_start = self._to_video(ev.x, ev.y)

    def _mouse_move(self, ev):
        if self.draw_mode and self._drag_start:
            x, y = self._to_video(ev.x, ev.y)
            x0, y0 = self._drag_start
            self.drag_zone = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
            self.render()

    def _mouse_up(self, ev):
        if not (self.draw_mode and self._drag_start):
            return
        z = self.drag_zone
        self.drag_zone = None
        self._drag_start = None
        self.draw_mode = False
        self.btn_zone.configure(text="2. Задать зону пит-бокса", fg_color="transparent")
        if z and (z[2] - z[0]) > 30 and (z[3] - z[1]) > 30:
            self.zone = z
            self.set_status("Зона обновлена", "green")
            self._recompute()
        else:
            self.set_status("Зона слишком маленькая - оставил прежнюю", "orange")
        self.render()

    def toggle_play(self):
        if not self.cap:
            return
        if self.is_playing:
            self.is_playing = False
            self.btn_play.configure(text="4. Воспроизвести")
            return
        if self.cur_idx >= self.total - 1:
            self._seek_to(0)
        self.is_playing = True
        self.btn_play.configure(text="Пауза")
        self.play_loop()

    def play_loop(self):
        if not self.is_playing or not self.cap:
            return
        t0 = time.time()
        ret, frame = self.cap.read()
        if not ret:
            self.is_playing = False
            self.btn_play.configure(text="4. Воспроизвести")
            return
        self.cur_frame = frame
        self.cur_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.seek.set(self.cur_idx)
        self.render()
        spent = (time.time() - t0) * 1000
        self.after(max(1, int(1000 / self.fps - spent)), self.play_loop)

    def _seek_to(self, idx):
        idx = int(np.clip(idx, 0, max(self.total - 1, 0)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self.cap.read()
        if ret:
            self.cur_frame, self.cur_idx = frame, idx
            self.seek.set(idx)
            self.render()

    def on_seek(self, value):
        if self.cap and not self.is_busy:
            self._seek_to(value)

    def toggle_manual_timer(self):
        if not self.cap:
            messagebox.showwarning("Внимание", "Сначала загрузи видео")
            return
        t = self.cur_idx / self.fps
        if self.manual_start is None:
            self.manual_start = t
            self.btn_timer.configure(text="⏹ Ручной замер: стоп", fg_color="#005A9C")
            self.lbl_manual.configure(text=f"Ручной замер идёт: старт на {t:.2f} с видео")
        else:
            dur = t - self.manual_start
            self.btn_timer.configure(text="⏱ Ручной замер: старт", fg_color="#8B0000")
            if dur <= 0:
                self.lbl_manual.configure(text="Стоп стоит раньше старта - замер отменён")
            else:
                self.lbl_manual.configure(
                    text=f"Ручной замер: {dur:.2f} с  ({self.manual_start:.2f} → {t:.2f} с видео)")
            self.manual_start = None

    def _on_param_change(self, _=None):
        self.conf = float(self.conf_slider.get())
        self.still_speed = float(self.still_slider.get())
        self._refresh_param_labels()
        self._recompute()

    def analyze_video(self):
        if not self.model or not self.video_path or self.is_busy:
            return
        self.is_busy = True
        self.is_playing = False
        self.btn_play.configure(text="4. Воспроизвести")
        self.btn_analyze.configure(text="Идёт поиск...")
        self.lbl_big.configure(text="Идёт анализ видео...", text_color="yellow")
        self.lbl_detail.configure(text="Модель просматривает каждый кадр. Это нужно сделать "
                                       "один раз для видео.")
        self.lbl_hint.configure(text="")
        self.progress.set(0)
        self._update_buttons()
        threading.Thread(target=self._analyze_thread, daemon=True).start()

    def _analyze_thread(self):
        try:
            cap = cv2.VideoCapture(self.video_path)
            total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
            classes = None if CAR_CLASS is None else [CAR_CLASS]
            nan = float("nan")
            rows, idx = [], 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                r = self.model.predict(frame, conf=DETECT_CONF, imgsz=IMGSZ, classes=classes,
                                       verbose=False, device=self.device)[0]
                if len(r.boxes):
                    i = int(r.boxes.conf.argmax())
                    x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                    rows.append((idx, x1, y1, x2, y2, float(r.boxes.conf[i])))
                else:
                    rows.append((idx, nan, nan, nan, nan, nan))
                idx += 1
                if idx % 5 == 0:
                    self.after(0, lambda i=idx: self.progress.set(min(i / total, 1)))
                    self.set_status(f"Анализ: кадр {idx} из {total}", "yellow")
            cap.release()
            df = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "conf"])
            df.to_csv(OUTPUT_DIR / f"detections_{Path(self.video_path).stem}.csv", index=False)
            self.after(0, lambda: self._analysis_done(df))
        except Exception as e:
            msg = str(e)
            self.after(0, lambda: self._analysis_error(msg))

    def _analysis_done(self, df):
        self.dets = df
        self.is_busy = False
        self.progress.set(1)
        self.btn_analyze.configure(text="3. Найти пит-стоп")
        self.set_status("Анализ завершён", "green")
        self._recompute()
        self._update_buttons()
        self._seek_to(self.result["start_frame"] if self.result and
                      self.result["start_frame"] is not None else 0)

    def _analysis_error(self, msg):
        self.is_busy = False
        self.btn_analyze.configure(text="3. Найти пит-стоп")
        self._show_result()
        self._update_buttons()
        messagebox.showerror("Ошибка", msg)

    def _recompute(self):
        if self.dets is None or self.zone is None:
            return
        r = compute_pit_time(self.dets, self.fps, self.zone,
                             min_conf=self.conf, still_speed=self.still_speed)
        self.result = r
        d = r["debug"]
        self.arr = {k: d[k].to_numpy() for k in ("x1", "y1", "x2", "y2", "cx_s", "cy_s")}
        self._show_result()
        self._update_buttons()
        self.render()

    def _show_result(self):
        r = self.result
        if self.dets is None or r is None:
            self.lbl_big.configure(text="Результат появится здесь", text_color="gray")
            self.lbl_detail.configure(
                text="Порядок: 1) загрузи видео  2) проверь жёлтую зону - она должна "
                     "накрывать место, где болид стоит на пит-стопе  3) нажми «Найти пит-стоп»")
            self.lbl_hint.configure(text="")
            return
        cov = f"Модель видела болид в {r['coverage'] * 100:.0f}% кадров."
        if r["time_s"] is None:
            self.lbl_big.configure(text="Пит-стоп не найден", text_color="#FF6666")
            self.lbl_detail.configure(text=cov)
            self.lbl_hint.configure(
                text="Что попробовать: проверь, что жёлтая зона накрывает место остановки; "
                     "уменьши «Уверенность модели»; увеличь «Допуск на движение».")
        else:
            s, e = r["start_frame"], r["end_frame"]
            self.lbl_big.configure(text=f"⏱ Пит-стоп: {r['time_s']:.2f} с", text_color="#55DD55")
            self.lbl_detail.configure(
                text=f"Болид остановился на {s / self.fps:.2f} с видео (кадр {s}) "
                     f"и снова поехал на {e / self.fps:.2f} с (кадр {e}).  {cov}")
            self.lbl_hint.configure(
                text="Время = от момента, когда болид замер в жёлтой зоне, до момента, когда он "
                     "тронулся. Белый бокс - то, что нашла модель, зелёная точка - сглаженный "
                     "центр, по которому считается время.")

    def save_video(self):
        if self.result is None or self.is_busy:
            return
        self.is_busy = True
        self._update_buttons()
        self.progress.set(0)
        threading.Thread(target=self._save_thread, daemon=True).start()

    def _save_thread(self):
        try:
            cap = cv2.VideoCapture(self.video_path)
            total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = OUTPUT_DIR / f"result_{Path(self.video_path).stem}.mp4"
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(self.draw_overlay(frame, idx))
                idx += 1
                if idx % 10 == 0:
                    self.after(0, lambda i=idx: self.progress.set(min(i / total, 1)))
            cap.release()
            writer.release()
            self.after(0, lambda: self._save_done(out))
        except Exception as e:
            msg = str(e)
            self.after(0, lambda: self._analysis_error(msg))

    def _save_done(self, out):
        self.is_busy = False
        self.progress.set(1)
        self._update_buttons()
        messagebox.showinfo("Готово", f"Видео сохранено:\n{out}")
if __name__ == "__main__":
    app = F1PitStopApp()
    app.mainloop()

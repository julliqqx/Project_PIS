import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
import glob
import numpy as np

def imread_unicode(path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None

def imwrite_unicode(path, img):
    try:
        ext = os.path.splitext(path)[1] or ".jpg"
        ok, buf = cv2.imencode(ext, img)
        if not ok: return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False

class DatasetAnnotator:
    def __init__(self, root):
        self.root = root
        self.root.title("Разметчик датасета для YOLO (ULTIMATE FIX)")
        self.root.geometry("900x700")

        self.image_dir = ""
        self.dataset_dir = ""
        self.image_paths = []
        self.current_idx = 0
        
        self.img_cv = None
        self.img_tk = None
        
        self.start_x = None
        self.start_y = None
        self.current_x = None
        self.current_y = None
        
        self.boxes = []
        
        self.display_w = 0
        self.display_h = 0
        
        self.setup_ui()
        
    def setup_ui(self):
        top_frame = tk.Frame(self.root)
        top_frame.pack(pady=5)
        
        tk.Button(top_frame, text="1. Выбрать папку с фото", command=self.load_images, bg="#e0e0e0").pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="2. Выбрать папку датасета", command=self.choose_dataset_dir, bg="#e0e0e0").pack(side=tk.LEFT, padx=5)
        
        num_frame = tk.Frame(self.root)
        num_frame.pack(pady=5)
        tk.Label(num_frame, text="Стартовый номер:").pack(side=tk.LEFT)
        self.start_num_var = tk.StringVar(value="1")
        tk.Entry(num_frame, textvariable=self.start_num_var, width=10).pack(side=tk.LEFT, padx=5)
        
        self.info_label = tk.Label(self.root, text="Файл не выбран | Рамок: 0", font=("Arial", 12, "bold"), fg="blue")
        self.info_label.pack(pady=5)
        
        self.canvas = tk.Canvas(self.root, cursor="cross", bg="#333333", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # События мыши
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        
        bottom_frame = tk.Frame(self.root)
        bottom_frame.pack(pady=10)
        
        tk.Button(bottom_frame, text="<< ОТМЕНИТЬ РАМКУ (Или Ctrl+Z / Backspace)", command=self.undo_box, bg="#ff9999", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=5)
        tk.Button(bottom_frame, text="СОХРАНИТЬ И ДАЛЕЕ >>", command=self.save_and_next, bg="#99ff99", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=5)

        self.root.bind_all("<Control-z>", self.undo_box)
        self.root.bind_all("<Control-Z>", self.undo_box)
        self.root.bind_all("<BackSpace>", self.undo_box) # Backspace - самая надежная клавиша

    def choose_dataset_dir(self):
        path = filedialog.askdirectory(title="Выберите папку для сохранения dataset")
        if path:
            self.dataset_dir = path
            os.makedirs(os.path.join(self.dataset_dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(self.dataset_dir, "labels"), exist_ok=True)
            messagebox.showinfo("Успех", f"Датасет будет сохраняться в:\n{self.dataset_dir}")

    def load_images(self):
        folder = filedialog.askdirectory(title="Выберите папку с фото")
        if folder:
            self.image_dir = folder
            self.image_paths = []
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.webp'):
                self.image_paths.extend(glob.glob(os.path.join(folder, ext)))
            self.image_paths.sort()
            
            if self.image_paths:
                self.current_idx = 0
                self.load_current_image()
            else:
                messagebox.showwarning("Ошибка", "В папке нет изображений!")

    def load_current_image(self):
        if not self.image_paths: return
        
        path = self.image_paths[self.current_idx]
        self.img_cv = imread_unicode(path)
        
        if self.img_cv is None:
            messagebox.showerror("Ошибка", f"Не удалось прочитать файл:\n{path}")
            self.next_image()
            return
            
        self.boxes = []
        self.start_x = None
        
        h, w = self.img_cv.shape[:2]
        scale = min(800/w, 600/h)
        self.display_w = int(w * scale)
        self.display_h = int(h * scale)
        
        img_rgb = cv2.cvtColor(self.img_cv, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize((self.display_w, self.display_h))
        self.img_tk = ImageTk.PhotoImage(img_pil)
        
        self.canvas.config(width=self.display_w, height=self.display_h)
        
        self.redraw_canvas()

    def redraw_canvas(self):
        """ГЛАВНАЯ ФУНКЦИЯ: Очищает холст и заново рисует картинку + все сохраненные рамки."""
        self.canvas.delete("all")
        
        if self.img_tk:
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.img_tk)
            
        for (x1, y1, x2, y2) in self.boxes:
            self.canvas.create_rectangle(x1, y1, x2, y2, outline='red', width=2)
            
        if self.start_x is not None and self.current_x is not None:
            self.canvas.create_rectangle(self.start_x, self.start_y, self.current_x, self.current_y, outline='yellow', width=2)
            
        self.update_info()

    def update_info(self):
        if not self.image_paths: return
        path = self.image_paths[self.current_idx]
        self.info_label.config(text=f"Файл: {os.path.basename(path)} | {self.current_idx+1}/{len(self.image_paths)} | Рамок: {len(self.boxes)}")

    def on_press(self, event):
        self.start_x = event.x
        self.start_y = event.y
        self.current_x = event.x
        self.current_y = event.y
        self.redraw_canvas()

    def on_drag(self, event):
        self.current_x = event.x
        self.current_y = event.y
        self.redraw_canvas()

    def on_release(self, event):
        if self.start_x is None:
            return
            
        x1 = min(self.start_x, self.current_x)
        y1 = min(self.start_y, self.current_y)
        x2 = max(self.start_x, self.current_x)
        y2 = max(self.start_y, self.current_y)
        
        if (x2 - x1) > 5 and (y2 - y1) > 5:
            self.boxes.append((x1, y1, x2, y2))
            
        self.start_x = None
        self.start_y = None
        self.current_x = None
        self.current_y = None
        
        self.redraw_canvas()

    def undo_box(self, event=None):
        """Удаляет последнюю добавленную рамку и перерисовывает холст."""
        if self.boxes:
            self.boxes.pop() 
            self.redraw_canvas() 

    def get_next_filename(self):
        try:
            start_num = int(self.start_num_var.get())
        except ValueError:
            start_num = 1
            
        labels_dir = os.path.join(self.dataset_dir, "labels")
        existing_labels = glob.glob(os.path.join(labels_dir, "*.txt"))
        
        if not existing_labels:
            return f"{start_num:06d}"
            
        numbers = []
        for lbl in existing_labels:
            name = os.path.basename(lbl).replace(".txt", "")
            if name.isdigit():
                numbers.append(int(name))
                
        if not numbers:
            return f"{start_num:06d}"
            
        next_num = max(numbers) + 1
        if next_num < start_num:
             next_num = start_num
        return f"{next_num:06d}"

    def save_and_next(self):
        if not self.dataset_dir:
            messagebox.showwarning("Внимание", "Сначала выберите папку для сохранения датасета!")
            return

        new_name_base = self.get_next_filename()
        
        src_img_path = self.image_paths[self.current_idx]
        ext = os.path.splitext(src_img_path)[1]
        dst_img_path = os.path.join(self.dataset_dir, "images", f"{new_name_base}{ext}")
        if self.img_cv is not None:
            imwrite_unicode(dst_img_path, self.img_cv)
        
        dst_lbl_path = os.path.join(self.dataset_dir, "labels", f"{new_name_base}.txt")
        with open(dst_lbl_path, "w") as f:
            for (x1, y1, x2, y2) in self.boxes:
                # Нормализация YOLO (0.0 - 1.0)
                x_center = ((x1 + x2) / 2) / self.display_w
                y_center = ((y1 + y2) / 2) / self.display_h
                width = (x2 - x1) / self.display_w
                height = (y2 - y1) / self.display_h
                
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                width = max(0, min(1, width))
                height = max(0, min(1, height))
                
                f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
        self.next_image()

    def next_image(self):
        if self.current_idx < len(self.image_paths) - 1:
            self.current_idx += 1
            self.load_current_image()
        else:
            messagebox.showinfo("Конец", "Все фотографии из папки обработаны!")

if __name__ == "__main__":
    root = tk.Tk()
    app = DatasetAnnotator(root)
    root.mainloop()
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import os
import threading
import glob

class SimpleLicensePlateDetector:
    def __init__(self):
        self.model = None
        self.classes = ['broken', 'non broken']
        self.current_files = []
        self.current_index = 0
        
        self.load_model()
        self.setup_gui()
    
    def load_model(self):
        """Load YOLO model in a separate thread"""
        def load_thread():
            try:
                self.model = YOLO("runs/detect/train/weights/best.pt")
            except:
                self.model = YOLO("yolov8n.pt")
        threading.Thread(target=load_thread, daemon=True).start()
    
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("License Plate Detector")
        self.root.geometry("1000x700")
        
        # Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="Scan Single Image", command=self.upload_single_image).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Scan Folder", command=self.upload_folder).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Previous", command=self.previous_image).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Next", command=self.next_image).pack(side=tk.LEFT, padx=5)
        
        # Image display
        self.panel = tk.Label(self.root, text="No Image Loaded", font=("Arial", 16))
        self.panel.pack(padx=10, pady=10)
        
        # Status
        self.status_label = tk.Label(self.root, text="Status: Ready", font=("Arial", 12))
        self.status_label.pack(pady=5)
    
    def update_status(self, message):
        self.status_label.config(text=f"Status: {message}")
    
    def upload_single_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg *.bmp")])
        if path:
            self.current_files = [path]
            self.current_index = 0
            self.process_current_image()
    
    def upload_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.current_files = []
            for ext in ('*.jpg', '*.png', '*.jpeg', '*.bmp'):
                self.current_files.extend(glob.glob(os.path.join(folder, ext)))
            if not self.current_files:
                messagebox.showerror("Error", "No images found in folder.")
                return
            self.current_index = 0
            self.process_current_image()
    
    def process_current_image(self):
        if not self.current_files:
            return
        path = self.current_files[self.current_index]
        threading.Thread(target=self.predict_image, args=(path,), daemon=True).start()
    
    def predict_image(self, path):
        self.update_status(f"Processing {os.path.basename(path)}")
        image = cv2.imread(path)
        if image is None:
            self.update_status("Failed to load image")
            return
        results = self.model.predict(source=path, conf=0.25, verbose=False)[0]
        for box, conf, cls in zip(results.boxes.xyxy, results.boxes.conf, results.boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            class_id = int(cls)
            label = self.classes[class_id] if class_id < len(self.classes) else "unknown"
            color = (0, 255, 0) if label == "non broken" else (255, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image, f"{label}: {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image)
        image_pil.thumbnail((800, 600))
        image_tk = ImageTk.PhotoImage(image_pil)
        self.panel.config(image=image_tk, text="")
        self.panel.image = image_tk
        self.update_status("Done")
    
    def next_image(self):
        if self.current_files and self.current_index < len(self.current_files) - 1:
            self.current_index += 1
            self.process_current_image()
    
    def previous_image(self):
        if self.current_files and self.current_index > 0:
            self.current_index -= 1
            self.process_current_image()
    
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = SimpleLicensePlateDetector()
    app.run()
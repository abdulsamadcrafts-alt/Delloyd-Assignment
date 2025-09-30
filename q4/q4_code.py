import cv2
import os
import time
from datetime import datetime

class FaceBlurringApp:
    def __init__(self):
        # Load Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.face_cascade.empty():
            raise Exception("❌ Could not load Haar Cascade XML")

        # Webcam capture
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("❌ Could not open webcam")

        # Video writer
        self.fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.out = None
        self.saving = False
        self.video_filename = ""

        # Blur settings
        self.blur_intensity = 50  # 0–100
        self.blur_enabled = True

        # FPS calculation
        self.prev_time = 0
        self.fps = 0

        # Output folder
        self.output_dir = "saved_videos"
        os.makedirs(self.output_dir, exist_ok=True)

        print("🎥 Face Blurring Application Started")
        print("Controls:")
        print("  Q - Quit")
        print("  S - Start/Stop recording")
        print("  B - Toggle blur ON/OFF")
        print("  +/- - Increase/Decrease blur intensity")
        print("  0 - No blur")
        print("  1 - Maximum blur")
        print("  C - Capture screenshot")

    def generate_filename(self, ext):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.output_dir, f"{ts}.{ext}")

    def apply_blur(self, frame):
        """Detect and blur multiple faces"""
        if not self.blur_enabled or self.blur_intensity == 0:
            return frame

        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # ✅ improve detection in low light

        # ✅ more relaxed parameters to detect multiple faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,     # smaller step for better accuracy
            minNeighbors=4,      # slightly relaxed
            minSize=(30, 30),    # smaller faces allowed
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Loop over all faces found
        for (x, y, w, h) in faces:
            expand = 15  # expand detection box a bit
            x1, y1 = max(0, x - expand), max(0, y - expand)
            x2, y2 = min(frame.shape[1], x + w + expand), min(frame.shape[0], y + h + expand)

            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:  # ensure valid ROI
                ksize = max(1, (self.blur_intensity // 2) * 2 + 1)
                roi_blur = cv2.GaussianBlur(roi, (ksize, ksize), 0)
                frame[y1:y2, x1:x2] = roi_blur

            # Draw bounding box + label for EACH face
            box_color = (0, 255, 0) if self.blur_intensity < 50 else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(frame, f"Blur {self.blur_intensity}%", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        return frame

    def toggle_recording(self, frame):
        if not self.saving:
            self.video_filename = self.generate_filename("avi")
            h, w = frame.shape[:2]
            self.out = cv2.VideoWriter(self.video_filename, self.fourcc, 20.0, (w, h))
            self.saving = True
            print(f"▶️ Started recording: {self.video_filename}")
        else:
            self.saving = False
            if self.out:
                self.out.release()
                self.out = None
            print(f"⏹️ Stopped recording: {self.video_filename}")

    def capture_screenshot(self, frame):
        filename = self.generate_filename("png")
        cv2.imwrite(filename, frame)
        print(f"📸 Screenshot saved: {filename}")

    def adjust_blur(self, increase=True):
        step = 5
        self.blur_intensity = min(100, self.blur_intensity + step) if increase else max(0, self.blur_intensity - step)
        print(f"Blur intensity: {self.blur_intensity}%")

    def update_fps(self):
        current_time = time.time()
        dt = current_time - self.prev_time
        if dt > 0:
            self.fps = 1.0 / dt
        self.prev_time = current_time

    def run(self):
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                self.update_fps()

                processed = self.apply_blur(frame.copy())

                if self.saving and self.out:
                    self.out.write(processed)
                    cv2.circle(processed, (30, 30), 10, (0, 0, 255), -1)

                # Show FPS
                cv2.putText(processed, f"FPS: {int(self.fps)}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                cv2.imshow("Face Blurring App", processed)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.toggle_recording(processed)
                elif key == ord('b'):
                    self.blur_enabled = not self.blur_enabled
                    print(f"Blur {'enabled' if self.blur_enabled else 'disabled'}")
                elif key in [ord('+'), ord('=')]:
                    self.adjust_blur(True)
                elif key in [ord('-'), ord('_')]:
                    self.adjust_blur(False)
                elif key == ord('0'):
                    self.blur_intensity = 0
                elif key == ord('1'):
                    self.blur_intensity = 100
                elif key == ord('c'):
                    self.capture_screenshot(processed)

        finally:
            self.cleanup()

    def cleanup(self):
        if self.cap:
            self.cap.release()
        if self.out:
            self.out.release()
        cv2.destroyAllWindows()
        print("✅ Application closed")

if __name__ == "__main__":
    app = FaceBlurringApp()
    app.run()

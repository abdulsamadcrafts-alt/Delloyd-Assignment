import os
# Suppress TensorFlow oneDNN info logs early, before importing mediapipe or tensorflow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import mediapipe as mp

class FaceFeatureDetector:
    def __init__(self):
        print("[INFO] Initializing MediaPipe models...")
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh

        # Initialize MediaPipe Face Detection model
        self.face_detection = self.mp_face_detection.FaceDetection(
            min_detection_confidence=0.7
        )
        # Initialize MediaPipe Face Mesh model
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        print("[INFO] Setting up webcam...")
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("[ERROR] Could not open webcam. Please check camera access.")

        print("[INFO] Webcam opened successfully. Face Feature Detection started.")
        print("[INFO] Press ESC to exit.")

    def add_simple_ui(self, frame, face_count):
        """Add clean, minimal UI overlay to frame"""
        h, w = frame.shape[:2]

        # Header bar
        cv2.rectangle(frame, (0, 0), (w, 40), (50, 50, 50), -1)
        cv2.putText(frame, "Face Feature Detection", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Face count on top-right
        cv2.putText(frame, f"Faces: {face_count}", (w - 100, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Footer bar with exit instruction
        cv2.rectangle(frame, (0, h - 25), (w, h), (50, 50, 50), -1)
        cv2.putText(frame, "ESC: Exit", (10, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def process_frame(self, frame):
        """Detect faces and facial features in the frame"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_count = 0

        # Face detection
        face_results = self.face_detection.process(rgb)
        if face_results.detections:
            for detection in face_results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)
                # Draw bounding box around face
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 255, 255), 2)
                face_count += 1

        # Face mesh for detailed landmarks
        mesh_results = self.face_mesh.process(rgb)
        if mesh_results.multi_face_landmarks:
            for landmarks in mesh_results.multi_face_landmarks:
                h, w, _ = frame.shape

                # Nose tip landmark (index 1)
                nose_tip = landmarks.landmark[1]
                cv2.circle(frame, (int(nose_tip.x * w), int(nose_tip.y * h)), 3, (0, 255, 0), -1)

                # Iris centers (left 468, right 473)
                left_eye_center = landmarks.landmark[468]
                right_eye_center = landmarks.landmark[473]
                cv2.circle(frame, (int(left_eye_center.x * w), int(left_eye_center.y * h)), 2, (255, 0, 0), -1)
                cv2.circle(frame, (int(right_eye_center.x * w), int(right_eye_center.y * h)), 2, (255, 0, 0), -1)

                # Extra iris points for detail
                left_iris_points = [469, 470, 471, 472]
                right_iris_points = [474, 475, 476, 477]

                for idx in left_iris_points:
                    point = landmarks.landmark[idx]
                    cv2.circle(frame, (int(point.x * w), int(point.y * h)), 1, (200, 0, 0), -1)

                for idx in right_iris_points:
                    point = landmarks.landmark[idx]
                    cv2.circle(frame, (int(point.x * w), int(point.y * h)), 1, (200, 0, 0), -1)

        return frame, face_count

    def run(self):
        print("[INFO] Starting main loop...")
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[WARN] Failed to grab frame from webcam.")
                    break

                processed_frame, face_count = self.process_frame(frame)
                self.add_simple_ui(processed_frame, face_count)

                cv2.imshow("Face Feature Detection", processed_frame)

                # Press ESC to exit
                if cv2.waitKey(1) & 0xFF == 27:
                    print("[INFO] ESC pressed, exiting...")
                    break

        except Exception as e:
            print(f"[ERROR] Exception occurred: {e}")

        finally:
            self.cleanup()

    def cleanup(self):
        print("[INFO] Cleaning up resources...")
        self.cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Application closed.")


if __name__ == "__main__":
    print("[INFO] Script started.")
    try:
        detector = FaceFeatureDetector()
        detector.run()
    except Exception as e:
        print(f"[ERROR] Failed to start FaceFeatureDetector: {e}")
    print("[INFO] Script ended.")

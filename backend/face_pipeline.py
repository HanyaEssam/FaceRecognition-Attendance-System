import cv2
import numpy as np
from pathlib import Path
SFACE_COSINE_THRESHOLD = 0.363


class FacePipeline:
    def __init__(self,
                 score_threshold=0.9):
        BASE_DIR = Path(__file__).resolve().parent
        MODELS_DIR = BASE_DIR / "models"
        YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet.onnx"
        SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface.onnx"
        self.detector = cv2.FaceDetectorYN_create(
            YUNET_MODEL_PATH, "", (320, 320), score_threshold, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF_create(SFACE_MODEL_PATH, "")
        

    def detect_faces(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces

    def get_embedding(self, frame, face_row):
        aligned = self.recognizer.alignCrop(frame, face_row)
        embedding = self.recognizer.feature(aligned)
        return embedding.flatten()

    def match(self, embedding, known_employees, threshold=SFACE_COSINE_THRESHOLD):
        best_match, best_score = None, -1.0
        for emp in known_employees:
            score = self.recognizer.match(
                embedding.reshape(1, -1).astype(np.float32),
                emp["embedding"].reshape(1, -1).astype(np.float32),
                cv2.FaceRecognizerSF_FR_COSINE,
            )
            if score > best_score:
                best_score, best_match = score, emp
        if best_score >= threshold:
            return best_match, best_score
        return None, best_score


def face_sharpness(frame, face_row):
    """
    Laplacian variance on the face crop -- a cheap, standard blur proxy.
    ...
    """
    x, y, w, h = face_row[:4].astype(int)
    x, y = max(x, 0), max(y, 0)
    crop = frame[y:y + h, x:x + w]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def face_quality_score(frame, face_row):
    """
    Combines sharpness and face prominence into a single quality score
    for ONE detected face in ONE frame. Used to compare the SAME
    physical person's face across multiple burst frames and pick their
    individually sharpest occurrence -- rather than picking one frame
    that's best for the "group" as a whole, which can starve a smaller
    or blurrier person's face while favoring someone else visible in
    that same shot.
    """
    frame_area = frame.shape[0] * frame.shape[1]
    sharpness = face_sharpness(frame, face_row)
    w, h = face_row[2], face_row[3]
    prominence = (w * h) / frame_area if frame_area > 0 else 0
    return sharpness * (0.5 + prominence)

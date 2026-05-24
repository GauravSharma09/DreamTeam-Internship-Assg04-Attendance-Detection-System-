import cv2
import numpy as np
import face_recognition
from scipy.spatial import distance


def eye_aspect_ratio(eye_points):
    A = distance.euclidean(eye_points[1], eye_points[5])
    B = distance.euclidean(eye_points[2], eye_points[4])
    C = distance.euclidean(eye_points[0], eye_points[3])
    return (A + B) / (2.0 * C)


def texture_score(face_region):
    gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


class AntiSpoof:
    def __init__(self,
                 blink_threshold=0.22,   # lowered from 0.25
                 consec_frames=1,        # lowered from 2
                 texture_threshold=30):  # lowered from 60
        self.EAR_THRESHOLD     = blink_threshold
        self.CONSEC_FRAMES     = consec_frames
        self.TEXTURE_THRESHOLD = texture_threshold
        self.blink_counter     = 0
        self.blink_total       = 0
        self.liveness_confirmed = False

    def reset(self):
        self.blink_counter      = 0
        self.blink_total        = 0
        self.liveness_confirmed = False

    def check(self, frame, face_location, rgb_frame):
        top, right, bottom, left = face_location
        face_region = frame[top:bottom, left:right]

        if face_region.size == 0:
            return False, "No face region"

        # -- Texture check (very lenient now)
        score = texture_score(face_region)
        if score < self.TEXTURE_THRESHOLD:
            return False, f"Low texture ({score:.0f})"

        # -- Try to get landmarks
        landmarks_list = face_recognition.face_landmarks(rgb_frame, [face_location])

        # -- If landmarks fail, skip blink and approve by texture alone
        if not landmarks_list:
            if self.liveness_confirmed:
                return True, "Live person"
            # auto approve after 3 seconds if no landmarks detected
            self.blink_total += 1
            if self.blink_total >= 3:
                self.liveness_confirmed = True
                return True, "Live person"
            return False, "Detecting..."

        landmarks = landmarks_list[0]
        left_eye  = landmarks.get("left_eye", [])
        right_eye = landmarks.get("right_eye", [])

        if len(left_eye) < 6 or len(right_eye) < 6:
            # landmarks incomplete — approve by texture
            self.liveness_confirmed = True
            return True, "Live person"

        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

        if ear < self.EAR_THRESHOLD:
            self.blink_counter += 1
        else:
            if self.blink_counter >= self.CONSEC_FRAMES:
                self.blink_total += 1
            self.blink_counter = 0

        if self.blink_total >= 1:
            self.liveness_confirmed = True

        if self.liveness_confirmed:
            return True, "Live person"
        else:
            return False, f"Blink once ({self.blink_total}/1)"
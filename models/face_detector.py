"""Finds every face in a picture (YuNet). It only says where a face is, never whose face it is."""
import cv2
import numpy as np

from utils.downloads import path_of


class FaceDetector:
    def __init__(self, min_score=0.6, work_side=800):
        self.net = cv2.FaceDetectorYN.create(str(path_of("detector")), "", (320, 320), min_score, 0.3, 50)
        self.work_side = work_side

    def __call__(self, frame):
        """Returns an array of [x, y, width, height, score], biggest face first."""
        h, w = frame.shape[:2]
        k = min(1.0, self.work_side / max(h, w))
        small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
        self.net.setInputSize((small.shape[1], small.shape[0]))
        found = self.net.detect(np.ascontiguousarray(small))[1]
        if found is None:
            return np.empty((0, 5))
        boxes = np.column_stack([found[:, :4] / k, found[:, 14]])
        boxes = boxes[(boxes[:, 2] > 12) & (boxes[:, 3] > 12)]
        return boxes[np.argsort(-boxes[:, 2] * boxes[:, 3])]

    def look(self, frame, mouths, side=640):
        """(uprightness, width of the biggest mouth in pixels of this frame).

        The detector also "finds" upright faces in pictures that stand on their head. So the 478-point face model has to
        agree with it: same eyes, nose and mouth, and the eyes level. 1 is a sure upright face, 0 is none.
        """
        h, w = frame.shape[:2]
        k = min(1.0, side / max(h, w))
        small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else np.ascontiguousarray(frame)
        self.net.setInputSize((small.shape[1], small.shape[0]))
        found = self.net.detect(small)[1]
        total, mouth = 0.0, 0.0
        for f in () if found is None else found[:3]:
            m = mouths.measure(small, f[:4])
            if m is None:
                continue
            eyes = m["keys"][1] - m["keys"][0]
            level = max(0.0, eyes[0] / (np.linalg.norm(eyes) + 1e-6))
            points = np.array([f[4:6], f[6:8], f[8:10], (f[10:12] + f[12:14]) / 2])
            apart = np.linalg.norm(points - m["keys"], axis=1).mean() / f[3]
            total += float(f[14] * level * np.exp(-(apart / 0.08) ** 2))
            mouth = max(mouth, m["width"] / k)
        return total, mouth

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

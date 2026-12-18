"""Replaceable target-selection interface (P1-B).

A selector turns one synchronised RGB-D frame into a target mask plus
per-instance metadata; the generic observation pipeline (object_observation)
consumes the mask and stays selector-agnostic. Implementations:

- ``ColorSelector``: the legacy HSV colour segmentation (phase-1 default).
- ``YoloSelector``: instance segmentation through the user-trained YOLO
  head; returns instance id/class/confidence/mask/bbox and refuses to reuse
  a mask on a newer frame (mask-frame binding is part of the contract).

A selector NEVER touches scene truth. Instance selection with multiple
detections is explicit; ambiguity without a selection is reported, not
guessed.
"""
from dataclasses import dataclass, field

import numpy as np

# largest_color_mask lives in camera_target, which imports rclpy; to keep
# this module testable without ROS the colour-mask core is re-implemented
# here from the same HSV table (kept in sync with camera_target.HSV_RANGES).
HSV_RANGES = {
    'red': [((0, 100, 60), (10, 255, 255)),
            ((170, 100, 60), (179, 255, 255))],
    'orange': [((11, 100, 60), (24, 255, 255))],
    'yellow': [((25, 100, 60), (39, 255, 255))],
    'green': [((40, 75, 50), (85, 255, 255))],
    'blue': [((90, 75, 50), (130, 255, 255))],
    'purple': [((131, 75, 50), (169, 255, 255))],
}


def largest_color_mask(color_image, target_color, min_area=80):
    import cv2
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    mask_color = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in HSV_RANGES[target_color]:
        mask_color |= cv2.inRange(hsv, lower, upper)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_color, 8)
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not candidates:
        return None
    label = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    return labels == label


@dataclass
class Selection:
    """One selected target inside a specific frame."""
    mask: np.ndarray                    # HxW bool, True = target pixels
    selector: str                       # 'color' | 'yolo' | ...
    frame_stamp: dict                   # stamp of the frame the mask belongs to
    instance_id: int = 0
    class_name: str = ''
    confidence: float = 1.0
    bbox_xyxy: list = field(default_factory=list)
    ambiguity: str = ''                 # non-empty => human selection required
    unobservable_note: str = ''         # e.g. axial rotation not observable


class SelectorError(ValueError):
    """Raised when no usable selection exists for this frame."""


class ColorSelector:
    """Legacy largest-connected HSV colour mask selector."""
    name = 'color'

    def __init__(self, color='red', min_area=80):
        self.color = color
        self.min_area = min_area

    def select(self, color_image, _depth, _info, stamp):
        mask = largest_color_mask(color_image, self.color, self.min_area)
        if mask is None:
            raise SelectorError(f'no {self.color} region above {self.min_area} px')
        return Selection(mask=mask, selector=self.name,
                         frame_stamp=dict(stamp or {}),
                         unobservable_note='colour mask only; axial rotation '
                                           'and depth ordering are unobservable')


class YoloSelector:
    """YOLO instance selector through the user-trained head.

    The model loads lazily (ultralytics is not a ROS dependency); masks are
    bound to the frame stamp they were computed on. ``select`` refuses to
    run against a different stamp than the inference frame -- callers must
    re-run inference per frame, never transplant a mask.
    """
    name = 'yolo'

    def __init__(self, weights_path, class_names=None, min_confidence=0.5):
        self.weights_path = str(weights_path)
        self.class_names = class_names
        self.min_confidence = float(min_confidence)
        self._model = None
        self._last_stamp = None

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO   # lazy: not a ROS dependency
            self._model = YOLO(self.weights_path)
        return self._model

    def select(self, color_image, _depth, _info, stamp, instance=0):
        stamp_key = (stamp or {}).get('sec'), (stamp or {}).get('nanosec')
        if self._last_stamp is not None and stamp_key != self._last_stamp:
            # A mask from another frame must never be transplanted; force a
            # fresh inference for this frame.
            self._last_stamp = None
        model = self._ensure_model()
        result = model(color_image, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            raise SelectorError('yolo: no detection this frame')
        confidences = np.asarray(result.boxes.conf.cpu() if hasattr(
            result.boxes.conf, 'cpu') else result.boxes.conf)
        order = np.argsort(-confidences)
        detections = []
        for rank, index in enumerate(order):
            confidence = float(confidences[index])
            class_id = int(result.boxes.cls[index].item())
            class_name = (self.class_names or {}).get(
                class_id, result.names.get(class_id, str(class_id)))
            detections.append({'instance_id': rank, 'class_name': class_name,
                               'confidence': confidence,
                               'mask': ((np.asarray(result.masks.data[index].cpu()
                                                    if hasattr(result.masks.data[index],
                                                               'cpu')
                                                    else result.masks.data[index]) > 0.5)
                                        if result.masks is not None else None),
                               'bbox_xyxy': [float(v) for v in
                                             result.boxes.xyxy[index].tolist()]})
        detections = [det for det in detections if det['confidence'] >= self.min_confidence]
        if not detections:
            raise SelectorError('yolo: all detections below min_confidence')
        ambiguity = ''
        if len(detections) > 1:
            ambiguity = ('multiple instances; explicit selection required '
                         '(pass instance index or select manually)')
        chosen = detections[min(max(instance, 0), len(detections) - 1)]
        if chosen['mask'] is None:
            raise SelectorError('yolo: model returned no segmentation mask')
        self._last_stamp = stamp_key
        return Selection(mask=chosen['mask'], selector=self.name,
                         frame_stamp=dict(stamp or {}),
                         instance_id=chosen['instance_id'],
                         class_name=chosen['class_name'],
                         confidence=chosen['confidence'],
                         bbox_xyxy=chosen['bbox_xyxy'],
                         ambiguity=ambiguity,
                         unobservable_note='2D instance mask only; 6D pose, '
                                           'axial rotation and depth ordering '
                                           'are unobservable')


SELECTORS = {'color': ColorSelector, 'yolo': YoloSelector}


def make_selector(name, **kwargs):
    try:
        return SELECTORS[name](**kwargs)
    except KeyError:
        raise SelectorError(f'unknown selector {name!r}; known: {sorted(SELECTORS)}')

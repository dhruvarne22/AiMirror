"""
Face and outfit analyzer.

Honest about what each metric measures and what its limits are:

  eye_aspect_ratio    : 6-point EAR. Lower = eyes more closed. Tiredness proxy.
  under_eye_ratio     : brightness of under-eye region / brightness of cheek.
                        Lower = darker shadows. Affected by lighting AND fatigue.
  facial_tilt_deg     : head tilt angle in degrees from vertical.
  smile_ratio         : mouth width / height. Wider = bigger smile. Mood proxy.
  facial_symmetry     : how symmetric the face is across the midline [0..1].
  skin_brightness     : L of skin patches [0..100]. Affected by lighting heavily.
  skin_lab_a          : LAB a-channel of skin. Higher = redder.
  skin_lab_b          : LAB b-channel. Higher = more yellow.
  outfit              : dominant colors + brightness + harmony class for the
                        torso region just below the face.

Compare deltas against your own baseline; absolute values are not very meaningful.
"""

import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
_face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
)

# Landmark indices for the 6-point EAR (MediaPipe Face Mesh topology)
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Single-point anchors
NOSE_TIP   = 1
CHIN       = 175
FOREHEAD   = 10
LEFT_EAR   = 234
RIGHT_EAR  = 454

LEFT_CHEEK_ANCHOR  = 50
RIGHT_CHEEK_ANCHOR = 280

# Mouth corners + top/bottom
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291
MOUTH_TOP    = 0
MOUTH_BOTTOM = 17


# ----------------------------------------------------------------------
# Public entry
# ----------------------------------------------------------------------

def analyze(image_bytes):
    """Run analysis on a JPEG/PNG image (bytes). Returns metrics dict or None."""
    img = _decode(image_bytes)
    if img is None:
        return None
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = _face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    landmarks = result.multi_face_landmarks[0].landmark
    pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)

    metrics = {}
    metrics["eye_aspect_ratio"] = _avg_ear(pts)
    metrics["facial_tilt_deg"]  = _facial_tilt(pts)
    metrics["smile_ratio"]      = _smile_ratio(pts)
    metrics["facial_symmetry"]  = _facial_symmetry(pts)

    skin_mask = _make_skin_mask(img.shape[:2], pts)
    metrics["skin_brightness"]  = _skin_brightness(img, skin_mask)
    metrics["skin_lab_a"]       = _skin_lab_channel(img, skin_mask, 1)
    metrics["skin_lab_b"]       = _skin_lab_channel(img, skin_mask, 2)

    metrics["under_eye_ratio"]  = _under_eye_ratio(img, pts)
    metrics["outfit"]           = _analyze_outfit(img, pts)
    metrics["face_bbox"]        = _bbox_dict(pts)
    return metrics


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------

def _decode(image_bytes):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _ear(pts, eye_idx):
    eye = pts[eye_idx]
    A = _dist(eye[1], eye[5])
    B = _dist(eye[2], eye[4])
    C = _dist(eye[0], eye[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0


def _avg_ear(pts):
    return float((_ear(pts, LEFT_EYE) + _ear(pts, RIGHT_EYE)) / 2)


def _facial_tilt(pts):
    """Angle (deg) from vertical of the chin-to-forehead vector."""
    delta = pts[FOREHEAD] - pts[CHIN]
    angle = np.degrees(np.arctan2(delta[0], -delta[1]))  # 0 = upright, +ve = tilted right
    return float(angle)


def _smile_ratio(pts):
    """Mouth width / height. Higher = wider smile."""
    width  = _dist(pts[MOUTH_LEFT], pts[MOUTH_RIGHT])
    height = _dist(pts[MOUTH_TOP], pts[MOUTH_BOTTOM])
    return float(width / height) if height > 0 else 0.0


def _facial_symmetry(pts):
    """Reflect 6 left landmarks across the vertical line through the nose tip,
    measure how close they land to the corresponding right landmarks.
    Returns score in [0, 1]; 1 = perfectly symmetric."""
    mid_x = pts[NOSE_TIP][0]
    pairs = [(33, 263), (133, 362), (61, 291), (50, 280), (101, 330), (205, 425)]
    diffs = []
    for li, ri in pairs:
        left  = pts[li]
        right = pts[ri]
        reflected = np.array([2 * mid_x - left[0], left[1]])
        diffs.append(_dist(reflected, right))
    avg_diff = float(np.mean(diffs))
    face_w = abs(pts[LEFT_EAR][0] - pts[RIGHT_EAR][0])
    if face_w == 0:
        return 1.0
    normalized = avg_diff / face_w
    return float(max(0.0, min(1.0, 1.0 - normalized * 2)))


def _patch(img_shape, center, half_w, half_h):
    """Return (x0,y0,x1,y1) clipped to image."""
    h, w = img_shape
    cx, cy = int(center[0]), int(center[1])
    return max(0, cx - half_w), max(0, cy - half_h), min(w, cx + half_w), min(h, cy + half_h)


def _make_skin_mask(img_shape, pts):
    """Boolean mask covering forehead + cheek patches (avoids eyes/mouth/eyebrows)."""
    h, w = img_shape
    mask = np.zeros((h, w), dtype=np.uint8)

    eye_w = abs(pts[33][0] - pts[133][0])
    patch_h = int(max(8, eye_w * 0.6))
    patch_w = int(max(10, eye_w * 0.8))

    # Forehead — above the eyes by ~1.5 eye widths
    forehead_center = pts[FOREHEAD] + np.array([0, eye_w * 0.4])
    x0, y0, x1, y1 = _patch((h, w), forehead_center, patch_w, patch_h)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 255

    # Cheeks
    for anchor in (LEFT_CHEEK_ANCHOR, RIGHT_CHEEK_ANCHOR):
        x0, y0, x1, y1 = _patch((h, w), pts[anchor], patch_w, patch_h)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255

    return mask


def _skin_brightness(img, mask):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    vals = gray[mask > 0]
    return float(vals.mean() / 255 * 100) if vals.size else 0.0


def _skin_lab_channel(img, mask, channel):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    vals = lab[:, :, channel][mask > 0]
    return float(vals.mean()) if vals.size else 128.0


def _under_eye_ratio(img, pts):
    """
    Brightness of under-eye region as % of cheek brightness.
    100 = same as cheek (no shadow). <100 = darker (shadows).
    Lighting-sensitive — use deltas vs. your baseline, not absolute value.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    def rect_mean(x0, y0, x1, y1):
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return float(gray[y0:y1, x0:x1].mean())

    def under_eye_brightness(eye_idx):
        eye = pts[eye_idx]
        x_min, y_min = eye.min(axis=0)
        x_max, y_max = eye.max(axis=0)
        eye_h = y_max - y_min
        y0 = int(y_max + eye_h * 0.15)
        y1 = int(y_max + eye_h * 1.4)
        return rect_mean(int(x_min), y0, int(x_max), y1)

    under = [under_eye_brightness(LEFT_EYE), under_eye_brightness(RIGHT_EYE)]
    under = [v for v in under if v is not None]
    if not under:
        return 100.0

    eye_w = abs(pts[33][0] - pts[133][0])
    half = int(max(10, eye_w * 0.6))
    cheeks = [
        rect_mean(int(pts[LEFT_CHEEK_ANCHOR][0]) - half, int(pts[LEFT_CHEEK_ANCHOR][1]) - half,
                  int(pts[LEFT_CHEEK_ANCHOR][0]) + half, int(pts[LEFT_CHEEK_ANCHOR][1]) + half),
        rect_mean(int(pts[RIGHT_CHEEK_ANCHOR][0]) - half, int(pts[RIGHT_CHEEK_ANCHOR][1]) - half,
                  int(pts[RIGHT_CHEEK_ANCHOR][0]) + half, int(pts[RIGHT_CHEEK_ANCHOR][1]) + half),
    ]
    cheeks = [v for v in cheeks if v is not None]
    if not cheeks:
        return 100.0
    return float(np.mean(under) / np.mean(cheeks) * 100)


def _bbox_dict(pts):
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    return {"x": float(x_min), "y": float(y_min),
            "w": float(x_max - x_min), "h": float(y_max - y_min)}


# ----------------------------------------------------------------------
# Outfit
# ----------------------------------------------------------------------

def _analyze_outfit(img, pts):
    h, w = img.shape[:2]
    box = _bbox_dict(pts)
    chin_y = pts[CHIN][1]
    y0 = int(chin_y + box["h"] * 0.10)
    y1 = int(min(h, chin_y + box["h"] * 2.2))
    cx = int(box["x"] + box["w"] / 2)
    half = int(box["w"] * 1.3)
    x0 = max(0, cx - half)
    x1 = min(w, cx + half)
    if y1 <= y0 + 10 or x1 <= x0 + 10:
        return None

    torso = img[y0:y1, x0:x1]
    pixels = torso.reshape(-1, 3).astype(np.float32)

    # Subsample for speed
    if pixels.shape[0] > 6000:
        idx = np.random.choice(pixels.shape[0], 6000, replace=False)
        pixels = pixels[idx]

    n = 4
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, n, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS)
    centers = centers.astype(np.int32)

    _, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    total = counts.sum()
    colors = []
    for i in order:
        b, g, r = centers[i].tolist()
        colors.append({
            "hex": f"#{r:02x}{g:02x}{b:02x}",
            "rgb": [r, g, b],
            "proportion": float(counts[i] / total),
        })

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    brightness = float(hsv[:, :, 2].mean() / 255 * 100)
    saturation = float(hsv[:, :, 1].mean() / 255 * 100)
    harmony    = _color_harmony(colors)

    return {
        "dominant_colors": colors,
        "brightness":      brightness,
        "saturation":      saturation,
        "harmony":         harmony,
    }


def _color_harmony(colors):
    if len(colors) < 2:
        return {"label": "monochromatic", "score": 1.0, "hue_diff_deg": 0.0}

    def hue_deg(rgb):
        bgr = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
        h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0, 0]
        return int(h) * 2  # OpenCV hue 0..179 -> degrees 0..358

    hues = [hue_deg(c["rgb"]) for c in colors[:2]]
    diff = abs(hues[0] - hues[1])
    if diff > 180:
        diff = 360 - diff

    if diff < 20:
        label, score = "monochromatic", 0.85
    elif diff < 45:
        label, score = "analogous", 0.90
    elif 100 <= diff <= 140:
        label, score = "triadic", 0.80
    elif 160 <= diff <= 180:
        label, score = "complementary", 0.95
    else:
        label, score = "mixed", 0.55

    return {"label": label, "score": score, "hue_diff_deg": float(diff)}
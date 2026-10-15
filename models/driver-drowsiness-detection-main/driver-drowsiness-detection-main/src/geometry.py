"""Pure landmark-geometry helpers. No I/O, no state — trivially testable."""
from scipy.spatial import distance


def eye_aspect_ratio(eye):
    """EAR from 6 eye landmarks. Falls toward 0 as the eye closes."""
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(shape):
    """MAR from the 68-point mouth landmarks. Rises when the mouth opens (yawn)."""
    A = distance.euclidean(shape[50], shape[58])
    B = distance.euclidean(shape[52], shape[56])
    C = distance.euclidean(shape[48], shape[54])
    return (A + B) / (2.0 * C)


def head_drop_ratio(shape):
    """Vertical nose->chin gap normalised by inter-ocular distance.

    Scale- and distance-invariant; falls when the head tilts down because the
    chin foreshortens toward the nose. Returns None if the face is degenerate.
    """
    nose_y, chin_y = shape[30][1], shape[8][1]
    left_c = shape[36:42].mean(axis=0)
    right_c = shape[42:48].mean(axis=0)
    interocular = distance.euclidean(left_c, right_c)
    if interocular < 1e-3:
        return None
    return (chin_y - nose_y) / interocular


def largest_face(faces):
    """Pick the biggest detected face (most likely the driver)."""
    return max(faces, key=lambda r: r.width() * r.height())

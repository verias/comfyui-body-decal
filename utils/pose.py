import numpy as np

# OpenPose / DWPose COCO-18 keypoint indices
NOSE = 0
NECK = 1
R_SHOULDER = 2
R_ELBOW = 3
R_WRIST = 4
L_SHOULDER = 5
L_ELBOW = 6
L_WRIST = 7
R_HIP = 8
R_KNEE = 9
R_ANKLE = 10
L_HIP = 11
L_KNEE = 12
L_ANKLE = 13
R_EAR = 16
L_EAR = 17

def get_people_from_pose(pose_keypoint):
    """
    DWPose pose_keypoint usually looks like:
    {
      "people": [
        {
          "pose_keypoints_2d": [x,y,score,x,y,score,...]
        }
      ],
      "canvas_width": ...,
      "canvas_height": ...
    }

    Sometimes nodes wrap this in a list. We handle both.
    """
    if isinstance(pose_keypoint, list):
        if len(pose_keypoint) == 0:
            return []
        pose_keypoint = pose_keypoint[0]

    if not isinstance(pose_keypoint, dict):
        return []

    return pose_keypoint.get("people", [])


def keypoints_to_array(person):
    pts = person.get("pose_keypoints_2d", [])
    if not pts:
        return None

    arr = np.array(pts, dtype=np.float32).reshape((-1, 3))
    return arr


def valid_point(kpts, idx, min_conf=0.15):
    if kpts is None or idx >= len(kpts):
        return None
    x, y, c = kpts[idx]
    if c < min_conf or x <= 0 or y <= 0:
        return None
    return np.array([x, y], dtype=np.float32)


def choose_largest_person(people):
    best = None
    best_area = -1

    for person in people:
        kpts = keypoints_to_array(person)
        if kpts is None:
            continue

        valid = kpts[kpts[:, 2] > 0.15]
        if len(valid) < 4:
            continue

        xs = valid[:, 0]
        ys = valid[:, 1]
        area = (xs.max() - xs.min()) * (ys.max() - ys.min())

        if area > best_area:
            best_area = area
            best = kpts

    return best

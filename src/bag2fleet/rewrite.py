"""Change clocks, frame names and poses inside messages of any type."""

import numpy as np
from rosbags.interfaces import Nodetype

from .geometry import IDENTITY, compose, inverse, quat_to_matrix

TIME = "builtin_interfaces/msg/Time"
CLOUD = "sensor_msgs/msg/PointCloud2"
FLOAT64 = 8
UNITS = (1.0, 1e-3, 1e-6, 1e-9)


def get_time(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def set_time(stamp, ns):
    stamp.sec, stamp.nanosec = divmod(int(ns), 1_000_000_000)


def get_pose(msg):
    """Pose or Transform -> (p, q)."""
    p = msg.position if hasattr(msg, "position") else msg.translation
    q = msg.orientation if hasattr(msg, "orientation") else msg.rotation
    q = np.array([q.x, q.y, q.z, q.w], float)
    norm = np.linalg.norm(q)
    return np.array([p.x, p.y, p.z], float), q / norm if norm > 0 else IDENTITY[1].copy()


def set_pose(msg, pose):
    p = msg.position if hasattr(msg, "position") else msg.translation
    q = msg.orientation if hasattr(msg, "orientation") else msg.rotation
    p.x, p.y, p.z = map(float, pose[0])
    q.x, q.y, q.z, q.w = map(float, pose[1])


class Walker:
    """Finds the time stamps and frame names in any message type.

    The message definition says where they are, so custom types work as well.
    """

    def __init__(self, typestore):
        self.typestore = typestore
        self.plans = {}

    def plan(self, msgtype):
        if msgtype not in self.plans:
            steps = []
            for name, (kind, arg) in self.typestore.fielddefs[msgtype][1]:
                if kind == Nodetype.BASE:
                    if arg[0] == "string" and name.endswith("frame_id"):
                        steps.append((name, "frame", None))
                elif kind == Nodetype.NAME:
                    steps += self._nested(name, arg, "one")
                elif arg[0][0] == Nodetype.NAME:
                    steps += self._nested(name, arg[0][1], "many")
            self.plans[msgtype] = steps
        return self.plans[msgtype]

    def _nested(self, name, msgtype, count):
        if msgtype == TIME:
            return [(name, "time" if count == "one" else "times", None)]
        steps = self.plan(msgtype)
        return [(name, count, steps)] if steps else []

    def apply(self, msg, msgtype, shift=0, rename=None):
        self._apply(msg, self.plan(msgtype), shift, rename)

    def _apply(self, msg, steps, shift, rename):
        for name, kind, inner in steps:
            value = getattr(msg, name)
            if kind == "frame":
                if rename and value:
                    setattr(msg, name, rename(value))
            elif kind == "time":
                self._shift(value, shift)
            elif kind == "times":
                for item in value:
                    self._shift(item, shift)
            elif kind == "one":
                self._apply(value, inner, shift, rename)
            else:
                for item in value:
                    self._apply(item, inner, shift, rename)

    @staticmethod
    def _shift(stamp, shift):
        if stamp.sec or stamp.nanosec:  # an all-zero stamp means "not set"
            set_time(stamp, get_time(stamp) + shift)

    def first_frame(self, msg, msgtype):
        """The frame a message is expressed in, or '' if it has none."""
        return self._first(msg, self.plan(msgtype))

    def _first(self, msg, steps):
        for name, kind, inner in steps:
            value = getattr(msg, name)
            if kind == "frame":
                found = value
            elif kind == "one":
                found = self._first(value, inner)
            elif kind == "many" and len(value):
                found = self._first(value[0], inner)
            else:
                continue
            if found:
                return found
        return ""


# --- clocks inside point clouds -------------------------------------------------

def _column(msg, field):
    kind = np.dtype(">f8" if msg.is_bigendian else "<f8")
    layout = np.dtype({"names": ["v"], "formats": [kind], "offsets": [field.offset],
                       "itemsize": msg.point_step})
    if not msg.data.flags.writeable:
        msg.data = msg.data.copy()
    rows = msg.height if msg.row_step != msg.point_step * msg.width else 1
    count = msg.width if rows > 1 else msg.width * msg.height
    for r in range(rows):
        yield np.ndarray((count,), layout, msg.data.data, r * msg.row_step)["v"]


def find_point_clock(msg):
    """(field name, seconds per unit) if points carry absolute times, else None.

    Some drivers stamp each point with the full date and time. Others store the time
    since the scan began, which must be left alone. The values tell them apart.
    """
    stamp = get_time(msg.header.stamp) * 1e-9
    if msg.width * msg.height == 0 or stamp < 2:
        return None
    for field in msg.fields:
        if field.datatype != FLOAT64 or field.name in ("x", "y", "z"):
            continue
        values = np.concatenate(list(_column(msg, field)))
        values = values[np.isfinite(values) & (values > 0)]
        if len(values):
            middle = float(np.median(values))
            for unit in UNITS:
                if abs(middle * unit - stamp) < 1.0 and middle * unit > 1.0:
                    return field.name, unit
    return None


def shift_point_clock(msg, clock, shift):
    name, unit = clock
    field = next((f for f in msg.fields if f.name == name), None)
    if field is None or msg.width * msg.height == 0:
        return
    for column in _column(msg, field):
        good = np.isfinite(column) & (column > 0)
        column[good] += shift * 1e-9 / unit


# --- poses ----------------------------------------------------------------------

def turn_covariance(cov, q):
    """Re-express a 6x6 pose covariance after its frame was turned by q."""
    turn = np.zeros((6, 6))
    turn[:3, :3] = turn[3:, 3:] = quat_to_matrix(q)
    return (turn @ np.asarray(cov, float).reshape(6, 6) @ turn.T).reshape(36)


def rezero(msg, msgtype, start):
    """Express a pose message relative to this robot's own starting pose."""
    back = inverse(start)
    if msgtype == "geometry_msgs/msg/PoseStamped":
        set_pose(msg.pose, compose(back, get_pose(msg.pose)))
    else:  # Odometry and PoseWithCovarianceStamped
        set_pose(msg.pose.pose, compose(back, get_pose(msg.pose.pose)))
        msg.pose.covariance = turn_covariance(msg.pose.covariance, back[1])


def rezero_transform(transform, start_parent, start_child=None):
    pose = compose(inverse(start_parent), get_pose(transform))
    if start_child is not None:
        pose = compose(pose, start_child)
    set_pose(transform, pose)
"""Read what the planner needs from a bag: positions, frames and fixed transforms."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.highlevel.anyreader import AnyReaderError
from rosbags.interfaces import QosDurability
from rosbags.rosbag2 import ReaderError
from rosbags.typesys import Stores, get_typestore

from . import Bag2FleetError
from .plan import Route
from .rewrite import CLOUD, Walker, find_point_clock, get_pose, get_time

ODOMETRY = "nav_msgs/msg/Odometry"
POSE = "geometry_msgs/msg/PoseStamped"
POSE_COV = "geometry_msgs/msg/PoseWithCovarianceStamped"
TF = "tf2_msgs/msg/TFMessage"
POSE_TYPES = (ODOMETRY, POSE, POSE_COV)
USUAL_ODOM_FRAMES = ("odom", "odom_combined", "camera_init", "world", "map")


def clean(frame):
    return frame.lstrip("/")


def is_static(topic):
    return topic.rsplit("/", 1)[-1] == "tf_static"


def is_latched(connection):
    return any(q.durability == QosDurability.TRANSIENT_LOCAL
               for q in connection.ext.offered_qos_profiles)


def open_bag(path, distro="humble"):
    path = Path(path)
    if not path.exists():
        raise Bag2FleetError(f"There is no bag at {path}.")
    if path.suffix == ".bag":
        raise Bag2FleetError(
            f"{path.name} is a ROS 1 bag. Convert it first:\n"
            f"  rosbags-convert --src {path.name} --dst {path.stem}")
    try:
        store = get_typestore(Stores(f"ros2_{distro}"))
    except ValueError:
        raise Bag2FleetError(f"Unknown ROS 2 distribution: {distro}.") from None
    if path.is_dir() and not (path / "metadata.yaml").exists():
        raise Bag2FleetError(
            f"{path} is not a complete ROS 2 bag, as it has no metadata.yaml. If the "
            f"recording was cut off, try:\n  ros2 bag reindex {path}")
    try:
        return AnyReader([path], default_typestore=store)
    except (AnyReaderError, ReaderError, OSError) as error:
        raise Bag2FleetError(f"Cannot read {path}: {error}") from None


@dataclass
class Scan:
    start: int
    end: int
    tracks: dict = field(default_factory=dict)       # (source, frame, child) -> [(t, stamp, p, q)]
    moving: Counter = field(default_factory=Counter)  # (parent, child) -> messages on /tf
    fixed: dict = field(default_factory=lambda: defaultdict(list))  # child -> [(t, transform)]
    point_clocks: dict = field(default_factory=dict)  # topic -> (field, unit)
    unreadable: dict = field(default_factory=dict)    # topic -> why
    clock_offset: int = 0                             # bag clock minus message clock (ns)
    odom_frames: set = field(default_factory=set)
    world_frames: set = field(default_factory=set)

    def start_pose(self, frame, t0, t1):
        """Where the robot was in `frame` at the start of a piece, or None."""
        options = [k for k in self.tracks if k[1] == frame]
        options.sort(key=lambda k: (k[0].startswith("tf:"), -len(self.tracks[k])))
        for key in options:
            for t, _, p, q in self.tracks[key]:
                if t0 <= t < t1:
                    return p, q
        return None


def scan(reader, odom_frame=None):
    out = Scan(reader.start_time, reader.end_time)
    walker = Walker(reader.typestore)
    wanted, offsets = [], []
    for conn in reader.connections:
        if conn.msgtype not in reader.typestore.fielddefs:
            out.unreadable[conn.topic] = f"the bag does not say what {conn.msgtype} looks like"
            continue
        if conn.msgtype in (*POSE_TYPES, TF):
            wanted.append(conn)
        sample = _sample(reader, conn)
        if sample:
            t, msg = sample
            header = getattr(msg, "header", None)
            if header is not None and get_time(header.stamp):
                offsets.append(t - get_time(header.stamp))
            if conn.msgtype == CLOUD and (clock := find_point_clock(msg)):
                out.point_clocks[conn.topic] = clock
    out.clock_offset = int(np.median(offsets)) if offsets else 0

    tracks = defaultdict(list)
    for conn, t, raw in reader.messages(connections=wanted) if wanted else ():
        msg = reader.deserialize(raw, conn.msgtype)
        if conn.msgtype == TF:
            for item in msg.transforms:
                parent, child = clean(item.header.frame_id), clean(item.child_frame_id)
                if is_static(conn.topic):
                    out.fixed[child].append((t, item))
                else:
                    out.moving[parent, child] += 1
                    tracks[f"tf:{conn.topic}", parent, child].append(
                        (t, get_time(item.header.stamp), *get_pose(item.transform)))
        else:
            pose = msg.pose if conn.msgtype == POSE else msg.pose.pose
            child = clean(msg.child_frame_id) if conn.msgtype == ODOMETRY else ""
            tracks[conn.topic, clean(msg.header.frame_id), child].append(
                (t, get_time(msg.header.stamp), *get_pose(pose)))
    out.tracks = dict(tracks)
    _sort_frames(out, {c.topic: c.msgtype for c in reader.connections}, odom_frame)
    return out


def _sample(reader, conn):
    """One message from the middle of the bag, or failing that the first one."""
    for start in ((reader.start_time + reader.end_time) // 2, None):
        for _, t, raw in reader.messages(connections=[conn], start=start):
            return t, reader.deserialize(raw, conn.msgtype)
    return None


def _sort_frames(out, types, odom_frame):
    """Decide which frames each robot restarts (odom) and which to leave out (map)."""
    odom = {frame for topic, frame, _ in out.tracks if types.get(topic) == ODOMETRY}
    parents = {parent for parent, _ in out.moving}
    if odom_frame:
        odom.add(clean(odom_frame))
    elif not odom:
        # Without odometry messages, use the usual names, else the top of the moving tree.
        named = [f for f in USUAL_ODOM_FRAMES if f in parents]
        odom = {named[0]} if named else parents - {child for _, child in out.moving}
    above = defaultdict(set)
    for parent, child in out.moving:
        above[child].add(parent)
    for child, items in out.fixed.items():
        above[child].update(clean(item.header.frame_id) for _, item in items)
    world, todo = set(), list(odom)
    while todo:
        for parent in above[todo.pop()] - world:
            world.add(parent)
            todo.append(parent)
    # A frame that a moving transform places above odometry is another system's answer.
    # A frame merely bolted to an odometry frame is just a second name for it.
    moved_by = {parent for parent, child in out.moving if child in odom | world}
    out.odom_frames = {f for f in odom if f not in moved_by or f == clean(odom_frame or "")}
    out.world_frames = world - out.odom_frames


def pick_route(out, types, topic=None):
    """Choose the positions used for planning."""
    if topic:
        options = [k for k in out.tracks if k[0] in (topic, "/" + topic, f"tf:{topic}")]
        if not options:
            have = sorted({k[0] for k in out.tracks if not k[0].startswith("tf:")})
            raise Bag2FleetError(
                f"{topic} has no positions. Topics that do: {', '.join(have) or 'none'}.")
    else:
        options = [k for k in out.tracks if k[1] in out.odom_frames | out.world_frames]
    if not options:
        raise Bag2FleetError(
            "I cannot tell where the robot was: the bag has no odometry, pose or moving "
            "transform.\nRun your SLAM on the bag first and pass its result: --route route.tum")

    def rank(key):
        is_tf = key[0].startswith("tf:")
        return (key[1] in out.odom_frames, not is_tf and types.get(key[0]) == ODOMETRY,
                len(out.tracks[key]))

    key = max(options, key=rank)
    rows = sorted(out.tracks[key], key=lambda r: r[0])
    source = f"{key[1]} -> {key[2]} on {key[0][3:]}" if key[0].startswith("tf:") else key[0]
    return Route(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
                 np.array([r[2] for r in rows]), np.array([r[3] for r in rows]), source, key[1])


def load_tum(path, out):
    """A route from a file: time x y z qx qy qz qw on each line, time in seconds."""
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as error:
        raise Bag2FleetError(f"Cannot read {path}: {error.strerror}.") from None
    for number, line in enumerate(lines, 1):
        parts = line.split("#")[0].replace(",", " ").split()
        if not parts:
            continue
        try:
            seconds, _, part = parts[0].partition(".")
            if "e" in parts[0].lower():
                stamp = round(float(parts[0]) * 1e9)
            else:  # keep every digit; a float cannot hold today's date in nanoseconds
                stamp = int(seconds) * 1_000_000_000 + int((part + "0" * 9)[:9])
            values = [float(v) for v in parts[1:8]]
            if len(values) != 7:
                raise ValueError
        except ValueError:
            raise Bag2FleetError(
                f"{path}, line {number}: expected 'time x y z qx qy qz qw'.") from None
        rows.append((stamp, values))
    rows.sort(key=lambda r: r[0])
    stamp = np.array([r[0] for r in rows], dtype=np.int64)
    values = np.array([r[1] for r in rows], float).reshape(-1, 7)
    t = stamp + out.clock_offset
    inside = (t >= out.start) & (t < out.end)
    if np.count_nonzero(inside) < 2:
        raise Bag2FleetError(f"The times in {path} do not match the times in the bag.")
    return Route(t[inside], stamp[inside], values[inside, :3], values[inside, 3:],
                 str(path), "file")
"""Make a small bag to try bag2fleet with:  python -m bag2fleet.demo demo/office

A simulated robot with a 2D laser drives through a building. Its wheel odometry drifts,
and the true positions are on /ground_truth.
"""

import sys
from pathlib import Path

import numpy as np
from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness, QosReliability,
                                QosTime)
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

START = 1_760_000_000  # seconds; an ordinary date, so clocks look like real ones
MOUNT = (0.20, 0.0, 0.30)  # laser position on the robot
BEAMS, RANGE = 360, 20.0

# The building: an outer wall and four solid blocks, leaving 4 m wide corridors.
BLOCKS = [(0, 0, 40, 24), (4, 4, 18, 10), (22, 4, 36, 10), (4, 14, 16, 20), (22, 14, 36, 20),
          (17, 15, 18, 16), (9, 11.6, 9.8, 12.4), (30, 1.6, 31, 2.2)]
STOPS = [(2, 2), (20, 2), (20, 12), (2, 12), (2, 22), (20, 22), (20, 12), (38, 12), (38, 22),
         (20, 22), (20, 2), (38, 2), (38, 12), (20, 12), (2, 12), (2, 2)]


def walls():
    lines = []
    for x0, y0, x1, y1 in BLOCKS:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        lines += [(*a, *b) for a, b in zip(corners, corners[1:] + corners[:1])]
    return np.array(lines, float)


def drive(dt=0.05, speed=1.0):
    """Follow the stops. Returns t, x, y, heading, speed, turn rate."""
    x, y = STOPS[0]
    heading, t, rows = 0.0, 0.0, []
    for goal in STOPS[1:]:
        while np.hypot(goal[0] - x, goal[1] - y) > 0.5:
            error = np.arctan2(goal[1] - y, goal[0] - x) - heading
            error = (error + np.pi) % (2 * np.pi) - np.pi
            turn = np.clip(2.0 * error, -1.2, 1.2)
            v = speed * max(0.0, np.cos(error)) ** 2
            rows.append((t, x, y, heading, v, turn))
            heading += turn * dt
            x += v * np.cos(heading) * dt
            y += v * np.sin(heading) * dt
            t += dt
    return np.array(rows)


def cast(x, y, heading, lines, beams=BEAMS):
    """Laser ranges from a pose to the nearest wall."""
    angle = heading + np.linspace(-np.pi, np.pi, beams, endpoint=False)
    dx, dy = np.cos(angle)[:, None], np.sin(angle)[:, None]
    ax, ay = lines[:, 0] - x, lines[:, 1] - y
    ex, ey = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
    cross = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (ax * ey - ay * ex) / cross
        along = (ax * dy - ay * dx) / cross
    far = np.where((np.abs(cross) > 1e-12) & (far > 0) & (along >= 0) & (along <= 1), far, np.inf)
    return far.min(axis=1)


def make(path, storage="mcap", seed=1, scan_every=2):
    """Write the bag and return the true route (t, x, y, heading, speed, turn rate)."""
    rng = np.random.default_rng(seed)
    store = get_typestore(Stores.ROS2_HUMBLE)
    T = store.types
    lines, rows = walls(), drive()

    def stamp(t):
        ns = START * 1_000_000_000 + round(t * 1e9)
        return ns, T["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9)

    def header(t, frame):
        return T["std_msgs/msg/Header"](stamp=stamp(t)[1], frame_id=frame)

    def vector(x=0.0, y=0.0, z=0.0):
        return T["geometry_msgs/msg/Vector3"](x=float(x), y=float(y), z=float(z))

    def turned(yaw):
        return T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=float(np.sin(yaw / 2)),
                                                 w=float(np.cos(yaw / 2)))

    def transform(t, parent, child, x, y, z, yaw):
        return T["geometry_msgs/msg/TransformStamped"](
            header=header(t, parent), child_frame_id=child,
            transform=T["geometry_msgs/msg/Transform"](translation=vector(x, y, z),
                                                       rotation=turned(yaw)))

    def odometry(t, frame, x, y, yaw, v, w, cov):
        return T["nav_msgs/msg/Odometry"](
            header=header(t, frame), child_frame_id="base_link",
            pose=T["geometry_msgs/msg/PoseWithCovariance"](
                pose=T["geometry_msgs/msg/Pose"](
                    position=T["geometry_msgs/msg/Point"](x=float(x), y=float(y), z=0.0),
                    orientation=turned(yaw)), covariance=cov),
            twist=T["geometry_msgs/msg/TwistWithCovariance"](
                twist=T["geometry_msgs/msg/Twist"](linear=vector(v), angular=vector(z=w)),
                covariance=np.zeros(36)))

    def points(t, ranges):
        """The same scan as a cloud whose points carry absolute times, like some lidars."""
        kind = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("timestamp", "<f8")])
        data = np.zeros(len(ranges), kind)
        angle = np.linspace(-np.pi, np.pi, len(ranges), endpoint=False)
        data["x"], data["y"] = ranges * np.cos(angle), ranges * np.sin(angle)
        data["timestamp"] = START + t + np.linspace(0, 0.1, len(ranges), endpoint=False)
        field = T["sensor_msgs/msg/PointField"]
        fields = [field(name=n, offset=kind.fields[n][1], datatype=8 if n == "timestamp" else 7,
                        count=1) for n in kind.names]
        return T["sensor_msgs/msg/PointCloud2"](
            header=header(t, "laser"), height=1, width=len(data), fields=fields,
            is_bigendian=False, point_step=kind.itemsize, row_step=kind.itemsize * len(data),
            data=np.frombuffer(data.tobytes(), np.uint8).copy(), is_dense=True)

    def occupancy(t):
        return T["nav_msgs/msg/OccupancyGrid"](
            header=header(t, "map"),
            info=T["nav_msgs/msg/MapMetaData"](
                map_load_time=stamp(t)[1], resolution=1.0, width=40, height=24,
                origin=T["geometry_msgs/msg/Pose"](
                    position=T["geometry_msgs/msg/Point"](x=0.0, y=0.0, z=0.0),
                    orientation=turned(0))),
            data=np.zeros(960, np.int8))

    once = [Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL,
                QosTime(0, 0), QosTime(0, 0), QosLiveliness.AUTOMATIC, QosTime(0, 0), False)]
    plugin = {"mcap": StoragePlugin.MCAP, "sqlite3": StoragePlugin.SQLITE3}[storage]
    with Writer(Path(path), version=8, storage_plugin=plugin) as writer:
        topics = {}

        def send(t, topic, msgtype, msg, qos=()):
            if topic not in topics:
                topics[topic] = writer.add_connection(topic, msgtype, typestore=store,
                                                      offered_qos_profiles=qos)
            writer.write(topics[topic], stamp(t)[0], store.serialize_cdr(msg, msgtype))

        TF = "tf2_msgs/msg/TFMessage"
        send(0, "/tf_static", TF,
             T[TF](transforms=[transform(0, "base_link", "laser", *MOUNT, 0)]), once)
        send(0, "/robot_description", "std_msgs/msg/String",
             T["std_msgs/msg/String"](data="<robot name='demo'/>"), once)
        send(0, "/map", "nav_msgs/msg/OccupancyGrid", occupancy(0), once)

        ox, oy, oyaw = 0.0, 0.0, 0.0  # odometry starts at zero and slowly goes wrong
        cov = np.diag([0.04, 0.01, 0.0, 0.0, 0.0, 0.02]).reshape(36)
        for i, (t, x, y, yaw, v, w) in enumerate(rows):
            if i:
                dt = t - rows[i - 1, 0]
                v_old, w_old = rows[i - 1, 4], rows[i - 1, 5]
                oyaw += (w_old * 1.004 + rng.normal(0, 0.01) + 0.0002) * dt
                ox += v_old * 1.005 * np.cos(oyaw) * dt
                oy += v_old * 1.005 * np.sin(oyaw) * dt
            send(t, "/odom", "nav_msgs/msg/Odometry",
                 odometry(t, "odom", ox, oy, oyaw, v, w, cov))
            send(t, "/ground_truth", "nav_msgs/msg/Odometry",
                 odometry(t, "map", x, y, yaw, v, w, np.zeros(36)))
            edges = [transform(t, "odom", "base_link", ox, oy, 0, oyaw)]
            if i % 10 == 0:  # an earlier SLAM run's answer, which must not leak through
                turn = yaw - oyaw
                edges.append(transform(
                    t, "map", "odom", x - (np.cos(turn) * ox - np.sin(turn) * oy),
                    y - (np.sin(turn) * ox + np.cos(turn) * oy), 0, turn))
                send(t, "/clock", "rosgraph_msgs/msg/Clock",
                     T["rosgraph_msgs/msg/Clock"](clock=stamp(t)[1]))
            send(t, "/tf", TF, T[TF](transforms=edges))
            if i % scan_every == 0:
                lx, ly = x + MOUNT[0] * np.cos(yaw), y + MOUNT[0] * np.sin(yaw)
                ranges = cast(lx, ly, yaw, lines) + rng.normal(0, 0.01, BEAMS)
                step = 2 * np.pi / BEAMS
                send(t, "/scan", "sensor_msgs/msg/LaserScan", T["sensor_msgs/msg/LaserScan"](
                    header=header(t, "laser"), angle_min=float(-np.pi),
                    angle_max=float(np.pi - step), angle_increment=float(step),
                    time_increment=0.0, scan_time=0.1, range_min=0.05, range_max=RANGE,
                    ranges=np.where(ranges < RANGE, ranges, np.inf).astype(np.float32),
                    intensities=np.zeros(0, np.float32)))
                if i % (5 * scan_every) == 0:
                    send(t, "/points", "sensor_msgs/msg/PointCloud2", points(t, ranges))
    return rows


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "demo/office")
    if target.exists():
        sys.exit(f"{target} already exists.")
    target.parent.mkdir(parents=True, exist_ok=True)
    route = make(target)
    print(f"Wrote {target}: {route[-1, 0]:.0f} s of driving.\n"
          f"Now try:  bag2fleet {target.as_posix()} -n 3")
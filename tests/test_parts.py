"""Checks on the planner, the frame sorting and the less common message types."""

from collections import Counter, defaultdict

import numpy as np
import pytest
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

from bag2fleet import Bag2FleetError
from bag2fleet.plan import Route, make_plan
from bag2fleet.rewrite import Walker, find_point_clock, rezero_transform, shift_point_clock
from bag2fleet.scan import ODOMETRY, Scan, _sort_frames
from bag2fleet.geometry import compose, inverse, quat_mul, quat_to_matrix


def route(points, speed=1.0):
    """A level route through corner points, one pose every 0.1 s."""
    points = np.array(points, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    t = np.arange(0, s[-1] / speed, 0.1)
    p = np.zeros((len(t), 3))
    for k in range(2):
        p[:, k] = np.interp(t * speed, s, points[:, k])
    q = np.tile([0.0, 0, 0, 1], (len(t), 1))
    ns = (t * 1e9).astype(np.int64) + 10**18
    return Route(ns, ns, p, q, "test", "odom")


def test_a_straight_road_has_no_meetings():
    """The end of one piece touching the start of the next is not a meeting."""
    plan = make_plan(route([(0, 0), (200, 0)]), 3)
    assert not plan.meetings and not plan.connected
    assert plan.groups == [[0], [1], [2]]


def test_two_laps_give_two_robots_a_lap_each():
    square = [(0, 0), (40, 0), (40, 40), (0, 40)]
    plan = make_plan(route([*square, *square, (0, 0)]), 2)
    assert plan.connected
    assert plan.shared_m[0, 1] > 100


def test_cuts_are_moved_to_keep_the_team_linked():
    """A long way in, then laps: with equal thirds, robot 1 would never meet anyone."""
    lap = [(160, 0), (185, 0), (185, 20), (160, 20)]
    r = route([(0, 0), *lap, *lap, *lap, (160, 0)])
    third = r.t[-1] / 3e9 - 1e9 / 3
    equal = make_plan(r, 3, cuts=[third, 2 * third])
    assert equal.groups == [[0], [1, 2]]
    assert make_plan(r, 3).connected

def test_standing_still_is_not_travelling():
    r = route([(0, 0), (2, 0)], speed=0.1)
    with pytest.raises(Bag2FleetError, match="too short"):
        make_plan(r, 2)


@pytest.mark.parametrize("n", [2, 5, 8, 10])
def test_segments_cover_the_bag_once(n):
    square = [(0, 0), (40, 0), (40, 40), (0, 40)]
    plan = make_plan(route(square * 5), n)
    assert len(plan.segments) == n
    assert all(a[1] == b[0] for a, b in zip(plan.segments, plan.segments[1:]))


def frames(moving, fixed=(), odometry=(), choose=None):
    scan = Scan(0, 1)
    scan.moving = Counter(dict.fromkeys(moving, 1))
    store = get_typestore(Stores.ROS2_HUMBLE)
    T = store.types
    scan.fixed = defaultdict(list)
    for parent, child in fixed:
        header = T["std_msgs/msg/Header"](
            stamp=T["builtin_interfaces/msg/Time"](sec=0, nanosec=0), frame_id=parent)
        scan.fixed[child].append((0, T["geometry_msgs/msg/TransformStamped"](
            header=header, child_frame_id=child, transform=None)))
    scan.tracks = {(f"/o{i}", f, "base"): [] for i, f in enumerate(odometry)}
    _sort_frames(scan, {f"/o{i}": ODOMETRY for i in range(len(odometry))}, choose)
    return scan.odom_frames, scan.world_frames


def test_which_frames_restart_and_which_are_left_out():
    tree = [("map", "odom"), ("odom", "base")]
    assert frames(tree) == ({"odom"}, {"map"})
    assert frames(tree, odometry=["odom"]) == ({"odom"}, {"map"})
    # True positions published as odometry in the map frame must not restart the map.
    assert frames(tree, odometry=["odom", "map"]) == ({"odom"}, {"map"})
    # KITTI-style: only a world frame, straight to the sensor.
    assert frames([("world", "imu_link")]) == ({"world"}, set())
    # A fixed map -> odom is still a map.
    assert frames([("odom", "base")], fixed=[("map", "odom")]) == ({"odom"}, {"map"})
    # Two odometries bolted together both restart.
    assert frames([("odom", "base"), ("camera_init", "body")], fixed=[("odom", "camera_init")],
                  odometry=["odom", "camera_init"]) == ({"odom", "camera_init"}, set())
    assert frames([("start", "base")]) == ({"start"}, set())


def test_fixed_link_between_two_restarted_frames_stays_true():
    """base seen through either odometry frame must be the same place."""
    T = get_typestore(Stores.ROS2_HUMBLE).types
    rng = np.random.default_rng(0)

    def pose():
        q = rng.normal(size=4)
        return rng.normal(size=3), q / np.linalg.norm(q)

    link, start_a = pose(), pose()
    start_b = compose(inverse(link), start_a)
    msg = T["geometry_msgs/msg/Transform"](
        translation=T["geometry_msgs/msg/Vector3"](*link[0]),
        rotation=T["geometry_msgs/msg/Quaternion"](*link[1]))
    rezero_transform(msg, start_a, start_b)
    got = msg.translation, msg.rotation
    assert np.allclose([got[0].x, got[0].y, got[0].z], 0, atol=1e-12)
    assert abs(got[1].w) == pytest.approx(1)


def test_quaternions_match_matrices():
    rng = np.random.default_rng(1)
    a, b = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 4)))
    assert np.allclose(quat_to_matrix(quat_mul(a, b)), quat_to_matrix(a) @ quat_to_matrix(b))


def test_custom_messages_are_understood():
    """Times and frames are found in types this tool has never heard of."""
    store = get_typestore(Stores.ROS2_HUMBLE)
    store.register(get_types_from_msg(
        "std_msgs/Header header\nstring sensor_frame_id\nstring note\nmy_msgs/Part[] parts",
        "my_msgs/msg/Thing"))
    store.register(get_types_from_msg("builtin_interfaces/Time seen\nfloat32 size",
                                      "my_msgs/msg/Part"))
    T = store.types
    time = T["builtin_interfaces/msg/Time"]
    msg = T["my_msgs/msg/Thing"](
        header=T["std_msgs/msg/Header"](stamp=time(sec=5, nanosec=900_000_000), frame_id="cam"),
        sensor_frame_id="/lens", note="cam",
        parts=[T["my_msgs/msg/Part"](seen=time(sec=7, nanosec=0), size=1.0),
               T["my_msgs/msg/Part"](seen=time(sec=0, nanosec=0), size=1.0)])
    Walker(store).apply(msg, "my_msgs/msg/Thing", 200_000_000, lambda f: "r1/" + f.lstrip("/"))
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (6, 100_000_000)
    assert (msg.header.frame_id, msg.sensor_frame_id, msg.note) == ("r1/cam", "r1/lens", "cam")
    assert msg.parts[0].seen.nanosec == 200_000_000
    assert msg.parts[1].seen.sec == msg.parts[1].seen.nanosec == 0  # "not set" stays not set
    assert Walker(store).plan("std_msgs/msg/String") == []


@pytest.mark.parametrize("unit, absolute", [(1.0, True), (1e-9, True), (1e-6, True), (1.0, False)])
@pytest.mark.parametrize("rows", [1, 4])
def test_point_clocks(unit, absolute, rows):
    """Absolute times move; times counted from the start of the scan do not."""
    T = get_typestore(Stores.ROS2_HUMBLE).types
    base = 1_760_000_000
    width, step, pad = 8, 16, 5
    data = np.zeros((rows, width * step + (pad if rows > 1 else 0)), np.uint8)
    values = ((base if absolute else 0) + np.linspace(0.01, 0.1, width)) / unit
    for r in range(rows):
        data[r, :width * step].reshape(width, step)[:, 4:12] = values.view(np.uint8).reshape(-1, 8)
    flat = data.reshape(-1)
    flat.flags.writeable = False
    msg = T["sensor_msgs/msg/PointCloud2"](
        header=T["std_msgs/msg/Header"](
            stamp=T["builtin_interfaces/msg/Time"](sec=base, nanosec=0), frame_id="l"),
        height=rows, width=width, is_bigendian=False, point_step=step, row_step=data.shape[1],
        fields=[T["sensor_msgs/msg/PointField"](name="timestamp", offset=4, datatype=8, count=1)],
        data=flat, is_dense=True)
    clock = find_point_clock(msg)
    assert clock == (("timestamp", unit) if absolute else None)
    if absolute:
        shift_point_clock(msg, clock, 60 * 10**9)
        new = msg.data.reshape(rows, -1)[:, :width * step].reshape(-1, step)[:, 4:12]
        new = np.ascontiguousarray(new).view("<f8")[:, 0]
        assert np.allclose(new * unit - np.tile(values, rows) * unit, 60, atol=1e-5)
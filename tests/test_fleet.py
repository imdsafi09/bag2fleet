"""Checks on finished bags, made with the command a user would type."""

import csv
import json

import numpy as np
import pytest
from rosbags.interfaces import QosDurability

from bag2fleet import demo
from bag2fleet.cli import main
from bag2fleet.geometry import compose, inverse, quat_to_matrix, yaw_of
from bag2fleet.rewrite import get_pose, get_time

from conftest import Bag

ROBOTS = ("robot1", "robot2", "robot3")


def answers(out, robot):
    rows = [line.split() for line in (out / "answers" / f"{robot}.tum").read_text().splitlines()]
    return {int(r[0].replace(".", "")): (np.array(r[1:4], float), np.array(r[4:8], float))
            for r in rows}


def static(bag, topic="/tf_static"):
    return {i.child_frame_id: i for _, m in bag[topic] for i in m.transforms}


def wall_distance(points):
    lines = demo.walls()
    a, d = lines[:, :2], lines[:, 2:] - lines[:, :2]
    rel = points[:, None] - a[None]
    along = np.clip((rel * d).sum(2) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(rel - along[..., None] * d, axis=2).min(1)


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_robots_scans_land_on_the_real_walls(fleet, robot):
    """The whole chain at once: clocks, answers, sensor mount and scans must all agree."""
    out, bag = fleet
    where, mount = answers(out, robot), static(bag)[f"{robot}/laser"]
    assert mount.header.frame_id == f"{robot}/base_link"
    used = 0
    for _, msg in bag[f"/{robot}/scan"]:
        pose = compose(where[get_time(msg.header.stamp)], get_pose(mount.transform))
        angle = msg.angle_min + msg.angle_increment * np.arange(len(msg.ranges))
        good = np.isfinite(msg.ranges)
        local = np.stack([msg.ranges * np.cos(angle), msg.ranges * np.sin(angle)], 1)[good]
        world = local @ quat_to_matrix(pose[1])[:2, :2].T + pose[0][:2]
        assert np.percentile(wall_distance(world), 95) < 0.05
        used += 1
    assert used > 100


def test_robots_start_together_and_nothing_is_out_of_order(fleet):
    out, bag = fleet
    start = json.loads((out / "fleet.json").read_text())["start_ns"]
    assert bag.order == sorted(bag.order)
    assert bag.order[0] == start
    for robot in ROBOTS:
        assert 0 <= bag[f"/{robot}/odom"][0][0] - start < 0.1e9


def test_every_message_is_kept_exactly_once(office, fleet):
    """Nothing lost or doubled at the cuts."""
    _, _, source = office
    _, bag = fleet
    for topic in ("/odom", "/scan", "/points"):
        assert sum(len(bag[f"/{r}{topic}"]) for r in ROBOTS) == len(source[topic])
    assert len(bag["/tf"]) == len(source["/tf"])


def test_message_clocks_moved_with_the_bag_clock(fleet):
    _, bag = fleet
    for robot in ROBOTS:
        for topic in ("odom", "scan", "points"):
            for t, msg in bag[f"/{robot}/{topic}"]:
                assert get_time(msg.header.stamp) == t
    for t, msg in bag["/tf"]:
        assert all(get_time(i.header.stamp) == t for i in msg.transforms)


@pytest.mark.parametrize("robot", ROBOTS)
def test_clocks_inside_point_clouds_moved_too(fleet, robot):
    _, bag = fleet
    for t, msg in bag[f"/{robot}/points"]:
        inner = msg.data.reshape(msg.width, msg.point_step)[:, 12:20].copy().view("<f8")[:, 0]
        assert abs(inner[0] - t * 1e-9) < 1e-5
        assert 0.09 < inner[-1] - inner[0] < 0.1


@pytest.mark.parametrize("robot", ROBOTS)
def test_odometry_restarts_at_zero(fleet, robot):
    _, bag = fleet
    p, q = get_pose(bag[f"/{robot}/odom"][0][1].pose.pose)
    assert np.abs(p).max() < 1e-9 and abs(yaw_of(q)) < 1e-9


def test_restarted_odometry_keeps_the_same_motion(office, fleet):
    """Only the starting point may change, not the path driven from it."""
    _, _, source = office
    out, bag = fleet
    original = {t: get_pose(m.pose.pose) for t, m in source["/odom"]}
    for info in json.loads((out / "fleet.json").read_text())["robots"]:
        new = [(t - info["clock_shift_ns"], get_pose(m.pose.pose))
               for t, m in bag[f"/{info['name']}/odom"]]
        for (t0, a), (t1, b) in zip(new[::200], new[200::200]):
            want = compose(inverse(original[t0]), original[t1])
            got = compose(inverse(a), b)
            assert np.allclose(got[0], want[0], atol=1e-9)
            assert abs(yaw_of(got[1]) - yaw_of(want[1])) < 1e-9


def test_odometry_and_tf_still_agree(fleet):
    _, bag = fleet
    odom = {(r, t): m for r in ROBOTS for t, m in bag[f"/{r}/odom"]}
    for t, msg in bag["/tf"]:
        for item in msg.transforms:
            robot = item.header.frame_id.split("/")[0]
            same = get_pose(odom[robot, t].pose.pose)
            assert np.allclose(get_pose(item.transform)[0], same[0], atol=1e-9)


def test_covariance_turns_with_the_odometry(office, fleet):
    """More uncertain along the original x axis must stay along that same real direction."""
    _, _, source = office
    _, bag = fleet
    old, new = source["/odom"][0][1], bag["/robot2/odom"]
    at = {t: m for t, m in source["/odom"]}
    out, _ = fleet
    info = json.loads((out / "fleet.json").read_text())["robots"][1]
    first = at[new[0][0] - info["clock_shift_ns"]]
    turn = yaw_of(get_pose(first.pose.pose)[1])
    assert abs(np.sin(turn)) > 0.5  # otherwise this test proves nothing
    c, s = np.cos(-turn), np.sin(-turn)
    want = np.array([[c, -s], [s, c]]) @ np.diag([0.04, 0.01]) @ np.array([[c, s], [-s, c]])
    got = new[0][1].pose.covariance.reshape(6, 6)
    assert np.allclose(got[:2, :2], want)
    assert np.isclose(got[5, 5], old.pose.covariance.reshape(6, 6)[5, 5])


def test_the_answer_does_not_leak(fleet):
    _, bag = fleet
    for topic in bag.messages:
        assert not any(word in topic for word in ("ground_truth", "map", "clock"))
    names = {f for _, m in bag["/tf"] for i in m.transforms
             for f in (i.header.frame_id, i.child_frame_id)}
    assert names == {f"{r}/{f}" for r in ROBOTS for f in ("odom", "base_link")}


def test_things_sent_once_reach_every_robot(fleet):
    _, bag = fleet
    assert len(bag["/tf_static"]) == 1  # late listeners only get the last message
    assert set(static(bag)) == {f"{r}/laser" for r in ROBOTS}
    for robot in ROBOTS:
        assert bag[f"/{robot}/robot_description"][0][1].data == "<robot name='demo'/>"
        assert bag.qos[f"/{robot}/robot_description"][0].durability == QosDurability.TRANSIENT_LOCAL
    assert bag.qos["/tf_static"][0].durability == QosDurability.TRANSIENT_LOCAL


def test_meetings_are_real(fleet):
    """Check the meeting list against the answer files alone."""
    out, _ = fleet
    rows = list(csv.DictReader((out / "answers" / "meetings.csv").open()))
    assert len(rows) >= 3
    for row in rows:
        a = answers(out, row["robot_a"])[int(row["time_a"].replace(".", ""))]
        b = answers(out, row["robot_b"])[int(row["time_b"].replace(".", ""))]
        assert np.linalg.norm(a[0] - b[0]) == pytest.approx(float(row["distance_m"]), abs=0.006)
        assert float(row["distance_m"]) <= 3.0


def test_start_poses_link_odometry_to_the_shared_frame(split):
    """start * restarted odometry = shared frame, when both come from the same source."""
    out, bag = split("-n", "2")
    for info in json.loads((out / "fleet.json").read_text())["robots"]:
        start = info["start_in_shared_frame"]
        start = np.array(start["position"]), np.array(start["quaternion_xyzw"])
        where = answers(out, info["name"])
        for t, msg in bag[f"/{info['name']}/odom"][::300]:
            assert np.allclose(compose(start, get_pose(msg.pose.pose))[0], where[t][0], atol=1e-4)


def test_separate_tf(split):
    _, bag = split("-n", "2", "--separate-tf")
    assert "/tf" not in bag.messages and "/tf_static" not in bag.messages
    for robot in ("robot1", "robot2"):
        item = bag[f"/{robot}/tf"][0][1].transforms[0]
        assert (item.header.frame_id, item.child_frame_id) == ("odom", "base_link")
        assert set(static(bag, f"/{robot}/tf_static")) == {"laser"}
        assert bag[f"/{robot}/scan"][0][1].header.frame_id == "laser"


def test_separate_bags_hold_the_same_messages(split):
    out, one = split("-n", "2", "--separate-bags", "--prefix", "r", bag="r1")
    two = Bag(out / "r2")
    assert {t.split("/")[1] for t in one.messages if t.count("/") > 1} == {"r1"}
    assert {t.split("/")[1] for t in two.messages if t.count("/") > 1} == {"r2"}
    assert set(static(one)) == {"r1/laser"} and set(static(two)) == {"r2/laser"}


def test_overlap_copies_data(office, split):
    _, _, source = office
    _, bag = split("-n", "2", "--overlap", "10")
    total = len(bag["/robot1/odom"]) + len(bag["/robot2/odom"])
    assert total - len(source["/odom"]) == pytest.approx(200, abs=1)


def test_drop_and_keep(split):
    _, bag = split("-n", "2", "--drop", "/poi*", "--keep", "/ground_truth")
    assert not any("points" in t for t in bag.messages)
    assert bag["/robot1/ground_truth"][0][1].pose.pose.position.x == 2.0


def test_route_from_a_file(office, split, tmp_path):
    _, _, source = office
    lines = ["# time x y z qx qy qz qw"]
    for t, m in source["/ground_truth"]:
        p, q = get_pose(m.pose.pose)
        lines.append(f"{t // 10**9}.{t % 10**9:09d} " + " ".join(map(str, (*p, *q))))
    (tmp_path / "slam.tum").write_text("\n".join(lines))
    out, _ = split("-n", "2", "--route", str(tmp_path / "slam.tum"))
    assert answers(out, "robot1")[min(answers(out, "robot1"))][0][0] == pytest.approx(2.0)


def test_other_storage(tmp_path):
    demo.make(tmp_path / "old", storage="sqlite3", scan_every=40)
    assert main([str(tmp_path / "old"), "-o", str(tmp_path / "out")]) == 0
    assert list((tmp_path / "out" / "fleet").glob("*.db3"))
    assert Bag(tmp_path / "out" / "fleet")["/robot2/scan"]


def test_plan_only_writes_no_bag(office, tmp_path):
    assert main([str(office[0]), "-o", str(tmp_path / "x"), "--plan-only"]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["x_plan.png"]


@pytest.mark.parametrize("args, text", [
    (["-n", "1"], "must be 2 to 10"),
    (["--cuts", "9999"], "lie inside the bag"),
    (["--cuts", "abc"], "seconds separated by commas"),
    (["--cuts", "50,100"], "need 1 cut times"),
    (["--route", "/nope"], "has no positions"),
    (["--prefix", "1bad"], "must start with a letter"),
    (["--distro", "nope"], "Unknown ROS 2 distribution"),
])
def test_mistakes_get_a_plain_answer(office, tmp_path, capsys, args, text):
    assert main([str(office[0]), "-o", str(tmp_path / "x"), *args]) == 1
    assert text in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_never_overwrites(office, tmp_path, capsys):
    (tmp_path / "x").mkdir()
    assert main([str(office[0]), "-o", str(tmp_path / "x")]) == 1
    assert "already exists" in capsys.readouterr().err


def test_missing_and_ros1_bags(tmp_path, capsys):
    assert main([str(tmp_path / "none")]) == 1
    (tmp_path / "old.bag").write_bytes(b"#ROSBAG V2.0\n")
    assert main([str(tmp_path / "old.bag")]) == 1
    assert "rosbags-convert" in capsys.readouterr().err
    (tmp_path / "cut_off").mkdir()  # a recording that was never finished
    assert main([str(tmp_path / "cut_off")]) == 1
    assert "ros2 bag reindex" in capsys.readouterr().err

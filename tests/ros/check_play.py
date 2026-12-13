"""Play a finished fleet bag in the real ROS 2 and look at it as a robot's software would.

    python3 tests/ros/check_play.py demo/office_fleet/fleet
"""

import os
import signal
import subprocess
import sys
import time
from collections import defaultdict

import rclpy
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

ROBOTS = ("robot1", "robot2", "robot3")


def main(bag):
    print(subprocess.run(["ros2", "bag", "info", bag], check=True, text=True,
                         capture_output=True).stdout)
    rclpy.init()
    node = rclpy.create_node("check_play")
    seen, clock = defaultdict(list), []
    for robot in ROBOTS:
        for topic, kind in (("scan", LaserScan), ("points", PointCloud2)):
            name = f"/{robot}/{topic}"
            node.create_subscription(kind, name, seen[name].append, 100)
    # The player offers its clock as best effort; asking for more would give nothing.
    node.create_subscription(Clock, "/clock", clock.append, qos_profile_sensor_data)

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    player = subprocess.Popen(["ros2", "bag", "play", bag, "--clock", "--rate", "4"],
                              start_new_session=True)
    try:
        spin(8)
        # These start listening late, as software often does. What was sent only once, at the
        # start, must still reach them.
        tf = Buffer()
        listener = TransformListener(tf, node)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for robot in ROBOTS:
            name = f"/{robot}/robot_description"
            node.create_subscription(String, name, seen[name].append, latched)
        spin(6)
        results = {"the player is still running": player.poll() is None,
                   "the clock is running": len(clock) > 10}
        for robot in ROBOTS:
            scans, clouds = seen[f"/{robot}/scan"], seen[f"/{robot}/points"]
            results[f"{robot}: laser scans arrive"] = len(scans) > 50
            results[f"{robot}: point clouds arrive"] = len(clouds) > 10
            results[f"{robot}: scans are in its own frame"] = {
                s.header.frame_id for s in scans} == {f"{robot}/laser"}
            results[f"{robot}: scans match the clock"] = bool(scans and clock) and abs(
                Time.from_msg(scans[-1].header.stamp).nanoseconds
                - Time.from_msg(clock[-1].clock).nanoseconds) < 2e9
            results[f"{robot}: a late listener gets its description"] = len(
                seen[f"/{robot}/robot_description"]) == 1
            try:
                # Needs the moving and the fixed transforms, both from this robot.
                tf.lookup_transform(f"{robot}/odom", f"{robot}/laser", Time())
                found = True
            except TransformException as error:
                print(error)
                found = False
            results[f"{robot}: the laser's position is known"] = found
        results["robots are not linked in advance"] = not tf.can_transform(
            "robot1/odom", "robot2/odom", Time())
        del listener
    finally:
        if player.poll() is None:
            os.killpg(player.pid, signal.SIGINT)
        player.wait(timeout=20)
    for name, good in results.items():
        print(f"  {'ok  ' if good else 'FAIL'} {name}")
    node.destroy_node()
    rclpy.shutdown()
    print("PASSED" if all(results.values()) else "FAILED")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

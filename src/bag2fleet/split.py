"""Write the fleet: one new bag (or one per robot) plus the answer files."""

import csv
import json
import shutil
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from heapq import merge
from pathlib import Path

import numpy as np
from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness, QosReliability,
                                QosTime)
from rosbags.rosbag2 import StoragePlugin, Writer

from . import Bag2FleetError, __version__
from .geometry import IDENTITY, level
from .rewrite import CLOUD, Walker, rezero, rezero_transform, set_time, shift_point_clock
from .scan import POSE_TYPES, TF, clean, is_latched, is_static, open_bag

LATCHED = [Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL,
               QosTime(0, 0), QosTime(0, 0), QosLiveliness.SYSTEM_DEFAULT, QosTime(0, 0), False)]


@dataclass
class Options:
    prefix: str = "robot"
    separate_tf: bool = False     # /robot1/tf with plain frame names (the Nav2 way)
    separate_bags: bool = False
    rezero: bool = True
    keep: tuple = ()
    drop: tuple = ()
    storage: str = ""             # "mcap", "sqlite3" or "" for the same as the input
    distro: str = "humble"


@dataclass
class Report:
    written: Counter = field(default_factory=Counter)  # (robot, topic) -> messages
    left_out: dict = field(default_factory=dict)       # topic -> reason
    bags: list = field(default_factory=list)


def _matches(topic, patterns):
    return any(fnmatchcase(topic, p if p.startswith(("/", "*")) else "/" + p) for p in patterns)


class Robot:
    """Produces one robot's messages: its piece of the bag, made to look like its own."""

    def __init__(self, index, segment, shift, scan, options, report):
        self.index, self.segment, self.shift = index, segment, shift
        self.scan, self.options, self.report = scan, options, report
        self.name = f"{options.prefix}{index + 1}"
        self.starts = {}
        for frame in scan.odom_frames:
            pose = scan.start_pose(frame, *segment) if options.rezero else None
            self.starts[frame] = level(pose) if pose else IDENTITY

    def frame(self, name):
        if self.options.separate_tf:
            return name
        return f"{self.name}/{clean(name)}"

    def topic(self, topic):
        if not self.options.separate_tf and topic in ("/tf", "/tf_static"):
            return topic
        return f"/{self.name}/{topic.lstrip('/')}"

    def static_transforms(self):
        """Every fixed sensor position, as it stood when this robot set off."""
        out = []
        for child, items in sorted(self.scan.fixed.items()):
            before = [item for t, item in items if t <= self.segment[0]]
            # Robots change their transforms, so each works on its own copy.
            kept = self.fix_transform(deepcopy(before[-1] if before else items[0][1]))
            if kept:
                out.append(kept)
        return out

    def fix_transform(self, item):
        """Restart odometry at zero and drop another system's map. Frame names stay as is."""
        parent, child = clean(item.header.frame_id), clean(item.child_frame_id)
        if parent in self.scan.world_frames or child in self.scan.world_frames:
            return None
        if parent in self.starts:
            rezero_transform(item.transform, self.starts[parent], self.starts.get(child))
        return item

    def why_not(self, topic):
        if _matches(topic, self.options.drop):
            return "you asked to drop it"
        if topic == "/clock":
            return "robots share one clock; play the bag with --clock instead"
        return self.scan.unreadable.get(topic)

    def convert(self, reader, walker, conn, raw):
        """New message bytes, or None to leave the message out."""
        steps = walker.plan(conn.msgtype)
        if not steps:
            return raw
        msg = reader.deserialize(raw, conn.msgtype)
        if conn.msgtype == TF:
            msg.transforms = [i for i in map(self.fix_transform, msg.transforms) if i]
            if not msg.transforms:
                return None
        elif not _matches(conn.topic, self.options.keep):
            frame = clean(walker.first_frame(msg, conn.msgtype))
            if frame in self.scan.world_frames:
                self.report.left_out[conn.topic] = (
                    f'it is given in "{frame}", which would reveal where the robots are')
                return None
            if frame in self.starts and self.options.rezero:
                if conn.msgtype not in POSE_TYPES:
                    self.report.left_out[conn.topic] = (
                        f'it is drawn in "{frame}", which now restarts at zero for each robot')
                    return None
                rezero(msg, conn.msgtype, self.starts[frame])
        if conn.msgtype == CLOUD and (clock := self.scan.point_clocks.get(conn.topic)):
            shift_point_clock(msg, clock, self.shift)
        if getattr(msg, "timebase", 0):  # Livox scans carry a second, whole-number clock
            msg.timebase += self.shift
        walker.apply(msg, conn.msgtype, self.shift, self.frame)
        return reader.typestore.serialize_cdr(msg, conn.msgtype)

    def messages(self, source):
        """Yield (time, robot, topic, connection, bytes) in time order."""
        with open_bag(source, self.options.distro) as reader:
            walker = Walker(reader.typestore)
            use = []
            for conn in reader.connections:
                reason = self.why_not(conn.topic)
                if reason:
                    self.report.left_out[conn.topic] = reason
                elif not (conn.msgtype == TF and is_static(conn.topic)):
                    use.append(conn)
            begin, stop = self.segment
            # Messages sent once, such as a robot description: give every robot the latest.
            for conn in use:
                if is_latched(conn) and conn.msgtype != TF:
                    last = None
                    for _, _, raw in reader.messages(connections=[conn], stop=begin):
                        last = raw
                    if last is not None:
                        data = self.convert(reader, walker, conn, last)
                        if data is not None:
                            yield begin + self.shift, self.index, self.topic(conn.topic), conn, data
            if not use:
                return
            for conn, t, raw in reader.messages(connections=use, start=begin, stop=stop):
                data = self.convert(reader, walker, conn, raw)
                if data is not None:
                    yield t + self.shift, self.index, self.topic(conn.topic), conn, data


class Output:
    """A bag being written. Topics are added as they first appear."""

    def __init__(self, path, storage, typestore):
        self.writer = Writer(path, version=8, storage_plugin=storage)
        self.writer.open()
        self.typestore, self.topics = typestore, {}

    def write(self, topic, msgtype, qos, t, data):
        key = topic, msgtype
        if key not in self.topics:
            self.topics[key] = self.writer.add_connection(
                topic, msgtype, typestore=self.typestore, offered_qos_profiles=qos)
        self.writer.write(self.topics[key], t, data)


def _storage(source, wanted):
    if not wanted:
        source = Path(source)
        files = [source] if source.is_file() else list(source.iterdir())
        wanted = "mcap" if any(".mcap" in f.name for f in files) else "sqlite3"
    return {"mcap": StoragePlugin.MCAP, "sqlite3": StoragePlugin.SQLITE3}[wanted]


def _size(source):
    source = Path(source)
    return sum(f.stat().st_size for f in ([source] if source.is_file() else source.rglob("*"))
               if f.is_file())


def _seconds(ns):
    return f"{int(ns) // 1_000_000_000}.{int(ns) % 1_000_000_000:09d}"


def write_fleet(source, out, plan, route, scan, options, progress=None):
    """Write everything into `out`, which must not exist yet."""
    out = Path(out)
    if out.exists():
        raise Bag2FleetError(f"{out} already exists. Choose another name with -o.")
    spans = sum(b - a for a, b in plan.segments) / max(scan.end - scan.start, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    need, free = _size(source) * spans * 1.1, shutil.disk_usage(out.parent).free
    if need > free:
        raise Bag2FleetError(f"Not enough disk space: about {need / 1e9:.1f} GB needed, "
                             f"{free / 1e9:.1f} GB free.")
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        raise Bag2FleetError(f"{partial} is left over from an earlier run. Please remove it.")
    partial.mkdir()
    try:
        report = _write(source, partial, plan, route, scan, options, progress)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)  # only what this run created
        raise
    partial.rename(out)
    report.bags = [out / name for name in report.bags]
    return report


def _write(source, out, plan, route, scan, options, progress):
    # Robots set off together, at the start of the last piece. Moving every clock forward
    # rather than back means no time can ever become negative.
    together = max(a for a, _ in plan.segments)
    report = Report()
    robots = [Robot(i, seg, together - seg[0], scan, options, report)
              for i, seg in enumerate(plan.segments)]
    storage = _storage(source, options.storage)
    total = sum(b - a for a, b in plan.segments)
    outputs, sinks = [], {}
    with open_bag(source, options.distro) as reader:
        store = reader.typestore
        static_qos = next((c.ext.offered_qos_profiles for c in reader.connections
                           if is_static(c.topic) and is_latched(c)), LATCHED)
        try:
            for robot in robots:
                if options.separate_bags or not outputs:
                    name = robot.name if options.separate_bags else "fleet"
                    outputs.append(Output(out / name, storage, store))
                    report.bags.append(name)
                sinks[robot.index] = outputs[-1]
            _write_static(robots, sinks, store, static_qos, together, report)
            done, streams = 0, [robot.messages(source) for robot in robots]
            for t, index, topic, conn, data in merge(*streams, key=lambda m: m[0]):
                sinks[index].write(topic, conn.msgtype, conn.ext.offered_qos_profiles, t, data)
                report.written[index, topic] += 1
                done += 1
                if progress and done % 200 == 0:
                    alive = sum(min(t - together, b - a) for a, b in plan.segments)
                    progress(alive / total)
        finally:
            for output in outputs:
                output.writer.close()
    for topic in [t for t in report.left_out if _was_written(report, robots, t)]:
        del report.left_out[topic]
    _write_answers(out, source, plan, route, scan, options, robots, together)
    return report


def _was_written(report, robots, topic):
    return any(report.written[r.index, r.topic(topic)] for r in robots)


def _write_static(robots, sinks, store, qos, together, report):
    """One message per topic: late listeners only ever receive the last one sent."""
    if not store.fielddefs.get(TF):
        return
    batches = {}
    for robot in robots:
        items = robot.static_transforms()
        for item in items:
            item.header.frame_id = robot.frame(item.header.frame_id)
            item.child_frame_id = robot.frame(item.child_frame_id)
            set_time(item.header.stamp, together - robot.scan.clock_offset)
        key = id(sinks[robot.index]), robot.topic("/tf_static")
        batches.setdefault(key, (robot, []))[1].extend(items)
    message = store.types[TF]
    for (_, topic), (robot, items) in batches.items():
        if items:
            sinks[robot.index].write(topic, TF, qos, together,
                                     store.serialize_cdr(message(transforms=items), TF))
            report.written[robot.index, topic] += 1


def _write_answers(out, source, plan, route, scan, options, robots, together):
    """Where the robots really were, in one shared frame, for scoring afterwards."""
    answers = out / "answers"
    answers.mkdir()
    robots_json = []
    for robot, (begin, stop) in zip(robots, plan.segments):
        inside = np.flatnonzero((route.t >= begin) & (route.t < stop))
        with open(answers / f"{robot.name}.tum", "w", encoding="utf-8", newline="\n") as file:
            for i in inside:
                stamp = route.stamp[i] or route.t[i]
                numbers = " ".join(f"{v:.9g}" for v in (*route.p[i], *route.q[i]))
                file.write(f"{_seconds(stamp + robot.shift)} {numbers}\n")
        first = inside[0]
        p, q = level((route.p[first], route.q[first]))
        robots_json.append({
            "name": robot.name,
            "from_s": round((begin - scan.start) / 1e9, 3),
            "to_s": round((stop - scan.start) / 1e9, 3),
            "clock_shift_ns": robot.shift,
            "start_in_shared_frame": {"position": [round(float(v), 6) for v in p],
                                      "quaternion_xyzw": [round(float(v), 9) for v in q]},
        })
    names = [r.name for r in robots]
    with open(answers / "meetings.csv", "w", encoding="utf-8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["robot_a", "robot_b", "time_a", "time_b", "distance_m",
                        "heading_difference_deg", "shared_route_m"])
        for m in sorted(plan.meetings, key=lambda m: (m.a, m.b, m.t_a)):
            table.writerow([
                names[m.a], names[m.b],
                _seconds(m.t_a + robots[m.a].shift - scan.clock_offset),
                _seconds(m.t_b + robots[m.b].shift - scan.clock_offset),
                f"{m.distance:.2f}", f"{m.heading_deg:.0f}", f"{m.shared_m:.1f}"])
    (out / "fleet.json").write_text(json.dumps({
        "made_by": f"bag2fleet {__version__}",
        "source": Path(source).name,
        "positions_from": route.source,
        "start_ns": together,
        "odometry_restarts_at_zero": options.rezero,
        "robots": robots_json,
        "shared_route_m": [[round(float(v), 1) for v in row] for row in plan.shared_m],
        "all_robots_linked": plan.connected,
    }, indent=2) + "\n", encoding="utf-8", newline="\n")
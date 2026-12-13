"""The bag2fleet command."""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from . import Bag2FleetError, __version__
from .plan import make_plan
from .scan import ODOMETRY, load_tum, open_bag, pick_route, scan
from .split import Options, write_fleet


def _parser():
    p = argparse.ArgumentParser(
        prog="bag2fleet", description="Turn one robot's ROS 2 bag into a multi-robot SLAM test.")
    p.add_argument("bag", help="the ROS 2 bag (a folder, or a single .mcap/.db3 file)")
    p.add_argument("-n", "--robots", type=int, default=2, help="how many robots (default 2)")
    p.add_argument("-o", "--out", help="output folder (default: <bag>_fleet)")
    p.add_argument("--plan-only", action="store_true",
                   help="show the plan and save its picture, but write no bag")
    plan = p.add_argument_group("planning")
    plan.add_argument("--route", metavar="TOPIC_OR_FILE",
                      help="where to read positions: a topic, or a .tum/.txt file from your SLAM")
    plan.add_argument("--meet", type=float, default=3.0, metavar="M",
                      help="robots this close count as meeting (default 3 m)")
    plan.add_argument("--cuts", metavar="S,S", help="cut at these seconds instead of choosing")
    plan.add_argument("--overlap", type=float, default=0.0, metavar="S",
                      help="also copy S seconds from before each cut into the next robot")
    out = p.add_argument_group("output")
    out.add_argument("--prefix", default="robot", help="robot name (default robot -> robot1)")
    out.add_argument("--separate-tf", action="store_true",
                     help="use /robot1/tf and plain frame names instead of one shared /tf")
    out.add_argument("--separate-bags", action="store_true", help="write one bag per robot")
    out.add_argument("--drop", action="append", default=[], metavar="TOPIC",
                     help="leave a topic out; * works; can be repeated")
    out.add_argument("--keep", action="append", default=[], metavar="TOPIC",
                     help="keep a topic that would be left out, poses unchanged")
    out.add_argument("--keep-odometry", action="store_true",
                     help="do not restart odometry at zero (gives the robots' positions away)")
    out.add_argument("--odom-frame", help="name of the odometry frame, if it is guessed wrong")
    out.add_argument("--storage", choices=["mcap", "sqlite3"], help="default: same as the input")
    out.add_argument("--distro", default="humble",
                     help="ROS 2 version the bag came from, for older bags (default humble)")
    p.add_argument("--version", action="version", version=f"bag2fleet {__version__}")
    return p


def _show_plan(plan, route, names, start, overlap):
    print(f"\nPositions from {route.source}")
    for name, (a, b) in zip(names, plan.segments):
        own = route.p[(route.t >= a) & (route.t < b)]
        metres = np.linalg.norm(np.diff(own, axis=0), axis=1).sum()
        print(f"  {name:10s} {(a - start) / 1e9:7.1f} to {(b - start) / 1e9:7.1f} s   "
              f"{metres:7.1f} m")
    print("\nMeetings (same place, visited at different times)")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            count = sum(m.a == i and m.b == j for m in plan.meetings)
            if count:
                print(f"  {names[i]} and {names[j]}: {count} "
                      f"meeting{'s' * (count != 1)}, {plan.shared_m[i, j]:.0f} m of shared route")
    if not plan.meetings:
        print("  none")
    if not plan.connected:
        groups = "  |  ".join(", ".join(names[i] for i in group) for group in plan.groups)
        print(f"\nWARNING: these groups never meet: {groups}")
        if overlap:
            print("  Only the copied overlap links them.")
        else:
            fewer = "fewer robots, " if len(names) > 2 else ""
            print(f"  No SLAM system can join their maps. Try {fewer}a larger --meet, or\n"
                  "  --overlap 10 (robots then share 10 s of identical data, which is\n"
                  "  easier than real life).")


def run(args):
    source = Path(args.bag)
    out = Path(args.out) if args.out else source.with_name(source.stem + "_fleet")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.prefix):
        raise Bag2FleetError("--prefix must start with a letter and use only letters, digits, _.")
    if out.exists():
        raise Bag2FleetError(f"{out} already exists. Choose another name with -o.")
    try:
        cuts = [float(c) for c in args.cuts.split(",")] if args.cuts else None
    except ValueError:
        raise Bag2FleetError("--cuts needs seconds separated by commas, like 120,300.") from None
    options = Options(prefix=args.prefix, separate_tf=args.separate_tf,
                      separate_bags=args.separate_bags, rezero=not args.keep_odometry,
                      keep=tuple(args.keep), drop=tuple(args.drop), storage=args.storage or "",
                      distro=args.distro)
    print(f"Reading {source} ...")
    with open_bag(source, args.distro) as reader:
        found = scan(reader, args.odom_frame)
        types = {c.topic: c.msgtype for c in reader.connections}
        from_file = args.route and args.route not in types and Path(args.route).is_file()
        route = load_tum(args.route, found) if from_file else pick_route(found, types, args.route)
    names = [f"{args.prefix}{i + 1}" for i in range(args.robots)]
    plan = make_plan(route, args.robots, radius=args.meet, t0=found.start, t1=found.end,
                     cuts=cuts, overlap=args.overlap)
    _show_plan(plan, route, names, found.start, args.overlap)
    if args.plan_only:
        _picture(plan, route, names, out.with_name(out.name + "_plan.png"))
        return
    print()
    if types.get(route.source) == ODOMETRY and route.frame in found.odom_frames:
        print("Note: the answer files use this odometry, so they include its drift."
              "\n      For scoring, pass better positions with --route.\n")
    report = write_fleet(source, out, plan, route, found, options, _progress)
    print("\rWriting 100 %" if sys.stdout.isatty() else "Written.")
    _picture(plan, route, names, out / "plan.png")
    if report.left_out:
        print("\nLeft out")
        for topic, reason in sorted(report.left_out.items()):
            print(f"  {topic}: {reason}")
    print(f"\nDone: {sum(report.written.values()):,} messages in {out}")
    print("Play it with:")
    for bag in report.bags:
        print(f"  ros2 bag play {bag} --clock")


def _progress(fraction):
    if sys.stdout.isatty():
        print(f"\rWriting {100 * min(fraction, 1):3.0f} %", end="", flush=True)


def _picture(plan, route, names, path):
    try:
        from .plot import draw
    except ImportError:
        print("\n(No picture: install matplotlib to get one.)")
        return
    draw(plan, route, names, path)
    print(f"\nPicture of the plan: {path}")


def main(argv=None):
    try:
        run(_parser().parse_args(argv))
    except Bag2FleetError as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
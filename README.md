# bag2fleet

**Turn one robot's ROS 2 bag into a multi-robot SLAM test.**

Testing multi-robot SLAM normally takes several robots. If you have one robot and one
recording, bag2fleet cuts the recording into 2 to 10 "robots" that set off at the same time,
cross each other's paths, and know nothing about where the others are.

![One recording split between three robots](docs/plan.png)

It is plain Python, so ROS 2 does not need to be installed to make the bag.

## Try it

```bash
git clone https://github.com/imdsafi09/bag2fleet
cd bag2fleet
pip install -e ".[plot]"

python -m bag2fleet.demo demo/office                     # makes a small example bag
bag2fleet demo/office -n 3 --route /ground_truth         # splits it between 3 robots
```

On a computer with ROS 2:

```bash
ros2 bag play demo/office_fleet/fleet --clock
```

## Use your own bag

```bash
bag2fleet my_bag -n 3 --plan-only                        # look at the plan first
bag2fleet my_bag -n 3                                    # then write the bag
```

Your bag needs to show where the robot was, through odometry, a pose topic or `/tf`. If it does
not, or if the odometry drifts a lot, run your usual SLAM on the bag once and pass the result as
a [TUM file](https://github.com/MichaelGrupp/evo/wiki/Formats): `--route slam.tum`.

A ROS 1 bag has to be converted first: `rosbags-convert --src old.bag --dst new_bag`.

## What you get

```
my_bag_fleet/
  fleet/                 the new bag: /robot1/scan, /robot2/scan, ... and one /tf
  plan.png               who drives where
  fleet.json             where each robot starts, in one shared frame
  answers/robot1.tum     where each robot really was, for scoring with evo
  answers/meetings.csv   every place two robots both visit, and when
```

## Why not just cut the bag by hand?

Because a simple cut quietly gives wrong results. bag2fleet takes care of these:

| Problem | What bag2fleet does |
|---|---|
| Robot 2's odometry carries on from robot 1's, so the answer is given away | Restarts each robot's odometry at zero, in the topic and in `/tf`, and turns the covariance to match |
| An old `map` frame or true-position topic is still in the bag | Leaves it out and tells you |
| The robots never visit the same place, so their maps cannot be joined | Chooses cuts that make the routes cross, and warns you if none do |
| The end of one piece touches the start of the next and looks like a meeting | Only counts places a robot left and another came back to |
| Some lidars stamp every single point with the date and time | Finds and moves those clocks too |
| Fixed sensor positions are only sent once, at the start | Gives every robot its own copy |

Message types it has never seen are handled as well, as long as the bag includes their
definitions.

## Options

| Option | Meaning |
|---|---|
| `-n 3` | number of robots, 2 to 10 |
| `--route TOPIC` or `FILE` | where to read positions |
| `--meet 5` | count robots within 5 m as meeting (default 3) |
| `--cuts 120,300` | cut at these seconds instead of choosing |
| `--overlap 10` | copy 10 s from before each cut into the next robot |
| `--separate-tf` | `/robot1/tf` with plain frame names, as Nav2 expects, instead of one `/tf` with `robot1/odom` |
| `--separate-bags` | one bag per robot |
| `--drop TOPIC`, `--keep TOPIC` | leave a topic out, or force it in |

`bag2fleet --help` lists them all.

## Part of a toolkit

Four tools that each work alone, and together let you test multi-robot SLAM with one robot's
recording:

1. **bag2fleet** splits the recording into several robots and writes down where they really
   were.
2. [fleet-radio](https://github.com/imdsafi09/fleet-radio) only lets messages through when the robots are in range, with walls, limited
   bandwidth and lost packets.
3. [fleet-score](https://github.com/imdsafi09/fleet-score) tells you how well your SLAM did: is each robot right, and do their maps agree?
4. [bag2fault](https://github.com/imdsafi09/bag2fault) damages a recording on purpose, to find out which sensor faults break
   your SLAM.

## Know the limits

- **The robots cannot see each other.** They were never there together, so no robot shows up in
  another's scans or images. The same door may also be open for one robot and closed for another.
- **Every robot has the same sensors**, because they were all the same robot.
- **`--overlap` is easier than real life.** The shared seconds are identical data, not two
  robots' separate views. Prefer a recording that returns to the same places.
- **GPS and compass data stay in**, as on a real robot. Use `--drop` if your test should do
  without them.
- **The answer files are only as good as the positions they come from.** Odometry drifts, so use
  ground truth or a good SLAM result for scoring.
- **Clocks that are plain numbers** are only moved inside point clouds and Livox scans. Other
  types without a ROS time stamp, such as PX4's, are passed on unchanged.

## How it is tested

The tests use finished bags. The main one places every robot's laser points using only the
output files and checks that they land on the real walls of the simulated building. It has also
been tried on part of a real car drive with a 3D lidar.

On every change, a finished bag is also played in real ROS 2 Humble and Jazzy, stored as both
`mcap` and `sqlite3`. The check listens as a robot's software would: every robot's scans, clouds,
frames and clock must be right, even for a listener that starts late.

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
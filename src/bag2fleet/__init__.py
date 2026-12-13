"""Turn one robot's ROS 2 bag into a multi-robot SLAM test."""

__version__ = "0.1.0"


class Bag2FleetError(Exception):
    """A problem the user can fix; shown without a traceback."""
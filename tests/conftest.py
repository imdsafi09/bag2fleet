from collections import defaultdict
from pathlib import Path

import pytest
from rosbags.highlevel import AnyReader

from bag2fleet import demo
from bag2fleet.cli import main


class Bag:
    """A whole bag in memory: messages[topic] = [(t, msg)]."""

    def __init__(self, path):
        self.messages, self.raw, self.qos, self.order = defaultdict(list), defaultdict(list), {}, []
        with AnyReader([Path(path)]) as reader:
            for conn, t, raw in reader.messages():
                self.messages[conn.topic].append((t, reader.deserialize(raw, conn.msgtype)))
                self.raw[conn.topic].append(bytes(raw))
                self.qos[conn.topic] = conn.ext.offered_qos_profiles
                self.order.append(t)

    def __getitem__(self, topic):
        assert topic in self.messages, f"{topic} not in {sorted(self.messages)}"
        return self.messages[topic]


@pytest.fixture(scope="session")
def office(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "office"
    route = demo.make(path, scan_every=8)
    return path, route, Bag(path)


@pytest.fixture(scope="session")
def fleet(office, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "fleet"
    assert main([str(office[0]), "-n", "3", "-o", str(out), "--route", "/ground_truth"]) == 0
    return out, Bag(out / "fleet")


@pytest.fixture
def split(office, tmp_path):
    """split("-n", "2", ...) runs the command and returns (folder, Bag)."""
    def run(*args, bag="fleet"):
        out = tmp_path / "out"
        assert main([str(office[0]), "-o", str(out), *args]) == 0
        return out, Bag(out / bag)
    return run
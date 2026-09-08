import pytest

from adapters.googol_gnc import GncIoAdapter, GncMotionAdapter
from safevision_twin.devices import AxisMoveCommand, PositionTriggerConfig
from safevision_twin.devices.configuration import load_device_configuration


class FakeGncBridge:
    def __init__(self):
        self.connected = False
        self.moves = []
        self.trigger = None
        self.home_calls = []
        self.inputs = {}
        self.outputs = {}
        self.states = {
            axis_id: {
                "position": 0.0,
                "command_position": 0.0,
                "velocity": 0.0,
                "servo_on": True,
                "homed": True,
                "in_position": True,
                "alarm": None,
            }
            for axis_id in range(5)
        }

    def configure(self, configuration):
        io = configuration["io"]
        self.inputs = {address: bool(item.get("normal", False)) for address, item in io["inputs"].items()}
        self.outputs = {address: False for address in io["outputs"]}

    def connect(self): self.connected = True
    def disconnect(self): self.connected = False
    def controller_status(self): return {"connected": self.connected, "status": "IN_POSITION", "servo_ready": True}
    def read_axis_state(self, axis_id): return dict(self.states[axis_id])

    def move_group(self, commands):
        self.moves.append(commands)
        for command in commands:
            state = self.states[command["axis_id"]]
            target = command["position"] + state["position"] if command["relative"] else command["position"]
            state.update({"position": target, "command_position": target, "in_position": True})
        return {"ack": True}

    def stop_all(self, immediate=False): return None
    def servo(self, axis_id, enabled): self.states[axis_id]["servo_on"] = enabled
    def clear_alarm(self, axis_ids): return None
    def home_axes(self, axis_ids, synchronized=False): self.home_calls.append((axis_ids, synchronized))

    def configure_position_trigger(self, axis_id, position, camera_output, light_output):
        self.trigger = (axis_id, position, camera_output, light_output)
        return {"ack": True}

    def read_inputs(self, addresses): return {address: self.inputs[address] for address in addresses}
    def read_outputs(self, addresses): return {address: self.outputs[address] for address in addresses}
    def write_output(self, address, value): self.outputs[address] = bool(value)


@pytest.fixture
def configuration():
    return load_device_configuration(str(__import__("pathlib").Path(__file__).resolve().parents[1]))


def test_logical_y_is_one_synchronized_bridge_command(configuration, monkeypatch):
    monkeypatch.setenv("SAFEVISION_Y2_DIRECTION_CONFIRMED", "1")
    bridge = FakeGncBridge()
    motion = GncMotionAdapter(bridge)
    motion.configure(configuration)
    motion.connect()

    motion.move(AxisMoveCommand("Y", 25.0, 30.0, 200.0))

    command = bridge.moves[-1]
    assert [item["axis_id"] for item in command] == [1, 2]
    assert command[0]["position"] == 25.0
    assert command[1]["position"] == -25.0
    assert motion.status()["position"]["y"] == pytest.approx(25.0)


def test_y_motion_is_blocked_until_mirror_direction_confirmed(configuration, monkeypatch):
    monkeypatch.delenv("SAFEVISION_Y2_DIRECTION_CONFIRMED", raising=False)
    bridge = FakeGncBridge()
    motion = GncMotionAdapter(bridge)
    motion.configure(configuration)
    motion.connect()

    with pytest.raises(RuntimeError, match="y2_direction_not_commissioned"):
        motion.move(AxisMoveCommand("Y", 25.0, 10.0, 100.0))


def test_soft_limit_and_position_trigger_are_checked(configuration, monkeypatch):
    monkeypatch.setenv("SAFEVISION_Y2_DIRECTION_CONFIRMED", "1")
    bridge = FakeGncBridge()
    motion = GncMotionAdapter(bridge)
    motion.configure(configuration)
    motion.connect()

    with pytest.raises(RuntimeError, match="soft_limit_exceeded"):
        motion.move(AxisMoveCommand("X", 500.0, 10.0, 100.0))
    motion.configure_position_trigger(PositionTriggerConfig("Y", 100.0))
    assert bridge.trigger[:2] == (1, 100.0)


def test_io_adapter_maps_addresses_and_synthesizes_interlocks(configuration):
    bridge = FakeGncBridge()
    io = GncIoAdapter(bridge)
    io.configure(configuration)
    io.connect()

    inputs = io.read_inputs()
    assert inputs["estop_ok"] is True
    assert inputs["x_limit_ok"] is True
    assert inputs["plc_connected"] is True
    io.write_output("vacuum_valve", True)
    assert io.read_outputs()["vacuum_valve"] is True


def test_home_all_requires_confirmed_sequence_and_homes_gantry_together(configuration, monkeypatch):
    monkeypatch.setenv("SAFEVISION_Y2_DIRECTION_CONFIRMED", "1")
    bridge = FakeGncBridge()
    motion = GncMotionAdapter(bridge)
    motion.configure(configuration)
    motion.connect()

    with pytest.raises(RuntimeError, match="home_sequence_not_commissioned"):
        motion.home_all()

    monkeypatch.setenv("SAFEVISION_HOME_SEQUENCE", '["Z", "X", "Y", "THETA"]')
    monkeypatch.setenv("SAFEVISION_HOME_SEQUENCE_CONFIRMED", "1")
    motion.home_all()

    assert bridge.home_calls == [([3], False), ([0], False), ([1, 2], True), ([4], False)]

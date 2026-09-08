import pytest

from adapters.hikrobot_mvs import choose_device_index


DEVICES = [
    {"index": 0, "model": "MV-CS050-90GC", "serial_number": "A001"},
    {"index": 1, "model": "MV-CS050-90GC", "serial_number": "A002"},
]


def test_camera_selection_prefers_exact_serial():
    assert choose_device_index(DEVICES, serial_number="A002") == 1


def test_camera_selection_rejects_ambiguous_model():
    with pytest.raises(RuntimeError, match="mvs_camera_model_ambiguous"):
        choose_device_index(DEVICES)


def test_camera_selection_accepts_single_model_match():
    assert choose_device_index(DEVICES[:1]) == 0

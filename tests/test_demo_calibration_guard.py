import json

from scripts import twin_state_server


def test_demo_calibration_is_used_only_when_enabled(tmp_path, monkeypatch):
    missing_real = tmp_path / "missing-real.json"
    demo_path = tmp_path / "demo.json"
    demo_path.write_text(
        json.dumps(
            {
                "status": "VALID",
                "version": "test-demo",
                "mode": "DEMO_ASSUMED",
                "assumed": True,
                "execution_allowed": False,
                "mm_per_px": 0.1,
                "image_width": 2448,
                "image_height": 2048,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(twin_state_server, "CALIBRATION_PATH", str(missing_real))
    monkeypatch.setattr(twin_state_server, "DEMO_CALIBRATION_PATH", str(demo_path))

    monkeypatch.setenv("SAFEVISION_ALLOW_ASSUMED_CALIBRATION", "1")
    calibration = twin_state_server._load_calibration()
    assert calibration["version"] == "test-demo"
    assert twin_state_server._is_assumed_calibration(calibration)
    assert calibration["execution_allowed"] is False

    monkeypatch.setenv("SAFEVISION_ALLOW_ASSUMED_CALIBRATION", "0")
    assert twin_state_server._load_calibration() == {}


def test_measured_calibration_takes_precedence_over_demo(tmp_path, monkeypatch):
    real_path = tmp_path / "real.json"
    demo_path = tmp_path / "demo.json"
    real_path.write_text(
        json.dumps(
            {
                "status": "VALID",
                "version": "measured",
                "mm_per_px": 0.02,
                "image_width": 2448,
                "image_height": 2048,
            }
        ),
        encoding="utf-8",
    )
    demo_path.write_text(
        json.dumps(
            {
                "status": "VALID",
                "version": "demo",
                "mode": "DEMO_ASSUMED",
                "assumed": True,
                "mm_per_px": 0.1,
                "image_width": 2448,
                "image_height": 2048,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(twin_state_server, "CALIBRATION_PATH", str(real_path))
    monkeypatch.setattr(twin_state_server, "DEMO_CALIBRATION_PATH", str(demo_path))
    monkeypatch.setenv("SAFEVISION_ALLOW_ASSUMED_CALIBRATION", "1")

    calibration = twin_state_server._load_calibration()
    assert calibration["version"] == "measured"
    assert not twin_state_server._is_assumed_calibration(calibration)

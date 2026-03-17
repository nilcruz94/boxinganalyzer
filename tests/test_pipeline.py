from src.detection.tracker import BoxingTracker


def test_tracker_assigns_two_fighters():
    tracker = BoxingTracker(max_fighters=2)

    detections_frame_0 = [
        {"track_id": 10, "class_id": 0, "confidence": 0.95, "x1": 100, "y1": 100, "x2": 200, "y2": 300},
        {"track_id": 20, "class_id": 0, "confidence": 0.93, "x1": 500, "y1": 120, "x2": 620, "y2": 320},
    ]

    rows = tracker.update(0, detections_frame_0)

    assert len(rows) == 2
    assert rows[0]["fighter_id"] == 1
    assert rows[1]["fighter_id"] == 2
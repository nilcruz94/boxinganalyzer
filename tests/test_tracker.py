from src.detection.tracker import BoxingTracker


def test_tracker_assigns_two_fighters_on_first_frame():
    tracker = BoxingTracker(max_fighters=2)

    detections_frame_0 = [
        {
            "track_id": 10,
            "class_id": 0,
            "confidence": 0.95,
            "x1": 100,
            "y1": 100,
            "x2": 200,
            "y2": 300,
        },
        {
            "track_id": 20,
            "class_id": 0,
            "confidence": 0.93,
            "x1": 500,
            "y1": 120,
            "x2": 620,
            "y2": 320,
        },
    ]

    rows = tracker.update(0, detections_frame_0)

    assert len(rows) == 2
    assert rows[0]["fighter_id"] == 1
    assert rows[1]["fighter_id"] == 2
    assert rows[0]["track_id"] == 10
    assert rows[1]["track_id"] == 20


def test_tracker_keeps_same_fighter_id_across_frames():
    tracker = BoxingTracker(max_fighters=2)

    frame_0 = [
        {
            "track_id": 10,
            "class_id": 0,
            "confidence": 0.95,
            "x1": 100,
            "y1": 100,
            "x2": 200,
            "y2": 300,
        },
        {
            "track_id": 20,
            "class_id": 0,
            "confidence": 0.93,
            "x1": 500,
            "y1": 120,
            "x2": 620,
            "y2": 320,
        },
    ]

    frame_1 = [
        {
            "track_id": 10,
            "class_id": 0,
            "confidence": 0.94,
            "x1": 110,
            "y1": 102,
            "x2": 210,
            "y2": 302,
        },
        {
            "track_id": 20,
            "class_id": 0,
            "confidence": 0.92,
            "x1": 495,
            "y1": 122,
            "x2": 615,
            "y2": 322,
        },
    ]

    rows_0 = tracker.update(0, frame_0)
    rows_1 = tracker.update(1, frame_1)

    assert rows_0[0]["fighter_id"] == 1
    assert rows_0[1]["fighter_id"] == 2
    assert rows_1[0]["fighter_id"] == 1
    assert rows_1[1]["fighter_id"] == 2


def test_tracker_limits_to_two_most_confident_detections():
    tracker = BoxingTracker(max_fighters=2)

    detections = [
        {
            "track_id": 10,
            "class_id": 0,
            "confidence": 0.95,
            "x1": 100,
            "y1": 100,
            "x2": 200,
            "y2": 300,
        },
        {
            "track_id": 20,
            "class_id": 0,
            "confidence": 0.93,
            "x1": 500,
            "y1": 120,
            "x2": 620,
            "y2": 320,
        },
        {
            "track_id": 30,
            "class_id": 0,
            "confidence": 0.40,
            "x1": 800,
            "y1": 130,
            "x2": 900,
            "y2": 330,
        },
    ]

    rows = tracker.update(0, detections)

    assert len(rows) == 2
    returned_track_ids = {row["track_id"] for row in rows}
    assert returned_track_ids == {10, 20}


def test_tracker_returns_empty_list_when_no_detections():
    tracker = BoxingTracker(max_fighters=2)

    rows = tracker.update(0, [])

    assert rows == []
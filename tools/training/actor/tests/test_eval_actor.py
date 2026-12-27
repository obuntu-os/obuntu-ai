"""eval_actor must accept exactly the replies Pilot accepts."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import eval_actor as E  # noqa: E402


def test_brace_inside_a_string_is_still_valid_json():
    reply = '{"action":"click","x":500,"y":250,"say":"Clicking Slack (Flathub}"}'
    assert E.parse_json(reply)["y"] == 250
    assert E.point_from(reply, 1920, 1080) == (960.0, 270.0)


def test_plain_and_broken_replies():
    assert E.parse_json('ok {"action":"done"} trailing')["action"] == "done"
    assert E.parse_json('{"action":"click","x":5') is None
    assert E.point_from("(500, 500)", 200, 100) == (100.0, 50.0)

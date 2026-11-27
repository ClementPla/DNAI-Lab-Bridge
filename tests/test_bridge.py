import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlparse

import numpy as np
import pytest
from didascalie.com import decorators, server

from dnai_lab_bridge import cloud as cloud_module
from dnai_lab_bridge import dnai
from dnai_lab_bridge.bridge import csv_label, prepare, register, save_csv, to_masks
from dnai_lab_bridge.cloud import Cloud

KEY = "test-key"


def fake_segment(image, pixel_size, model="single", tta=True, valid_only=True,
                 error_threshold=None):
    """Stands in for `dnai.segment`: a bicolor fiber on row 10."""
    labelmap = np.zeros(image.shape[:2], np.uint8)
    labelmap[10, 5:15] = 1
    labelmap[10, 15:25] = 2
    return labelmap


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, image, **settings):
        self.calls.append((image, settings))
        return fake_segment(image, **settings)


def frame(h=40, w=60):
    image = np.zeros((h, w, 3), np.uint8)
    image[..., 0] = 100  # red
    image[..., 1] = 200  # green
    return image


def click(name="DNAi", **args):
    return server._handle({
        "op": "segment",
        "name": name,
        "image": {"buf": frame().tobytes(), "shape": [40, 60, 3], "dtype": "uint8"},
        "labels": ["CldU", "IdU", "Other"],
        "frame_name": "patient-42/slide.czi",
        "args": args,
    })


@pytest.fixture
def run():
    decorators._REGISTRY.clear()
    recorder = Recorder()
    register(recorder, pixel_size=0.2)
    return recorder


# Image preparation and masks


def test_image_is_cldu_first_at_model_resolution():
    working, pixel_size = prepare(frame(40, 60), 0.13)
    assert working.shape == (20, 30, 2)
    assert (working[..., 0] == 200).all() and (working[..., 1] == 100).all()
    assert pixel_size == pytest.approx(0.26)


def test_coarse_image_is_not_upsampled():
    working, pixel_size = prepare(frame(40, 60), 0.5, "Red")
    assert working.shape == (40, 60, 2) and pixel_size == 0.5
    assert (working[..., 0] == 100).all()


def test_masks_are_full_size_exclusive_and_widened():
    labelmap = fake_segment(np.zeros((20, 30, 2), np.uint8), 0.26)
    masks = to_masks(labelmap, 40, 60)
    assert masks["CldU"].shape == (40, 60)
    assert not (masks["CldU"] & masks["IdU"]).any()
    assert masks["CldU"][20, 20] and masks["IdU"][20, 40]
    assert masks["CldU"][17, 20] and not masks["CldU"][15, 20]
    assert to_masks(labelmap, 40, 60, width=5)["CldU"].sum() > masks["CldU"].sum()


def test_masks_with_one_analog_or_none():
    only_idu = np.zeros((10, 10), np.uint8)
    only_idu[5, 5] = 2
    masks = to_masks(only_idu, 10, 10)
    assert not masks["CldU"].any() and masks["IdU"][5, 5]
    empty = to_masks(np.zeros((10, 10), np.uint8), 10, 10)
    assert not empty["CldU"].any() and not empty["IdU"].any()


# The Didascalie rows


def test_the_rows_and_their_settings(run):
    functions = {f["name"]: f for f in server._handle({"op": "ping"})["functions"]}
    assert list(functions) == ["DNAi", "Save output as csv"]
    assert functions["Save output as csv"]["wants"] == ["masks", "frame_index", "frame_name"]
    params = {p["name"]: p for p in functions["DNAi"]["params"]}
    assert list(params) == ["model", "pixel_size", "cldu_colour", "tta", "valid_only",
                            "remove_errors", "error_threshold", "fiber_width"]
    assert params["pixel_size"]["default"] == 0.2


def test_a_click_runs_dnai_and_returns_masks(run):
    reply = click()
    assert reply["ok"], reply.get("error")
    assert {m["label"] for m in reply["masks"]} == {"CldU", "IdU"}
    assert all(m["shape"] == [40, 60] for m in reply["masks"])
    image, settings = run.calls[0]
    assert image.shape == (31, 46, 2)  # 0.2 -> 0.26 µm/px
    assert settings["model"] == "single" and settings["error_threshold"] is None


def test_settings_reach_dnai(run):
    reply = click(model="Ensemble of 4 (4x slower)", pixel_size=0.52, cldu_colour="Red",
                  tta=False, valid_only=False, remove_errors=True, error_threshold=0.7)
    assert reply["ok"], reply.get("error")
    image, settings = run.calls[0]
    assert (image[..., 0] == 100).all()  # red first
    assert settings == {"pixel_size": 0.52, "model": "ensemble", "tta": False,
                        "valid_only": False, "error_threshold": 0.7}
    assert not click(pixel_size=20.0)["ok"]


@pytest.mark.parametrize("change", [
    {"model": "Ensemble of 4 (4x slower)"}, {"pixel_size": 0.5}, {"cldu_colour": "Red"},
    {"tta": False}, {"valid_only": False}, {"remove_errors": True},
])
def test_a_model_setting_runs_dnai_again(run, change):
    click()
    click(**change)
    assert len(run.calls) == 2


def test_same_frame_or_only_the_width_does_not_run_dnai_again(run):
    assert click(fiber_width=1)["ok"]
    assert click(fiber_width=1)["ok"]
    assert click(fiber_width=5)["ok"]
    assert len(run.calls) == 1


def test_the_error_threshold_is_ignored_while_errors_are_kept(run):
    click(error_threshold=0.2)
    click(error_threshold=0.9)
    assert len(run.calls) == 1


# dnai.segment, with DNAi replaced


class FakeFibers:
    def __init__(self):
        self.applied = []

    def valid_copy(self):
        self.applied.append("valid")
        return self

    def filter_errors(self, threshold):
        self.applied.append(("errors", threshold))
        return self

    def get_labelmap(self, h, w, width):
        return np.zeros((h, w), np.uint8)


@pytest.mark.parametrize("valid_only, threshold, applied, error_model", [
    (True, None, ["valid"], None),
    (False, None, [], None),
    (True, 0.4, ["valid", ("errors", 0.4)], "error model"),
])
def test_valid_fibers_and_errors_are_separate_filters(
    monkeypatch, valid_only, threshold, applied, error_model
):
    fibers, seen = FakeFibers(), {}

    def run_one_file(*args, **kwargs):
        seen.update(kwargs)
        return fibers

    deployment = types.ModuleType("dnafiber.deployment")
    deployment.run_one_file = run_one_file
    preprocess = types.ModuleType("dnafiber.data.preprocess")
    preprocess.preprocess = lambda image, **kwargs: image
    monkeypatch.setitem(sys.modules, "dnafiber.deployment", deployment)
    monkeypatch.setitem(sys.modules, "dnafiber.data.preprocess", preprocess)
    monkeypatch.setattr(dnai, "_models", {"single": "model", "errors": "error model"})

    dnai.segment(np.zeros((4, 6, 2), np.uint8), 0.26, "single", True, valid_only, threshold)
    assert fibers.applied == applied
    assert seen["error_detection_model"] == error_model


def test_arrays_round_trip():
    image = np.arange(24, dtype=np.uint8).reshape(2, 6, 2)
    assert np.array_equal(dnai.from_bytes(dnai.to_bytes(image)), image)


# Cloud mode, against a fake of worker.api


class FakeWorker:
    def __init__(self):
        self.jobs = {}
        self.polls = 0  # 202 replies before each result
        self.fail = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, body=b""):
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def authorized(self):
                if self.headers.get("Authorization") == f"Bearer {KEY}":
                    return True
                self.reply(401, b"bad key")

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.authorized():
                    job = f"job-{len(outer.jobs)}"
                    params = dict(parse_qsl(urlparse(self.path).query))
                    outer.jobs[job] = {"left": outer.polls, "body": body, "params": params}
                    self.reply(200, json.dumps({"job_id": job}).encode())

            def do_GET(self):
                if not self.authorized():
                    return
                job = outer.jobs[self.path.rsplit("/", 1)[1]]
                if outer.fail:
                    return self.reply(500, b"worker crashed")
                if job["left"] > 0:
                    job["left"] -= 1
                    return self.reply(202)
                labelmap = fake_segment(dnai.from_bytes(job["body"]), 0.26)
                self.reply(200, dnai.to_bytes(labelmap))

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(cloud_module, "POLL_S", 0.01)
    fake = FakeWorker()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


def test_cloud_runs_a_click_on_the_worker(worker):
    decorators._REGISTRY.clear()
    register(Cloud(worker.url, KEY))
    reply = click()
    assert reply["ok"], reply.get("error")
    (job,) = worker.jobs.values()
    params = dict(job["params"])
    assert float(params.pop("pixel_size")) == pytest.approx(0.26)
    assert params == {"model": "single", "tta": "True", "valid_only": "True"}
    assert dnai.from_bytes(job["body"]).shape == (20, 30, 2)
    assert b"patient-42" not in job["body"]  # the frame name stays on this computer


def test_a_timed_out_job_is_collected_by_the_next_click(worker):
    worker.polls = 10_000
    run = Cloud(worker.url, KEY, budget=0.05)
    image = np.zeros((20, 30, 2), np.uint8)
    with pytest.raises(TimeoutError, match="still running"):
        run(image, pixel_size=0.26)
    worker.jobs["job-0"]["left"] = 0
    run.budget = 5
    assert run(image, pixel_size=0.26).any()
    assert len(worker.jobs) == 1


def test_a_failed_job_is_forgotten(worker):
    run = Cloud(worker.url, KEY)
    image = np.zeros((20, 30, 2), np.uint8)
    worker.fail = True
    with pytest.raises(RuntimeError, match="500"):
        run(image, pixel_size=0.26)
    worker.fail = False
    run(image, pixel_size=0.26)
    assert len(worker.jobs) == 2


def test_a_wrong_key_is_reported(worker):
    with pytest.raises(PermissionError, match="API key"):
        Cloud(worker.url, "wrong")(np.zeros((4, 4, 2), np.uint8), pixel_size=0.26)


# Save output as csv (needs DNAi)


def drawn_fibers(width=3):
    """A bicolor fiber (40 + 20 px) and a single-color one, drawn `width` px wide."""
    cldu, idu = np.zeros((80, 120), np.uint8), np.zeros((80, 120), np.uint8)
    cldu[20 - width // 2 : 20 + width // 2 + 1, 10:50] = 1
    idu[20 - width // 2 : 20 + width // 2 + 1, 50:70] = 1
    cldu[60 - width // 2 : 60 + width // 2 + 1, 10:60] = 1
    return {"CldU": cldu, "IdU": idu}


def read_csv(path):
    return pytest.importorskip("pandas").read_csv(path, encoding="utf-8-sig")


def test_csv_measures_the_drawn_fibers(tmp_path):
    pytest.importorskip("dnafiber")
    path, count = save_csv(drawn_fibers(), 0.5, True, None, 3, tmp_path)
    assert path.parent == tmp_path and path.name.startswith("frame3_")
    table = read_csv(path)
    assert len(table) == count == 1
    assert "Error probability" not in table
    assert table["First analog (µm)"][0] == pytest.approx(20, abs=2)
    assert table["Second analog (µm)"][0] == pytest.approx(10, abs=2)


def test_csv_length_does_not_depend_on_the_drawn_width(tmp_path):
    pytest.importorskip("dnafiber")
    thin = read_csv(save_csv(drawn_fibers(1), 0.5, True, "a", 0, tmp_path / "1")[0])
    wide = read_csv(save_csv(drawn_fibers(7), 0.5, True, "a", 0, tmp_path / "2")[0])
    assert wide["First analog (µm)"][0] == pytest.approx(thin["First analog (µm)"][0], abs=3)


def test_csv_can_keep_single_color_fibers(tmp_path):
    pytest.importorskip("dnafiber")
    path, _ = save_csv(drawn_fibers(), 0.5, False, None, 0, tmp_path)
    assert sorted(read_csv(path)["Valid"]) == [False, True]


def test_csv_reports_what_is_missing(tmp_path):
    pytest.importorskip("dnafiber")
    with pytest.raises(ValueError, match="IdU"):
        save_csv({"CldU": np.zeros((4, 4), np.uint8)}, 0.13, True, None, 0, tmp_path)
    empty = {"CldU": np.zeros((9, 9), np.uint8), "IdU": np.zeros((9, 9), np.uint8)}
    with pytest.raises(ValueError, match="No fibers"):
        save_csv(empty, 0.13, True, None, 0, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name, label", [
    ("2024-11-25/siBRCA2+siTONSL-07.czi#s0/t0/z0", "siBRCA2_siTONSL-07_s0_t0_z0"),
    ("a/stack.lif#s2/t5/zmax", "stack_s2_t5_zmax"),
    ("sub/image.png", "image"),
    ("C:\\data\\slide 1.tif", "slide_1"),
    ("", "frame4"),
    (None, "frame4"),
])
def test_csv_file_is_named_after_the_image(name, label):
    assert csv_label(name, 4) == label


def test_csv_row_goes_through_didascalie(tmp_path):
    pytest.importorskip("dnafiber")
    decorators._REGISTRY.clear()
    register(Recorder(), csv_folder=tmp_path)
    masks = {name: {"buf": m.tobytes(), "shape": list(m.shape), "dtype": "uint8"}
             for name, m in drawn_fibers().items()}
    reply = server._handle({
        "op": "segment",
        "name": "Save output as csv",
        "image": {"buf": bytes(80 * 120 * 3), "shape": [80, 120, 3], "dtype": "uint8"},
        "labels": ["CldU", "IdU"],
        "frame_index": 0,
        "frame_name": "plate 1/slide:2.czi",
        "masks": masks,
        "args": {"pixel_size": 0.5},
    })
    (path,) = tmp_path.glob("*.csv")
    assert reply == {"ok": True, "masks": [], "unknown": [],
                     "message": f"Saved 1 fiber to {path}"}
    assert path.name.startswith("slide_2_")
    assert read_csv(path)["Image Name"][0] == "plate 1/slide:2.czi"

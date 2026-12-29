"""
Replay runs of each strategy on a drawing of the table.

Records each run as timed events, builds visualiser.html with those runs inside it, and opens it.
It does not change SimRobot: it wraps it in a subclass that notes what happened and when.

Usage:  python visualise.py
Set SIM_MODULE below to the name of the file that holds SimRobot and the strategies (without .py).
Needs visualiser_template.html in the same folder.
"""
import importlib
import json
import os
import shutil
import subprocess
import webbrowser

from navigation import find_shortest_path

SIM_MODULE = "main_training"    # the file with SimRobot, the strategies and make_test_layouts
LAYOUTS = 6                     # how many of the fixed test layouts to export
TIME_LIMITS = (300, 600, 900)
STRATEGIES = ("fixed_order", "nearest_first", "nearest_first_counting", "learned", "cheat")
TEMPLATE_FILE = "visualiser_template.html"
OUT_FILE = "visualiser.html"
OPEN_IN_BROWSER = True

sim = importlib.import_module(SIM_MODULE)

# The learned strategy needs the trained model. If your file keeps it in a global called `model`
# and it has not been loaded yet, load it here from the saved file.
if "learned" in STRATEGIES and hasattr(sim, "learned") and getattr(sim, "model", None) is None:
    model_file = getattr(sim, "MODEL_FILE", "rack_policy")
    if os.path.exists(model_file) or os.path.exists(model_file + ".zip"):
        from sb3_contrib import MaskablePPO
        sim.model = MaskablePPO.load(model_file, device="cpu")


class TracingRobot(sim.SimRobot):
    """A SimRobot that also keeps a list of what it did and when."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = []

    def drive_to(self, destination):
        path = find_shortest_path(self.node, destination)
        t0 = self.t
        super().drive_to(destination)
        if len(path) > 1:
            self.trace.append({"type": "drive", "t0": t0, "t1": self.t, "path": path})

    def check_rack(self, rack, return_to_rack=False):
        lift_wait = self.lift_wait(rack)        # depends only on the lift, so it can be read before driving
        bay = self._boxes.get(rack)             # what the check is about to find
        t_before = self.t
        first = len(self.trace)

        super().check_rack(rack, return_to_rack)

        drives = [e for e in self.trace[first:] if e["type"] == "drive"]
        to_rack = [e for e in drives if e["path"][-1] == rack and e["t0"] == t_before]
        t = to_rack[0]["t1"] if to_rack else t_before

        if lift_wait:
            self.trace.append({"type": "lift", "t0": t, "t1": t + lift_wait, "node": rack, "up": "Lower" in rack})
            t += lift_wait

        if bay is None:
            self.trace.append({"type": "empty", "t0": t, "t1": t + sim.EMPTY_CHECK, "rack": rack})
            return

        self.trace.append({"type": "pickup", "t0": t, "t1": t + sim.pickup_time(rack), "rack": rack, "bay": bay})
        to_bay = [e for e in drives if e["path"][-1] == bay][0]
        t = to_bay["t1"]
        self.trace.append({"type": "drop", "t0": t, "t1": t + sim.DROP_OFF, "bay": bay,
                           "counted": t + sim.DROP_OFF <= self.time_limit})

    def go_home(self):
        before = self.score
        super().go_home()
        self.trace.append({"type": "home", "t0": self.t, "t1": self.t, "in_time": self.home,
                           "bonus": self.score > before})


def open_page(path):
    """Open the page in the browser. Under WSL the browser is on Windows, so it is given the Windows path."""
    wslpath = shutil.which("wslpath")
    if wslpath:
        windows_path = subprocess.run([wslpath, "-w", path], capture_output=True, text=True).stdout.strip()
        explorer = shutil.which("explorer.exe") or "/mnt/c/Windows/explorer.exe"
        subprocess.run([explorer, windows_path])
    else:
        webbrowser.open("file://" + path)


def record(strategy, boxes, time_limit):
    robot = TracingRobot(boxes, time_limit)
    strategy(robot)
    events = sorted(robot.trace, key=lambda e: e["t0"])
    for e in events:
        e["t0"], e["t1"] = round(e["t0"], 2), round(e["t1"], 2)
    return {"score": robot.score, "delivered": robot.delivered, "home": robot.home,
            "end": round(robot.t, 2), "events": events}


if __name__ == "__main__":
    layouts = sim.make_test_layouts()[:LAYOUTS]
    runs, used = [], []

    for name in STRATEGIES:
        strategy = getattr(sim, name, None)
        if strategy is None:
            print(f"skipping {name}: not found in {SIM_MODULE}")
            continue
        try:
            for i, boxes in enumerate(layouts):
                for time_limit in TIME_LIMITS:
                    run = record(strategy, boxes, time_limit)
                    run.update({"strategy": name, "layout": i, "time_limit": time_limit})
                    runs.append(run)
            used.append(name)
        except Exception as error:
            runs = [r for r in runs if r["strategy"] != name]
            print(f"skipping {name}: {error}")

    data = {"strategies": used, "time_limits": list(TIME_LIMITS), "layouts": layouts, "runs": runs}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, TEMPLATE_FILE), encoding="utf-8") as f:
        page = f.read()
    page = page.replace("/*__TRACES__*/ null", json.dumps(data, separators=(",", ":")))
    out = os.path.join(here, OUT_FILE)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {OUT_FILE}: {len(runs)} runs, strategies {used}")
    if OPEN_IN_BROWSER:
        open_page(out)

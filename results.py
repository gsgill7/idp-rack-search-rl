"""
Results for the write-up: what the learned strategy actually does, and how every strategy
scores as the time limit changes.

Usage:  python results.py     (takes about a minute)
Prints the behaviour check and the score table, and writes score_vs_time_limit.png.
It loads the model saved by main_training.py and does not retrain.
"""
import os
from collections import Counter

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sb3_contrib import MaskablePPO

import main_training as sim

HERE = os.path.dirname(os.path.abspath(__file__))
TIME_LIMITS = list(range(250, 951, 50))        # the range the model was trained on, every 50 seconds
CHART_FILE = "score_vs_time_limit.png"

STRATEGIES = (sim.fixed_order, sim.nearest_first, sim.nearest_first_counting, sim.learned, sim.cheat)
NAMES = {
    "fixed_order": "Fixed order (the real robot)",
    "nearest_first": "Nearest first",
    "nearest_first_counting": "Nearest first, counting",
    "learned": "Learned (PPO)",
    "cheat": "Ceiling (knows the layout)",
}


# ------------------ BEHAVIOUR CHECK ------------------

CLOSE = 3.0            # seconds: a choice this close to the nearest rack is two rack positions away at most

class WatchedRobot(sim.SimRobot):
    """A SimRobot that also notes, every time a rack is chosen, what kind of choice it was."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = Counter()

    def check_rack(self, rack, return_to_rack=False):
        unchecked = [r for r in sim.rack_nodes if r not in self.found]
        # Racks still worth checking: the ones in rows that have not given up both their blocks yet
        worth = [r for r in unchecked if self.blocks_found_in_row(r) < sim.BLOCKS_PER_ROW]
        reach = self.time_to_reach(rack)

        self.seen["choices"] += 1
        self.seen["nearest"] += reach <= min(map(self.time_to_reach, unchecked))
        if rack in worth:
            extra = reach - min(map(self.time_to_reach, worth))
            self.seen["nearest_worth"] += extra <= 0
            self.seen["close"] += extra <= CLOSE
        if len(worth) < len(unchecked):                 # a finished row still has unchecked racks to waste time on
            self.seen["could_waste"] += 1
            self.seen["wasted"] += rack not in worth

        super().check_rack(rack, return_to_rack)


def run_all(strategy, layouts, time_limit):
    """Run one strategy on every layout. Returns (average score, totals of what the robots did)."""
    totals = Counter()
    for boxes in layouts:
        robot = WatchedRobot(boxes, time_limit)
        strategy(robot)
        totals.update(robot.seen)
        totals.update(runs=1, score=robot.score, home=robot.home)
    return totals["score"] / totals["runs"], totals


def percent(part, whole):
    return f"{100 * part / whole:5.1f}%" if whole else "    - "


def print_behaviour(totals):
    """How each strategy chooses, added up over every run at every time limit."""
    print("\nBehaviour, over every test layout at every time limit")
    print("  Columns: how often the rack chosen is (1) the nearest unchecked rack, (2) the nearest one still worth")
    print(f"  checking, i.e. not in a row whose two blocks are both found, (3) within {CLOSE:g} s of that;")
    print("  (4) how often a finished row is skipped when one could be checked; (5) runs that get home in time.")
    print(f"  {'':<30} {'nearest':>9} {'nearest':>9} {'close to':>9} {'skips a':>13} {'home':>9}")
    print(f"  {'':<30} {'rack':>9} {'worth it':>9} {'that':>9} {'finished row':>13} {'in time':>9}")
    for strategy in STRATEGIES[:-1]:                    # not the ceiling: it is told where the blocks are
        t = totals[strategy.__name__]
        print(f"  {NAMES[strategy.__name__]:<30} {percent(t['nearest'], t['choices']):>9} "
              f"{percent(t['nearest_worth'], t['choices']):>9} {percent(t['close'], t['choices']):>9} "
              f"{percent(t['could_waste'] - t['wasted'], t['could_waste']):>13} {percent(t['home'], t['runs']):>9}")


def print_scores(scores):
    print("\nAverage score at each time limit")
    print("  limit  " + "".join(f"{strategy.__name__:>24}" for strategy in STRATEGIES))
    for i, time_limit in enumerate(TIME_LIMITS):
        print(f"  {time_limit:>5}  " + "".join(f"{scores[strategy.__name__][i]:>24.1f}" for strategy in STRATEGIES))
    print("  average" + "".join(f"{sum(scores[s.__name__]) / len(TIME_LIMITS):>24.1f}" for s in STRATEGIES))


# ------------------ CHART ------------------

SURFACE, INK, INK_SOFT, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINE_COLOURS = {                                        # a colour-blind-safe set, in this fixed order
    "learned": "#257de0",
    "fixed_order": "#f47230",
    "nearest_first": "#00b894",
    "nearest_first_counting": "#f2a600",
}
LABEL_GAP = 7.5                                         # least distance between line labels, in points of score


def draw_chart(scores, path):
    """Average score against time limit, one line per strategy, each named at its right-hand end."""
    fig = Figure(figsize=(10, 5.6), dpi=160, facecolor=SURFACE)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.075, 0.125, 0.62, 0.685], facecolor=SURFACE)

    fig.text(0.02, 0.95, "Average score against time limit", color=INK, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 0.89, "Mean over the same 1,000 test layouts at each time limit. 300 s is the real robot; "
                         "longer limits stand in for a faster one.", color=INK_SOFT, fontsize=9.5, va="top")

    x_min, x_max = TIME_LIMITS[0] - 15, TIME_LIMITS[-1] + 15
    top = 15 * (int(max(max(values) for values in scores.values()) // 15) + 1)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, top)
    ax.set_xticks(range(300, TIME_LIMITS[-1] + 1, 100))
    ax.set_yticks(range(0, top + 1, 30))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_SOFT, labelsize=9.5, length=0)
    ax.set_xlabel("Time limit (seconds)", color=INK_SOFT, fontsize=9.5, labelpad=8)
    ax.set_ylabel("Average score (points)", color=INK_SOFT, fontsize=9.5, labelpad=8)

    # The ceiling is a limit, not a competitor, so it is a dashed grey line drawn under the others.
    # The learned line is drawn last so it sits on top where it runs along the counting rule.
    styles = {"cheat": dict(color=INK_SOFT, linewidth=1.4, dashes=(4, 3))}
    for name, colour in LINE_COLOURS.items():
        styles[name] = dict(color=colour, linewidth=2, solid_capstyle="round", solid_joinstyle="round")
    for layer, name in enumerate(["cheat", *reversed(LINE_COLOURS)]):
        ax.plot(TIME_LIMITS, scores[name], zorder=2 + layer, **styles[name])
        if name != "cheat":
            ax.plot(TIME_LIMITS[-1], scores[name][-1], "o", color=styles[name]["color"], markersize=7.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=2 + layer)

    # Name every line at its end, with a short sample of the line beside the name. Where the ends
    # crowd together the names are spread out and joined back to their lines with thin leader lines.
    ends = sorted((scores[name][-1], name) for name in scores)
    places = []
    for value, name in ends:
        places.append(max(value, places[-1] + LABEL_GAP) if places else value)
    slide = max(0.0, places[-1] - (top - 3))            # keep the top name inside the plot's height
    places = [place - slide for place in places]

    end_x = (TIME_LIMITS[-1] - x_min) / (x_max - x_min)
    across = ax.get_yaxis_transform()                   # x as a fraction of the plot's width, y in points of score
    for (value, name), place in zip(ends, places):
        ax.plot([end_x + 0.012, 1.035, 1.055], [value, place, place], transform=across, color=AXIS,
                linewidth=0.8, clip_on=False, zorder=1)
        ax.plot([1.065, 1.105], [place, place], transform=across, clip_on=False, **styles[name])
        ax.text(1.12, place, NAMES[name], transform=across, color=INK, fontsize=9.5, va="center", clip_on=False)

    fig.savefig(path, facecolor=SURFACE)


# ------------------ MAIN ------------------

if __name__ == "__main__":
    if sim.model is None:
        sim.model = MaskablePPO.load(os.path.join(HERE, sim.MODEL_FILE), device="cpu")

    print(f"model: {sim.MODEL_FILE}.zip")

    layouts = sim.make_test_layouts()
    scores = {strategy.__name__: [] for strategy in STRATEGIES}
    totals = {strategy.__name__: Counter() for strategy in STRATEGIES}

    for time_limit in TIME_LIMITS:
        for strategy in STRATEGIES:
            score, seen = run_all(strategy, layouts, time_limit)
            scores[strategy.__name__].append(score)
            totals[strategy.__name__].update(seen)
        print(f"scored {time_limit} s", flush=True)

    print_behaviour(totals)
    print_scores(scores)
    draw_chart(scores, os.path.join(HERE, CHART_FILE))
    print(f"\nwrote {CHART_FILE}")

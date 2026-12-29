import os
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib import MaskablePPO

from navigation import drive_time

# ------------------ THE TABLE ------------------

# The order the real robot checks the racks in (from main.py)
rack_nodes = [
    "LowerRackA6", "LowerRackA5", "LowerRackA4", "LowerRackA3", "LowerRackA2", "LowerRackA1",
    "LowerRackB1", "LowerRackB2", "LowerRackB3", "LowerRackB4", "LowerRackB5", "LowerRackB6",
    "UpperRackA1", "UpperRackA2", "UpperRackA3", "UpperRackA4", "UpperRackA5", "UpperRackA6",
    "UpperRackB6", "UpperRackB5", "UpperRackB4", "UpperRackB3", "UpperRackB2", "UpperRackB1"
    ]

# The four rack rows, six positions each
rack_rows = [rack_nodes[i:i + 6] for i in range(0, 24, 6)]

# Drop-off bays, one per block colour
bay_nodes = ["Red", "Yellow", "Green", "Blue"]

# Everywhere the robot can be standing when it has to choose where to go next
decision_nodes = ["BoxInside"] + bay_nodes + rack_nodes

BLOCKS_PER_ROW = 2     # two blocks in every rack row: eight in total, two of each colour
TIME_SCALE = 900.0     # the learner sees time left divided by this, so one model can serve every time limit
GO_HOME = len(rack_nodes)  # the learner's choices: 0 to 23 are the racks in rack_nodes order, 24 is go home

# ------------------ TIMINGS AND SCORING ------------------

EMPTY_CHECK = 8.0      # rack visit that finds nothing, including turning in and out (estimate)
PICKUP = 24.0          # rack visit with a pickup, lift already at height, including turning in and out (measured)
DROP_OFF = 11.0        # drop-off at a bay, including reversing out and the U-turn (measured)
LIFT_RAISE = 16.0      # raising the lift for a lower rack when it is down (measured)
LIFT_LOWER = 13.0      # lowering the lift for an upper rack when it is up (from the lift speed in actuators.py)
UPPER_PICKUP_EXTRA = 13.0  # extra on an upper pickup: the lift goes from 0 to 35, not 30 to 35 (from the lift speed in actuators.py)
BLOCK_POINTS = 15      # for each block delivered in time
HOME_POINTS = 15       # for being back in the start box in time, if enough blocks were delivered
HOME_MIN_BLOCKS = 2    # blocks that must be delivered for the home points to count


def pickup_time(rack):
    """Seconds for a rack visit that finds a block."""
    return PICKUP + (UPPER_PICKUP_EXTRA if "Upper" in rack else 0.0)


# ------------------ SIMULATED ROBOT ------------------

class SimRobot:
    """
    The robot from main.py with the hardware taken out and a clock added.
    Every strategy drives one of these, so they all get the same timings, lift and scoring.
    """

    def __init__(self, boxes, time_limit=300, verbose=False):
        """
        Args:
            boxes: {rack node: bay node} for every rack holding a block, e.g. {"LowerRackA6": "Blue"}.
                   Stands in for the distance sensor (is there a block?) and the colour sensor (which bay?).
                   On the robot the colour sensor returned "<Colour>Junction" and the last stretch into
                   the bay was a timed drive; here the bay nodes in maze_map stand in for that.
            time_limit: Seconds in a run. 300 is the real robot; 600 is the same as a robot twice as fast.
            verbose: Print the clock at each event.
        """
        self._boxes = dict(boxes)   # hidden: a strategy only learns what is in a rack by checking it
        self.time_limit = time_limit
        self.verbose = verbose

        self.node = "BoxInside"
        self.heading = 0            # leaves the start box facing north
        self.lift_up = True         # main.py raises the lift before the run starts
        self.t = 0.0
        self.score = 0
        self.delivered = 0
        self.home = False           # got back to the start box in time
        self.found = {}             # {rack: True/False} for every rack checked so far (True = it held a block)

    def log(self, event):
        if self.verbose:
            print(f"{self.t:6.1f} s  {event}")

    def drive_to(self, destination):
        dt, self.heading = drive_time(self.node, self.heading, destination)
        self.t += dt
        self.node = destination

    def lift_wait(self, rack):
        """Seconds spent moving the lift on arrival: lower racks need it up, upper racks need it down."""
        if "Lower" in rack and not self.lift_up:  return LIFT_RAISE
        if "Upper" in rack and self.lift_up:      return LIFT_LOWER
        return 0.0

    def time_to_reach(self, rack):
        """Seconds from now until the robot is ready to check a rack: the drive plus any lift wait."""
        return drive_time(self.node, self.heading, rack)[0] + self.lift_wait(rack)

    def round_trip_time(self, rack, bay):
        """Seconds from now to reach a rack, pick up a block there, deliver it to a bay and get home."""
        return (self.time_to_reach(rack) + pickup_time(rack)
                + drive_time(rack, 2, bay)[0] + DROP_OFF + drive_time(bay, 0, "BoxInside")[0])

    def worst_case_time(self, rack):
        """
        Seconds from now to check a rack and get home, if it turns out to hold a block
        for whichever bay takes longest.
        """
        return max(self.round_trip_time(rack, bay) for bay in bay_nodes)

    def has_time_for(self, rack):
        """True while a full pickup, the longest delivery and the trip home would still fit in the time left."""
        return self.t + self.worst_case_time(rack) <= self.time_limit

    def blocks_found_in_row(self, rack):
        """How many blocks have been found so far in the same row as this rack."""
        row = rack[:-1]             # "LowerRackA6" -> "LowerRackA"
        return sum(found for checked, found in self.found.items() if checked[:-1] == row)

    def check_rack(self, rack, return_to_rack=False):
        """
        Drive to a rack and check it. If it holds a block, pick it up and deliver it to its bay.

        Args:
            rack: Rack node to check (string)
            return_to_rack: Drive back to the rack after a drop-off, as main.py did.
                            Otherwise the robot stays at the bay.
        """
        self.drive_to(rack)
        self.log(f"arrive {rack}")

        if self.lift_wait(rack):
            self.t += self.lift_wait(rack)
            self.lift_up = "Lower" in rack
            self.log("lift raised" if self.lift_up else "lift lowered")

        bay = self._boxes.pop(rack, None)
        self.found[rack] = bay is not None

        if bay is None:
            self.t += EMPTY_CHECK
            # main.py turns to face north after an empty check, or south at the two dead ends
            self.heading = 2 if rack in ("UpperRackA6", "UpperRackB1") else 0
            self.log("empty")
            return

        self.t += pickup_time(rack)
        self.heading = 2            # main.py turns to face south after a pickup
        self.log(f"picked up, leaving for {bay}")

        self.drive_to(bay)
        self.log(f"arrive {bay}")

        self.t += DROP_OFF
        self.heading = 0            # comes out of the bay facing back up the stub
        self.lift_up = False
        if self.t <= self.time_limit:
            self.delivered += 1
            self.score += BLOCK_POINTS
            self.log(f"dropped off, score {self.score}")
        else:
            self.log("dropped off too late to count")

        if return_to_rack:
            self.drive_to(rack)
            self.log(f"back at {rack}")

    def go_home(self):
        """Drive back to the start box. Scores the home points if it is in time and enough blocks were delivered."""
        self.drive_to("BoxInside")
        self.home = self.t <= self.time_limit
        if self.home and self.delivered >= HOME_MIN_BLOCKS:
            self.score += HOME_POINTS
        self.log(f"home, score {self.score}")

    def observe(self):
        """
        What the learner sees when it has to choose. Nothing in it says where the unfound blocks are.

        Returns:
            List of numbers, in this order:
            - where the robot is: one flag per node in decision_nodes
            - whether the lift is up: one flag
            - time left in the run, divided by TIME_SCALE
            - what is known about each rack in rack_nodes: three flags (unchecked, empty, held a block)
        """
        position = [1.0 if self.node == node else 0.0 for node in decision_nodes]
        lift = [1.0 if self.lift_up else 0.0]
        time_left = [max(self.time_limit - self.t, 0.0) / TIME_SCALE]

        racks = []
        for rack in rack_nodes:
            if rack not in self.found:
                racks += [1.0, 0.0, 0.0]    # unchecked
            elif self.found[rack]:
                racks += [0.0, 0.0, 1.0]    # held a block
            else:
                racks += [0.0, 1.0, 0.0]    # empty

        return position + lift + time_left + racks

    def valid_choices(self):
        """
        Which choices the learner is allowed to make now.

        Returns:
            List of True/False: one per rack in rack_nodes (True if it has not been checked yet),
            then one for going home, which is always allowed.
        """
        return [rack not in self.found for rack in rack_nodes] + [True]


# ------------------ STRATEGIES ------------------
# Each one drives a SimRobot until the run is over. None of them can see where the blocks are:
# they only know what the robot has found in the racks it has checked.

def fixed_order(robot):
    """
    Strategy 1: what the real robot did (main.py).
    Check the racks in a fixed order and drive back to the rack after every drop-off.
    It never heads home early: it only goes home once every rack has been checked.
    """
    for rack in rack_nodes:
        robot.check_rack(rack, return_to_rack=True)
        if robot.t >= robot.time_limit:
            robot.log("time up")
            return
    robot.go_home()


def nearest_first(robot):
    """
    Strategy 2: always go to the unchecked rack that is quickest to reach from where the robot is now,
    counting drive time and any lift wait. After a drop-off it stays at the bay and chooses from there.
    It only considers racks where a full pickup, the longest delivery and the trip home would still fit
    in the time left, and heads home when no rack fits.
    """
    while True:
        racks = [rack for rack in rack_nodes if rack not in robot.found and robot.has_time_for(rack)]
        if not racks:
            break
        robot.check_rack(min(racks, key=robot.time_to_reach))
    robot.go_home()


def nearest_first_counting(robot):
    """
    Strategy 3: nearest first, but it counts. Every row holds two blocks, so once both blocks in a row
    have been found it skips the rest of that row. Same go-home rule as strategy 2.
    """
    while True:
        racks = [rack for rack in rack_nodes
                 if rack not in robot.found and robot.blocks_found_in_row(rack) < BLOCKS_PER_ROW
                 and robot.has_time_for(rack)]
        if not racks:
            break
        robot.check_rack(min(racks, key=robot.time_to_reach))
    robot.go_home()


def cheat(robot):
    """
    Not a fair strategy: it is told where the blocks are. It goes straight to the nearest block it
    still has time to deliver and get home from, and heads home when there is none.
    This is the ceiling: it shows how much there is to win by searching better.
    """
    while True:
        # robot._boxes is the hidden layout, which the real strategies never look at
        racks = [rack for rack in rack_nodes if rack in robot._boxes
                 and robot.t + robot.round_trip_time(rack, robot._boxes[rack]) <= robot.time_limit]
        if not racks:
            break
        robot.check_rack(min(racks, key=robot.time_to_reach))
    robot.go_home()


def run(strategy, boxes, time_limit=300, verbose=False):
    """
    Run one strategy on one layout.

    Args:
        strategy: fixed_order, nearest_first, nearest_first_counting, cheat or learned
        boxes: {rack node: bay node} for every rack holding a block
        time_limit: Seconds in the run
        verbose: Print the clock at each event

    Returns:
        The robot at the end of the run. Its score is robot.score.
    """
    robot = SimRobot(boxes, time_limit, verbose)
    strategy(robot)
    return robot


# ------------------ LAYOUTS ------------------

TEST_SEED = 0          # fixes the test layouts, so every strategy is scored on exactly the same set
TEST_LAYOUTS = 1000


def random_layout(rng):
    """
    A random block layout: two blocks in each rack row, eight in total, two of each colour.

    Args:
        rng: A random.Random to draw from

    Returns:
        {rack node: bay node} for the eight racks holding a block
    """
    racks = [rack for row in rack_rows for rack in rng.sample(row, BLOCKS_PER_ROW)]
    colours = bay_nodes * 2
    rng.shuffle(colours)
    return dict(zip(racks, colours))


def make_test_layouts():
    """
    The fixed set of layouts every strategy is scored on, the trained one included.
    Train on fresh layouts from random_layout, never on these.
    """
    rng = random.Random(TEST_SEED)
    return [random_layout(rng) for _ in range(TEST_LAYOUTS)]


# ------------------ LEARNING ------------------

TRAIN_TIME_LIMITS = (250, 950)   # every training run gets a random time limit in this range (seconds)
TRAIN_STEPS = 3_000_000          # choices the learner makes in total during training
MODEL_FILE = "rack_policy_learning_rate"       # the trained model is saved here, with .zip added to the name


class RackEnv(gym.Env):
    """
    The simulated robot behind the Gymnasium interface, so a training library can drive it.
    Each episode is one run, on a fresh random layout with a random time limit.
    """

    def __init__(self):
        n = len(SimRobot({}).observe())
        # Every number is a 0/1 flag except time left, which goes a little above 1 at the longest time limits
        self.observation_space = spaces.Box(0.0, TRAIN_TIME_LIMITS[1] / TIME_SCALE, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(rack_nodes) + 1)     # 24 racks + go home
        self.rng = random.Random()

    def reset(self, seed=None, options=None):
        """Start a new run. Returns (observation, info)."""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        time_limit = self.rng.uniform(*TRAIN_TIME_LIMITS)
        self.robot = SimRobot(random_layout(self.rng), time_limit)
        return np.array(self.robot.observe(), dtype=np.float32), {}

    def step(self, action):
        """
        Make one choice: check a rack, or go home.
        Returns (observation, reward, run over, cut short, info).
        The reward is the points just scored, counted in blocks: 1 for a delivery, 1 for getting home.
        """
        before = self.robot.score
        if action == GO_HOME:
            self.robot.go_home()
            done = True
        else:
            self.robot.check_rack(rack_nodes[action])
            done = self.robot.t >= self.robot.time_limit
        reward = (self.robot.score - before) / BLOCK_POINTS
        return np.array(self.robot.observe(), dtype=np.float32), reward, done, False, {}

    def action_masks(self):
        """Which choices are allowed now. MaskablePPO asks for this before every choice."""
        return np.array(self.robot.valid_choices())


def train():
    """Train a new model on fresh random layouts, save it to MODEL_FILE and return it."""
    # device="cpu": a network this small trains about four times faster on the CPU than on the GPU
    model = MaskablePPO("MlpPolicy", RackEnv(), gamma=1.0, verbose=1, device="cpu",learning_rate=lambda remaining: 3e-4 * remaining)
    print(model.policy)    # the network's actual PyTorch layers
    model.learn(total_timesteps=TRAIN_STEPS)
    model.save(MODEL_FILE)
    return model


model = None           # the trained model that the learned strategy uses; set in main


def learned(robot):
    """
    Strategy 4: the trained model chooses which rack to check next and when to go home.
    It is given only what robot.observe() shows, the same as in training.
    """
    while robot.t < robot.time_limit:
        obs = np.array(robot.observe(), dtype=np.float32)
        choice, _ = model.predict(obs, action_masks=np.array(robot.valid_choices()), deterministic=True)
        if choice == GO_HOME:
            robot.go_home()
            return
        robot.check_rack(rack_nodes[int(choice)])
    robot.log("time up")


# ------------------ MAIN ------------------

if __name__ == "__main__":
    # A model that is already saved is loaded, never trained over.
    # To train a new one, give MODEL_FILE a new name (or delete the saved .zip file).
    if os.path.exists(MODEL_FILE + ".zip"):
        model = MaskablePPO.load(MODEL_FILE, device="cpu")
        print(f"loaded {MODEL_FILE}.zip, not retraining")
    else:
        model = train()
    layouts = make_test_layouts()

    for time_limit in (300, 600, 900):
        print(f"Time limit {time_limit} s, {len(layouts)} layouts")
        for strategy in (fixed_order, nearest_first, nearest_first_counting, learned, cheat):
            robots = [run(strategy, boxes, time_limit) for boxes in layouts]
            score = sum(robot.score for robot in robots) / len(robots)
            delivered = sum(robot.delivered for robot in robots) / len(robots)
            checked = sum(len(robot.found) for robot in robots) / len(robots)
            home = 100 * sum(robot.home for robot in robots) / len(robots)
            print(f"  {strategy.__name__:<24} score {score:5.1f}   blocks {delivered:4.2f}   "
                  f"racks checked {checked:4.1f}   home in time {home:5.1f}%")

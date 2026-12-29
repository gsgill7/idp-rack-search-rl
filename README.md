
# Learning a rack-search strategy for a warehouse robot

Our Cambridge IDP robot had to find blocks hidden in racks and deliver them against the clock. In the competition it checked the racks in a fixed order. Here a policy trained with reinforcement learning (PPO) chooses which rack to check next, in a simulator built from [the robot's own navigation code](https://github.com/gsgill7/IDP).

**Result:** the learned policy scores about a third more than the fixed order (85.2 against 63.8 points on average). It matches the best rule I could write by hand (85.0) without being given it, and is slightly ahead of it at the real robot's five-minute limit.

https://github.com/user-attachments/assets/65e812da-80e7-449b-9ad4-710b5fb4506d

![Average score against time limit](score_vs_time_limit.png)

## Results

Average score over 1,000 random layouts.

| Strategy | 300 s | 600 s | 900 s | Average, 250 to 950 s |
| --- | --- | --- | --- | --- |
| Fixed order (the real robot) | 31.1 | 62.2 | 90.0 | 63.8 |
| Nearest first | 50.0 | 79.8 | 106.7 | 81.4 |
| Nearest first, counting (skips finished rows) | 51.3 | 88.7 | 115.2 | 85.0 |
| **Learned (PPO)** | **52.8** | **88.9** | **115.0** | **85.2** |
| Ceiling (told where the blocks are) | 60.0 | 90.0 | 120.0 | 91.2 |

300 s is the real robot. The longer limits stand in for a faster one. The last column averages the fifteen time limits on the chart, 250 to 950 s in steps of 50.

- **Fixed order** is the competition code: a set sequence of racks, a drive back to the same rack after every delivery, and no trip home.
- **Nearest first** checks the nearest unchecked position, and heads home once there is no time left to fetch another block and still get back.
- **Nearest first, counting** does the same, and skips the rest of a row once both its blocks are found. It is the best rule I could write by hand.
- **Learned** is the trained policy.
- **Ceiling** is told where the blocks are and fetches the nearest one each time. It is not a real strategy. It shows how much is left to gain.

## Where the gain comes from

Averaged over all the time limits, the learned policy is 21.4 points ahead of the fixed order.

- **14.1 of those points are the start-box bonus.** The competition code never headed home, so it never scored it. Any strategy that watches the clock gets this.
- **7.2 points are extra blocks:** about half a block more per run (4.74 against 4.26). This is the part that comes from searching better.

At the real robot's 300 s, 12.8 of the 21.7 points are the bonus.

Most of the gain needs no learning. Heading home in time and taking the nearest rack reaches 81.4. Skipping finished rows adds the last 3.6 points, and that is the step the policy found for itself.

## How it works

- **Task:** 8 blocks hidden in 24 rack positions, two per row. 15 points per delivery, and 15 for being back in the start box when time runs out, if at least two blocks were delivered. Points that do not depend on the search order are left out.
- **Simulator:** the robot's map and route-finding code, with timings measured from a video of the competition run.
- **What sets the pace:** the lift. The controller could only drive one motor at a time, so the robot stands still whenever the lift moves. A pickup takes 24 s and a drop-off 11 s, against 8 s to check an empty position. That is why only two or three blocks fit into 300 s.
- **Policy sees:** where the robot is, the lift position, time left, and what it has found at each position so far.
- **Policy chooses:** which position to check next, or to go home.
- **Training:** `MaskablePPO`, 3 million steps, random layouts and time limits from 250 to 950 s. The learning rate falls steadily to zero over the run. Holding it constant gave 84.3 on average instead of 85.2.

## What it learned

- **Skips a row once both its blocks are found:** 99.9% of the time. It was never told there are two per row.
- **Searches close to nearest-first:** 94.5% of its choices are within 3 s of the nearest useful position.
- **Gambles at the end:** it goes for one more block where the hand-written rule heads home. At 300 s that gets it 2.67 blocks against 2.42, at the cost of missing the start box in 15% of runs (6% across all time limits).

## Limits

- Simulation only. The policy has not been run on the robot.
- Timings come from one video, and a few are estimates, including everything on the ramp and the upper level.
- Across the whole range it is level with the best hand-written rule, not ahead of it. Its edge is at the shorter time limits.
- Each model was trained once. There are no repeat runs to show how much the score moves from one training run to the next.
- Routes are chosen by driving time without counting turns. Counting them would shorten 8 of the 3,248 possible routes, by 2 s each.
- The ceiling fetches the nearest block each time, which is not always the best order. A full search of the orders scores 90.3 at 600 s against its 90.0.

## Files

- `main_training.py`: the simulated robot, the hand-written strategies, the training environment and the training itself.
- `navigation.py`: the robot's map and route-finding, with the timings added.
- `results.py`: scores every strategy on the 1,000 test layouts, prints the tables and draws the chart.
- `visualise.py` and `visualiser_template.html`: build `visualiser.html`, a replay of sample runs. Download it and open it in a browser.
- `rack_policy_learning_rate.zip`: the trained model.
- `rack_policy.zip`: the earlier model with a constant learning rate. Set `MODEL_FILE = "rack_policy"` in `main_training.py` to score it.

## Running it

```
pip install sb3-contrib gymnasium matplotlib

python main_training.py   # scores at 300, 600 and 900 s (trains first if no model is saved, about 25 minutes)
python results.py         # tables and chart
python visualise.py       # replay page
```

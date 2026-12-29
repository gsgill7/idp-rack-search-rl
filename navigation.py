from functools import lru_cache

# ------------------ GRAPH NAVIGATION ------------------

# Map[node][neighbor] = direction (0=N, 1=E, 2=S, 3=W)
maze_map = {
    "BoxInside": {"BoxEntrance": 0},
    "BoxEntrance": {"BoxJunction": 0, "BoxInside": 2},
    "BoxJunction": {"YellowJunction": 1, "BoxEntrance": 2, "GreenJunction": 3},
    "GreenJunction": {"BoxJunction": 1, "Green": 2, "BlueJunction": 3},
    "Green": {"GreenJunction": 0},
    "BlueJunction": {"LowerRackA6": 0, "GreenJunction": 1, "Blue": 2},
    "Blue": {"BlueJunction": 0},
    "YellowJunction": {"RedJunction": 1, "Yellow": 2, "BoxJunction": 3},
    "Yellow": {"YellowJunction": 0},
    "RedJunction": {"LowerRackB1": 0, "YellowJunction": 3, "Red": 2},
    "Red": {"RedJunction": 0},
    "LowerRackA6": {"LowerRackA5": 0, "BlueJunction": 2},
    "LowerRackA5": {"LowerRackA4": 0, "LowerRackA6": 2},
    "LowerRackA4": {"LowerRackA3": 0, "LowerRackA5": 2},
    "LowerRackA3": {"LowerRackA2": 0, "LowerRackA4": 2},
    "LowerRackA2": {"LowerRackA1": 0, "LowerRackA3": 2},
    "LowerRackA1": {"LeftCross": 0, "LowerRackA2": 2},
    "LeftCross": {"BackLeftTurn": 0, "LowerRackA1": 2},
    "BackLeftTurn": {"LowerRamp": 1, "LeftCross": 2},
    "LowerRackB1": {"LowerRackB2": 0, "RedJunction": 2},
    "LowerRackB2": {"LowerRackB3": 0, "LowerRackB1": 2},
    "LowerRackB3": {"LowerRackB4": 0, "LowerRackB2": 2},
    "LowerRackB4": {"LowerRackB5": 0, "LowerRackB3": 2},
    "LowerRackB5": {"LowerRackB6": 0, "LowerRackB4": 2},
    "LowerRackB6": {"RightCross": 0, "LowerRackB5": 2},
    "RightCross": {"BackRightTurn": 0, "LowerRackB6": 2},
    "BackRightTurn": {"RightCross": 2, "LowerRamp": 3},
    "LowerRamp": {"BackRightTurn": 1, "UpperRamp": 2, "BackLeftTurn": 3},
    "UpperRamp": {"LowerRamp": 0, "UpperRightTurn": 1, "UpperLeftTurn": 3},
    "UpperRightTurn": {"UpperRackB6": 0, "UpperRamp": 3},
    "UpperRackB6": {"UpperRackB5": 0, "UpperRightTurn": 2},
    "UpperRackB5": {"UpperRackB4": 0, "UpperRackB6": 2},
    "UpperRackB4": {"UpperRackB3": 0, "UpperRackB5": 2},
    "UpperRackB3": {"UpperRackB2": 0, "UpperRackB4": 2},
    "UpperRackB2": {"UpperRackB1": 0, "UpperRackB3": 2},
    "UpperRackB1": {"UpperRackB2": 2},
    "UpperLeftTurn": {"UpperRackA1": 0, "UpperRamp": 1},
    "UpperRackA1": {"UpperRackA2": 0, "UpperLeftTurn": 2},
    "UpperRackA2": {"UpperRackA3": 0, "UpperRackA1": 2},
    "UpperRackA3": {"UpperRackA4": 0, "UpperRackA2": 2},
    "UpperRackA4": {"UpperRackA5": 0, "UpperRackA3": 2},
    "UpperRackA5": {"UpperRackA6": 0, "UpperRackA4": 2},
    "UpperRackA6": {"UpperRackA5": 2}
}

def find_shortest_path(start_node, end_node):
    """
    Find the quickest path between two nodes using Dijkstra's algorithm.
    Edges are weighted by edge_time; turns are not counted when choosing the route.

    Args:
        start_node: Starting node name (string)
        end_node: Destination node name (string)
    
    Returns:
        List of node names representing the quickest path, or None if no path exists
    """
    if start_node not in maze_map:
        print(f"Error: Start node '{start_node}' not found in maze map")
        return None
    
    if end_node not in maze_map and end_node not in [neighbor for neighbors in maze_map.values() for neighbor in neighbors]:
        print(f"Error: End node '{end_node}' not found in maze map")
        return None
    
    # Initialize distances and previous nodes
    distances = {node: float('inf') for node in maze_map}
    distances[start_node] = 0
    # Allow previous to hold either None or a node name string for type checkers
    try:
        from typing import Dict, Optional  # type: ignore
        previous: Dict[str, Optional[str]] = {node: None for node in maze_map}
    except Exception:
        # typing may not be available in MicroPython at runtime; fall back without annotation
        previous = {node: None for node in maze_map}
    unvisited = set(maze_map.keys())
    
    # Add end_node to unvisited if it's not already in maze_map
    if end_node not in maze_map:
        distances[end_node] = float('inf')
        previous[end_node] = None
        unvisited.add(end_node)
    
    while unvisited:
        # Find unvisited node with minimum distance
        # (ties go to the name that sorts first, so the same route is picked on every run)
        current = min(unvisited, key=lambda node: (distances[node], node))
        
        # If we reached the destination or no path exists
        if current == end_node or distances[current] == float('inf'):
            break
        
        unvisited.remove(current)
        
        # Check all neighbors of current node
        if current in maze_map:
            for neighbor in maze_map[current]:
                if neighbor in unvisited:
                    # Each edge is weighted by its drive time, so the route is the quickest and not the fewest steps
                    alt_distance = distances[current] + edge_time(current, neighbor)
                    
                    if alt_distance < distances[neighbor]:
                        distances[neighbor] = alt_distance
                        previous[neighbor] = current
    
    # Reconstruct path
    if distances[end_node] == float('inf'):
        print(f"No path found from '{start_node}' to '{end_node}'")
        return None
    
    path = []
    current = end_node
    while current is not None:
        path.insert(0, current)
        current = previous[current]
    
    #print(f"Shortest path from '{start_node}' to '{end_node}': {path}")
    #print(f"Path length: {len(path) - 1} steps")
    
    return path

def relative_turn(current_dir, new_dir):
    """
    Calculate the relative turn needed to go from current_dir to new_dir.
    
    Args:
        current_dir: Current direction (0=N, 1=E, 2=S, 3=W)
        new_dir: New direction (0=N, 1=E, 2=S, 3=W)
    
    Returns:
        +1 for right turn, -1 for left turn, 2 for U-turn, 0 for straight
    """
    diff = (new_dir - current_dir) % 4
    if diff == 1:  return +1   # turn right
    if diff == 3:  return -1   # turn left
    if diff == 2:  return  2   # U-turn
    return 0                   # straight

# ------------------ TIMING ------------------

# Seconds to drive one step of the map, not counting turns.
JUNCTION_ROW = 3.0     # between neighbouring junctions on the bay row (measured from the video)
LONG_STRAIGHT = 5.0    # corner junction to the first lower rack position (measured on the left, assumed the same on the right)
BAY_STUB = 3.0         # junction into its drop-off bay (worked out: rack to yellow bay took 21 s = 5 + 3*3 + 2 turns + 3)
RACK_STEP = 1.5        # between neighbouring rack positions (estimate)
SHORT_STEP = 1.5       # start box, back crosses, upper corner to its first rack position (estimate)
BACK_STRAIGHT = 5.0    # back corner to the ramp (estimate)
RAMP = 8.0             # the ramp itself (estimate)
UPPER_STRAIGHT = 3.0   # ramp to an upper corner (estimate)

BAYS = {"Red", "Yellow", "Green", "Blue"}

def edge_time(a, b):
    """
    Time to drive one step between two neighbouring nodes, not counting any turn.

    Args:
        a: Node the step starts from (string)
        b: Neighbouring node the step ends at (string)

    Returns:
        Seconds for the step. The same in both directions.
    """
    if b not in maze_map.get(a, {}):
        raise ValueError(f"'{a}' and '{b}' are not neighbours in the maze map")

    nodes = {a, b}
    junctions = [node for node in nodes if node.endswith("Junction")]
    racks = [node for node in nodes if "Rack" in node]

    if nodes & BAYS:                         return BAY_STUB
    if len(junctions) == 2:                  return JUNCTION_ROW
    if junctions and racks:                  return LONG_STRAIGHT
    if len(racks) == 2:                      return RACK_STEP
    if nodes == {"LowerRamp", "UpperRamp"}:  return RAMP
    if "LowerRamp" in nodes:                 return BACK_STRAIGHT
    if "UpperRamp" in nodes:                 return UPPER_STRAIGHT
    return SHORT_STEP

TURN = 2.0             # seconds for a turn at a node (measured from the video)

def path_time(path, heading):
    """
    Time to drive a path, counting a turn wherever the direction of travel changes.

    Args:
        path: List of node names, as returned by find_shortest_path
        heading: Direction the robot faces at the start (0=N, 1=E, 2=S, 3=W)

    Returns:
        (seconds for the whole path, heading at the end)
    """
    t = 0.0
    for a, b in zip(path, path[1:]):
        d = maze_map[a][b]          # direction of travel for this step
        if d != heading:
            t += TURN
            heading = d
        t += edge_time(a, b)
    return t, heading

@lru_cache(maxsize=None)
def drive_time(start_node, heading, end_node):
    """
    Time to drive from one node to another along the quickest path.
    This is the travel-time table: each (start, heading, end) is worked out once and then remembered.

    Args:
        start_node: Starting node name (string)
        heading: Direction the robot faces at the start (0=N, 1=E, 2=S, 3=W)
        end_node: Destination node name (string)

    Returns:
        (seconds for the drive, heading on arrival)
    """
    return path_time(find_shortest_path(start_node, end_node), heading)

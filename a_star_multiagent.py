# cbs_multiagent.py
import numpy as np
import heapq
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random
from collections import defaultdict, deque

# -------------------------
# Environment / helpers
# -------------------------
def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def edge_collision_free_grid(p1, p2, maze):
    """Robust Bresenham supercover used elsewhere (not needed for grid moves here)."""
    # For 8-connected single-step moves we only need to ensure target is free.
    # This function is left here if you adapt to continuous moves.
    return True

# -------------------------
# Low-level A* (time-expanded) with constraints
# -------------------------
def a_star_time(maze, start, goal, constraints, max_time=200):
    """
    A* in (x,y,t) space that respects:
      - vertex constraints: set of (x,y,t) disallowed
      - edge constraints: set of ((x1,y1),(x2,y2),t) disallowed meaning moving from x1->x2 at time t is forbidden
    Returns path as list of positions [(x,y), ...] indexed by time (t=0..T)
    """
    rows, cols = maze.shape
    start = tuple(start)
    goal = tuple(goal)

    def in_bounds(p):
        x,y = p
        return 0 <= x < rows and 0 <= y < cols

    # constraint lookup helpers
    vertex_constraints = set()   # (x,y,t)
    edge_constraints = set()     # ( (x1,y1), (x2,y2), t )
    for c in constraints:
        if c['type'] == 'vertex':
            vertex_constraints.add((c['pos'][0], c['pos'][1], c['t']))
        else:
            a,b,t = c['edge'][0], c['edge'][1], c['t']
            edge_constraints.add(( (a[0],a[1]), (b[0],b[1]), t ))

    # A* node will be (x,y,t)
    start_node = (start[0], start[1], 0)
    goal_pos = (goal[0], goal[1])

    # priority queue
    open_heap = []
    heapq.heappush(open_heap, (heuristic(start, goal_pos), 0, start_node))
    came_from = {}   # (x,y,t) -> parent (x,y,t-1)
    cost_so_far = {start_node: 0}

    visited = set()

    while open_heap:
        f, _, current = heapq.heappop(open_heap)
        x,y,t = current

        # If exceeds max_time, skip
        if t > max_time:
            continue

        # Success: reached goal position; but ensure we can "stay" at goal for future timesteps
        if (x,y) == goal_pos:
            # Reconstruct path (positions only)
            path = []
            node = current
            while node in came_from or node == start_node:
                path.append((node[0], node[1]))
                if node == start_node:
                    break
                node = came_from[node]
            path.reverse()
            return path

        # Expand neighbors: 8-connected plus wait
        moves = [(0,0),(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)]
        for dx,dy in moves:
            nx, ny = x + dx, y + dy
            nt = t + 1
            if not in_bounds((nx,ny)):
                continue
            if maze[nx, ny] != 0:
                continue

            # Check vertex constraint at nt
            if (nx, ny, nt) in vertex_constraints:
                continue
            # Check edge constraint for move current -> next at time t (moving during time t -> t+1)
            if ((x,y), (nx,ny), t) in edge_constraints:
                continue
            # Also avoid being in same (x,y,t) as other agent by constraints already encoded.

            neighbor = (nx, ny, nt)
            new_cost = cost_so_far[current] + distance((x,y),(nx,ny))
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + heuristic((nx,ny), goal_pos)
                heapq.heappush(open_heap, (priority, random.random(), neighbor))
                came_from[neighbor] = current

        # Note: do not revisit identical (x,y,t) states redundantly

    return None

def heuristic(a, b):
    # admissible Manhattan (works with 8-neigh too)
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

# -------------------------
# Conflict detection
# -------------------------
def detect_first_conflict(paths):
    """
    paths: list of lists of (x,y) positions (time-indexed)
    returns either None or (agent_i, agent_j, time, type, details)
    type: 'vertex' with details = (pos)
          'edge'   with details = (pos_i_t, pos_i_t1, pos_j_t, pos_j_t1)
    """
    num_agents = len(paths)
    max_t = max(len(p) for p in paths)
    for t in range(max_t):
        # vertex conflicts
        occ = {}
        for i in range(num_agents):
            pos = paths[i][t] if t < len(paths[i]) else paths[i][-1]  # wait at goal
            if pos in occ:
                return (i, occ[pos], t, 'vertex', pos)
            occ[pos] = i
        # edge conflicts (swap)
        for i in range(num_agents):
            pos_i_t = paths[i][t] if t < len(paths[i]) else paths[i][-1]
            pos_i_t1 = paths[i][t+1] if t+1 < len(paths[i]) else paths[i][-1]
            for j in range(i+1, num_agents):
                pos_j_t = paths[j][t] if t < len(paths[j]) else paths[j][-1]
                pos_j_t1 = paths[j][t+1] if t+1 < len(paths[j]) else paths[j][-1]
                if pos_i_t == pos_j_t1 and pos_j_t == pos_i_t1:
                    return (i, j, t+1, 'edge', (pos_i_t, pos_i_t1, pos_j_t, pos_j_t1))
    return None

# -------------------------
# High-level CBS
# -------------------------
def compute_initial_paths(maze, agents):
    paths = []
    for a in agents:
        p = a_star_time(maze, a['start'], a['goal'], constraints=[], max_time=200)
        if p is None:
            raise RuntimeError(f"No path for agent {a}")
        paths.append(p)
    return paths

def cbs(maze, agents, max_iter=1000):
    """
    agents: list of dicts {'start':(x,y),'goal':(x,y)}
    returns: paths list-of-lists
    """
    # Node: (cost, id, constraints_list, paths)
    # constraints_list: list of dicts like {'type':'vertex','pos':(x,y),'t':t} or {'type':'edge','edge':((x1,y1),(x2,y2)),'t':t}
    root_constraints = []
    root_paths = []
    for a in agents:
        p = a_star_time(maze, a['start'], a['goal'], root_constraints, max_time=300)
        if p is None:
            return None
        root_paths.append(p)
    root_cost = sum(len(p) for p in root_paths)

    open_heap = []
    heapq.heappush(open_heap, (root_cost, 0, root_constraints, root_paths))
    node_id = 1
    it = 0

    while open_heap and it < max_iter:
        it += 1
        cost, _, constraints, paths = heapq.heappop(open_heap)
        conflict = detect_first_conflict(paths)
        if conflict is None:
            return paths  # conflict-free set
        # unpack conflict
        i, j, t, ctype, details = conflict

        # Generate two child nodes, each adding a constraint forbidding the conflicting action for one agent
        children = []
        if ctype == 'vertex':
            pos = details
            # child 1: forbid agent i being at pos at time t
            c1 = list(constraints) + [{'type':'vertex','pos':pos,'t':t}]
            # child 2: forbid agent j being at pos at time t
            c2 = list(constraints) + [{'type':'vertex','pos':pos,'t':t}]
            # replan agent i for c1, agent j for c2
            # For each child, only replan the constrained agent to save time
            # child 1 (replan agent i)
            new_paths1 = list(paths)
            p_i = a_star_time(maze, agents[i]['start'], agents[i]['goal'], c1, max_time=400)
            if p_i is not None:
                new_paths1[i] = p_i
                new_cost1 = sum(len(p) for p in new_paths1)
                children.append((new_cost1, c1, new_paths1, i))
            # child 2 (replan agent j)
            new_paths2 = list(paths)
            p_j = a_star_time(maze, agents[j]['start'], agents[j]['goal'], c2, max_time=400)
            if p_j is not None:
                new_paths2[j] = p_j
                new_cost2 = sum(len(p) for p in new_paths2)
                children.append((new_cost2, c2, new_paths2, j))

        elif ctype == 'edge':
            # details = (pos_i_t, pos_i_t1, pos_j_t, pos_j_t1)
            pos_i_t, pos_i_t1, pos_j_t, pos_j_t1 = details
            # forbid edge for agent i at time t: moving pos_i_t -> pos_i_t1 at time t
            e1 = {'type':'edge','edge':(pos_i_t, pos_i_t1),'t':t}
            e2 = {'type':'edge','edge':(pos_j_t, pos_j_t1),'t':t}
            c1 = list(constraints) + [e1]
            c2 = list(constraints) + [e2]

            new_paths1 = list(paths)
            p_i = a_star_time(maze, agents[i]['start'], agents[i]['goal'], c1, max_time=400)
            if p_i is not None:
                new_paths1[i] = p_i
                new_cost1 = sum(len(p) for p in new_paths1)
                children.append((new_cost1, c1, new_paths1, i))

            new_paths2 = list(paths)
            p_j = a_star_time(maze, agents[j]['start'], agents[j]['goal'], c2, max_time=400)
            if p_j is not None:
                new_paths2[j] = p_j
                new_cost2 = sum(len(p) for p in new_paths2)
                children.append((new_cost2, c2, new_paths2, j))
        # push children onto open
        for cst_cost, cst_list, cst_paths, which in children:
            heapq.heappush(open_heap, (cst_cost, node_id, cst_list, cst_paths))
            node_id += 1

    return None

# -------------------------
# Example usage & animation
# -------------------------
# Maze (same as you used)
maze = np.zeros((20,20))
maze[5:15, 10] = 1
maze[10,10] = 0
maze[12, 3:17] = 1
maze[12, 8] = 0
maze[3:5, 3:5] = 1
maze[7:9, 15:18] = 1
maze[16:18, 5:7] = 1

# Agents: B (4-10) example — choose 5 agents
agents = [
    {'start':(0,0),'goal':(19,19),'color':'red'},
    {'start':(19,0),'goal':(0,19),'color':'blue'},
    {'start':(0,19),'goal':(19,0),'color':'green'},
    {'start':(10,0),'goal':(10,19),'color':'orange'},
]

print("Planning initial CBS solution (may take a moment)...")
paths = cbs(maze, agents, max_iter=1000)
if paths is None:
    raise RuntimeError("CBS failed to find solution")

print("Solution found! Path lengths:", [len(p) for p in paths])

# Make all paths same length by letting agents wait at the goal
max_len = max(len(p) for p in paths)
for i,p in enumerate(paths):
    if len(p) < max_len:
        last = p[-1]
        paths[i] = p + [last]*(max_len - len(p))

# Visualization / animation
fig, ax = plt.subplots(figsize=(6,6))
ax.imshow(maze, cmap="gray_r")
ax.set_xticks([])
ax.set_yticks([])

agent_scatters = []
path_lines = []
colors = [a['color'] for a in agents]
for c in colors:
    s = ax.plot([], [], "o", color=c, markersize=8)[0]
    l = ax.plot([], [], "-", color=c, linewidth=2, alpha=0.6)[0]
    agent_scatters.append(s)
    path_lines.append(l)

explored_dummy = []  # we don't animate low-level explored nodes to keep it simple

def init_anim():
    for s,l in zip(agent_scatters,path_lines):
        s.set_data([],[])
        l.set_data([],[])
    return agent_scatters + path_lines

def update_anim(t):
    artists = []
    for i, (p, s, l) in enumerate(zip(paths, agent_scatters, path_lines)):
        pos = p[t] if t < len(p) else p[-1]
        s.set_data([pos[1]],[pos[0]])
        # plot history line
        hist = p[:t+1]
        xs, ys = zip(*hist)
        l.set_data(ys, xs)
        artists.extend([s,l])
    return artists

ani = animation.FuncAnimation(fig, update_anim, frames=len(paths[0]), interval=300,
                                blit=True, init_func=init_anim, repeat=False)

plt.show()
# ani.save("cbs_multiagent.gif", writer=animation.PillowWriter(fps=3))
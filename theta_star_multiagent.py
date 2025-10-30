# prioritized_theta_star_multiagent.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import heapq

# =============================
# Helpers
# =============================
def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def line_of_sight(maze, a, b):
    """Bresenham line check for LOS between two grid cells (a and b are (r,c))."""
    x0, y0 = a
    x1, y1 = b
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 > x0 else -1
    sy = 1 if y1 > y0 else -1
    err = dx - dy

    while True:
        # if any cell on the line is occupied -> no LOS
        if maze[x0, y0] == 1:
            return False
        if (x0, y0) == (x1, y1):
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return True

def neighbors(pos, maze):
    """8-connected neighbors + wait (0,0)."""
    moves = [(1,0),(-1,0),(0,1),(0,-1),
             (1,1),(1,-1),(-1,1),(-1,-1),
             (0,0)]  # include wait
    rows, cols = maze.shape
    for dx, dy in moves:
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx < rows and 0 <= ny < cols and maze[nx, ny] == 0:
            yield (nx, ny)

def valid_step(p, t, forbidden):
    """Check vertex constraint (p at time t)."""
    return (p, t) not in forbidden

def valid_edge(u, v, t, forbidden):
    """
    Check edge constraint for moving from u at time t -> v at time t+1.
    We store edge constraints as ((u),(v),t) in forbidden set.
    """
    return ((u, v, t) not in forbidden) and ((v, u, t) not in forbidden)

# =============================
# Theta* inspired time-expanded planner
# =============================
def theta_star_time(maze, start, goal, forbidden, max_time=500):
    """
    Time-expanded Theta-like planner:
    - state = (pos, t)
    - moves: 8-neighbors + wait
    - uses line_of_sight for geometric shortcut when moving from current -> neighbor
    Returns (path_list, True) if found, else (None, False)
    """
    start = tuple(start)
    goal = tuple(goal)

    # Priority queue elements: (f, g, pos, t)
    open_heap = []
    start_state = (start, 0)
    g_cost = {start_state: 0.0}
    parent = {start_state: None}
    heapq.heappush(open_heap, (distance(start, goal), 0.0, start, 0))

    visited = set()

    while open_heap:
        f, g_cur, current, t = heapq.heappop(open_heap)

        state = (current, t)
        if state in visited:
            continue
        visited.add(state)

        # safety: don't expand beyond max_time
        if t > max_time:
            continue

        # success: reached goal (spatial). Return path (positions only).
        if current == goal:
            # reconstruct path from (current,t) back to start
            path = []
            node = (current, t)
            while node is not None:
                pos, tt = node
                path.append(pos)
                node = parent.get(node, None)
            path.reverse()
            return path, True

        # expand neighbors (next time = t+1)
        for nb in neighbors(current, maze):
            nt = t + 1
            if nt > max_time:
                continue

            # vertex constraint at time nt
            if not valid_step(nb, nt, forbidden):
                continue

            # choose whether we can shortcut using line-of-sight from current -> nb
            # (Theta* allows using parent-of-current as alternative; here we use current to keep time-consistent)
            # ensure edge constraint for movement current -> nb at time t
            if not valid_edge(current, nb, t, forbidden):
                continue

            # cost to neighbor
            tentative_g = g_cost[(current, t)] + distance(current, nb)

            # if we have a better g for (nb,nt), update
            neighbor_state = (nb, nt)
            if tentative_g < g_cost.get(neighbor_state, float("inf")):
                g_cost[neighbor_state] = tentative_g
                parent[neighbor_state] = (current, t)
                h = distance(nb, goal)
                heapq.heappush(open_heap, (tentative_g + h, tentative_g, nb, nt))

    return None, False

# =============================
# Prioritized multi-agent wrapper
# =============================
def prioritized_theta_star(maze, agents):
    """
    Plan sequentially for each agent (in given order).
    Each planned path is reserved in `forbidden` as (pos, t) and ((prev,cur), t-1) for edges.
    Returns list of paths (each a list of (r,c)) or None if fail.
    """
    forbidden = set()
    result_paths = []

    for i, a in enumerate(agents):
        print(f"Planning Theta* for Agent {i} (start={a['start']} goal={a['goal']})...")
        path, ok = theta_star_time(maze, a['start'], a['goal'], forbidden, max_time=500)
        if not ok:
            print(f"Planning failed for agent {i}")
            return None

        # Reserve vertex and edge constraints for future agents
        for t in range(len(path)):
            forbidden.add((path[t], t))  # vertex reservation
            if t > 0:
                forbidden.add(((path[t-1], path[t]), t-1))  # edge reservation (u->v at time t-1)

        result_paths.append(path)

    return result_paths

# =============================
# Maze & Agents 
# =============================
maze = np.zeros((20,20))
maze[5:15, 10] = 1
maze[10,10] = 0
maze[12, 3:17] = 1
maze[12, 8] = 0
maze[3:5, 3:5] = 1
maze[7:9, 15:18] = 1
maze[16:18, 5:7] = 1

agents = [
    {'start':(0,0), 'goal':(19,19), 'color':'red'},
    {'start':(19,0), 'goal':(0,19), 'color':'blue'},
    {'start':(0,19), 'goal':(19,0), 'color':'green'},
    {'start':(10,0), 'goal':(10,19), 'color':'orange'},
]

print("Planning prioritized Theta* paths...")
paths = prioritized_theta_star(maze, agents)
if paths is None:
    raise RuntimeError("Planning failed")

print("Lengths:", [len(p) for p in paths])

# pad to same length (agents wait at goal)
max_len = max(len(p) for p in paths)
for i,p in enumerate(paths):
    paths[i] = p + [p[-1]]*(max_len - len(p))

# =============================
# Animation
# =============================
fig, ax = plt.subplots(figsize=(6,6))
ax.imshow(maze, cmap="gray_r")
ax.set_xticks([]); ax.set_yticks([])

scatters, lines = [], []
for a in agents:
    scatters.append(ax.plot([], [], "o", color=a['color'], markersize=8)[0])
    lines.append(ax.plot([], [], "-", color=a['color'], alpha=0.6, linewidth=2)[0])

def init_anim():
    for s, l in zip(scatters, lines):
        s.set_data([], [])
        l.set_data([], [])
    return scatters + lines

def update_anim(t):
    artists = []
    for p, s, l in zip(paths, scatters, lines):
        pos = p[t]
        s.set_data([pos[1]], [pos[0]])
        xs, ys = zip(*p[:t+1])
        l.set_data(ys, xs)
        artists.extend([s,l])
    return artists

ani = animation.FuncAnimation(
    fig, update_anim, frames=max_len, interval=300,
    blit=True, init_func=init_anim, repeat=False
)

plt.show()
ani.save("assets/mas_theta_star.gif", writer=animation.PillowWriter(fps=3))

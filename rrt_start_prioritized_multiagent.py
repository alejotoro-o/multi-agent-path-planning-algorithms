# prioritized_rrt_star_multiagent.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random
import math

# =============================
# Environment Helpers
# =============================
def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def neighbors(p, maze):
    moves = [(0,1),(1,0),(-1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1),(0,0)]
    rows, cols = maze.shape
    for dx,dy in moves:
        x = p[0] + dx
        y = p[1] + dy
        if 0 <= x < rows and 0 <= y < cols and maze[x,y] == 0:
            yield (x,y)

def valid_time_step(p, t, forbidden):
    return (p,t) not in forbidden

def valid_edge(u, v, t, forbidden):
    return (u,v,t) not in forbidden and (v,u,t) not in forbidden

# =============================
# RRT* Time-Based
# =============================
def backtrace(parent, node):
    path = []
    while node in parent or node[1] == 0:
        pos,t = node
        path.append(pos)
        if t == 0:
            break
        node = parent[node]
    return list(reversed(path))

def rrt_star_time(maze, start, goal, forbidden, max_iter=7000, max_time=200):
    start = tuple(start)
    goal = tuple(goal)

    nodes = [(start,0)]
    parent = {}
    cost = { (start,0): 0 }

    radius = 3  # neighbor search radius

    for _ in range(max_iter):
        # Goal bias sampling
        if random.random() < 0.2:
            sample = goal
        else:
            sample = (random.randrange(maze.shape[0]), random.randrange(maze.shape[1]))

        # Get nearest node
        near, t = min(nodes, key=lambda nd: distance(nd[0], sample))

        # Try one-step steering toward sample
        best_next = None
        best_dist = math.inf
        for nb in neighbors(near, maze):
            d = distance(nb, sample)
            if d < best_dist:
                best_next = nb
                best_dist = d

        if best_next is None:
            continue

        nt = t + 1
        if nt > max_time:
            continue

        if not valid_time_step(best_next, nt, forbidden):
            continue
        if not valid_edge(near, best_next, t, forbidden):
            continue

        # Initialize cost assuming near is parent
        best_parent = (near, t)
        new_node = (best_next, nt)
        new_cost = cost[best_parent] + distance(near, best_next)

        # Rewire: search other nearby nodes
        for u, ut in nodes:
            if abs(ut - nt) > 2:  # time compatibility check
                continue
            if distance(u, best_next) <= radius:
                if valid_edge(u, best_next, ut, forbidden):
                    alt_cost = cost[(u,ut)] + distance(u, best_next)
                    if alt_cost < new_cost:
                        best_parent = (u,ut)
                        new_cost = alt_cost

        # Add new node to tree
        parent[new_node] = best_parent
        cost[new_node] = new_cost
        nodes.append(new_node)

        # Attempt rewiring children
        for u, ut in nodes:
            if (u,ut) == new_node:
                continue
            if abs(ut - nt) > 2:
                continue
            if distance(u, best_next) <= radius:
                if valid_edge(best_next, u, nt, forbidden):
                    alt_cost = cost[new_node] + distance(u, best_next)
                    if alt_cost < cost.get((u,ut), float("inf")):
                        parent[(u,ut)] = new_node
                        cost[(u,ut)] = alt_cost

        # Check for goal
        if best_next == goal:
            return backtrace(parent, new_node), True

    return None, False

# =============================
# Prioritized Multi-Agent RRT*
# =============================
def prioritized_rrt_star(maze, agents):
    forbidden = set()
    result_paths = []

    for i, a in enumerate(agents):
        print(f"Planning RRT* for Agent {i}...")
        path, ok = rrt_star_time(maze, a['start'], a['goal'], forbidden)
        if not ok:
            print("Failed for agent", i)
            return None

        # Reserve space-time & edge constraints
        for t in range(len(path)):
            forbidden.add((path[t], t))
            if t > 0:
                forbidden.add(((path[t-1], path[t]), t-1))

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

print("Planning prioritized RRT* paths...")
paths = prioritized_rrt_star(maze, agents)
if paths is None:
    raise RuntimeError("Planning failed")

print("Lengths:", [len(p) for p in paths])

max_len = max(len(p) for p in paths)
for i,p in enumerate(paths):
    paths[i] = p + [p[-1]]*(max_len-len(p))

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
    for s,l in zip(scatters, lines):
        s.set_data([],[])
        l.set_data([],[])
    return scatters + lines

def update_anim(t):
    artists = []
    for p,s,l in zip(paths, scatters, lines):
        pos = p[t]
        s.set_data([pos[1]], [pos[0]])
        xs, ys = zip(*p[:t+1])
        l.set_data(ys, xs)
        artists.extend([s,l])
    return artists

ani = animation.FuncAnimation(
    fig, update_anim, frames=max_len,
    interval=300, blit=True, init_func=init_anim, repeat=False
)

plt.show()
ani.save("assets/mas_rrt_star.gif", writer=animation.PillowWriter(fps=3))

import heapq
import math
import numpy as np

class Node():
    def __init__(self, parent=None, position=None, g=None):
        self.parent = parent
        self.position = position
        self.g = g

    def __lt__(self, other):
        return self.g < other.g

def getOutput(nodes,M):
  y = np.zeros((M[0], M[1]))
  for i in nodes:
    for j in i:
      y[j.position] = j.g

  for i in range(M[0]):
    for j in range(M[1]):
      if y[i,j] == math.inf:
        y[i,j] = -1

  return y
def Dijkstra(m,goal,M):
    #if m.shape[0] == m.shape[1]:
    M = [m.shape[0], m.shape[1]]
    Q = []
    nodes = createNodes(M)
    nodes[goal[0]][goal[1]].g = 0
    heapq.heappush(Q, nodes[goal[0]][goal[1]])

    while len(Q) > 0:
        current = heapq.heappop(Q)
        for i in getNeighbor(m, current.position, M):
            temp = current.g + 1
            if temp < nodes[i[0]][i[1]].g:
                nodes[i[0]][i[1]].g = temp
                nodes[i[0]][i[1]].parent = current

                if not nodes[i[0]][i[1]] in Q:
                    heapq.heappush(Q, nodes[i[0]][i[1]])
    return getOutput(nodes, M)


def createNodes(M):
    node_list = []
    for i in range(M[0]):
        node_list.append([])
        for j in range(M[1]):
            node_list[i].append(Node(parent=None, position=(i, j), g=math.inf))

    return node_list

def getNeighbor( m, point, M):
    x, y = point
    neighbor = []

    if x > 0:
        neighbor.append((x - 1, y))
    if x < M[0] - 1:
        neighbor.append((x + 1, y))
    if y > 0:
        neighbor.append((x, y - 1))
    if y < M[1] - 1:
        neighbor.append((x, y + 1))

    points = []
    for i in neighbor:
        if not isBlocked(m, i):
            points.append(i)

    return points

def isBlocked( m, point):
    if m[point] == 1:
        return True
    return False


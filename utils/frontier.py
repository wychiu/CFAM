#!/usr/bin/env python
import random

import numpy as np
import skimage.measure
from utils.SPT import findshortpath, findshortpath_dijikstra
from utils.miscellaneous import dist, check_in_rect, map_to_30x30, map_to_odomcoord, rotate_mat, odom_to_mapcoord
from utils.Resnet import predict_model
import math
from treelib import Node, Tree
import matplotlib.pyplot as plt
import networkx as nx
import cv2


def calculate_frontiers(occ_map):
    # x - semantic map of shape (B, N, H, W)
    # 0:known/free map, 1: occupied/exp, -1: unknown
    frontiers = []
    unknown_mask = (occ_map == -1).astype(np.uint8)
    free_mask = (occ_map == 0).astype(np.uint8)

    unknown_mask_shiftup = np.pad(
        unknown_mask, ((0, 1), (0, 0)), mode="constant", constant_values=0
    )[1:, :]
    unknown_mask_shiftdown = np.pad(
        unknown_mask, ((1, 0), (0, 0)), mode="constant", constant_values=0
    )[:-1, :]
    unknown_mask_shiftleft = np.pad(
        unknown_mask, ((0, 0), (0, 1)), mode="constant", constant_values=0
    )[:, 1:]
    unknown_mask_shiftright = np.pad(
        unknown_mask, ((0, 0), (1, 0)), mode="constant", constant_values=0
    )[:, :-1]

    frontier_mask = (
                            (free_mask == unknown_mask_shiftup)
                            | (free_mask == unknown_mask_shiftdown)
                            | (free_mask == unknown_mask_shiftleft)
                            | (free_mask == unknown_mask_shiftright)
                    ) & (free_mask == 1)
    frontier_idxes = list(zip(*np.where(frontier_mask)))

    area_pf = np.zeros(unknown_mask.shape)
    for i in frontier_idxes:
        area_pf[i[0], i[1]] = (unknown_mask[i[0] + 1, i[1] + 1] + unknown_mask[i[0] - 1, i[1] - 1] + \
                              unknown_mask[i[0] + 1, i[1] - 1] + unknown_mask[i[0] - 1, i[1] + 1] + \
                              unknown_mask[i[0] + 1, i[1]] + unknown_mask[i[0] - 1, i[1]] + \
                              unknown_mask[i[0], i[1] + 1] + unknown_mask[i[0], i[1] - 1])
    x = []
    y = []
    c = []
    for i in frontier_idxes:
        x.append(i[0])
        y.append(i[1])
        c.append((area_pf[i[0], i[1]]))
    frontier = list(zip(x, y, c))
    # plt.imshow(unknown_mask, cmap=plt.get_cmap('tab20c'))
    # sc = plt.scatter(y, x, c=c, s=5, cmap=plt.get_cmap('Reds'))
    # plt.colorbar(sc)

    ss = np.zeros(occ_map.shape)
    for i in frontier:
        ss[i[0], i[1]] = 1
    labeled_image, count = skimage.measure.label(ss, connectivity=2, return_num=True)
    object_features = skimage.measure.regionprops(labeled_image)

    # Filter out small frontiers
    frnt_ind = np.where(np.array([len(t.coords) for t in object_features]) > 20)[0]

    return frontier, [t.coords[int(len(t.coords)/2)] for t in [object_features[ind] for ind in frnt_ind]], [t.coords for t in [object_features[ind] for ind in frnt_ind]]

def clear_broken_frontier(frtr, err_f):
    frtr = np.array(frtr)
    err_f = np.array(err_f)
    return [fr for fr in frtr if fr not in err_f]

def frontiers_to_waypoint(frontier, shape, rbt):
    ss = np.zeros(shape)
    for i in frontier:
        ss[i[0], i[1]] = 1
    labeled_image, count = skimage.measure.label(ss, connectivity=2, return_num=True)
    object_features = skimage.measure.regionprops(labeled_image)
    obj_area = []
    distan = []
    for c in range(count):
        obj_area.append(object_features[c].area)
        fdit = dist(object_features[c].centroid, rbt)
        if object_features[c].area > 150:
            distan.append(fdit)
        else:
            distan.append(10000)
    if (sum(distan)/len(distan)) > 9999:
        max_lbl = obj_area.index(max(obj_area))
    else:
        max_lbl = distan.index(min(distan))

    # centeroid = [(object_features[max_lbl].bbox[0] + object_features[max_lbl].bbox[2])/2,
    #              (object_features[max_lbl].bbox[1] + object_features[max_lbl].bbox[3]) / 2]
    return object_features[max_lbl].centroid, object_features[max_lbl].coords

def egocentric_map(pmap, rbt_pos_map):
    if rbt_pos_map[0] - 80 < 0 or rbt_pos_map[0] + 80 > pmap.shape[0] or rbt_pos_map[1] - 80 < 0 \
            or rbt_pos_map[1] + 80 > pmap.shape[0]:
        if rbt_pos_map[0] - 80 < 0:
            shrk_pmap = pmap[: round(rbt_pos_map[0]) + 80 + abs(round(rbt_pos_map[0]) - 80),
                round(rbt_pos_map[1]) - 80: round(rbt_pos_map[1]) + 80]
        if rbt_pos_map[0] + 80 > pmap.shape[0]:
            shrk_pmap = pmap[round(rbt_pos_map[0]) - 80 - abs(round(rbt_pos_map[0]) + 80 - pmap.shape[0]):,
                round(rbt_pos_map[1]) - 80: round(rbt_pos_map[1]) + 80]
        if rbt_pos_map[1] - 80 < 0:
            shrk_pmap = pmap[round(rbt_pos_map[0]) - 80: round(rbt_pos_map[0]) + 80,
                        : round(rbt_pos_map[1]) + 80 + abs(round(rbt_pos_map[1]) - 80)]
        if rbt_pos_map[1] + 80 > pmap.shape[1]:
            shrk_pmap = pmap[round(rbt_pos_map[0]) - 80: round(rbt_pos_map[0]) + 80,
                        round(rbt_pos_map[1]) - 80 - abs(round(rbt_pos_map[1]) + 80 - pmap.shape[1]):]
    else:
        shrk_pmap = pmap[round(rbt_pos_map[0]) - 80: round(rbt_pos_map[0]) + 80,
                round(rbt_pos_map[1]) - 80: round(rbt_pos_map[1]) + 80]

    return shrk_pmap


def clear_shot_goal(rbt_pos_map, goal_pos_map, pmap, shrk_pmap):
    linterp_x = np.linspace([rbt_pos_map[0]], [goal_pos_map[0]], dtype="int")
    linterp_y = np.linspace([rbt_pos_map[1]], [goal_pos_map[1]], dtype="int")
    for iter_t, t in enumerate(linterp_x):
        chk_avl = check_in_rect([round(rbt_pos_map[0]) + 80, round(rbt_pos_map[1]) - 80],
                                [round(rbt_pos_map[0]) - 80, round(rbt_pos_map[1]) + 80],
                                [linterp_x[iter_t], linterp_y[iter_t]])
        if not chk_avl:
            resol = (pmap.shape[0] / shrk_pmap.shape[0])
            tmp_goal = [linterp_x[iter_t - 1], linterp_y[iter_t - 1]]
            # convert coarse map coordinate to fine map coordinate
            rbt_tmp_goal = [tmp_goal[0] - (round(rbt_pos_map[0]) - 80),
                            tmp_goal[1] - (round(rbt_pos_map[1]) - 80)]
            if rbt_tmp_goal[0] > shrk_pmap.shape[0]: rbt_tmp_goal[0] = shrk_pmap.shape[0] - 5
            if rbt_tmp_goal[1] > shrk_pmap.shape[1]: rbt_tmp_goal[1] = shrk_pmap.shape[1] - 5
            rbt_tmp_goal = [rbt_tmp_goal[0] + (round(rbt_pos_map[0]) - 80),
                            rbt_tmp_goal[1] + (round(rbt_pos_map[1]) - 80)]
            break
        else:
            rbt_tmp_goal = goal_pos_map
    return rbt_tmp_goal


def path_modification(path, pmap, _Map):
    rsd = math.ceil(0.5 / _Map.info.resolution)  # Robot safe dist
    new_path = []
    for pt in path:
        chng = [0, 0]
        bound_sqr = pmap[math.ceil(pt[0]) - rsd : math.ceil(pt[0]) + rsd+1,
                    math.ceil(pt[1]) - rsd : math.ceil(pt[1]) + rsd+1]
        if np.any(bound_sqr==1):
            for t in np.argwhere(bound_sqr == 1):
                x_ki = pt[0] - t[0]
                y_ki = pt[1] - t[1]
                alpha = 15
                chng = [math.ceil(x_ki * alpha/ dist(pt, t)), math.ceil(y_ki * alpha/ dist(pt, t))]
        new_path.append([pt[0] + chng[0], pt[1]+chng[1]])
    return new_path


def path_from_distmap(rbt_pos_map, output, pmap, shrk_pmap, rbt_tmp_goal, Map, _dijkstra):
    rbt_pos_centered = rbt_pos_map  # rbt position while converted from coarse map to fine map, i.e ego centric map
    img_shrink_resol = (output.shape[0] / pmap.shape[0])
    img_grow_resol = (shrk_pmap.shape[0] / output.shape[0])

    rbt_30x30_pos = map_to_30x30(rbt_pos_map, rbt_pos_centered, shrk_pmap.shape[0])

    shrnk_tmp_goal = [math.ceil((rbt_tmp_goal[0] - (round(rbt_pos_map[0]) - 80)) * (30 / shrk_pmap.shape[0])),
                      math.ceil((rbt_tmp_goal[1] - (round(rbt_pos_map[1]) - 80)) * (30 / shrk_pmap.shape[0]))]

    # Path w.r.t output from transformer 30x30 map
    print("Finding short path")
    if _dijkstra:
        #kernel = np.ones((5, 5), np.uint8)
        shrt_path_x, shrt_path_y = findshortpath_dijikstra(output, rbt_pos_map, shrnk_tmp_goal)
        # shrt_path_x, shrt_path_y = findshortpath_dijikstra(output, rbt_30x30_pos, shrnk_tmp_goal)
        return [map_to_odomcoord(h, Map) for h in zip(shrt_path_x, shrt_path_y)], shrt_path_x, shrt_path_y
    else:
        shrt_path_x, shrt_path_y = findshortpath(output, rbt_30x30_pos, shrnk_tmp_goal)

    # path w.r.t shrk_pmap, egocentric map 160x160
    shrt_path_x_map = [img_grow_resol * spx for spx in shrt_path_x]
    shrt_path_y_map = [img_grow_resol * spy for spy in shrt_path_y]

    # Path w.r.t pmap: original map 384x384
    path_shrk_pmap = [rotate_mat(0, [shrt_path_x_map[z], shrt_path_y_map[z], 0],
                                 [round(rbt_pos_centered[0]) - 80, round(rbt_pos_centered[1]) - 80, 0])
                      for z, _ in enumerate(shrt_path_x)]
    map_path_x = [e[0] for e in path_shrk_pmap]
    map_path_y = [e[1] for e in path_shrk_pmap]

    # modify path for clear route
    try:
        modified_path = path_modification(path_shrk_pmap, pmap, Map)
    except:
        modified_path = path_shrk_pmap

    return [map_to_odomcoord(h, Map) for h in path_shrk_pmap], map_path_x, map_path_y

def convert_graphviz(s, shape='circle'):
    nodes, connections = [], []
    graph = nx.Graph()

    if s.nodes:
        for n in s.expand_tree(mode=s.WIDTH):
            nid = s[n].identifier
            state = '"{0}" [label="{1}", shape={2}]'.format(
                nid, s[n].tag, shape)
            nodes.append(state)
            for c in s.children(nid):
                cid = c.identifier
                # connections.append('"{0}" -> "{1}"'.format(nid, cid))
                connections.append('("{0}", "{1}")'.format(nid, cid))
                graph.add_edge(nid, cid)
    pos = nx.nx_agraph.graphviz_layout(graph, prog="dot")
    nx.draw_networkx(graph, pos, with_labels=True, node_size=2000, node_color="#FFE792", arrows=1)

    plt.figure(2)
    plt.gcf()
    plt.clf()
    plt.cla()
    plt.show()



class node():
    def __init__(self, coord):
        self.parent = None
        self.reward = 0
        self.coord = coord
        self.action_coord = [[0, 0], [0, 0], [0, 0]]
        self.visited = False




def node_pos_searcher(b, n):
    d = b.expand_tree(mode=1)
    pt = []
    for i in d:
        pt.append(i)
    num = pt.index(n)
    if num+1 < len(pt):
        return pt[num+1]
    else:
        return None


def act_coord_ok(coord, rbt_pt, map, Map, buffer):

    # Check 1 : If obstacle on the path
    line_x = np.linspace([rbt_pt[0]], [coord[0]], dtype="int")
    line_y = np.linspace([rbt_pt[1]], [coord[1]], dtype="int")
    map_val = map[line_x, line_y]
    if np.any(map_val==1):
        return False
    else:
        # Check 2: if near (0.3m range) old coordinates
        rang = int((0.3 - Map.info.origin.position.x) / Map.info.resolution)
        for t in buffer.all_nodes():
            if (coord[0] > t.data.coord[0]-rang) and (coord[0] < t.data.coord[0]+rang) and (coord[1] > t.data.coord[1]-rang) and (coord[1] < t.data.coord[1]+rang):
                return False
        return True


class pomdp():
    def __init__(self):
        self.buffer = None
        self.dk = False
        self.previous = 0
        self.current = 0
        self.flip_switch = 0
        self.ResNet = predict_model()
        self.visited_frtr = []
    #   returns action based coordinated
    #   actions:
    #       move up 100 px,
    #       turn 30deg left and move 100 px,
    #       turn 30 deg right and move 100 px
    def get_act_coord(self, rbt, pos,yaw, M):
        range_check = 2
        y = [rotate_mat(0, [0, 0, 0], [range_check, 0]), rotate_mat(-30, [0, 0, 0], [range_check, 0]), rotate_mat(30, [0, 0, 0], [range_check, 0])]
        r = [rotate_mat(math.degrees(yaw), [rbt.x, rbt.y, 0], q) for q in y]
        return [odom_to_mapcoord(g, M) for g in r]


    def check(self, map, pos, goal, yaw, Map, rbt_pos, frontier_ct):

        #   Calculate reward
        din, dout, reward = self.ResNet.predict(map, pos, goal)

        if self.buffer is None:
            self.buffer = Tree()
            self.buffer.create_node(0, 1, data=node(pos))
            self.current = 1
            self.buffer.get_node(self.current).data.visited = True

        self.buffer.get_node(self.current).data.reward = reward
        act_coord = self.get_act_coord(rbt_pos, pos, yaw, Map)
        if act_coord_ok(act_coord[0], pos, map, Map, self.buffer):
            self.buffer.create_node(0, round(self.current) + 1.1, parent=self.current, data=node(act_coord[0]))
        if act_coord_ok(act_coord[1], pos, map, Map, self.buffer):
            self.buffer.create_node(0, round(self.current) + 1.2, parent=self.current, data=node(act_coord[1]))
        if act_coord_ok(act_coord[2], pos, map, Map, self.buffer):
            self.buffer.create_node(0, round(self.current) + 1.3, parent=self.current, data=node(act_coord[2]))
        self.previous = self.current

        # Finds the next node in tree as per depth first search
        _current = node_pos_searcher(self.buffer, self.current)

        # If no possible actions can be taken , then use random
        if _current == None:
            return self.get_dk(frontier_ct, None)
        else:
            self.current = _current


        self.buffer.get_node(self.current).data.visited = True
        convert_graphviz(self.buffer)
        return self.buffer.get_node(self.current).data.coord



    def get_dk(self, frontier, f):
        self.dk = True
        return random.choice(frontier)


    def _print(self):
        print(self.buffer._reader)

    def greedy(self,map, pos, goal, frontier):
        reward = np.zeros((len(frontier)))
        for _f, f in enumerate(frontier):
            reward[_f] = self.ResNet.predict(map, f, goal)
        # for z in zip(frontier, reward):
        #     print(z)
        return frontier[np.argmin(reward)].tolist()

    def compute_Q(self, fr, frtr, visited_frtr):
        v_frtr = [vf["frontier"] for vf in visited_frtr]
        available_frtr=[]
        for item in frtr:
            ckl = []
            for ck in v_frtr:
                if item["frontier"][0]==ck[0] and item["frontier"][1]==ck[1]:
                    ckl.append(True)
                else:
                    ckl.append(False)
            if not np.any(ckl):
                available_frtr.append(item)

        min_Q = []
        Q = fr["reward"][0]
        for a_frt in available_frtr:
            visited_frtr.append(a_frt)
            min_Q.append(self.compute_Q(a_frt, frtr, visited_frtr))
        Q += min(min_Q) if len(min_Q) > 0 else 0
        return Q
    def bellman_eq(self, map, pos, goal, frontiers_ctr):
        Q = 0

        # get Reward for all frontiers
        frtr = []

        for f in frontiers_ctr:
            frtr.append({"reward": self.ResNet.predict(map, f, goal),
                         "Q": Q, "frontier": f})

        vis_front = self.visited_frtr.copy()
        min_frtr_Q = []
        for fr in frtr:
            vis_front.append(fr)
            min_frtr_Q.append(self.compute_Q(fr, frtr, vis_front))

        try:choosen_frtr = frtr[np.argmin(min_frtr_Q)]  # frontier with shortest distance to the goal
        except: return None
        self.visited_frtr.append(choosen_frtr)

        return choosen_frtr["frontier"]



        # Compute Q



# plt.subplot(121)
# for t in act_coord:
#     plt.scatter(t[1], t[0])




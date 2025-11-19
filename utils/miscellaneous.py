#!/usr/bin/env python

import numpy as np
import cv2
import math

def check_in_rect(bl, tr, p):  # bottom left, top right , point
    if (p[0] < bl[0] and p[0] > tr[0] and p[1] > bl[1] and p[1] < tr[1]):
        return True
    else:
        return False

def dist(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5

def last_pt_map(glbl_map, rbt_pt, pt_int):
    line_x = np.linspace([rbt_pt[0]], [pt_int[0]], dtype="int")
    line_y = np.linspace([rbt_pt[1]], [pt_int[1]], dtype="int")
    map_val = glbl_map[line_x, line_y]
    part2_focus = 0

    split = int(map_val.shape[0]/4)
    parted = [sum(map_val[:split]), sum(map_val[split:split*2]), sum(map_val[split*2:split*3]), sum(map_val[split*3:])]
    for i in parted:
        if i < 0 and i > sum(parted)/4:
                part2_focus = parted.index(i)

    for iter, j in enumerate(map_val[split*part2_focus:]):
        # 0 known location others unkown/obstacle
        if j != 0:
            return line_x[(split*part2_focus) + iter - 1], line_y[(split*part2_focus) + iter - 1]

    if sum(parted) == 0:
        return pt_int


def odom_to_mapcoord(coord, Map):
    return [int((coord[0] - Map.info.origin.position.x) / Map.info.resolution),
            int((coord[1] - Map.info.origin.position.y) / Map.info.resolution)]


def map_to_odomcoord(coord, Map):
    return [(coord[0] * Map.info.resolution) + Map.info.origin.position.x,
            (coord[1] * Map.info.resolution) + Map.info.origin.position.y]

def map_to_30x30(coord, rbt_pos, finemap_size):
    # convert coarse map to fine map coordinate
    fine_map = [coord[0] - (round(rbt_pos[0]) - 80), coord[1] - (round(rbt_pos[1]) - 80)]
    # fine map to 30x30 map
    shrink_resol = 30 / finemap_size
    return [round(fine_map[0] * shrink_resol), round(fine_map[1] * shrink_resol)]

def rotate_mat(rotation, d_position, p2r):
    x_c, x_s = math.cos(math.radians(0)), math.sin(math.radians(0))
    y_c, y_s = math.cos(math.radians(0)), math.sin(math.radians(0))
    z_c, z_s = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
    d_x = d_position[0]
    d_y = d_position[1]
    d_z = d_position[2]

    translate_matrix = np.array([[1, 0, 0, d_x], [0, 1, 0, d_y], [0, 0, 1, d_z], [0, 0, 0, 1]])
    rotate_x_matrix = np.array([[1, 0, 0, 0], [0, x_c, x_s, 0], [0, -x_s, x_c, 0], [0, 0, 0, 1]])
    rotate_y_matrix = np.array([[y_c, 0, y_s, 0], [0, 1, 0, 0], [-y_s, 0, y_c, 0], [0, 0, 0, 1]])
    rotate_z_matrix = np.array([[z_c, -z_s, 0, 0], [z_s, z_c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    trans_mat = np.dot(translate_matrix, np.dot(rotate_y_matrix, np.dot(rotate_x_matrix, rotate_z_matrix)))
    # p2r.append(0)
    return np.dot(trans_mat, np.array([p2r[0], p2r[1], 0, 1])).tolist()[0:3]


# Return success, SPL, soft_SPL, distance_to_goal measures
def get_metrics(curr_pos, episode_goal_positions, success_distance,
                start_end_episode_distance, agent_episode_distance,
                stop_signal):

    # returns distance to the closest goal position, make sure goal height is same as current pose height
    distance_to_goal = dist(curr_pos, episode_goal_positions)
    if distance_to_goal <= success_distance and stop_signal:
        success = 1.0
    else:
        success = 0.0

    spl = 1 * (start_end_episode_distance /
                     max(start_end_episode_distance, agent_episode_distance))
    ep_soft_success = max(0, (1 - distance_to_goal / start_end_episode_distance))
    soft_spl = ep_soft_success * (start_end_episode_distance / max(
        start_end_episode_distance, agent_episode_distance))

    nav_metrics = {
        'distance_to_goal': distance_to_goal,
        'success': ep_soft_success,
        'spl': spl,
        'softspl': soft_spl
    }

    print(f'========> {nav_metrics}')
    return nav_metrics
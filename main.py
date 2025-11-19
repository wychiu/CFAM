#!/usr/bin/env python

from robot_controls import robot_controls
from miscellaneous import odom_to_mapcoord, dist, get_metrics, map_to_30x30, rotate_mat
from frontier import (egocentric_map, calculate_frontiers, clear_shot_goal, path_from_distmap, pomdp)
from SPT import SPT

import matplotlib.pyplot as plt
import rospy
import math
import random
import numpy as np

from geometry_msgs.msg import Vector3
from tf.transformations import euler_from_quaternion

############# CONFIG ##############
Model = "POMDP"     # Random or POMDP or Greedy


####################################

rospy.init_node('frontir_explr')
lidarMaxDist = 3.5
goal = [17, -15]
Max_episodes = 100
buffer = None
frontier = [0, 0]
map_path_x=0
map_path_y = 0
rbt_tmp_goal=[0,0]
#SPT = SPT()
rbt = robot_controls(lidarMaxDist)
pomdp = pomdp()

rbt_eps_dist = 0

_, Map = rbt.get_map()

rbt_strt_pos, _, _ = rbt.getOdometry()
print('got odom')
rbt_strt_pos = odom_to_mapcoord([rbt_strt_pos.x, rbt_strt_pos.y], Map)
prev_tmp_goal = odom_to_mapcoord(rbt_strt_pos, Map)
print("initiated all settings")
plt.ion()
step=0
#for episodes in range(Max_episodes):
while True:
    # Get robot coordinates
    rbt_pos, _, yaw = rbt.getOdometry()

    # Get lidar based Occupancy Grid Map (OGM)
    # Map info : -1 unknown, 1 obstacle, 0 known location
    pmap, Map = rbt.get_map() # Only lidar
    # pmap, Map = rbt.get_map_lidarcam()  # Lidar and realsense camera


    # Convert goal and robot coordinate into map coordinates
    goal_pos_map = odom_to_mapcoord([goal[0], goal[1]], Map)
    rbt_pos_map = odom_to_mapcoord([rbt_pos.x, rbt_pos.y], Map)

    # Get egocentric map from OGM
    shrk_pmap = egocentric_map(pmap, rbt_pos_map)


    # If goal coordinate is in known location
    if step %5 ==0:
        if pmap[round(goal_pos_map[0]), round(goal_pos_map[1])] != 0:
            # define the frontiers. group frontier and get center
            frontier, frontier_center, grpd_frontier = calculate_frontiers(pmap)

            if Model == "Random":
                rbt_tmp_goal = random.choice(frontier_center)

            elif Model == "Greedy":
                rbt_tmp_goal = pomdp.greedy(pmap, rbt_pos_map, goal_pos_map, frontier_center)

            elif Model == "POMDP":
                rbt_tmp_goal = pomdp.bellman_eq(pmap, rbt_pos_map, goal_pos_map, frontier_center)

            else:
                if not pomdp.dk :
                    rbt_tmp_goal = pomdp.get_dk(frontier_center, frontier)
                    print("Dk")
                else:
                    rbt_tmp_goal = pomdp.check(pmap, rbt_pos_map, goal_pos_map, yaw, Map, rbt_pos, frontier_center)
                    print("POMDP")

        else:
            # if goal is in known area, get the nearest coordinate as temp goal
            #rbt_tmp_goal = clear_shot_goal(rbt_pos_map, goal_pos_map, pmap, shrk_pmap)
            rbt_tmp_goal = goal_pos_map
            frontier_center = None

    ############# CAN ADD THE LOCAL CONTROLLER OF CHOICE here ################
    # Should Takes input map (pmap) and  temporary goal (rbt_tmp_goal)  and can make the robot move towards the temporary goal controls
    # something similar to https://emanual.robotis.com/docs/en/platform/turtlebot3/navigation/#navigation where given goal the robot reaches the destination
    # if step % 20 == 0:
    #     print(step)
    #     # Get distant pixel map
    #     _dijkstra = True
    #     output = SPT.SPT(rbt_tmp_goal, rbt_pos_map, shrk_pmap, Map, pmap, pmap, dijkstra=False)
    #
    #     # Get the shortest path from 30x30 into 384x984 coordinates
    #     paths, map_path_x, map_path_y = path_from_distmap(rbt_pos_map, output, pmap, shrk_pmap, rbt_tmp_goal, Map, _dijkstra)
    ###############################################################################

    # visualize plot
    # pmap = np.flip(pmap,axis=1)
    info = {
        "pmap": pmap,
        "map_path_x": map_path_x,
        "map_path_y": map_path_y,
        "goal_pos_map": goal_pos_map,
        "rbt_tmp_goal": rbt_tmp_goal,
        "rbt_pos_map": rbt_pos_map,
        "frontier": frontier_center,
        "pomdp": pomdp.buffer,
        "rotate": 180-math.degrees(yaw)
    }
    rbt.vis_queue.put(info)
    # print(rbt_pos_map)
    # plt.figure(1)
    # plt.ion()
    # plt.clf()
    # # #
    # # # plt.subplot(121)
    #
    # plt.imshow((np.rot90(pmap)), cmap=plt.get_cmap('GnBu'),origin='upper')
    # # plt.scatter(map_path_y, map_path_x)
    # # plt.scatter(goal_pos_map[1], goal_pos_map[0], marker="o",s=40,c='pink')
    # # plt.scatter(rbt_tmp_goal[1], rbt_tmp_goal[0], s=10, marker="^")
    # # _rbt_tmp_goal = map_to_30x30(rbt_tmp_goal, rbt_pos_map, len(pmap))
    # # plt.scatter(rbt_tmp_goal[1], rbt_tmp_goal[0], s=10, marker="^")
    # plt.scatter(rbt_pos_map[0], rbt_pos_map[1], marker="o",s=40, c='red')
    # # plt.plot([rbt_pos_map[1], rbt_pos_map[1] + 10 * math.cos(-yaw)],
    # #          [rbt_pos_map[0], rbt_pos_map[0] + 10 * math.sin(-yaw)], color="white", markersize=2)
    # # frontier_XY = np.zeros((len(frontier), 3))
    # # if len(frontier) > 2:
    # #     for itf, f in enumerate(frontier_center):
    # #         frontier_XY[itf, 0] = f[0]
    # #         frontier_XY[itf, 1] = f[1]
    # #    # sc = plt.scatter(frontier_XY[:, 1], frontier_XY[:, 0], c="#F7982f", ssc = plt.scatter(frontier_XY[:, 1], frontier_XY[:, 0], cmap=plt.get_cmap('Reds')))
    # #     sc = plt.scatter(frontier_XY[0, 1], frontier_XY[0, 0], c="#e05d25", s=5, cmap=plt.get_cmap('Reds'))
    # # plt.scatter(rbt_tmp_goal[1], rbt_tmp_goal[0], c='green', s=50)
    # #
    # # # if pomdp.buffer:
    # # #     for lef in pomdp.buffer.leaves():
    # # #         plt.scatter(lef.data.coord[1], lef.data.coord[0], c="grey", s=10)
    # #
    # #
    # #     # plt.colorbar(sc)
    # # plt.subplot(122)
    # # plt.imshow(output, cmap='hot', interpolation='nearest')
    # # plt.figure(1)
    # plt.xlim(rbt_pos_map[0]-80, rbt_pos_map[0]+80)
    # plt.ylim(rbt_pos_map[1]-80, rbt_pos_map[1]+80)
    # plt.gca().invert_yaxis()
    # plt.show()
    # plt.pause(0.1)
    #

    # plt.scatter(shrnk_tmp_goal[1], shrnk_tmp_goal[0], c="blue")
    # plt.scatter(rbt_30x30_pos[1], rbt_30x30_pos[0], c="green", marker="*")

    # calculate episodic distance covered
    # rbt_eps_dist += output[rbt_pos_map[0], rbt_pos_map[1]]

    # Send waypoints to the robot
    # print(paths)
   # rbt.waypoint_publisher(paths)
    if not rbt.finished_path:
        pomdp.dk = False

    if dist([rbt_pos.x, rbt_pos.y], goal) < 0.3:
        print("GOAL REACHED")
        metrices = get_metrics(rbt_pos_map, goal_pos_map, 1, output[rbt_strt_pos[0], rbt_strt_pos[1]],
                               rbt_eps_dist, True)
        break
    step+=1


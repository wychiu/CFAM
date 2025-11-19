#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid
import math
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
import tf
from tf.transformations import euler_from_quaternion
from geometry_msgs.msg import Vector3
from utils.miscellaneous import dist, odom_to_mapcoord, map_to_odomcoord
from utils.frontier import calculate_frontiers
from threading import Thread
import pyqtgraph as pg
from multiprocessing import Process, Manager, Queue

from numpy.linalg import norm

#from pyqtgraph.Qt import QtGui, QtWidgets
#from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QPushButton
#from PySide6 import QtCore
#from PyQt6.QtWidgets import QMainWindow, QPushButton, QVBoxLayout
#from PyQt6 import QtCore
from PyQt5.QtWidgets import QMainWindow, QPushButton, QApplication
from PyQt5 import QtCore

#from PySide6.QtGui import QPixmap, QScreen, QImage
#import multiprocessing
import sys
plt.ion()

class CenteredArrowItem(pg.ArrowItem):
    def paint(self, p, *args):
        p.translate(-self.boundingRect().center())
        pg.ArrowItem.paint(self, p, *args)
class MainWindow(QMainWindow):
    def __init__(self):
        QMainWindow.__init__(self)
        self.setWindowTitle("Frontier based navigation")
        self.resize(725, 588)

        self.imv = pg.ImageView(self)
        self.imv.ui.histogram.hide()
        self.imv.ui.roiBtn.hide()
        self.imv.ui.menuBtn.hide()
        # self.imv.setColorMap(pg.colormap.get('CET-D1'))
        self.imv_v = self.imv.getView()

        self.map_pth = pg.PlotCurveItem(pen=pg.mkPen({'color': "#0000FF", 'width': 4, 'dash': [2, 2]}))
        self.imv_v.addItem(self.map_pth)

        self.frontier = pg.ScatterPlotItem(brush=pg.mkBrush(color='#F7982f'), pen=pg.mkPen(None))
        self.imv_v.addItem(self.frontier)

        self.rbt_pos = CenteredArrowItem(tipAngle=60, headLen=10, tailLen=5, tailWidth=7, pen={'color': 'w', 'width': 2},  brush='r')
            #(pg.ScatterPlotItem(brush=pg.mkBrush(width=15, color='r'), pen=pg.mkPen(None), pxMode=False))
        self.imv_v.addItem(self.rbt_pos)

        self.goal_pos = pg.ScatterPlotItem(size=30, brush=pg.mkBrush(color='#FFAAEE'))
        self.imv_v.addItem(self.goal_pos)

        self.tmp_goal = pg.ScatterPlotItem(brush=pg.mkBrush(color='#00FFFF'), symbol='x', size=15, pen=pg.mkPen(None))
        self.imv_v.addItem(self.tmp_goal)

        self.pomdp = pg.ScatterPlotItem()
        self.imv_v.addItem(self.pomdp)

        self.Ui_buttons(self)
        self.show()
        self.imv.show()



    def Ui_buttons(self, parent):
        # Buttons for control
        self.button_list = QPushButton(parent=parent, text=">")
        self.button_list.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint)
        self.button_list.setFixedSize(15, 15)
        self.button_list.move(710, 10)
        self.button_list.setCheckable(True)
        self.button_list.clicked.connect(self.open_list)

        # button for frontier
        self.frontier_btn = QPushButton(parent=parent, text="Frontier")
        self.frontier_btn.move(733, 10)
        self.frontier_btn.setFixedSize(80, 18)
        self.frontier_btn.setCheckable(True)
        self.frontier_btn.setChecked(True) # keeps button clicked
        self.frontier_btn.clicked.connect(self.frontier_actn)

        # button for rbt pos
        self.rbt_pos_btn = QPushButton(parent=parent, text="Rbt Pose")
        self.rbt_pos_btn.move(733, 40)
        self.rbt_pos_btn.setFixedSize(80, 18)
        self.rbt_pos_btn.setCheckable(True)
        self.rbt_pos_btn.setChecked(True)
        self.rbt_pos_btn.clicked.connect(self.rbt_pos_actn)

        # button for rbt pos
        self.tmp_goal_btn = QPushButton(parent=parent, text="Tmp Goal")
        self.tmp_goal_btn.move(733, 70)
        self.tmp_goal_btn.setFixedSize(80, 18)
        self.tmp_goal_btn.setCheckable(True)
        self.tmp_goal_btn.setChecked(True)
        self.tmp_goal_btn.clicked.connect(self.tmp_goal_actn)

        # button for Map pth
        self.map_pth_btn = QPushButton(parent=parent, text="Path")
        self.map_pth_btn.move(733, 100)
        self.map_pth_btn.setFixedSize(80, 18)
        self.map_pth_btn.setCheckable(True)
        self.map_pth_btn.setChecked(True)
        self.map_pth_btn.clicked.connect(self.map_path_actn)

        # button for pomdp positions
        self.pomdp_btn = QPushButton(parent=parent, text="Pomdp")
        self.pomdp_btn.move(733, 130)
        self.pomdp_btn.setFixedSize(80, 18)
        self.pomdp_btn.setCheckable(True)
        self.pomdp_btn.setChecked(True)
        self.pomdp_btn.clicked.connect(self.pomdp_actn)

    def open_list(self):
        if self.button_list.isChecked():
            self.button_list.setText("<")

            self.resize(820, 588)
        else:
            self.button_list.setText(">")
            self.resize(725, 588)

    def frontier_actn(self):
        if self.frontier_btn.isChecked():
            self.frontier.setBrush(pg.mkBrush(color='#F7982f'))
        else:
            self.frontier.setBrush(pg.mkBrush(None))

    def rbt_pos_actn(self):
        if self.rbt_pos_btn.isChecked():
            self.rbt_pos.setBrush(pg.mkBrush(color='r', width=15))
        else:
            self.rbt_pos.setBrush(pg.mkBrush(None))
    def tmp_goal_actn(self):
        if self.tmp_goal_btn.isChecked():
            self.tmp_goal.setBrush(pg.mkBrush(color='#00FFFF'), symbol='x', size=15)
        else:
            self.tmp_goal.setBrush(pg.mkBrush(None))

    def map_path_actn(self):
        if self.map_pth_btn.isChecked():
            self.map_pth.setPen(pg.mkPen({'color': "#0000FF", 'width': 4, 'dash': [2, 2]}))
        else:
            self.map_pth.setPen(pg.mkPen(None))

    def pomdp_actn(self):
        if self.pomdp_btn.isChecked():
            self.pomdp.setBrush(pg.mkBrush(color='#8C5C32'))
        else:
            self.pomdp.setBrush(pg.mkBrush(None))
        # self.pixmap = QPixmap()
        #
        # self.resize(self.pixmap.width(), self.pixmap.height())
        # screenSize = QScreen.availableGeometry(QApplication.primaryScreen())
        # frmX = (screenSize.width() - self.width()) / 2
        # frmY = (screenSize.height() - self.height()) / 2
        # self.move(frmX, frmY)
        # self.show()

        # Window dimensions
        # geometry = self.screen().availableGeometry()
        # self.setFixedSize(geometry.width() * 0.8, geometry.height() * 0.7)
class robot_controls():
    def __init__(self, lidarMaxDist):
        self.lidarMaxDist = lidarMaxDist
        self.pub = rospy.Publisher('waypoint', Vector3, queue_size=5)
        self.finished_path = False
        self.vis_queue = Queue()
        self.vis_thread = Process(target=self.visualize_plot)
        self.vis_thread.start()
        #
        #

        # fig = plt.figure()  # the figure will be reused later
        # axe = fig.add_subplot(111)

        # _thread.start_new_thread(self.visualize_plot, (self.vis_queue, fig, axe))
        # p = multiprocessing.Process(target=self.visualize_plot, args=(self.vis_queue,))
        # p.start()
    def visualize_plot(self):
        app = QApplication(sys.argv)
        self.window = MainWindow()
        # self.window.show()
        # window.resize(400, 300)
        timer = QtCore.QTimer()
        timer.timeout.connect(self._update)
        timer.start(50)
        app.exec()
        # app = QtWidgets.QApplication([])
        #
        # win = pg.GraphicsLayoutWidget(title="Basic plotting examples")
        # win.resize(1000, 600)
        # win.setWindowTitle('pyqtgraph example: Plotting')
        # plot = win.addPlot(title="Frontier")
        # self.curve = plot.plot(pen='y')
        #

        #
        # app.exec()
        # while True:
        #     try:
        #         if not que_data.empty():
        #             info = que_data.get()
        #             print(info)
        #             # plot info
        #             plt.figure()
        #             # plt.ion()
        #             plt.clf()
        #             # plt.subplot(121)
        #             plt.imshow(info.pmap, cmap=plt.get_cmap('GnBu'))
        #             plt.scatter(info.map_path_y, info.map_path_x)
        #             plt.scatter(info.goal_pos_map[1], info.goal_pos_map[0], marker="*")
        #             # plt.scatter(info.rbt_tmp_goal[1], info.rbt_tmp_goal[0], s=10, marker="^")
        #             plt.scatter(info.rbt_pos_map[1], info.rbt_pos_map[0], marker="x")
        #             # plt.plot([info.rbt_pos_map[1], info.rbt_pos_map[1] + 10 * math.cos(yaw)],
        #             #          [rbt_pos_map[0], rbt_pos_map[0] + 10 * math.sin(yaw)], color="white", markersize=2)
        #             frontier_XY = np.zeros((len(info.frontier), 3))
        #             for itf, f in enumerate(info.frontier):
        #                 frontier_XY[itf, 0] = f[0]
        #                 frontier_XY[itf, 1] = f[1]
        #             sc = plt.scatter(frontier_XY[:, 1], frontier_XY[:, 0], c="#F7982f", s=5, cmap=plt.get_cmap('Reds'))
        #             sc = plt.scatter(frontier_XY[0, 1], frontier_XY[0, 0], c="#e05d25", s=5, cmap=plt.get_cmap('Reds'))
        #             plt.scatter(info.rbt_tmp_goal[1], info.rbt_tmp_goal[0], c='green', s=50)
        #             plt.show()
        #
        #             plt.pause(1)
        #     except:
        #         pass

    def _update(self):
        while not self.vis_queue.empty():
            item = self.vis_queue.get()

            # im_np = np.transpose(item['pmap'], (1, 0, 2)).copy()
            self.window.imv.clear()
            self.window.imv.setImage(item["pmap"])

            if item["map_path_x"]:
                self.window.map_pth.clear()
                self.window.map_pth.setData(x=item["map_path_x"], y=item["map_path_y"])

            if item["rbt_pos_map"]:
                self.window.rbt_pos.setPos(item["rbt_pos_map"][0], item["rbt_pos_map"][1])
                self.window.rbt_pos.setStyle(angle=item["rotate"])

            if item["goal_pos_map"]:
                self.window.goal_pos.clear()
                self.window.goal_pos.setData(x=[item["goal_pos_map"][0]], y=[item["goal_pos_map"][1]])

            if item["rbt_tmp_goal"] is not None:
                self.window.tmp_goal.clear()
                self.window.tmp_goal.setData(x=[item["rbt_tmp_goal"][0]], y=[item["rbt_tmp_goal"][1]])

            if item["frontier"]:
                self.window.frontier.clear()
                frontier_XY = np.zeros((len(item["frontier"]), 3))
                for itf, f in enumerate(item["frontier"]):
                    frontier_XY[itf, 0] = f[0]
                    frontier_XY[itf, 1] = f[1]
                self.window.frontier.setData(x=frontier_XY[:, 0], y=frontier_XY[:, 1])

            if item["pomdp"]:
                #self.window.pomdp.clear()
                # pdp_x = []
                # pdp_y = []
                # clr = []
                # for t in item["pomdp"].all_nodes():
                #     pdp_x.append(t.data.coord[0])
                #     pdp_y.append(t.data.coord[1])
                #     if t.data.visited:
                #         clr.append(pg.mkBrush(color='#B8D3D9'))
                #     else:
                #         clr.append(pg.mkBrush(color='#0CB1F2'))
                rot = item["pomdp"]
                # print(f'visualized angle = {rot}')

                arr = [item["rbt_pos_map"][0], item["rbt_pos_map"][1]]  # arrow shape
                tet = -math.atan(arr[0]/arr[1])
                rot_mat = [[np.cos(tet), np.sin(tet), 0],
                           [-np.sin(tet), np.cos(tet), 0], [0, 0, 1]]
                arr = np.matmul([arr[0], arr[1], 1], rot_mat)

                arr = np.matmul([[1, 0, 7.5], [0, 1, -20], [0, 0, 1]], [[arr[0]], [arr[1]], [1]])

                rot_mat = [[np.cos(rot), np.sin(rot), 0],
                           [-np.sin(rot), np.cos(rot), 0], [0, 0, 1]]
                arr = np.matmul([arr[0,0], arr[1,0], arr[2,0]], rot_mat)

                rot_mat = [[np.cos(-tet), np.sin(-tet), 0],
                                    [-np.sin(-tet), np.cos(-tet), 0], [0, 0, 1]]
                arr = np.matmul([arr[0], arr[1], arr[2]], rot_mat)
                #self.window.pomdp.setPos(item["rbt_pos_map"][0], item["rbt_pos_map"][1])
                #self.window.pomdp.setStyle(angle=-rot)


                #self.window.pomdp.setBrush(clr)
            self.vis_queue.empty()


    def get_map(self):
        Map = rospy.wait_for_message('map', OccupancyGrid, timeout=5)

        temp_map = np.zeros(Map.info.width ** 2)
        # Map info : -1 unknown, 100 obstacle, 0 known location
        for e in range(0, Map.info.width * Map.info.height):
            temp_map[e] = Map.data[e]
            # if temp_map[e] == -1:
            #     temp_map[e] = 1
            # if temp_map[e] == 0:
            #     temp_map[e] = 10
            if temp_map[e] == 100:
                temp_map[e] = 1
        return temp_map.reshape((Map.info.width, Map.info.width), order='f'), Map


    def getOdometry(self):
        odom = None
        while odom is None:
            try:
                odom = rospy.wait_for_message('odom', Odometry, timeout=5)
            except:
                pass
        rbt_position = odom.pose.pose.position
        rbt_orientation = odom.pose.pose.orientation
        orientation_list = [rbt_orientation.x, rbt_orientation.y, rbt_orientation.z, rbt_orientation.w]
        _, _, yaw = euler_from_quaternion(orientation_list)
        yaw = yaw

        return rbt_position, rbt_orientation, yaw


    def getLaserScan(self):
        data = None
        scan_range = []
        lds = [0] * 359
        while data is None:
            try:
                data = rospy.wait_for_message('scan', LaserScan, timeout=5)
                od = rospy.wait_for_message('odom', Odometry, timeout=5)
            except:
                pass
        for e, i in enumerate(range(0, 359)):
            lds[e] = data.ranges[i]
        for i in range(len(lds)):
            if lds[i] == float('Inf'):
                scan_range.append(self.lidarMaxDist)
            elif np.isnan(lds[i]):
                scan_range.append(0)
            elif lds[i] == 0:
                scan_range.append(self.lidarMaxDist)
            else:
                scan_range.append(lds[i])
        return np.linspace(0, 2 * np.pi, 359), lds


    def pause_sim(self, info):
        from std_srvs.srv import Empty
        if info == "pause":
            pause_physics_client = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
            pause_physics_client()
        else:
            pause_physics_client = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
            pause_physics_client()

    def is_debug(self):
        import sys

        gettrace = getattr(sys, 'gettrace', None)

        if gettrace is None:
            return False
        else:
            v = gettrace()
            if v is None:
                return False
            else:
                return True
    def waypoint_publisher(self, paths):


        v_goal = Vector3()
        rbt_pos, _, yaw = self.getOdometry()
        exit_path = False
        for i in paths:
            goal = i
            v_goal.x = goal[0]
            v_goal.y = goal[1]
            old_goal = []
            prev_pos = []
            dist_trav = 0
            while True:
                rbt_pos, orient, yaw = self.getOdometry()

                prev_pos.append(rbt_pos)
                # done = self.go2goal([rbt_pos.x, rbt_pos.y], goal, yaw, orient)
                # self.pub = rospy.Publisher('waypoint', Vector3, queue_size=10)
                if old_goal != goal:
                    if self.is_debug():
                        self.pub.unregister()
                        for ii in range(5):
                            self.pub = rospy.Publisher('waypoint', Vector3, queue_size=5)
                            self.pub.publish(v_goal)
                    else:
                        for ii in range(5):
                            self.pub.publish(v_goal)
                    old_goal = goal

                if dist(paths[-1], [rbt_pos.x, rbt_pos.y]) < 0.5:
                    print("Temp goal reached")

                if i != paths[-1]:
                    if dist(goal, [rbt_pos.x, rbt_pos.y]) < 0.5:
                        #print("Waypoint reached")
                        break
                else:
                    if dist(paths[-1], [rbt_pos.x, rbt_pos.y]) < 0.5:
                        # print((paths[-1], [rbt_pos.x, rbt_pos.y]))
                        print("Final Waypoint reached")
                        self.finished_path = True
                        break

                # print(goal, [rbt_pos.x, rbt_pos.y], dist(goal, [rbt_pos.x, rbt_pos.y]))

                if dist(paths[0], paths[-1]) < 0.5:
                    print("Paths not enough")
                    self.finished_path = False
                    break

                # If stuck, exit path and rerun the SPT
                for it, k in enumerate(prev_pos):
                    if it < 0:
                        dist_trav = dist_trav + math.sqrt(
                            (k.x - prev_pos[it - 1].x) ** 2 + (k.y - prev_pos[it - 1].y) ** 2)
                if len(prev_pos) > 200 and dist_trav < 0.3:
                    print("Oops! Stuck")
                    exit_path = True
                    break

                # for plotting purpose
                pmap, Map = self.get_map()
                frontier, frontier_center, grpd_frontier = calculate_frontiers(pmap)
                info = {
                    "pmap": pmap,
                    "map_path_x": None,
                    "map_path_y": None,
                    "goal_pos_map": None,
                    "rbt_tmp_goal": None,
                    "rbt_pos_map": odom_to_mapcoord([rbt_pos.x, rbt_pos.y], Map),
                    "frontier": frontier_center,
                    "pomdp": None,
                    "rotate": None
                }
                self.vis_queue.put(info)

    def waypoint_publisher_habitat(self, env, path_x, path_y, rbt_tmp_goal):
        # 1 agent moves forward. Agent moves in the direction of +x 0.25m
        # 2 rotates right 30deg
        # 3 rotates left 30deg
        # 0 agent stop,4:lookup,5:lookdown
        # robot heading angle starts 0 from left, top half +ve 0~3.14, bottom half -ve 0~-3.14
        if path_x == None:
            print("No path can be found")
            env.error_frontier.append(rbt_tmp_goal)
            return # no path can be found

        new_path_x = [path_x[0]]
        new_path_y = [path_y[0]]
        prevdist = 1
        for _t, t in enumerate(zip(path_x, path_y)):
            if _t < len(path_x)-1:
                if dist(t, [path_x[_t + 1], path_y[_t + 1]]) != prevdist:
                    prevdist = dist(t, [path_x[_t + 1], path_y[_t + 1]])
                    new_path_x.append(t[0])
                    new_path_y.append(t[1])
        new_path_x.append(path_x[-1])
        new_path_y.append(path_y[-1])


        exit_path = False
        for i in zip(new_path_x, new_path_y):
            goal = (i[1], i[0])

            pose = env.agent_coords

            old_goal = []
            prev_pos = []
            dist_trav = 0
            while True:
                repeated = False
                rbt_pos = env.agent_coords
                yaw = env.agent_map_pos_list[-1][2]
                alpha = 100
                done = False

                if dist(goal, rbt_pos) < 1:
                    break #temp goal is same as rbt pos


                e_gtg = [goal[0] - rbt_pos[0] + 0.001, goal[1] - rbt_pos[1] + 0.001]
                # k_gtg = 0.3* 1 - ((math.exp(-alpha * (norm(e_gtg) ** 2))) / (norm(e_gtg)))
                # self.u_gtg = [k_gtg * element for element in e_gtg]
                # u = self.u_gtg
                # va = np.matmul(np.array([[1, 0], [0, (1 / 1)]]),
                #                np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]]))
                # va = np.matmul(va, np.array(u))
                # angle = round(va[1], 3)
                # vel = round(va[0], 3)
                #
                # quad = angle % (2 * math.pi)
                #
                # an = np.matmul(np.matmul(np.array([[1, 0], [0, (1 / 1)]]),
                #           np.array([[math.cos(3.14-yaw), -math.sin(3.14-yaw)], [math.sin(3.14-yaw), math.cos(3.14-yaw)]])), e_gtg)
                # d_a = 3.14-yaw - math.atan2(an[1], an[0])
                # act = 1
                # if d_a<-0.7: act = 2
                # if d_a>0.7: act = 3
                # print(act)
                #
                #
                # choose action as per velocity
                # act = 0
                # if angle > 0.4 and angle <= math.pi:
                #     act = 3
                # elif angle < 0.4 or angle > 5.9:
                #     act = 1
                # elif angle > math.pi and angle <= 5.9:
                #     act = 2


                # b4_act_dist = dist(rbt_pos, goal)
                #
                # rbt_head_ang = env.agent_map_pos_list[-1][2]
                # v1_u = rbt_pos / np.linalg.norm(rbt_pos)
                # v2_u = goal / np.linalg.norm(goal)
                # #goal_angle = np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))
                # goal_angle = math.atan((rbt_pos[1]-goal[1])/(rbt_pos[0]-goal[0]+0.00001))
                # diff_angle = rbt_head_ang - goal_angle
                # if diff_angle < -0.4:
                #     act = 2
                # elif diff_angle > 0.4:
                #     act = 3
                # elif diff_angle == 0:
                #     break # robot is on the tmep goal
                # else:
                #     act = 1

                # if len(env.act_list) > 4:
                #     if 1 not in env.act_list[-4:]:
                #         act = 1

                # plt.imshow(env.occ_map)
                # plt.scatter(new_path_y, new_path_x, c='r')
                # _head = np.matmul(np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]), [20,0])
                # plt.plot([rbt_pos[0], rbt_pos[0]+_head[0]], [rbt_pos[1], rbt_pos[1]+_head[1]], linewidth=5)


               # act = int(input())
                #########
                # an = np.matmul(np.matmul(np.array([[1, 0], [0, (1 / 1)]]),
                #                          np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])),
                #                e_gtg)
                # goal_angle = yaw - math.atan2(an[1], an[0])
                # # goal_angle = math.atan2(goal[1], goal[0]) -3.14
                # angle_2_goal = goal_angle
                # if goal_angle < -math.pi:
                #     angle_2_goal = 2.0 * math.pi + goal_angle
                # if goal_angle > math.pi:
                #     angle_2_goal = -2.0 * math.pi + goal_angle
                #
                # if abs(angle_2_goal) < math.radians(15):
                #     act = 1
                # elif angle_2_goal > math.pi or ((angle_2_goal < 0) and (angle_2_goal > -math.pi)):
                #     act = 3
                # else:
                #     act = 2
                # act = 1
                # goal_angle = -yaw-math.atan2(e_gtg[1],e_gtg[0])
                #
                # if math.atan2(e_gtg[1],e_gtg[0]) < 0.5 and math.atan2(e_gtg[1],e_gtg[0]) > -0.5:
                #     goal_angle = yaw - math.atan2(e_gtg[1], e_gtg[0])
                #
                # if goal_angle < -math.pi:
                #     goal_angle = 2.0 * math.pi + goal_angle
                # if goal_angle > math.pi:
                #     goal_angle = -2.0 * math.pi + goal_angle
                #
                # if goal_angle < -0.5:
                #     act = 2
                # elif goal_angle > 0.5:
                #     act = 3
                #
                # d_pro = np.dot(np.array(+yaw), np.array(math.atan2(e_gtg[1],e_gtg[0])))
                # if d_pro > 0.5:
                #     act = 3
                # elif d_pro < -0.5:
                #     act = 2
                # else:
                #     act = 1



                #vec_goal = e_gtg
                vec_goal = np.matmul(np.array([[math.cos(-math.pi/2), -math.sin(-math.pi/2)], [math.sin(-math.pi/2), math.cos(-math.pi/2)]]),
                               e_gtg)
                #vec_goal = np.matmul(np.array([[math.cos(3.14), 0, math.sin(3.14)],[0,1,0], [ -math.sin(3.14),0, math.cos(3.14)]]),
                         # [vec_goal[0], vec_goal[1], 0])
                vec_robot = np.matmul(np.array([[math.cos(yaw+3.14), -math.sin(yaw+3.14)], [math.sin(yaw+3.14), math.cos(yaw+3.14)]]),
                                     np.array([dist(rbt_pos,goal), 0]))
                vec_right = np.matmul(np.array([[math.cos(-(math.pi/6)), -math.sin(-(math.pi/6))],
                                               [math.sin(-(math.pi/6)), math.cos(-(math.pi/6))]]), vec_robot)
                vec_left = np.matmul(np.array([[math.cos((math.pi/6)), -math.sin((math.pi/6))],
                                               [math.sin((math.pi/6)), math.cos((math.pi/6))]]), vec_robot)

                dot_pro = [np.dot(vec_goal[:2], vec_robot), np.dot(vec_goal[:2], vec_left), np.dot(vec_goal[:2], vec_right)]
                # if np.argmax(dot_pro) == 0:
                #     vec_goal = np.matmul(np.array(
                #         [[math.cos(3.14), 0, math.sin(3.14)], [0, 1, 0], [-math.sin(3.14), 0, math.cos(3.14)]]),
                #                           [vec_goal[0], vec_goal[1], 0])
                #     dot_pro = [np.dot(vec_goal[:2], vec_robot), np.dot(vec_goal[:2], vec_left),
                #                np.dot(vec_goal[:2], vec_right)]

                if np.argmax(dot_pro) == 1:
                    act = 3
                elif np.argmax(dot_pro) == 2:
                    act = 2
                else:
                    act = 1

                # Check if still in avoid obstacle stage
                if env.avoid_obstacle:
                    act = env.avoid_obstacle.pop(0)

                # Check if next point is navigable
                npse = np.matmul(np.array([[math.cos(yaw), -math.sin(yaw)],
                                           [math.sin(yaw), math.cos(yaw)]]), [0.25, 0])
                nextpose = np.array([env.agent_map_pos_list[-1][0]+npse[0], env.scene_height,
                                     -(env.agent_map_pos_list[-1][1]+npse[1])])

                # Check if robot is stuck, and cannot be found by is_navigable
                if len(env.agent_coord_list) > 15:
                    repeated = env.agent_coord_list[-15:].count(env.agent_coord_list[-1]) == 15

                # if ((not env.env._sim.is_navigable(nextpose) and act == 1) ):
                #     print("Not navigable")
                #     repeated = False
                #     for ch in range(1, 5, 1):
                #         n_right = np.matmul(np.array([[math.cos(yaw-((math.pi / 6)*ch)), -math.sin(yaw-((math.pi / 6)*ch))],
                #                                       [math.sin(yaw-((math.pi / 6)*ch)), math.cos(yaw-((math.pi / 6)*ch))]]),
                #                             [0.25, 0])
                #         n_left = np.matmul(np.array([[math.cos(yaw+((math.pi / 6)*ch)), -math.sin(yaw+((math.pi / 6)*ch))],
                #                                      [math.sin(yaw+((math.pi / 6)*ch)), math.cos(yaw+((math.pi / 6)*ch))]]),
                #                            [0.25, 0])
                #         np_right = np.array([env.agent_map_pos_list[-1][0]+n_right[0], env.scene_height,
                #                              -(env.agent_map_pos_list[-1][1]+n_right[1])])
                #         np_left = np.array([env.agent_map_pos_list[-1][0]+n_left[0], env.scene_height,
                #                             -(env.agent_map_pos_list[-1][1]+n_left[1])])
                #         if env.env._sim.is_navigable(np_right):
                #             for _ch in range(ch):
                #                 env.avoid_obstacle.append(2)
                #             env.avoid_obstacle.append(1)
                #             act = 2
                #             break
                #         elif env.env._sim.is_navigable(np_left):
                #             for _ch in range(ch):
                #                 env.avoid_obstacle.append(3)
                #             env.avoid_obstacle.append(1)
                #             act = 3
                #             break
                    # moveout from obstacle, turn and move forward



                # plt.clf()
                # plt.plot([0, vec_robot[0]], [0, vec_robot[1]], '-k+')
                # plt.plot([0, vec_goal[0]], [0, vec_goal[1]], '-r+')
                # plt.plot([0, vec_left[0]], [0, vec_left[1]], '-go')
                # plt.plot([0, vec_right[0]], [0, vec_right[1]], '-bo')
                # plt.axis('scaled')
                tmp_goal_pose = env.pxl_coords_to_pose(rbt_tmp_goal, env.pose_range,env.coords_range,env.WH)
                act = env.follower.get_next_action(
                    (tmp_goal_pose[0], env.scene_height, -tmp_goal_pose[1])
                    #env.env.current_episode.goals[0].position
                )
                if act is None or act==0:
                    act = 1

                env.act_list.append(act)
                print("Action: " + str(act))
                ob, _pose = env.get_obs_and_pose_by_action(act)
                env.agent_pos = np.array([_pose[0], env.scene_height, _pose[1]])
                self.obs_list = []
                self.pose_list = []
                for rot in [90, 180, 270, 0]:
                    heading_angle = rot / 180 * np.pi
                    heading_angle = env.plus_theta_fn(heading_angle, -_pose[2])
                    obs, pose = env.get_obs_and_pose(env.agent_pos, heading_angle)
                    env.obs_list.append(obs)
                    env.pose_list.append(pose)


                env.run()

                # get out of obstacle
                if len(env.agent_coord_list) > 2 and act == 1:
                    if dist(env.previous_pos, env.agent_coord_list[-1])<2:
                        print("Stuck in an obstacle")
                        env.collision_map[env.agent_coords[1]-3: env.agent_coords[1]+3,
                        env.agent_coords[0]-3: env.agent_coords[0]+3] = 1

                        env.reposition()
                        return
                    else:
                        env.previous_pos = env.agent_coords


                if len(env.agent_coord_list) > 15:
                    if env.agent_coord_list[-15:].count(env.agent_coord_list[-1]) == 15:
                        print("Stuck")
                        break

                if dist(goal, env.agent_coords) < 10 or dist(rbt_tmp_goal, env.agent_coords)<10:
                    print("waypoint reached")
                    break



                # for plotting purpose
                frontier, frontier_center, grpd_frontier = calculate_frontiers(env.occ_map)
                info = {
                    "pmap": env.occ_map,
                    "map_path_x": None,
                    "map_path_y": None,
                    "goal_pos_map": env.goal_map,
                    "rbt_tmp_goal": None,
                    "rbt_pos_map": [env.agent_coords[1], env.agent_coords[0]],
                    "frontier": frontier_center,
                    "pomdp": None,
                    "rotate": -(env.agent_map_pos_list[-1][2]*180)/np.pi
                }
                self.vis_queue.put(info)
                plt.imshow(env.obs_list[-1]["rgb"])

                plt.show()
                plt.pause(0.01)


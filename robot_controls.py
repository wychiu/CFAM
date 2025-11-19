#!/usr/bin/env python

import matplotlib.pyplot as plt
import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid
import math
import cv2
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
import tf
from tf.transformations import euler_from_quaternion
from geometry_msgs.msg import Vector3
from miscellaneous import dist, odom_to_mapcoord, map_to_odomcoord, rotate_mat
from frontier import calculate_frontiers
from threading import Thread
import pyqtgraph as pg
from multiprocessing import Process, Manager, Queue

from geometry_msgs.msg import PoseStamped
from numpy.linalg import norm

#from pyqtgraph.Qt import QtGui, QtWidgets
#from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QPushButton
#from PySide6 import QtCore
#from PyQt6.QtWidgets import QMainWindow, QPushButton, QVBoxLayout
#from PyQt6 import QtCore
from PyQt5.QtWidgets import QMainWindow, QPushButton, QApplication
from PyQt5 import QtCore,QtGui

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
        #self.imv_v.setTransform(QtGui.QTransform(1, 0, 0, 0, -1, 0))
        self.imv_v.invertY(False)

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
        temp_map = temp_map.reshape((Map.info.width, Map.info.width), order='f')
        return temp_map, Map

    def get_map_lidarcam(self):
        Map = rospy.wait_for_message('map', OccupancyGrid, timeout=5)
        RS_Map = rospy.wait_for_message('rtabmap/grid_map', OccupancyGrid, timeout=5)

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
        temp_map = temp_map.reshape((Map.info.width, Map.info.width), order='f')

        # REalsence map convertion and dilation
        RStemp_map = np.zeros(RS_Map.info.width * RS_Map.info.height)
        # Map info : -1 unknown, 100 obstacle, 0 known location
        for e in range(0, RS_Map.info.width * RS_Map.info.height):
            RStemp_map[e] = RS_Map.data[e]
            if RS_Map.data[e] == 100:
                RStemp_map[e] = -1
            # if temp_map[e] == -1:
            #     temp_map[e] = 1
            # if temp_map[e] == 0:
            #     temp_map[e] = 10
            # if RStemp_map[e] == 100:
            #     RStemp_map[e] = 1
        RStemp_map = RStemp_map.reshape((RS_Map.info.width, RS_Map.info.height), order='f')
        kernel = np.ones((3, 3), np.uint8)
        RStemp_map = cv2.dilate(RStemp_map, kernel, iterations=1)

        for ew in range(0, RS_Map.info.width):
            for eh in range(0, RS_Map.info.height):
                new, neh = map_to_odomcoord([ew,eh],RS_Map)
                m_new, m_neh = odom_to_mapcoord([new,neh], Map)
                if RStemp_map[ew,eh] != -1:
                    temp_map[m_new, m_neh] = RStemp_map[ew,eh]

        return temp_map, Map


    def getOdometry(self):
        odom = None
        while odom is None:
            try:
                odom = rospy.wait_for_message('odom', Odometry, timeout=5)
                # odom = rospy.wait_for_message('slam_out_pose', PoseStamped, timeout=5)
            except:
                pass
        rbt_position = odom.pose.pose.position
        rbt_orientation = odom.pose.pose.orientation
        orientation_list = [rbt_orientation.x, rbt_orientation.y, rbt_orientation.z, rbt_orientation.w]
        # rbt_position = odom.pose.position
        # rbt_orientation = odom.pose.orientation
        # orientation_list = [rbt_orientation.x, rbt_orientation.y, rbt_orientation.z, rbt_orientation.w]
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
                od = rospy.wait_for_message('odometry/filtered', Odometry, timeout=5)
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
            if exit_path: break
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
                # if old_goal != goal:
                #     if self.is_debug():
                #         self.pub.unregister()
                #         for ii in range(5):
                #             self.pub = rospy.Publisher('waypoint', Vector3, queue_size=5)
                #             self.pub.publish(v_goal)
                #     else:
                #         for ii in range(5):
                #             self.pub.publish(v_goal)
                    #old_goal = goal

                if dist(paths[-1], [rbt_pos.x, rbt_pos.y]) < 0.5:
                    print("Temp goal reached")
                    break

                if i != paths[-1]:
                    if dist(goal, [rbt_pos.x, rbt_pos.y]) < 1:
                        #print("Waypoint reached")
                        break
                else:
                    if dist(paths[-1], [rbt_pos.x, rbt_pos.y]) < 1:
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
                tmp_goal_pos = odom_to_mapcoord([paths[-1][0], paths[-1][1]], Map)
                for fc in frontier_center:
                    if fc[0]==tmp_goal_pos[0] and fc[1]==tmp_goal_pos[1]:
                        exit_path=True
                        break
                info = {
                    "pmap": pmap,
                    "map_path_x": None,
                    "map_path_y": None,
                    "goal_pos_map": None,
                    "rbt_tmp_goal": None,
                    "rbt_pos_map": odom_to_mapcoord([rbt_pos.x, rbt_pos.y], Map),
                    "frontier": frontier_center,
                    "pomdp": None,
                    "rotate": 180-(yaw*180)/np.pi
                }
                self.vis_queue.put(info)


#!/usr/bin/env python

import rospy

from nav_msgs.msg import Odometry, OccupancyGrid
import cv2
import math
import numpy as np
import matplotlib.pyplot as plt

import torch.nn.functional as F
import pytorch_lightning as pl
from torch import Tensor
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, SequentialSampler
from utils.Dijkstra import Dijkstra
from utils.miscellaneous import dist
from numpy.linalg import norm
from scipy.interpolate import CubicSpline

import tf

nemap = np.zeros([1, 2, 30, 30])
device = torch.device(
    "cuda:0") if torch.cuda.is_available() else torch.device("cpu")

def findshortpath(map, start, goal):
    pmap = np.copy(map)
    done = False
    i = start[0]
    j = start[1]
    x = [i]
    y = [j]
    prev_pos = [0, 0]
    kernel_size = 5
    rep_count = 0
    # for row in range(30):
    #     for col in range(30):
    #         if pmap[row, col] < 0 and pmap[row, col] > -1:
    #             goal_value = pmap[row, col]
    # If starting position is in obstacle, can help get out of obstacle
    if pmap[i, j] <= -1:
        if pmap[i - 1][j] > 0:
            i = i-1
        if pmap[i + 1][j] > 0:
            i = i+1
        if pmap[i][j-1] > 0:
            j = j - 1
        if pmap[i][j + 1] > 0:
            j = j + 1

    # Generate kernel
    # for i in range(kernel_size):
    #     for j in range(kernel_size):
    #         kernel[i][j] = [0 , 0]

    all_wt = np.zeros([kernel_size, kernel_size])
    # plt.ion()
    while not done:
        # wt = pmap[i, j]
        prev_pos = [i, j]
        try:
            # all_wt = [pmap[i - 1][j], pmap[i + 1][j], pmap[i][j - 1], pmap[i][j + 1],
            #           pmap[i - 1][j + 1], pmap[i + 1][j + 1], pmap[i - 1][j - 1], pmap[i + 1][j - 1]]
            for row in range(kernel_size):
                for col in range(kernel_size):
                    all_wt[row][col] = pmap[i+row-int(kernel_size/2), j+col-int(kernel_size/2)]
            all_wt[all_wt < 0] = np.nan
            minval_index = np.where(all_wt == np.nanmin(all_wt))
            i = i + minval_index[0][0] - int(kernel_size/2)
            j = j + minval_index[1][0] - int(kernel_size/2)
        except:
            break

        # for m, n in enumerate(all_wt):
        #     if n < 0:
        #         all_wt[m] = math.inf
        #
        #
        # for k, kk in enumerate(all_wt < pmap[i][j]):
        #     if kk == True and all_wt[k] == min(all_wt):
        #         min_index = k
        #         break
        #     else:
        #         min_index = 8
        # if (min_index == 0):
        #     i = i - 1
        # if (min_index == 1):
        #     i = i + 1
        # if (min_index == 2):
        #     j = j - 1
        # if (min_index == 3):
        #     j = j + 1
        # if (min_index == 4):
        #     i = i - 1
        #     j = j + 1
        # if (min_index == 5):
        #     i = i + 1
        #     j = j + 1
        # if (min_index == 6):
        #     j = j - 1
        #     i = i - 1
        # if (min_index == 7):
        #     j = j - 1
        #     i = i + 1
        if [i, j] == prev_pos:
            rep_count = rep_count + 1
        else:
            rep_count = 0

        # Check if new point is next to obstacle
        # if pmap[i-1][j] <= -1 or pmap[i+1][j] <= -1 or pmap[i][j-1] <= -1 or pmap[i][j+1] <= -1 or pmap[i - 1][j+1] <= \
        #         -1 or pmap[i+1][j+1] <= -1 or pmap[i-1][j-1] <= -1 or pmap[i+1][j-1] <= -1:
        #     pmap[i][j] = np.nanmax(all_wt)
        #     i = prev_pos[0]
        #     j = prev_pos[1]
        #
        #     continue
        x.append(i)
        y.append(j)

        if [i, j] == goal or rep_count > 0:
            x.pop()
            y.pop()
            done = True
        # plt.plot(y, x, color='White', linewidth='4')

    return x, y

def repulsive_force(map):
    repul_map = [[[0, 0] for col in range(map.shape[1])] for row in range(map.shape[0])]
    freespace = [fresp for fresp in zip(np.where(map!=-1)[0],np.where(map!=-1)[1])]
    obspace = [esp for esp in zip(np.where(map==-1)[0],np.where(map==-1)[1])]
    check = 4
    for fr in freespace:
        obspace = map[fr[0] - check: fr[0] + check + 1, fr[1] - check: fr[1] + check + 1]
        er_p = [erp for erp in zip(np.where(obspace == -1)[0],np.where(obspace == -1)[1])]
        if len(er_p) > 0:
            er_dis = [dist(fr, os) for os in er_p]
            error_pos = er_p[np.where(er_dis == min(er_dis))[0][0]]

            x_ki = fr[0] - error_pos[0]
            y_ki = fr[1] - error_pos[1]
            # repul_map[fr[0]][fr[1]] = [repul_map[fr[0]][fr[1]][0] + (x_ki/dist(fr, error_pos)),
            #                                repul_map[fr[0]][fr[1]][1] + (y_ki/dist(fr, error_pos))]
            repul_map[fr[0]][fr[1]] = [repul_map[fr[0]][fr[1]][0] *2 ,
                                           repul_map[fr[0]][fr[1]][1] *2]
    return repul_map


def behavior_ctrlr(map, x, y):
    check = 4
    x_new=[]
    y_new=[]
    rf = repulsive_force(map)
    for _k, k in enumerate(zip(x,y)):
        # tgt = map[int(k[0])-check: int(k[0])+check+1, int(k[1])-check: int(k[1])+check+1]
        # try:
        #     pos = np.argmin([dist([4,4], j) for j in zip(np.where(tgt == -1)[0], np.where(tgt == -1)[1])])
        # except:
        #     pos= []
        # _x = k[0]
        # _y = k[1]
        # if pos:
        #     obs_pos = [np.where(tgt == -1)[0][pos], np.where(tgt == -1)[1][pos]]
        #     obs_dist = dist([4, 4], obs_pos)
        #     obs_ang = math.degrees(math.atan2(4 - obs_pos[1], 4 - obs_pos[0]))
        #
        #     x_ki = 4 - obs_pos[0]
        #     y_ki = 4 - obs_pos[1]
        #     dist2_flwr = norm([x_ki, y_ki])
        #     ao = ((1/dist2_flwr) * (1/(dist2_flwr**2 + 1))) * np.array([x_ki, y_ki])
        #     u_ao = [math.ceil(4-ao[0]), math.ceil(4-ao[1])]
        #     # try:
        #     #     x_kg = k[0] - x[_k+1]
        #     #     y_kg = k[1] - y[_k+1]
        #     #     g_norm = norm([x_kg, y_kg])
        #     #     gtg = (2*(1-((math.exp(-(g_norm**2)))/g_norm))) * np.array([x_kg, y_kg])
        #     #     u_gtg =  [math.ceil(4-gtg[0]), math.ceil(4-gtg[1])]
        #     #     f=0.8*np.array(u_ao) + 0.2*np.array(u_gtg)
        #     #     _x=f[0]
        #     #     _y=f[1]
        #     # except:
        #     _x = k[0] + x_ki * 2
        #     _y = k[1] + y_ki * 2
        #
        #     try:
        #         if dist([_x, _y], [x_new[-1], y_new[-1]]) > 3:
        #             _x = math.ceil((_x+x_new[-1])/2)
        #             _y = math.ceil((_y+y_new[-1])/2)
        #     except:
        #         pass
        _x = math.ceil(k[0] + rf[k[0]][k[1]][0])
        _y = math.ceil(k[1] + rf[k[0]][k[1]][1])
        x_new.append(_x)
        y_new.append(_y)

        # for ul in range(len(x_new)):
        #     try:
        #         if dist([x_new[ul], y_new[ul]], [x_new[ul+1], y_new[ul+1]]) > 2:
        #             x_new[ul] = math.ceil((x_new[ul] + x_new[ul+1]) / 2)
        #             y_new[ul] = math.ceil((y_new[ul] + y_new[ul+1]) / 2)
        #     except:
        #         pass

        # cs = CubicSpline(x_new, y_new)
        # yn = cs(x_new)
    return x_new, y_new
def findshortpath_reverse(map, start):
    pmap = np.copy(map)
    done = False
    goal = np.where(pmap == 0)
    goal = [goal[0].tolist()[0], goal[1].tolist()[0]]
    i = goal[0]
    j = goal[1]
    x = [i]
    y = [j]
    prev_pos = [0, 0]
    rep_count = 0
    if pmap[i, j] <= -1:
        if pmap[i - 1][j] > 0:
            i = i-1
        elif pmap[i + 1][j] > 0:
            i = i+1
        elif pmap[i][j-1] > 0:
            j = j - 1
        elif pmap[i][j + 1] > 0:
            j = j + 1
        else:
            for c in range(2, 6, 1):
                if pmap[i - c][j] > 0:
                    i = i - c
                    break
                elif pmap[i + c][j] > 0:
                    i = i + c
                    break
                elif pmap[i][j - c] > 0:
                    j = j - c
                    break
                elif pmap[i][j + c] > 0:
                    j = j + c
                    break
    while not done:
        prev_pos = [i, j]
        try:
            all_wt = np.array([pmap[i - 1][j], pmap[i + 1][j], pmap[i][j - 1], pmap[i][j + 1],
                      pmap[i - 1][j + 1], pmap[i + 1][j + 1], pmap[i - 1][j - 1], pmap[i + 1][j - 1]])
            for t in np.where(all_wt < 0):
                all_wt[t] = np.nan
            min_index = np.where(all_wt == np.nanmax(all_wt))[0][0]
        except:
            return [None, None]

        if (min_index == 0):
            i = i - 1
        if (min_index == 1):
            i = i + 1
        if (min_index == 2):
            j = j - 1
        if (min_index == 3):
            j = j + 1
        if (min_index == 4):
            i = i - 1
            j = j + 1
        if (min_index == 5):
            i = i + 1
            j = j + 1
        if (min_index == 6):
            j = j - 1
            i = i - 1
        if (min_index == 7):
            j = j - 1
            i = i + 1
        if len(x) > np.max(pmap) :
            rep_count = rep_count + 1
        else:
            rep_count = 0

        # Check for wall
        # if dist([i,j], goal) > 50:
        #     err = 10
        #     if np.any(map[i-err:i, j] == -1): i = i+err
        #     if np.any(map[i:i+err, j] == -1): i = i-err
        #     if np.any(map[i, j-err:j] == -1): j = j+err
        #     if np.any(map[i, j:j+err] == -1): j = j-err



        x.append(i)
        y.append(j)

        if [i, j] == start or rep_count > 0:
            x.pop()
            y.pop()
            done = True
            x.reverse()
            y.reverse()
        # plt.plot(y, x, color='White', linewidth='4')
    #x, y = behavior_ctrlr(map, x, y)
    return x, y
def findshortpath_dijikstra(map, start, _):
    pmap = np.copy(map)
    done = False
    i = start[0]
    j = start[1]
    x = [i]
    y = [j]
    prev_pos = [0, 0]
    min_index=0
    rep_count = 0
    goal = np.where(pmap == 0)
    goal = [goal[0].tolist()[0], goal[1].tolist()[0]]
    # If starting position is in obstacle, can help get out of obstacle
    if pmap[i, j] <= -1:
        if pmap[i - 1][j] > 0:
            i = i-1
        elif pmap[i + 1][j] > 0:
            i = i+1
        elif pmap[i][j-1] > 0:
            j = j - 1
        elif pmap[i][j + 1] > 0:
            j = j + 1
        else:
            for c in range(2, 6, 1):
                if pmap[i - c][j] > 0:
                    i = i - c
                    break
                elif pmap[i + c][j] > 0:
                    i = i + c
                    break
                elif pmap[i][j - c] > 0:
                    j = j - c
                    break
                elif pmap[i][j + c] > 0:
                    j = j + c
                    break

    while not done:
        prev_pos = [i, j]
        try:
            all_wt = np.array([pmap[i - 1][j], pmap[i + 1][j], pmap[i][j - 1], pmap[i][j + 1],
                      pmap[i - 1][j + 1], pmap[i + 1][j + 1], pmap[i - 1][j - 1], pmap[i + 1][j - 1]])
            for t in np.where(all_wt < 0):
                all_wt[t] = np.nan
            min_index = np.where(all_wt == np.nanmin(all_wt))[0][0]

        except:
            x, y = findshortpath_reverse(map, start)
            return x, y
            #return [None, None]
            #break

        if (min_index == 0):
            i = i - 1
        if (min_index == 1):
            i = i + 1
        if (min_index == 2):
            j = j - 1
        if (min_index == 3):
            j = j + 1
        if (min_index == 4):
            i = i - 1
            j = j + 1
        if (min_index == 5):
            i = i + 1
            j = j + 1
        if (min_index == 6):
            j = j - 1
            i = i - 1
        if (min_index == 7):
            j = j - 1
            i = i + 1
        if [i, j] == prev_pos:
            rep_count = rep_count + 1
        else:
            rep_count = 0

        # Check for wall
        # if dist([i,j], goal) > 50:
        #     err = 10
        #     if np.any(map[i-err:i, j] == -1): i = i+err
        #     if np.any(map[i:i+err, j] == -1): i = i-err
        #     if np.any(map[i, j-err:j] == -1): j = j+err
        #     if np.any(map[i, j:j+err] == -1): j = j-err



        x.append(i)
        y.append(j)

        if [i, j] == goal or rep_count > 0:
            x.pop()
            y.pop()
            done = True
        # plt.plot(y, x, color='White', linewidth='4')
    x, y = behavior_ctrlr(map, x, y)
    return x, y

def dilation(img):
    kernel = np.ones((5, 5), np.uint8)
    return cv2.dilate(img, kernel, iterations=2)

class CNNEncoding(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=2, out_channels=64, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1)
        self.flatten = nn.Flatten(start_dim=2)

    def init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.conv1.weight.data, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.conv2.weight.data, nonlinearity='relu')

    def forward(self, x) -> Tensor:
        x = F.relu(self.conv1(x))
        x = self.conv2(x)
        x = self.flatten(x)

        return x


class PositionalEncoding(nn.Module):

    def __init__(self, d_model=64, max_len=2500, batch_size=20):
        super().__init__()
        pe = torch.zeros(1, d_model, max_len)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(0)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(max_len) / d_model)).unsqueeze(1)
        pe[0, 0::2, :] = torch.sin(torch.matmul(div_term, position))
        pe[0, 1::2, :] = torch.cos(torch.matmul(div_term, position))
        self.register_buffer('pe', pe)
        self.batch_size = batch_size

    def forward(self, x, d_model=64, max_len=2500):
        xs = x.to(device) + self.pe[:x.size(0)].to(device)
        return xs


class DSPT(nn.Module):
    def __init__(self, d_model=64, nhead=8, d_hid=512, nlayers=5, dropout=0.1, batch_size=20):
        super().__init__()
        self.model_type = 'DSPT'

        self.conv_encoder = CNNEncoding()
        self.batch_size = batch_size

        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, d_hid, dropout, batch_first=True)
        self.d_model = d_model

        self.pos_encoder = PositionalEncoding(max_len=30 ** 2, batch_size=batch_size)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, nlayers)

        self.decoder = nn.Linear(self.d_model, 1)

    def init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight.data, nonlinearity='relu')
        self.decoder.bias.data.zero_()
        nn.init.kaiming_uniform_(self.decoder.weight.data, nonlinearity='relu')

    def forward(self, src) -> Tensor:
        src = self.conv_encoder(src)
        src = self.pos_encoder(src)
        src = torch.transpose(src, 1, 2)
        output = self.transformer_encoder(src)
        output = self.decoder(output)
        return output


class WrappedModel(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.model = DSPT(batch_size=2)
        self.criterion = nn.MSELoss()
        print("Init Done")

    def predict_dataloader(self):
        labels = np.zeros([1, 30, 30])
        data = TensorDataset(torch.Tensor(nemap), torch.Tensor(labels))
        sampler = SequentialSampler(data)
        return DataLoader(data, sampler=sampler, batch_size=2)

    def predict_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        y_hat = torch.reshape(y_hat, (30, 30))
        loss = self.criterion(y_hat, y)
        output = y_hat.to('cpu').detach().numpy()
        return output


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

def shrink_mapngoal(rbt_tmp_goal, rbt_pos_map, shrk_pmap, Map):
    Mod_Map = Map
    Mod_Map.data = shrk_pmap.copy()

    shrnk_tmp_goal = [math.ceil((rbt_tmp_goal[0] - (round(rbt_pos_map[0]) - 80)) * (30 / shrk_pmap.shape[0])),
                      math.ceil((rbt_tmp_goal[1] - (round(rbt_pos_map[1]) - 80)) * (30 / shrk_pmap.shape[0]))]

    Mod_Map.data[np.where(Mod_Map.data == -1)] = 0
    Mod_Map.data = cv2.resize(dilation(Mod_Map.data), (30, 30), interpolation=cv2.INTER_NEAREST_EXACT)
    return shrnk_tmp_goal, Mod_Map

def shrink_mapngoal_fullmap(rbt_tmp_goal, rbt_pos_map, shrk_pmap, Map):
    Mod_Map = Map
    Mod_Map.data = shrk_pmap.copy()

    shrnk_tmp_goal = [math.ceil(rbt_tmp_goal[0] * (30 / shrk_pmap.shape[0])),
                      math.ceil(rbt_tmp_goal[1] * (30 / shrk_pmap.shape[0]))]

    Mod_Map.data[np.where(Mod_Map.data == -1)] = 0
    Mod_Map.data = cv2.resize(dilation(Mod_Map.data), (30, 30), interpolation=cv2.INTER_NEAREST_EXACT)
    return shrnk_tmp_goal, Mod_Map

class SPT():
    def __init__(self):
        #self.trainer = pl.Trainer(gpus=1)
        self.trainer = pl.Trainer(accelerator="auto")
        self.model = WrappedModel.load_from_checkpoint(
            "utils/ckpt/SPT_model.ckpt",
            config={"pred_dataset_size": 1, })
        plt.ion()

    # Map = rospy.wait_for_message('map', OccupancyGrid, timeout=5)
    # temp_map = np.zeros(Map.info.width**2)
    # for e in range(0, Map.info.width**2):
    #     temp_map[e] = Map.data[e]
    #     if temp_map[e] == 100 or temp_map[e] == -1:
    #         temp_map[e] = 1
    def SPT(self, _goal_pos_map, rbt_pos_map, _Map, pmap, unshrunk_map, dijkstra=False):
        if dijkstra:
            goal_pos_map, Map = shrink_mapngoal_fullmap(_goal_pos_map, rbt_pos_map, unshrunk_map, pmap)
            temp_map = Map.data
            temp_map[np.where(temp_map == -1)] = 1
            nemap[0, 0] = cv2.resize(temp_map, (30, 30), interpolation=cv2.INTER_NEAREST_EXACT)
        else:
            goal_pos_map, Map = shrink_mapngoal(_goal_pos_map, rbt_pos_map, _Map, pmap)
            temp_map = Map.data
            temp_map[np.where(temp_map == -1)] = 1
            nemap[0, 0] = cv2.resize(temp_map, (30, 30), interpolation=cv2.INTER_NEAREST_EXACT)

        goal_x = goal_pos_map[0]
        goal_y = goal_pos_map[1]
        if goal_x > 29: goal_x = 27
        if goal_y > 29: goal_y = 27
        nemap[0, 1] = np.zeros([30, 30])
        nemap[0, 1, goal_x, goal_y] = 1

        if dijkstra:
            umap = unshrunk_map.copy()
            umap[umap < 0] = 1
            # Dijiktra
            return Dijkstra(umap, [int(_goal_pos_map[0]), int(_goal_pos_map[1])], unshrunk_map.shape[0])
        else:
            return self.trainer.predict(self.model)[0]

    def SPT_habitat(self, goal_pos_map, rbt_pos_map, pmap):

        umap = pmap.copy()
        umap = dilation(umap)
        umap[umap < 0] = 1
        grow_len = 20
        if umap[goal_pos_map[0], goal_pos_map[1]] != 0:
            umap[goal_pos_map[0]-grow_len: goal_pos_map[0]+grow_len, goal_pos_map[1]-grow_len:goal_pos_map[1]+grow_len] \
                = pmap[goal_pos_map[0]-grow_len: goal_pos_map[0]+grow_len, goal_pos_map[1]-grow_len:goal_pos_map[1]+grow_len]
            umap[umap < 0] = 1
        # Dijiktra
        return Dijkstra(umap, [int(goal_pos_map[0]), int(goal_pos_map[1])], pmap.shape[0])

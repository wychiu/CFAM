import habitat
import habitat_sim
from habitat.tasks.utils import cartesian_to_polar
from habitat.datasets import make_dataset
from habitat.datasets.pointnav import pointnav_dataset
from habitat.utils.geometry_utils import quaternion_rotate_vector
import numpy as np
from math import cos, sin, acos, atan2, pi, floor, tan
import numpy.linalg as LA
import math
import matplotlib.pyplot as plt
from skimage.draw import line, circle_perimeter
import scipy
from skimage import morphology
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from utils.miscellaneous import dist

class SimpleRLEnv(habitat.RLEnv):
    def get_reward_range(self):
        return [-1, 1]

    def get_reward(self, observations):
        return 0

    def get_done(self, observations):
        return self.habitat_env.episode_over

    def get_info(self, observations):
        return self.habitat_env.get_metrics()

class habitat_env():
    def __init__(self):
        self.habitat_config = ('/home/mocarl/catkin_ws/src/sim2real/src/Frontier_expl_DRL_SPT/'
                               'utils/habitat_config/dataloader.yaml')
        self.scene_path = '/home/mocarl/catkin_ws/src/sim2real/src/bellman-exploration/habitat-lab/data/scene_datasets'
        self.scene = '5ZKStnWn8Zo'
        self.semantic_map_folder = ('/home/mocarl/catkin_ws/src/sim2real/src/bellman-exploration/output/'
                                    'semantic_map/test/')

        #================================ load habitat env============================================
        self.config = habitat.get_config(config_paths=self.habitat_config)
        self.config.defrost()
        self.config.SIMULATOR.SCENE = f'{self.scene_path}/mp3d/{self.scene}/{self.scene}.glb'
        self.config.DATASET.SCENES_DIR = self.scene_path
        self.config.freeze()
        #self.env = habitat.sims.make_sim(self.config.SIMULATOR.TYPE, config=self.config.SIMULATOR)
        dataset = make_dataset(id_dataset=self.config.DATASET.TYPE, config=self.config.DATASET)
        dataset.episodes = [dataset.episodes[_ds] for _ds, ds in enumerate(dataset.scene_ids) if
                            ds == self.config.SIMULATOR.SCENE]
        self.env = habitat.Env(config=self.config, dataset=dataset)

        self.env.reset()
        self.sem_map_npy = np.load(f'{self.semantic_map_folder}/{self.scene}_0/BEV_semantic_map.npy',
                                   allow_pickle=True).item()
        self.pose_range, self.coords_range, self.WH = ((self.sem_map_npy['min_X'], self.sem_map_npy['min_Z'],
                                                        self.sem_map_npy['max_X'], self.sem_map_npy['max_Z'])
                                                       , (self.sem_map_npy['min_x'], self.sem_map_npy['min_z'],
                                                       self.sem_map_npy['max_x'], self.sem_map_npy['max_z'])
                                                       , (self.sem_map_npy['W'], self.sem_map_npy['H']))

        #self.start_pose = (7.83827, -4.57793, -2.1932)
        self.start_pose = self.env.current_episode.start_position
        self.goal = [self.env.current_episode.goals[0].position[0], self.env.current_episode.goals[0].position[2]]
        self.goal_map = self.pose_to_coords(self.goal, self.pose_range, self.coords_range, self.WH)
        self.scene_height = 0.12089
        self.agent_pos = np.array([self.start_pose[0], self.scene_height,
                          self.start_pose[1]])
        self.obs_list = []
        self.pose_list = []
        self.agent_map_pos_list = []
        self.agent_coord_list = []
        self.act_list = []
        self.avoid_obstacle = []
        self.error_frontier = []
        self.previous_pos = self.pose_to_coords(self.start_pose, self.pose_range, self.coords_range, self.WH)
        self.collision_map = np.zeros((self.coords_range[3] + 1 - self.coords_range[1],
                                              self.coords_range[2] + 1 - self.coords_range[0]), dtype=np.int16)



        for rot in [90, 180, 270, 0]:
            heading_angle = rot / 180 * np.pi
            heading_angle = self.plus_theta_fn(heading_angle, self.start_pose[2])
            obs, pose = self.get_obs_and_pose(self.agent_pos, heading_angle)
            self.obs_list.append(obs)
            self.pose_list.append(pose)
        self.agent_pose = np.array([pose[0], self.scene_height, pose[1]])

        self.neighborhood_history = np.zeros((self.coords_range[3] + 1 - self.coords_range[1],
                                              self.coords_range[2] + 1 - self.coords_range[0]), dtype=np.bool)

        # self.LS = localNav_slam(self.pose_range, self.coords_range, self.WH, mark_locs=True, close_small_openings=False,
        #                    recover_on_collision=False,
        #                    fix_thrashing=False, point_cnt=2)
        # self.LS.reset(gt_occ_map)
        self.follower = ShortestPathFollower(
            self.env._sim, 0.5, False
        )


    def get_obs_and_pose(self, agent_pos, heading_angle, keep=True):
        """ get observation 'obs' at agent pose 'agent_pos' and orientation 'heading_angle' at current scene 'env'."""
        agent_rot = habitat_sim.utils.common.quat_from_angle_axis(
            heading_angle, habitat_sim.geo.GRAVITY)
        obs = self.env._sim.get_observations_at(agent_pos, agent_rot, keep_agent_at_new_pose=keep)
        #obs = env.step(0)
        agent_pos = self.env._sim.get_agent_state().position
        agent_rot = self.env._sim.get_agent_state().rotation
        heading_vector = quaternion_rotate_vector(agent_rot.inverse(),
                                                  np.array([0, 0, -1]))
        phi = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
        angle = phi
        pose = (agent_pos[0], agent_pos[2], angle)

        return obs, pose

    def get_obs_and_pose_by_action(self, act):
        obs = self.env.step(act)

        agent_pos = self.env._sim.get_agent_state().position
        agent_rot = self.env._sim.get_agent_state().rotation
        # print(f'agent_pos = {agent_pos}, agent_rot = {agent_rot}')
        heading_vector = quaternion_rotate_vector(agent_rot.inverse(),
                                                  np.array([0, 0, -1]))
        phi = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
        angle = phi
        pose = (agent_pos[0], agent_pos[2], angle)

        return obs, pose
    def project_pixels_to_world_coords(self, current_depth, current_pose,
                                       gap=2, FOV=90, cx=128, cy=128, theta_x=0.0, resolution_x=256,
                                       resolution_y=256, sensor_height=1.25,
                                       min_X=-50, min_Z=-50, max_X=50, max_Z=50, cell_size=0.05):
        """Project pixels in sseg_img into world frame given depth image current_depth and camera pose current_pose.
    (u, v) = KRT(XYZ)
    """
        # camera intrinsic matrix
        radian = FOV * pi / 180.
        focal_length = cx / tan(radian / 2)
        K = np.array([[focal_length, 0, cx], [0, focal_length, cy], [0, 0, 1]])
        inv_K = LA.inv(K)
        # first compute the rotation and translation from current frame to goal frame
        # then compute the transformation matrix from goal frame to current frame
        # thransformation matrix is the camera2's extrinsic matrix
        tx, tz, theta = current_pose
        # theta = -(theta + 0.5 * pi)
        # theta = -theta
        R_y = np.array([[cos(theta), 0, sin(theta)], [0, 1, 0],
                        [-sin(theta), 0, cos(theta)]])
        # used when I tilt the camera up/down
        R_x = np.array([[1, 0, 0], [0, cos(theta_x), -sin(theta_x)],
                        [0, sin(theta_x), cos(theta_x)]])
        R = R_y.dot(R_x)
        T = np.array([tx, 0, tz])
        transformation_matrix = np.empty((3, 4))
        transformation_matrix[:3, :3] = R
        transformation_matrix[:3, 3] = T

        # build the point matrix
        x = range(0, resolution_x, gap)
        y = range(0, resolution_y, gap)
        xv, yv = np.meshgrid(np.array(x), np.array(y))
        Z = current_depth[yv.flatten(),
                          xv.flatten()].reshape(yv.shape[0], yv.shape[1])
        points_4d = np.ones((yv.shape[0], yv.shape[1], 4), np.float32)
        points_4d[:, :, 0] = xv
        points_4d[:, :, 1] = yv
        points_4d[:, :, 2] = Z
        points_4d = np.transpose(points_4d, (2, 0, 1)).reshape((4, -1))  # 4 x N

        # apply intrinsic matrix
        points_4d[[0, 1, 3], :] = inv_K.dot(points_4d[[0, 1, 3], :])
        points_4d[0, :] = points_4d[0, :] * points_4d[2, :]
        points_4d[1, :] = points_4d[1, :] * points_4d[2, :]

        if False:
            points_4d_img = points_4d.reshape((4, yv.shape[0], yv.shape[1])).transpose((1, 2, 0))
            plt.imshow(points_4d_img[:, :, 1])
            plt.show()

        # transform kp1_4d from camera1(current) frame to camera2(goal) frame through transformation matrix
        points_3d = transformation_matrix.dot(points_4d)

        # reverse y-dim and add sensor height
        points_3d[1, :] = points_3d[1, :] * -1 + sensor_height

        if False:
            points_3d_img = points_3d.reshape((3, yv.shape[0], yv.shape[1])).transpose((1, 2, 0))
            plt.imshow(points_3d_img[:, :, 1])
            plt.show()

        depth_points = current_depth[yv.flatten(), xv.flatten()].flatten()
        good = np.logical_and(depth_points > 0, depth_points < 10)
        points_3d = points_3d[:, good]
        return points_3d


    def find_neighborhood(self, agent_coords, occupancy_map, SENSOR_HEIGHT=1.25, CELL_SIZE=0.05, GAP_COMPLEMENT=10):
        radius = int(SENSOR_HEIGHT/CELL_SIZE) + GAP_COMPLEMENT
        rr_cir, cc_cir = circle_perimeter(agent_coords[1], agent_coords[0], radius, method='andres')
        rr_full_cir = np.array([], dtype='int64')
        cc_full_cir = np.array([], dtype='int64')
        H, W = occupancy_map.shape
        for idx in range(len(rr_cir)):
            rr_line, cc_line = line(agent_coords[1], agent_coords[0], rr_cir[idx], cc_cir[idx])
            # make sure the points are inside the map
            mask_line = np.logical_and(np.logical_and(rr_line >= 0, rr_line < H),
                np.logical_and(cc_line >= 0, cc_line < W))
            rr_line = rr_line[mask_line]
            cc_line = cc_line[mask_line]
            # find the start point and the last point to complement
            first_unknown = np.nonzero(occupancy_map[rr_line, cc_line] == -1)[0]
            first_collision = np.nonzero(occupancy_map[rr_line, cc_line] == 1)[0]
            idx_first_unknown = 0 if len(first_unknown) == 0 else first_unknown[0]
            idx_first_collision = len(rr_line) if len(first_collision) == 0 else first_collision[0]
            rr_full_cir = np.concatenate((rr_full_cir, rr_line[idx_first_unknown:idx_first_collision]))
            cc_full_cir = np.concatenate((cc_full_cir, cc_line[idx_first_unknown:idx_first_collision]))
        mask_complement = np.zeros(occupancy_map.shape, dtype='bool')
        mask_complement[rr_full_cir, cc_full_cir] = True
        return mask_complement

    def plus_theta_fn(self, previous_theta, current_theta):
        """ compute angle current_theta plus angle previous theta."""
        result = current_theta + previous_theta
        if result < -math.pi:
            result += 2 * math.pi
        if result > math.pi:
            result -= 2 * math.pi
        return result

    def pxl_coords_to_pose(self, coords,
                           pose_range,
                           coords_range,
                           WH,
                           cell_size=0.05,
                           flag_cropped=True):
        """convert cell location 'coords' on the map to pose (X, Z) in the habitat environment"""
        x, y = coords
        min_X, min_Z, max_X, max_Z = pose_range
        min_x, min_z, max_x, max_z = coords_range

        if flag_cropped:
            X = (x + 0.5 + min_x) * cell_size + min_X
            Z = (WH[0] - (y + 0.5 + min_z)) * cell_size + min_Z
        else:
            X = (x + cell_size/2) * cell_size + min_X
            Z = (WH[0] - (y + cell_size/2)) * cell_size + min_Z
        return (X, Z)

    def pose_to_coords(self, cur_pose,
                       pose_range,
                       coords_range,
                       WH,
                       cell_size=0.05,
                       flag_cropped=True):
        """convert pose (X, Z) in the habitat environment to the cell location 'coords' on the map"""
        tx, tz = cur_pose[:2]

        if flag_cropped:
            x_coord = floor((tx - pose_range[0]) / cell_size - coords_range[0])
            z_coord = floor((WH[0] - (tz - pose_range[1]) / cell_size) -
                            coords_range[1])
        else:
            x_coord = floor((tx - pose_range[0]) / cell_size)
            z_coord = floor(WH[0] - (tz - pose_range[1]) / cell_size)

        return (x_coord, z_coord)

#with SimpleRLEnv(config=config) as env:

    def run(self):
        # habitat coordinate (X,y,z) -> (leftright, updown, frontback)

        #obs, pose = get_obs_and_pose(env, agent_pos, start_pose[2])
        x_grid = np.arange(-50, 50, 0.05)
        z_grid = np.arange(-50, 50, 0.05)
        y_grid = np.arange(0, 1.55, 0.05)
        four_dim_grid = np.zeros((len(z_grid), len(y_grid)+1, len(x_grid)), dtype=np.int16)


        agent_map_pose = (self.pose_list[-1][0], -self.pose_list[-1][1], -self.pose_list[-1][2])
        self.agent_map_pos_list.append(agent_map_pose)

        for _obs, obs in enumerate(self.obs_list):
            n_pose = self.pose_list[_obs]

            xyz_points = self.project_pixels_to_world_coords(obs["depth"], (n_pose[0], -n_pose[1], -n_pose[2]))
            mask_X = np.logical_and(xyz_points[0, :] > -50,
                                    xyz_points[0, :] < 50)
            mask_Z = np.logical_and(xyz_points[2, :] > -50,
                                    xyz_points[2, :] < 50)
            mask_XYZ = np.logical_and.reduce((mask_X, mask_Z))
            xyz_points = xyz_points[:, mask_XYZ]



            x_coord = np.floor(
                (xyz_points[0, :] - (-50)) / 0.05).astype(int)
            y_coord = np.digitize(xyz_points[1, :], y_grid)
            z_coord = (2000 - 1) - np.floor(
                (xyz_points[2, :] - (-50)) / 0.05).astype(int)
            if x_coord.shape[0] > 0:
                four_dim_grid[z_coord, y_coord, x_coord] += 1


        smaller_four_dim_grid = four_dim_grid[self.coords_range[1]:self.coords_range[3] + 1,
                                0:31, self.coords_range[0]:self.coords_range[2] + 1]
        # find explored region
        observed_area_flag = smaller_four_dim_grid.sum(axis=1) > 0
        cells_in_occupied_range = smaller_four_dim_grid[:, 5:31, :].sum(axis=1)
        #print(f'cells_in_occupied_range.shape = {cells_in_occupied_range.shape}')
        occupancy_map = np.zeros(observed_area_flag.shape, dtype=np.int16)
        occupancy_map[observed_area_flag == False] = -1     # unknown area
        mask_occupied = np.logical_and(cells_in_occupied_range >= 2,
                                                observed_area_flag)
        mask_free = np.logical_and(mask_occupied == False,
                                    observed_area_flag)
        occupancy_map[mask_free] = 0
        occupancy_map[mask_occupied] = 1

        self.agent_coords = self.pose_to_coords(agent_map_pose, self.pose_range,
                                              self.coords_range, self.WH)
        self.agent_coord_list.append(self.agent_coords)
        neighborhood_mask = self.find_neighborhood(self.agent_coords, occupancy_map)
        neighborhood_history = np.logical_or(self.neighborhood_history, neighborhood_mask)
        complement_mask = np.logical_and(neighborhood_history, occupancy_map == -1)
        occupancy_map = np.where(complement_mask, 0, occupancy_map)


        #============================== dilate the unknown space ===============================
        mask_occupied = (occupancy_map == 1)
        mask_unknown = (occupancy_map == -1)
        mask_unknown = scipy.ndimage.maximum_filter(mask_unknown, size=3)
        mask_unknown[mask_occupied == 1] = 0
        occupancy_map = np.where(mask_unknown, -1, occupancy_map)

        #============================= fill in the holes in the known area =====================
        mask_known = (occupancy_map != -1)
        mask_known = morphology.remove_small_holes(mask_known, 10000, connectivity=2)
        mask_known[mask_occupied == 1] = 0
        occupancy_map = np.where(mask_known, 0, occupancy_map)

        ##============================= add current loc =========================
        occupancy_map[self.agent_coords[1] - 1:self.agent_coords[1] + 2,
        self.agent_coords[0] - 1:self.agent_coords[0] + 2] = 0
        neighborhood_history[self.agent_coords[1] - 1:self.agent_coords[1] + 2,
        self.agent_coords[0] - 1:self.agent_coords[0] + 2] = True
        self.occ_map = occupancy_map.copy()
        #plt.imshow(occupancy_map)
        #plt.show()
        #pass

    def best_action(self, path_x, path_y):
        action = 0
        return action

    def reposition(self):
        _, prev_pos = self.get_obs_and_pose_by_action(1)
        for an in range(1, 9, 1):# 0 to 360 deg every 30 deg
            _, _ = self.get_obs_and_pose_by_action(2)
            o, pr_pos = self.get_obs_and_pose_by_action(1)
            plt.imshow(o['rgb'])
            plt.pause(0.1)
            if dist(prev_pos, pr_pos) > 1:

                break
        print("Action: " + str(1))
        ob, _pose = self.get_obs_and_pose_by_action(1)
        # agent_map_pose = (pr_pos[0], -pr_pos[1], -pr_pos[2])
        # self.agent_coords = self.pose_to_coords(agent_map_pose, self.pose_range,
        #                                         self.coords_range, self.WH)
        # self.agent_coord_list.append(self.agent_coords)


# hab = habitat_env()
# hab.run()
# for i in range(10):
#     hab.agent_pos[0] = hab.agent_pos[0]+1
#     hab.run()





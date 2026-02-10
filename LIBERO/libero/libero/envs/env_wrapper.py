import os
import numpy as np
import robosuite as suite
import matplotlib.cm as cm

from robosuite.utils.errors import RandomizationError

import libero.libero.envs.bddl_utils as BDDLUtils
from libero.libero.envs import *


class ControlEnv:
    def __init__(
        self,
        bddl_file_name,
        robots=["Panda"],
        controller="OSC_POSE",
        gripper_types="default",
        initialization_noise=None,
        use_camera_obs=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names=[
            "agentview",
            "robot0_eye_in_hand",
        ],
        camera_heights=128,
        camera_widths=128,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mujoco",
        renderer_config=None,
        **kwargs,
    ):
        assert os.path.exists(
            bddl_file_name
        ), f"[error] {bddl_file_name} does not exist!"

        controller_configs = suite.load_controller_config(default_controller=controller)

        problem_info = BDDLUtils.get_problem_info(bddl_file_name)
        # Check if we're using a multi-armed environment and use env_configuration argument if so

        # Create environment
        self.problem_name = problem_info["problem_name"]
        self.domain_name = problem_info["domain_name"]
        self.language_instruction = problem_info["language_instruction"]
        self.env = TASK_MAPPING[self.problem_name](
            bddl_file_name,
            robots=robots,
            controller_configs=controller_configs,
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
            **kwargs,
        )
    def set_lighting(self, intensity=1.0, angle=0.0):
        """
        设置环境光照强度和角度
        Args:
            intensity: float, 光照强度 (0.0~2.0)
            angle: float, 光照方向角度(弧度)
        """
        if not hasattr(self.sim, "model"):
            print("环境不支持光照设置")
            return
        # print(f"尝试设置光照强度: {intensity}, 角度: {angle} (弧度)")
        
        # print(f"light_count:{self.sim.model.nlight}")
        # 环境光 default: [0. 0. 0.]
        light_id = 1
        # # print(f"1-ambient:{self.sim.model.light_ambient[light_id]}")
        
        
        # # 漫反射光 default: [0.8 0.8 0.8]
        self.sim.model.light_diffuse[light_id] = np.zeros(3)
        # # print(f"1-diffuse:{self.sim.model.light_diffuse[light_id]}")
        
        # # 镜面反射光 default: [0.3 0.3 0.3]
        # # print(f"1-specular:{self.sim.model.light_specular[light_id]}")
        self.sim.model.light_specular[light_id] = np.zeros(3)
        
        # # 光源位置 default: [1. 1. 4.]
        # print(f"1-pos:{self.sim.model.light_pos[light_id]}")
        # # self.sim.model.light_pos[light_id] = np.array([x, y, z]) * 4.24# * 2.0
        # # 光源方向 default: [ 0. -0.14834045 -0.98893635]
        # print(f"1-dir:{self.sim.model.light_dir[light_id]}")
        # self.sim.model.light_dir[light_id] = -np.array([x, y, z])
        
        # 设置光照方向
        # self.sim.model.light_active[light_id] = 1
        
        light_id = 0  # 主光源 ID
        
        # 设置光照强度
        # print(f"{self.sim.model.light_pos[light_id]} {self.sim.model.light_dir[light_id]}\n")
        
        # 环境光 default: [0. 0. 0.]
        # self.sim.model.light_ambient[light_id] = intensity * np.ones(3)
        
        # 漫反射光 default: [0.8 0.8 0.8]
        self.sim.model.light_diffuse[light_id] = intensity * np.ones(3) * 0.8
        
        # 镜面反射光 default: [0.3 0.3 0.3]
        self.sim.model.light_specular[light_id] = intensity * np.ones(3) * 0.3
        
        # 设置光照方向
        self.sim.model.light_active[light_id] = 1
        
        # 光照仰角 (弧度), default: 1.169
        elevation = 1.169
        
        azimuth = angle
        x = np.cos(elevation) * np.cos(azimuth)
        y = np.cos(elevation) * np.sin(azimuth)
        z = np.sin(elevation)
        
        # 光源位置 default: [1. 1. 4.]
        self.sim.model.light_pos[light_id] = np.array([x, y, z]) * 2.44# * 2.0
        # 光源方向 default: [ 0. -0.14834045 -0.98893635]
        self.sim.model.light_dir[light_id] = -np.array([x, y, z])
        
        # 更新渲染器
        self.sim.forward()
        # print(f"光照设置完成: pos={self.sim.model.light_pos[light_id]}, dir={self.sim.model.light_dir[light_id]}\n")   
    
        
    def apply_external_force(self, force_magnitude=0.0, force_direction=None, force_duration=1):
        """
        对机器人施加外力
        Args:
            force_magnitude: float, 外力大小 (牛顿)
            force_direction: array, 外力方向 [x, y, z]，为None时随机方向
            force_duration: int, 外力持续时间 (仿真步数)
        """
        if not hasattr(self.sim, "data"):
            print("环境不支持外力设置")
            return
        
        try:
            # 通常机器人末端执行器名称类似 "robot0_eef" 或 "panda0_hand"
            robot_eef_names = [
            "gripper0_eef",         # 最佳选择：末端执行器坐标系
            "robot0_eef",           # 备选：机器人末端执行器
            "gripper0_right_gripper", # 次选：右夹爪
            "robot0_right_hand",    # 再次选：机器人右手
            "robot0_link7",         # 最后一个关节链接
            "robot0_link6",         # 倒数第二个关节链接
            ]
            robot_body_id = None
            
            for eef_name in robot_eef_names:
                try:
                    robot_body_id = self.sim.model.body_name2id(eef_name)
                    break
                except:
                    continue
                
            if robot_body_id is None:
                # 如果找不到末端执行器，使用机器人的第一个body
                for i, name in enumerate(self.sim.model.body_names):
                    if "robot" in name.lower() or "panda" in name.lower():
                        robot_body_id = i
                        print(f"未找到末端执行器,使用机器人首个body: {name}, ID: {robot_body_id}")
                        break
            
            if robot_body_id is None:
                print("无法找到机器人body")
                return
                
        except Exception as e:
            print(f"获取机器人body ID失败: {e}")
            return
        
        # 设置外力方向
        if force_direction is None:
            # 随机方向（单位向量）
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
        else:
            direction = np.array(force_direction)
            if np.linalg.norm(direction) > 1e-6:
                direction = direction / np.linalg.norm(direction)
            else:
                direction = np.array([1.0, 0.0, 0.0])  # 默认x方向
        
        # 计算外力向量
        external_force = force_magnitude * direction
        
        self.sim.data.xfrc_applied[robot_body_id, :3] = external_force
        self.sim.data.xfrc_applied[robot_body_id, 3:] = [0, 0, 0]  # 不施加力矩
        
        # 存储外力信息用于持续施加
        if not hasattr(self, '_external_force_info'):
            self._external_force_info = {}
        
        self._external_force_info = {
            'body_id': robot_body_id,
            'force': external_force,
            'duration': force_duration,
            'remaining_steps': force_duration
        }
        
        return True

    def update_external_force(self):
        """
        更新外力状态（在每个仿真步中调用）
        """
        if hasattr(self, '_external_force_info') and self._external_force_info:
            info = self._external_force_info
            
            if info['remaining_steps'] > 0:
                # 继续施加外力
                self.sim.data.xfrc_applied[info['body_id'], :3] = info['force']
                info['remaining_steps'] -= 1
            else:
                # 外力结束，清除
                self.sim.data.xfrc_applied[info['body_id'], :3] = [0, 0, 0]
                self._external_force_info = {}

    def clear_external_force(self):
        """
        立即清除所有外力
        """
        if hasattr(self, '_external_force_info') and self._external_force_info:
            body_id = self._external_force_info['body_id']
            self.sim.data.xfrc_applied[body_id, :3] = [0, 0, 0]
            self.sim.data.xfrc_applied[body_id, 3:] = [0, 0, 0]
            self._external_force_info = {}
            print("外力已清除")

    @property
    def obj_of_interest(self):
        return self.env.obj_of_interest

    def step(self, action):
        return self.env.step(action)

    def reset(self):
        success = False
        while not success:
            try:
                ret = self.env.reset()
                success = True
            except RandomizationError:
                pass
            finally:
                continue

        return ret

    def check_success(self):
        return self.env._check_success()

    @property
    def _visualizations(self):
        return self.env._visualizations

    @property
    def robots(self):
        return self.env.robots

    @property
    def sim(self):
        return self.env.sim

    def get_sim_state(self):
        return self.env.sim.get_state().flatten()

    def _post_process(self):
        return self.env._post_process()

    def _update_observables(self, force=False):
        self.env._update_observables(force=force)

    def set_state(self, mujoco_state):
        self.env.sim.set_state_from_flattened(mujoco_state)

    def reset_from_xml_string(self, xml_string):
        self.env.reset_from_xml_string(xml_string)

    def seed(self, seed):
        self.env.seed(seed)

    def set_init_state(self, init_state):
        return self.regenerate_obs_from_state(init_state)

    def regenerate_obs_from_state(self, mujoco_state):
        self.set_state(mujoco_state)
        self.env.sim.forward()
        self.check_success()
        self._post_process()
        self._update_observables(force=True)
        return self.env._get_observations()

    def close(self):
        self.env.close()
        del self.env


class OffScreenRenderEnv(ControlEnv):
    """
    For visualization and evaluation.
    """

    def __init__(self, **kwargs):
        # This shouldn't be customized
        kwargs["has_renderer"] = False
        kwargs["has_offscreen_renderer"] = True
        super().__init__(**kwargs)


class SegmentationRenderEnv(OffScreenRenderEnv):
    """
    This wrapper will additionally generate the segmentation mask of objects,
    which is useful for comparing attention.
    """

    def __init__(
        self,
        camera_segmentations="instance",
        camera_heights=128,
        camera_widths=128,
        **kwargs,
    ):
        assert camera_segmentations is not None
        kwargs["camera_segmentations"] = camera_segmentations
        kwargs["camera_heights"] = camera_heights
        kwargs["camera_widths"] = camera_widths
        self.segmentation_id_mapping = {}
        self.instance_to_id = {}
        self.segmentation_robot_id = None
        super().__init__(**kwargs)

    def step(self, action):
        return self.env.step(action)

    def reset(self):
        obs = self.env.reset()
        self.segmentation_id_mapping = {}

        for i, instance_name in enumerate(list(self.env.model.instances_to_ids.keys())):
            if instance_name == "Panda0":
                self.segmentation_robot_id = i

        for i, instance_name in enumerate(list(self.env.model.instances_to_ids.keys())):
            if instance_name not in ["Panda0", "RethinkMount0", "PandaGripper0"]:
                self.segmentation_id_mapping[i] = instance_name

        self.instance_to_id = {
            v: k + 1 for k, v in self.segmentation_id_mapping.items()
        }
        return obs

    def get_segmentation_instances(self, segmentation_image):
        # get all instances' segmentation separately
        seg_img_dict = {}
        segmentation_image[segmentation_image > self.segmentation_robot_id] = (
            self.segmentation_robot_id + 1
        )
        seg_img_dict["robot"] = segmentation_image * (
            segmentation_image == self.segmentation_robot_id + 1
        )

        for seg_id, instance_name in self.segmentation_id_mapping.items():
            seg_img_dict[instance_name] = segmentation_image * (
                segmentation_image == seg_id + 1
            )
        return seg_img_dict

    def get_segmentation_of_interest(self, segmentation_image):
        # get the combined segmentation of obj of interest
        # 1 for obj_of_interest
        # -1.0 for robot
        # 0 for other things
        ret_seg = np.zeros_like(segmentation_image)
        for obj in self.obj_of_interest:
            ret_seg[segmentation_image == self.instance_to_id[obj]] = 1.0
        # ret_seg[segmentation_image == self.segmentation_robot_id+1] = -1.0
        ret_seg[segmentation_image == 0] = -1.0
        return ret_seg

    def segmentation_to_rgb(self, seg_im, random_colors=False):
        """
        Helper function to visualize segmentations as RGB frames.
        NOTE: assumes that geom IDs go up to 255 at most - if not,
        multiple geoms might be assigned to the same color.
        """
        # ensure all values lie within [0, 255]
        seg_im = np.mod(seg_im, 256)

        if random_colors:
            colors = randomize_colors(N=256, bright=True)
            return (255.0 * colors[seg_im]).astype(np.uint8)
        else:
            # deterministic shuffling of values to map each geom ID to a random int in [0, 255]
            rstate = np.random.RandomState(seed=2)
            inds = np.arange(256)
            rstate.shuffle(inds)
            seg_img = (
                np.array(255.0 * cm.rainbow(inds[seg_im], 10))
                .astype(np.uint8)[..., :3]
                .astype(np.uint8)
                .squeeze(-2)
            )
            print(seg_img.shape)
            cv2.imshow("Seg Image", seg_img[::-1])
            cv2.waitKey(1)
            # use @inds to map each geom ID to a color
            return seg_img


class DemoRenderEnv(ControlEnv):
    """
    For visualization and evaluation.
    """

    def __init__(self, **kwargs):
        # This shouldn't be customized
        kwargs["has_renderer"] = False
        kwargs["has_offscreen_renderer"] = True
        kwargs["render_camera"] = "frontview"

        super().__init__(**kwargs)

    def _get_observations(self):
        return self.env._get_observations()

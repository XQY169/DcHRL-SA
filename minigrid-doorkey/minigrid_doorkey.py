import numpy as np
from copy import deepcopy
# 物体类型到数值的映射（确保唯一性）
OBJ_TO_VAL = {
    'wall': -1,
    'empty': 0,
    'unseen': -1,
    'key_red': 1,
    'key_blue': 2,
    'door_locked_red': 3,
    'door_open': -2,
    'chest': 4,
    'box': 5,
    'stone': 6,
    'agent': 7,
}
class TwoRoomKeyChestEnv:
    def __init__(self, map_size=16, obs_size=5):
        self.map_size = map_size  # 地图大小（如 9x9）
        self.obs_size = obs_size  # 观测窗口大小（如 5x5）
        self.max_steps = 300  # 最大步数
        self.step_count = 0  # 步数计数器
        self.carrying = -1  # 当前携带物品

        # self.mid_x = self.map_size // 2 + 2

        # self.door_y = 6
        # self.agent_pos_init, self.kr_pos, self.kb_pos, self.box_pos = 15,30,56,78
        #################################################################################
        # self.mid_x = self.map_size // 2 + np.random.choice([-1, 0, 1, 2])
        # self.door_y = np.clip(np.random.randint(self.map_size - 1), 1, self.map_size - 2)
        # self.agent_pos_init,self.kr_pos,self.kb_pos,self.box_pos = np.random.randint(0,(self.mid_x-1)*(self.map_size-2),4)
        # self.chest = self.mid_x + np.random.randint(1,self.map_size-self.mid_x-1), np.clip(np.random.randint(self.map_size-1),1,self.map_size-2)
        #################################################################################
        # self.chest = self.mid_x + 3,10

        # self.reset()

    def reset(self):
        """初始化环境状态"""
        self.mid_x = self.map_size // 2 + np.random.choice([-1, 0, 1, 2])
        self.door_y = np.clip(np.random.randint(self.map_size - 1), 1, self.map_size - 2)
        self.agent_pos_init,self.kr_pos,self.kb_pos,self.box_pos = np.random.randint(0,(self.mid_x-1)*(self.map_size-2),4)
        self.chest = self.mid_x + np.random.randint(1,self.map_size-self.mid_x-1), np.clip(np.random.randint(self.map_size-1),1,self.map_size-2)
        self.map = np.full((self.map_size, self.map_size), OBJ_TO_VAL['empty'], dtype=int)

        # 创建边界墙壁
        self.map[0, :] = self.map[-1, :] = self.map[:, 0] = self.map[:, -1] = OBJ_TO_VAL['wall']

        # 分隔两个房间（中间墙）

        for i in range(1, self.map_size - 1):
            self.map[self.mid_x, i] = OBJ_TO_VAL['wall']

        # 添加红门（中间墙）

        self.map[self.mid_x, self.door_y] = OBJ_TO_VAL['door_locked_red']

        # agent_pos,kr_pos,kb_pos,box_pos = np.random.randint(0,(self.mid_x-1)*(self.map_size-2),4)
        key_x, key_y = self.kr_pos // (self.map_size-2) + 1,self.kr_pos % (self.map_size-2) + 1
        self.map[key_x, key_y] = OBJ_TO_VAL['key_red']

        # 右侧房间：放置宝箱
        # chest_x, chest_y = self.mid_x + np.random.randint(1,self.map_size-mid_x-1), np.clip(np.random.randint(self.map_size-1),1,self.map_size-2)
        self.map[self.chest[0], self.chest[1]] = OBJ_TO_VAL['chest']

        # 添加蓝色钥匙（干扰项）在左侧房间
        blue_key_x, blue_key_y = self.kb_pos // (self.map_size-2) + 1,self.kb_pos % (self.map_size-2) + 1
        self.map[blue_key_x, blue_key_y] = OBJ_TO_VAL['key_blue']

        # 添加其他迷惑物品（如箱子、石头）
        box_x, box_y = self.box_pos // (self.map_size-2) + 1,self.box_pos % (self.map_size-2) + 1
        self.map[box_x, box_y] = OBJ_TO_VAL['box']

        # 设置智能体初始位置
        self.agent_pos = self.agent_pos_init // (self.map_size-2) + 1,self.agent_pos_init % (self.map_size-2) + 1
        self.carrying = -1
        self.step_count = 0
        return self._get_obs()
    def _get_obs(self):
        x, y = self.agent_pos
        half = self.obs_size // 2
        obs = np.full((self.obs_size, self.obs_size), OBJ_TO_VAL['unseen'], dtype=int)
        for i in range(-half, half + 1):
            for j in range(-half, half + 1):
                nx, ny = x + i, y + j
                if 0 <= nx < self.map_size and 0 <= ny < self.map_size:
                    obs[i + half, j + half] = self.map[nx, ny]
        return (obs,self.carrying,self.agent_pos)

    def step(self, action):
        """执行动作并返回新状态"""
        self.step_count += 1
        done = False
        if self.step_count == self.max_steps:
            done = True
        # 动作映射：0:上, 1:下, 2:左, 3:右, 4:拾取
        if action == 4:  # 拾取
            return self._pickup(done)

        # 移动动作
        dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][action]
        new_pos = self.agent_pos[0]+dx, self.agent_pos[1]+dy
        nx, ny = new_pos
        # 边界检查
        if 0 <= nx < self.map_size and 0 <= ny < self.map_size:
            cell = self.map[nx, ny]

            # 门检查（仅支持开门）
            # if cell == OBJ_TO_VAL['door_locked_red']:
            #     if self.carrying == OBJ_TO_VAL['key_red']:
            #         self.map[nx, ny] = OBJ_TO_VAL['door_open']
            #         self.carrying = -1
            #     else:
            #     return self._get_obs(), 0, False, {"collision": True}

            # 其他物体检查（如石头不可穿行）
            if cell == OBJ_TO_VAL['stone'] or cell == OBJ_TO_VAL['wall']:
                return (self._get_obs(), -0.01, done, {"collision": True})
            if self.map[self.agent_pos[0],self.agent_pos[1]] == OBJ_TO_VAL['door_locked_red']:
                if dx != -1:
                    return self._get_obs(), 0, done, {"collision": True}
            # 允许移动
            self.agent_pos = new_pos
        return self._get_obs(), 0, done, {}


    def _pickup(self,done):
        """执行拾取动作，将背包中原有物品放置在当前拾取位置"""
        x, y = self.agent_pos
        cell = self.map[x, y]
        if cell in [OBJ_TO_VAL['key_red'], OBJ_TO_VAL['key_blue'], OBJ_TO_VAL['chest'], OBJ_TO_VAL['box']]:
            if self.carrying != -1:
                self.map[x, y] = self.carrying  # 将旧物品放在当前位置
            else:
                self.map[x, y] = OBJ_TO_VAL['empty']  # 否则当前位置变为空
            self.carrying = cell
            if self.carrying == 4:
                return self._get_obs(), 5 - 3* (self.step_count / self.max_steps), True, {'task_done':True}
            else:
                return self._get_obs(), 0, done, {'task_done': False}

        if cell == OBJ_TO_VAL['door_locked_red']:
            if self.carrying == OBJ_TO_VAL['key_red']:
                self.map[x, y] = OBJ_TO_VAL['door_open']
                self.carrying = -1
                return self._get_obs(), 1, done, {"door_unlocked": True}
            else:
                return self._get_obs(), 0, done, {"door_unlocked": False}

        return self._get_obs(), 0, done, {"invalid_pickup": True}

    def render(self):
        """可视化当前地图状态"""
        symbols = {
            -1: '██',  # 墙壁/空地
            0: '  ',
            7: 'AA',  # 智能体
            1: 'KR',  # 红钥匙
            2: 'KB',  # 蓝钥匙
            3: '+D',  # 锁着的红门
            -2: '-D',  # 打开的门
            4: '$$',  # 宝箱
            5: 'BB',  # 箱子
            6: '**'  # 石头
        }

        rendered = deepcopy(self.map).astype(object)
        rendered[self.agent_pos[0], self.agent_pos[1]] = 7
        for i in range(self.map_size):
            row = ""
            for j in range(self.map_size):
                val = rendered[i, j]
                row += symbols.get(val, '  ')
            print(row)
        print(f"Carrying: {self.carrying}")





if __name__ == '__main__':

    obs_size = 5


    def calculate_mask(s, random_acts):
        print(s[0].flatten())
        key_map = {
            True: 'True',
            False: 'Fals'
        }
        mask1 = np.array([False] * obs_size ** 2)
        mask2 = np.array([False] * (4 * obs_size - 4))
        mask1[np.where(s[0].flatten()[:obs_size ** 2] <= 0)] = True
        print(mask1.reshape(obs_size, obs_size))
        mask2[np.where(s[0].flatten()[random_acts] == -1)] = True

        # if (s[0][obs_size // 2 + 1, obs_size // 2 - 1] == -1 or s[0][
        #     obs_size // 2 + 1, obs_size // 2 + 1] == -1):
        #     mask2[-obs_size:] = True
        for i in range(obs_size):
            row = ""
            for j in range(obs_size):
                if i == 0:
                    row += key_map[mask2[j]]
                    row += ' '
                elif i == obs_size - 1:
                    row += key_map[mask2[-obs_size + j]]
                    row += ' '
                else:
                    if j == 0:
                        row += key_map[mask2[obs_size + (i - 1) * 2]]
                        row += ' '
                    elif j == obs_size - 1:
                        row += key_map[mask2[obs_size + (i - 1) * 2 + 1]]
                        row += ' '
                    else:
                        row += "    "
                        row += ' '
            print(row)
        mask = np.concatenate((mask1, mask2))
        s = np.concatenate((s[0].flatten(), np.array([s[1]]), s[2]))
        return s, mask


    def random_act():
        random_acts = []
        for i in range(obs_size ** 2):
            if i < obs_size:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size,i % self.obs_size))
            elif i >= obs_size ** 2 - obs_size:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size, i % self.obs_size))
            elif i % obs_size == 0:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size, i % self.obs_size))
            elif (i + 1) % obs_size == 0:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size, i % self.obs_size))
        random_acts = np.array(random_acts)
        return random_acts


    env = TwoRoomKeyChestEnv()
    s = env.reset()
    random_acts = random_act()
    calculate_mask(s,random_acts)
    # print(s,calculate_mask(s,random_acts))
    env.render()
    # done = False
    # while not done:
    #     action = int(input())
    #     s_,r,done,info = env.step(action)
    #     calculate_mask(s_, random_acts)
    #     # print(s_,calculate_mask(s_,random_acts))
    #     env.render()
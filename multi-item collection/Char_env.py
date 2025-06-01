import numpy as np
import pickle
from matplotlib import pyplot as plt
from matplotlib.patheffects import withStroke


class Char_env(object):
    def __init__(self, random_id):
        filename = f'./pickle_datas/{random_id:05}_pickle_data.pkl'
        with open(filename,'rb') as f:
            self.data = pickle.load(f)
        self.reset_id(random_id)
        self.grid = self.data['grid'].copy()
        self.grid[0][0] = -2
        self.grid[4][4] = -1
        self.grid[4][7] = -1
        self.grid[9][5] = -1
        self.size = 12
        self.pos = [np.random.randint(0,self.size),np.random.randint(0,self.size)]
        # self.pos = np.array(self.data['init_loc']).copy()
        # self.pos = np.array([0, 0])
        self.game_id = self.data['game_id']
        self.bag = np.zeros(21)
        self.bump_wall = 0
        self.explore = 0
        self.re_explore = 0
        self.recapture = 0
        self.eliminate_flag = 0
        self.total_eliminate_flag = 0
        self.done = False
        self.dw = False
        self.ptr = 0
        self.max_steps = 8*self.size*self.size


    def reset_id(self,random_id):
        filename = f'./pickle_datas/{random_id:05}_pickle_data.pkl'
        with open(filename,'rb') as f:
            self.data = pickle.load(f)

    def reset(self):
        self.grid = self.data['grid'].copy()
        self.grid[0][0] = -2
        self.grid[4][4] = -1
        self.grid[4][7] = -1
        self.grid[9][5] = -1
        # self.pos = np.array(self.data['init_loc']).copy()
        # self.pos = np.array([0,0])
        self.size = 12
        self.pos = [np.random.randint(0,self.size),np.random.randint(0,self.size)]
        self.game_id = self.data['game_id']
        self.bag = np.zeros(21)
        self.done = False
        self.dw = False
        self.ptr = 0
        self.bump_wall = 0
        self.recapture = 0
        self.explore = 0
        self.re_explore = 0
        self.eliminate_flag = 0
        self.total_eliminate_flag = 0
        state = {'grid':self.grid,'pos':self.pos,'bag':self.bag}
        return state

    def step(self, action):
        self.ptr += 1
        carry = np.sum(self.bag)
        self.move(action)
        score,reward= self.calculate_score_and_reward(carry,action)
        # reward = self.calculate_reward(carry)
        next_state = {'grid':self.grid.copy(),'pos':self.pos.copy(),'bag':self.bag.copy()}
        return next_state, score,reward,self.done, self.dw,carry

    def move(self,action):
        if action == 0:
            if self.pos[0] < self.size - 1:
                self.pos[0] = self.pos[0] + 1

        elif action == 1:
            if self.pos[1] < self.size - 1:
                self.pos[1] = self.pos[1] + 1

        elif action == 2:
            if self.pos[0] > 0:
                self.pos[0] = self.pos[0] - 1

        elif action == 3:
            if self.pos[1] > 0:
                self.pos[1] = self.pos[1] - 1

        elif action == 4:
            if self.grid[self.pos[0]][self.pos[1]] == -1:
                self.recapture = 1
            elif self.grid[self.pos[0]][self.pos[1]] == -2:
                for l in range(len(self.bag)):
                    if self.bag[l] >= 4:
                        self.eliminate_flag += self.bag[l] // 4
                        self.bag[l] = self.bag[l] % 4
                self.total_eliminate_flag += self.eliminate_flag
            else:
                self.bag[self.grid[self.pos[0]][self.pos[1]]] += 1
                self.grid[self.pos[0]][self.pos[1]] = -1

    def calculate_score_and_reward(self,carry,action):
        reward = 0
        if self.recapture == 1:
            score = -2
            reward = -2
            self.recapture = 0
            if self.ptr >= self.max_steps:
                score = -(self.size*self.size - 4*self.total_eliminate_flag - 4)
                reward = -0.03*(self.size*self.size - 4*self.total_eliminate_flag - 4)
                self.dw = True
        else:
            score = -(0.1 + carry/(self.size*self.size))
            reward = -0.7*(0.1 + carry/(self.size*self.size))
            # reward = -0.7 * (0.2 + carry / (self.size * self.size))
            # reward = -0.7 * (0.15 + carry / (self.size * self.size))
            if self.eliminate_flag > 0:
                score += 3  * self.eliminate_flag
                # reward += 2 * self.eliminate_flag
                # reward += 5 * self.eliminate_flag
                reward += 1.5 * self.eliminate_flag
                self.eliminate_flag = 0
            if self.total_eliminate_flag == 35:
                # reward += 10
                reward += 4
                score += 100
                self.done = True
            elif self.ptr >= self.max_steps:
                score = -(self.size*self.size - 4*self.total_eliminate_flag - 4)
                # reward += -4
                # reward = -0.1*(self.size*self.size - 4*self.total_eliminate_flag - 4)
                reward = 0.03*(self.size*self.size - 4*self.total_eliminate_flag - 4)
                self.dw = True

        return score,reward

    # def render(self):

    def draw_grid(self):
        fig, ax = plt.subplots(figsize=(12, 12))

        # 绘制网格背景（可选）
        ax.set_xticks(np.arange(12))
        ax.set_yticks(np.arange(12))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(axis='both', which='both', length=0)

        # 添加单元格边框（可选）
        for spine in ax.spines.values():
            spine.set_visible(False)

        # 添加网格线（可选）
        ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 12, 1), minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)

        # 显示数字
        for i in range(12):
            for j in range(12):
                ax.text(j, i, str(self.grid[i, j]),
                        ha='center', va='center',
                        fontsize=10,
                        color='black',
                        weight='bold')

        # 添加起始标记
        ax.annotate('★',
                    xy=(self.pos[1], self.pos[0]),
                    xytext=(self.pos[1], self.pos[0]),
                    textcoords='data',
                    ha='left', va='top',
                    fontsize=20,
                    color='red',
                    path_effects=[withStroke(linewidth=2, foreground='white')])

        # 设置坐标轴范围
        ax.set_xlim(-0.5, 11.5)
        ax.set_ylim(11.5, -0.5)  # 倒置y轴保持矩阵方向一致

        # 添加标签和标题
        ax.set_xlabel("Column Index", fontsize=12)
        ax.set_ylabel("Row Index", fontsize=12)
        ax.set_title("12x12 Grid with Value Labels", fontsize=14, pad=20)

        plt.tight_layout()
        plt.show()

if __name__ == '__main__':
    env = Char_env(10)
    env.draw_grid()
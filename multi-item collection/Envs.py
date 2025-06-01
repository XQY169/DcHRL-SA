import collections
import copy
import ray
import torch
import numpy as np
from Char_env import Char_env

@ray.remote
class MyEnv:
    def __init__(self,kwargs_env,env_tune):
        self.__dict__.update(kwargs_env)
        self.__dict__.update(env_tune)
        self.seed_array = np.array([10])
        self.seed = np.random.choice(self.seed_array)
        self.env = Char_env(self.seed)
        self.random_act()
        self.env_size = self.env.size
        self.binary_action_size = int(np.ceil(np.log2(self.action_size)))
        self.binary_mask = 2 ** np.arange(self.binary_action_size, dtype=np.uint64)[::-1]
        self.id_mask = 2 ** np.arange(int(np.ceil(np.log2(100))), dtype=np.uint64)[::-1]
        self.step_mask = 2 ** np.arange(int(np.ceil(np.log2(self.env.max_steps))), dtype=np.uint64)[::-1]

    def reset(self):
        self.seed = np.random.choice(self.seed_array)
        self.env.reset_id(self.seed)
        s = self.env.reset()
        s,mask = self.process_state(s)
        return s,mask

    def random_act(self):
        random_acts = []
        for i in range(self.obs_size**2):
            if i < self.obs_size:
                random_acts.append(i)
            elif i >= self.obs_size**2 - self.obs_size:
                random_acts.append(i)
            elif i % self.obs_size == 0:
                random_acts.append(i)
            elif (i + 1)%self.obs_size == 0:
                random_acts.append(i)
        self.random_acts = np.array(random_acts)

    def step(self, a):
        target_act = self.process_action(a)
        actions = self.move_to_target(target_act,tuple(self.env.pos))
        total_reward = 0.0
        total_score = 0.0
        done = False
        dw = False
        info = None
        for j in actions:
            s_,score,r,done,dw,info = self.env.step(j)
            total_reward += r
            total_score += score
            if done or dw:
                break
        if not (done or dw):
            if self.pomdp:
                if a < self.obs_size ** 2:
                    s_, score, r, done, dw, info = self.env.step(4)
                    total_reward += r
                    total_score += score
            else:
                s_,score, r, done, dw, info = self.env.step(4)
                total_reward += r
                total_score += score
        s_,mask_ = self.process_state(s_)
        return s_,mask_,total_score, total_reward, done, dw, info

    def get_act(self, kwargs,mask,state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            mask = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)
            if kwargs['abs'] == True:
                state = kwargs['phi_net'](state).squeeze(0)
            a, logprob_a = kwargs['actor'].get_act(state, mask, deterministic=False, with_logprob=True)
            return a.cpu().numpy()[0], logprob_a.detach().cpu().numpy()[0]

    def get_data_lstm(self,kwargs,max_steps):
        s,mask = self.reset()

        datas = {'states':[],'actions':[],'actions_mask':[],'logprob_as':[],'next_states':[],'scores':[],'rewards':[],'dones':[],'dws':[],'infos':None}
        padding_s = np.zeros((kwargs['his_length'],s.shape[0]+self.binary_action_size))
        padding_s[-1,:] = np.concatenate((s,np.ones(self.binary_action_size)))
        for i in range(max_steps):
            a,logprob_a = self.get_act(kwargs,mask,padding_s)

            s_,mask_,score,r,done,dw,info = self.step(a)
            binary_a = self.int_to_binary(a,self.binary_mask)
            padding_s[-1,:] = np.concatenate((s,binary_a))
            padding_s_ = np.roll(padding_s,-1,axis=0)
            padding_s_[-1,:] = np.concatenate((s_,np.ones(self.binary_action_size)))
            datas['states'].append(padding_s)
            datas['next_states'].append(padding_s_)
            datas['actions'].append(a)
            datas['actions_mask'].append(mask)
            datas['logprob_as'].append(logprob_a)
            datas['scores'].append(score)
            datas['rewards'].append(r)
            datas['dones'].append(done)
            datas['dws'].append(dw)

            padding_s = padding_s_
            s = s_
            mask = mask_
            if done or dw:
                datas['infos'] = (self.env.ptr, self.env.total_eliminate_flag, np.sum(self.env.bag))
                break
        return datas
    def get_data_single(self,kwargs,max_steps):
        s,mask = self.reset()
        datas = {'states':[],'actions':[],'actions_mask':[],'logprob_as':[],'next_states':[],'scores':[],'rewards':[],'dones':[],'dws':[],'infos':None}
        for i in range(max_steps):
            a,logprob_a = self.get_act(kwargs,mask,s)
            s_,mask_,score,r,done,dw,info = self.step(a)

            datas['states'].append(s)
            datas['next_states'].append(s_)
            datas['actions'].append(a)
            datas['actions_mask'].append(mask)
            datas['logprob_as'].append(logprob_a)
            datas['scores'].append(score)
            datas['rewards'].append(r)
            datas['dones'].append(done)
            datas['dws'].append(dw)
            s = s_
            mask = mask_
            if done or dw:
                datas['infos'] = (self.env.ptr, self.env.total_eliminate_flag, np.sum(self.env.bag))
                break
        return datas
    def get_data(self,kwargs,max_steps):
        if kwargs['his_length'] == 1:
            return self.get_data_single(kwargs,max_steps)
        else:
            return self.get_data_lstm(kwargs,max_steps)

    def int_to_binary(self,data,mask):
        data = data.item()
        ans = (data & mask) // mask
        return ans

    def process_state(self,s):
        if self.pomdp:
            step_mask_state = self.int_to_binary(np.array([self.env.ptr]), self.step_mask)
            s_padded = self.get_local_observation(s['grid'],s['pos'],self.obs_size)#
            # print(s_padded)
            s = np.concatenate((s_padded.flatten(),s['bag'],s['pos'],step_mask_state))#
            mask1 = np.array([False] * self.obs_size**2 )
            mask2 = np.array([False] * (4*self.obs_size - 4))
            mask1[np.logical_or(s[:self.obs_size**2] == -1 , s[:self.obs_size**2] == -3)] = True
            count = np.count_nonzero(self.env.bag >= 4)
            if count == 0:
                mask1[np.where(s[:self.obs_size**2] == -2)] = True
            mask2[np.where(s[self.random_acts] == -3)] = True
            mask = np.concatenate((mask1,mask2))
        else:
            # map_id_mask = self.int_to_binary(np.array([self.seed]),self.id_mask)
            step_mask_state = self.int_to_binary(np.array([self.env.ptr]),self.step_mask)
            s = np.concatenate((s['grid'].flatten(), s['bag'], s['pos'],step_mask_state))#
            mask = np.array([False] * self.env_size**2 )
            mask[np.where(s[:self.env_size**2] == -1)] = True
            count = np.count_nonzero(self.env.bag >= 4)
            if count == 0:
                mask[np.where(s[:self.env_size ** 2] == -2)] = True
        return s,mask

    def process_action(self,a):
        a = a.item()
        if self.pomdp:
            if a >= self.obs_size**2:
                a = self.random_acts[a % self.obs_size**2]
            local_row = a // self.obs_size
            local_col = a % self.obs_size
            mid = self.obs_size // 2
            dx = local_row - mid
            dy = local_col - mid
            global_row = self.env.pos[0] + dx
            global_col = self.env.pos[1] + dy
            return (global_row, global_col)
        else:
            global_row = a // self.env_size
            global_col = a % self.env_size
            return (global_row,global_col)

    def get_local_observation(self,grid,pos,obs_size = 5,fill_value = -3):
        radius = obs_size//2
        x,y = pos
        x_start = max(x - radius,0)
        x_end = min(x+radius+1,grid.shape[0])
        y_start = max(y - radius,0)
        y_end = min(y+radius+1,grid.shape[1])
        local_obs = grid[x_start:x_end,y_start:y_end]
        pad_left = max(radius-x,0)
        pad_right = max(x + radius + 1 - grid.shape[0],0)
        pad_top = max(radius - y,0)
        pad_bottom = max(y + radius + 1 - grid.shape[1],0)

        padded = np.pad(local_obs,((pad_left,pad_right),(pad_top,pad_bottom)),
                        mode = 'constant',constant_values = fill_value)
        return padded
    def move_to_target(self,target,current_pos):
        x, y = current_pos
        target_x, target_y = target
        actions = []
        while x != target_x or y != target_y:
            if abs(target_x - x) > abs(target_y - y):
                if x < target_x:
                    x += 1
                    actions.append(0)  # 下
                else:
                    x -= 1
                    actions.append(2)  # 上
            else:
                if y < target_y:
                    y += 1
                    actions.append(1)  # 右
                else:
                    y -= 1
                    actions.append(3)  # 左
        return actions

import collections
import copy
import ray
import torch
import numpy as np
from minigrid_doorkey import TwoRoomKeyChestEnv
import time
@ray.remote
class MyEnv:
    def __init__(self,kwargs_env,env_tune):
        self.__dict__.update(kwargs_env)
        self.__dict__.update(env_tune)

        self.env = TwoRoomKeyChestEnv()
        self.random_act()
        # self.env = Char_env(10)
        self.env_size = self.env.map_size
        self.binary_action_size = int(np.ceil(np.log2(self.action_size)))
        self.binary_mask = 2 ** np.arange(self.binary_action_size, dtype=np.uint64)[::-1]
        self.step_mask = 2 ** np.arange(int(np.ceil(np.log2(self.env.max_steps))), dtype=np.uint64)[::-1]

    def reset(self):
        s = self.env.reset()
        s,mask = self.process_state(s)
        return s,mask

    def random_act(self):
        random_acts = []
        # random_pos = []
        for i in range(self.obs_size**2):
            if i < self.obs_size:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size,i % self.obs_size))
            elif i >= self.obs_size**2 - self.obs_size:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size, i % self.obs_size))
            elif i % self.obs_size == 0:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size, i % self.obs_size))
            elif (i + 1)%self.obs_size == 0:
                random_acts.append(i)
                # random_pos.append((i // self.obs_size, i % self.obs_size))
        self.random_acts = np.array(random_acts)
        # self.random_pos = np.array(random_pos)
    def step(self, a):
        target_act = self.process_action(a)
        # print(target_act)
        # self.env.render()
        actions = self.move_to_target(target_act,tuple(self.env.agent_pos))
        total_score = 0.0
        done = False
        info = None
        for j in actions:
            # self.env.render()
            # print(j)
            # time.sleep(1)
            s_,score,done,info = self.env.step(j)
            total_score += score
            if done:
                break
        if not (done):
            if self.pomdp:
                if a < self.obs_size ** 2:
                    # self.env.render()
                    # print(4)
                    # time.sleep(1)
                    s_, score, done, info = self.env.step(4)
                    total_score += score
            else:
                s_,score, done,info = self.env.step(4)
                total_score += score
        # print(self.env.ptr)
        # s_, r, done, dw, info = self.env.step(a)
        # print(self.env.ptr,done,dw)
        s_,mask_ = self.process_state(s_)
        return s_,mask_,total_score, total_score, done, done, info

    def get_act(self, kwargs,mask,state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            mask = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)
            if kwargs['abs'] == True:
                state = kwargs['phi_net'](state).squeeze(0)
            a, logprob_a = kwargs['actor'].get_act(state, mask, deterministic=False, with_logprob=True)
            return a.cpu().numpy()[0], logprob_a.detach().cpu().numpy()[0]

            # if mask.all().item():
            #     # a = np.array([np.random.choice(self.random_acts)])
            #     # logprob_a = np.array([np.log(1.0/len(self.random_acts))])
            #     mask[0][self.random_acts] = False
            #     a, logprob_a = kwargs['actor'].get_act(state, mask, deterministic=False, with_logprob=True)
            #     return a.cpu().numpy()[0], logprob_a.detach().cpu().numpy()[0]
            #     # return a,logprob_a
            # else:
            #     a, logprob_a = kwargs['actor'].get_act(state,mask, deterministic = False, with_logprob = True)
            #     return a.cpu().numpy()[0], logprob_a.detach().cpu().numpy()[0]
            # return a,logprob_a

    def get_data_lstm(self,kwargs,max_steps):
        s,mask = self.reset()

        datas = {'states':[],'actions':[],'actions_mask':[],'logprob_as':[],'next_states':[],'scores':[],'rewards':[],'dones':[],'dws':[],'infos':0}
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
                datas['infos'] = self.env.step_count
                break
        return datas
    def get_data_single(self,kwargs,max_steps):
        s,mask = self.reset()
        datas = {'states':[],'actions':[],'actions_mask':[],'logprob_as':[],'next_states':[],'scores':[],'rewards':[],'dones':[],'dws':[],'infos':0}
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
                datas['infos'] = self.env.step_count
                break
        return datas
    def get_data(self,kwargs,max_steps):
        if kwargs['his_length'] == 1:
            return self.get_data_single(kwargs,max_steps)
        else:
            return self.get_data_lstm(kwargs,max_steps)
    def int_to_binary(self,data,mask):
        # ans = np.zeros(self.action_size)
        # i = 1
        # while a > 0:
        #     ans[-i] = a % 2
        #     a = a // 2
        #     i += 1
        data = data.item()
        ans = (data & mask) // mask
        return ans
    def process_state(self,s):
        if self.pomdp:
            step_mask_state = self.int_to_binary(np.array([self.env.step_count]), self.step_mask)
            #
            s = np.concatenate((s[0].flatten(), np.array([s[1]]), s[2], step_mask_state))
            mask1 = np.array([False] * self.obs_size**2)
            mask2 = np.array([False] * (4*self.obs_size - 4))
            mask1[np.where(s[:self.obs_size**2] <= 0)] = True
            mask2[np.where(s[self.random_acts] == -1)] = True
            # if s[0][self.obs_size // 2+1,self.obs_size // 2-1] == -1 or s[0][self.obs_size // 2+1,self.obs_size // 2+1] == -1:
            #     mask2[self.random_acts[-self.obs_size:]] = True
            mask = np.concatenate((mask1,mask2))

        return s,mask

    def process_action(self,a):
        # act = self.action_expand*2*(a - 0.5)
        a = a.item()
        if self.pomdp:
            if a >= self.obs_size**2:
                a = self.random_acts[a % self.obs_size**2]
            local_row = a // self.obs_size
            local_col = a % self.obs_size
            mid = self.obs_size // 2
            dx = local_row - mid
            dy = local_col - mid
            global_row = self.env.agent_pos[0] + dx
            global_col = self.env.agent_pos[1] + dy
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
        # if self.env.map[x, y] == -2:
        #     if x < target_x:
        #         x += 1
        #         actions.append(3)
        #     elif x > target_x:
        #         x -= 1
        #         actions.append(2)

        while x != target_x or y != target_y:
            if y != target_y:
                if y < target_y:
                    y += 1
                    actions.append(1)
                else:
                    y -= 1
                    actions.append(0)
            else:
                if x < target_x:
                    x += 1
                    actions.append(3)
                else:
                    x -= 1
                    actions.append(2)
        return actions

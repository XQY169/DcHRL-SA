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
        self.env_size = self.env.map_size
        self.binary_action_size = int(np.ceil(np.log2(self.action_size)))
        self.binary_mask = 2 ** np.arange(self.binary_action_size, dtype=np.uint64)[::-1]
        self.step_mask = 2 ** np.arange(int(np.ceil(np.log2(self.env.max_steps))), dtype=np.uint64)[::-1]

    def reset(self):
        s = self.env.reset()
        s,mask = self.process_state(s)
        return s,mask

    def step(self, a):
        a = self.process_action(a)
        # self.env.render()
        # print(a)
        # time.sleep(1)
        s_,total_score,done,info = self.env.step(a)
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
        data = data.item()
        ans = (data & mask) // mask
        return ans
    def process_state(self,s):
        if self.pomdp:
            step_mask_state = self.int_to_binary(np.array([self.env.step_count]), self.step_mask)
            #
            s = np.concatenate((s[0].flatten(), np.array([s[1]]), s[2], step_mask_state))
            mask = np.array([False] * self.action_size)

        return s,mask

    def process_action(self,a):
        # act = self.action_expand*2*(a - 0.5)
        a = a.item()
        return a
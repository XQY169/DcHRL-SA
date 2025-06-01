import copy
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import os
import torch
import torch.nn.init as init

def param_init(init_type):
    def init_func(m):
        if init_type == 'kaiming_init':
            if isinstance(m,nn.Linear):
                init.kaiming_uniform_(m.weight,mode = 'fan_in',nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias,0)
        elif init_type == 'xavier_init':
            if isinstance(m,nn.Linear):
                init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias,0)
        if isinstance(m,nn.LSTM):
            for name,param in m.named_parameters():
                if 'weight_ih' in name:
                    init.xavier_normal_(param.data)
                elif 'weight_hh' in name:
                    init.orthogonal_(param.data)
    return init_func

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, net_width):
        super(Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, action_dim)

    def forward(self, state):
        n = torch.tanh(self.l1(state))
        n = torch.tanh(self.l2(n))
        n = self.l3(n)
        return n

    # def pi(self, state, softmax_dim = 0):
    #     n = self.forward(state)
    #     prob = F.softmax(n, dim=softmax_dim)
    #     return prob

    def get_act(self,s,mask,deterministic = False,with_logprob = True):
        # s = torch.from_numpy(s).float().to(self.dvc)
        # mask = torch.tensor(mask, dtype=torch.bool).to(self.dvc)
        with torch.no_grad():
            logits = self.forward(s)

            logits = logits.masked_fill(mask,torch.tensor(-1e20))
            logits = logits - logits.max()
            pi = F.softmax(logits,dim = 0).unsqueeze(0)
            if deterministic:
                a = torch.argmax(pi,dim = 1,keepdim=True)
                return a, None
            else:
                m = Categorical(pi)
                a = m.sample().unsqueeze(1)

                pi_a = pi.gather(1,a)
                # print(pi_a,a)
                return a, pi_a



class Critic(nn.Module):
    def __init__(self, state_dim,net_width):
        super(Critic, self).__init__()

        self.C1 = nn.Linear(state_dim, net_width)
        self.C2 = nn.Linear(net_width, net_width)
        self.C3 = nn.Linear(net_width, 1)

    def forward(self, state):
        v = torch.relu(self.C1(state))
        v = torch.relu(self.C2(v))
        v = self.C3(v)
        return v
class PPO_Actor(nn.Module):
    def __init__(self, state_dim, action_dim, net_width):
        super(PPO_Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, action_dim)

    def forward(self, state):
        n = torch.tanh(self.l1(state))
        n = torch.tanh(self.l2(n))
        n = self.l3(n)
        return n
    def pi(self,state,mask,softmax = 1):
        n = self.forward(state)
        n = n.masked_fill(mask, torch.tensor(-1e20))
        with torch.no_grad():
            n_max,_ = n.max(dim = 1,keepdim = True)
        n = n - n_max
        prob = F.softmax(n, dim=softmax)
        return prob
    def get_act(self, state,mask,deterministic,with_logprob):
        prob = self.pi(state,mask)
        if deterministic:
            a = torch.argmax(prob,dim = 1,keepdim=True)
            return a
        else:
            m = Categorical(prob)
            a = m.sample().unsqueeze(1)
            if with_logprob:
                log_prob = torch.log(prob.gather(1, a))
                # print(a//5,a%5)
                return a,log_prob
            else:
                return a,None

class PPO_Actor_v2(nn.Module):
    def __init__(self, state_dim, action_dim, net_width):
        super(PPO_Actor_v2, self).__init__()
        self.single_action_dim = int(action_dim**0.5)
        self.single_dim = int(np.ceil(np.log2(self.single_action_dim)))
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, self.single_action_dim)
        self.l4 = nn.Linear(net_width+self.single_dim,self.single_action_dim)

    def forward(self, state,mask,act1 = None,soft_max = 1):
        new_mask = mask.reshape(-1,self.single_action_dim,self.single_action_dim)
        row_mask = torch.all(new_mask,dim = 2)
        n = torch.tanh(self.l1(state))
        n = torch.tanh(self.l2(n))
        prob_a1 = self.l3(n)
        prob_a1 = prob_a1.masked_fill(row_mask,torch.tensor(-1e20))
        with torch.no_grad():
            prob_a1_max,_ = prob_a1.max(dim = soft_max,keepdim = True)
        prob_a1 = prob_a1 - prob_a1_max
        prob_a1 = F.softmax(prob_a1,dim = soft_max)
        if act1 == None:
            m = Categorical(prob_a1)
            act1 = m.sample().unsqueeze(1)
        log_prob_a1 = torch.log(prob_a1.gather(1,act1))
        act_bits = []
        for i in reversed(range(self.single_dim)):  # 从高位到低位（bit3到bit0）
            act_bits.append((act1 >> i) & 1)
        new_act1 = torch.cat(act_bits, dim=1)
        new_n = torch.cat((n,new_act1),dim = 1)
        prob_a2 = self.l4(new_n)
        col_mask = new_mask[torch.arange(act1.shape[0]),act1.squeeze(1),:].squeeze(1)
        prob_a2 = prob_a2.masked_fill(col_mask,torch.tensor(-1e20))
        with torch.no_grad():
            prob_a2_max,_ = prob_a2.max(dim = soft_max,keepdim = True)
        prob_a2 = prob_a2 - prob_a2_max
        prob_a2 = F.softmax(prob_a2,dim = soft_max)
        m2 = Categorical(prob_a2)
        act2 = m2.sample().unsqueeze(1)
        log_prob_a2 = torch.log(prob_a2.gather(1,act2))
        return act1*self.single_action_dim + act2,log_prob_a1+log_prob_a2,prob_a1,prob_a2

    def pi(self,state,mask,act1,softmax = 1):
        _,_,prob_1,prob_2 = self.forward(state,mask,act1 = act1,soft_max = softmax)
        return prob_1,prob_2
    def get_act(self, state,mask,deterministic,with_logprob):
        act,log_prob,_,_ = self.forward(state,mask)
        if deterministic:
            # a = torch.argmax(prob,dim = 1,keepdim=True)
            return act
        else:
            if with_logprob:
                return act,log_prob
            else:
                return act,None

class PPO_Actor_v3(nn.Module):
    def __init__(self, state_dim, action_dim, net_width):
        super(PPO_Actor_v3, self).__init__()
        self.single_action_dim = int(action_dim**0.5)
        self.single_dim = int(np.ceil(np.log2(self.single_action_dim)))
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, self.single_action_dim)
        self.l4 = nn.Linear(net_width, self.single_action_dim)

    def forward(self, state,mask,act1 = None,soft_max = 1):
        new_mask = mask.reshape(-1,self.single_action_dim,self.single_action_dim)
        row_mask = torch.all(new_mask,dim = 2)
        n = torch.tanh(self.l1(state))
        n = torch.tanh(self.l2(n))
        prob_a1 = self.l3(n)
        prob_a1 = prob_a1.masked_fill(row_mask,torch.tensor(-1e20))
        with torch.no_grad():
            prob_a1_max,_ = prob_a1.max(dim = soft_max,keepdim = True)
        prob_a1 = prob_a1 - prob_a1_max
        prob_a1 = F.softmax(prob_a1,dim = soft_max)
        if act1 == None:
            m = Categorical(prob_a1)
            act1 = m.sample().unsqueeze(1)
        log_prob_a1 = torch.log(prob_a1.gather(1,act1))
        prob_a2 = self.l4(n)
        col_mask = new_mask[torch.arange(act1.shape[0]),act1.squeeze(1),:].squeeze(1)
        prob_a2 = prob_a2.masked_fill(col_mask,torch.tensor(-1e20))
        with torch.no_grad():
            prob_a2_max,_ = prob_a2.max(dim = soft_max,keepdim = True)
        prob_a2 = prob_a2 - prob_a2_max
        prob_a2 = F.softmax(prob_a2,dim = soft_max)
        m2 = Categorical(prob_a2)
        act2 = m2.sample().unsqueeze(1)
        log_prob_a2 = torch.log(prob_a2.gather(1,act2))
        return act1*self.single_action_dim + act2,log_prob_a1+log_prob_a2,prob_a1,prob_a2

    def pi(self,state,mask,act1,softmax = 1):
        _,_,prob_1,prob_2 = self.forward(state,mask,act1 = act1,soft_max = softmax)
        return prob_1,prob_2
    def get_act(self, state,mask,deterministic,with_logprob):
        act,log_prob,_,_ = self.forward(state,mask)
        if deterministic:
            # a = torch.argmax(prob,dim = 1,keepdim=True)
            return act
        else:
            if with_logprob:
                return act,log_prob
            else:
                return act,None

class V_Critic(nn.Module):
    def __init__(self, state_dim,net_width):
        super(V_Critic, self).__init__()

        self.C1 = nn.Linear(state_dim, net_width)
        self.C2 = nn.Linear(net_width, net_width)
        self.C3 = nn.Linear(net_width, 1)

    def forward(self, state):
        v = torch.relu(self.C1(state))
        v = torch.relu(self.C2(v))
        v = self.C3(v)
        return v


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma_init=0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.FloatTensor(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))
        self.register_buffer('bias_epsilon', torch.FloatTensor(out_features))

        self.reset_parameters() # for mu and sigma
        self.reset_noise() # for epsilon

    def forward(self, x):
        if self.training:
            self.reset_noise()
            weight = self.weight_mu + self.weight_sigma.mul(self.weight_epsilon)  # mul是对应元素相乘
            bias = self.bias_mu + self.bias_sigma.mul(self.bias_epsilon)

        else:
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(x, weight, bias)

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)

        self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.out_features))

    def reset_noise(self):
        epsilon_i = self.scale_noise(self.in_features)
        epsilon_j = self.scale_noise(self.out_features)
        self.weight_epsilon.copy_(torch.ger(epsilon_j, epsilon_i))
        self.bias_epsilon.copy_(epsilon_j)

    def scale_noise(self, size):
        x = torch.randn(size)
        x = x.sign().mul(x.abs().sqrt())
        return x
class PPO_Actor_lstm(nn.Module):
    def __init__(self, state_size, action_size, neu_size):
        super(PPO_Actor_lstm, self).__init__()
        self.state_size = state_size
        binary_action_size = int(np.ceil(np.log2(action_size)))
        self.pre_process = nn.Linear(state_size+binary_action_size,neu_size)
        self.lstm_layer = nn.LSTM(neu_size, neu_size, batch_first=True)
        self.l2 = nn.Linear(state_size, neu_size)
        self.action_head = nn.Linear(neu_size*2, action_size)

    def forward(self, state):
        combine_state = state[:, :-1, :]
        combine_state = torch.tanh(self.pre_process(combine_state))
        last_state = state[:,-1,:self.state_size]
        _,(out_hx,out_cx) = self.lstm_layer(combine_state)
        a = torch.tanh(out_hx.squeeze(0))
        b = torch.tanh(self.l2(last_state))
        c = torch.cat((a,b),dim = 1)
        action = self.action_head(c)
        return action
    def pi(self,state,mask,softmax = 1):
        n = self.forward(state)
        n = n.masked_fill(mask,torch.tensor(-1e20))
        # prob_a1_max, _ = prob_a1.max(dim=soft_max, keepdim=True)
        with torch.no_grad():
            n_max,_ = n.max( dim=softmax, keepdim=True)
        n = n - n_max
        prob = F.softmax(n, dim=softmax)
        return prob

    def get_act(self, state,mask,deterministic,with_logprob):
        prob = self.pi(state,mask)
        if deterministic:
            a = torch.argmax(prob,dim = 1,keepdim=True)
            return a
        else:
            m = Categorical(prob)
            a = m.sample().unsqueeze(1)
            if with_logprob:
                log_prob = torch.log(prob.gather(1, a))
                return a,log_prob
            else:
                return a,None
class V_Critic_lstm(nn.Module):
    def __init__(self, state_size,action_size,net_width):
        super(V_Critic_lstm, self).__init__()
        self.state_size = state_size
        binary_action_size = int(np.ceil(np.log2(action_size)))
        # self.bn = nn.BatchNorm1d(state_size+action_size)
        self.pre_process = nn.Linear(state_size+binary_action_size,net_width)
        self.lstm_layer = nn.LSTM(net_width, net_width,batch_first=True)
        # self.C1 = nn.Linear(net_width, net_width)
        self.C2 = nn.Linear(state_size, net_width)
        self.C3 = nn.Linear(net_width*2, 1)

    def forward(self, state):
        combine_state = state[:, :-1, :]
        combine_state = torch.tanh(self.pre_process(combine_state))
        last_state = state[:, -1, :self.state_size]
        _,(out_hx,out_cx) = self.lstm_layer(combine_state)
        v = torch.tanh(out_hx.squeeze(0))
        v_2 = torch.tanh(self.C2(last_state))
        v_3 = torch.cat((v,v_2),1)
        v_4 = self.C3(v_3)

        return v_4



class PPO_ReplayBuffer():
    def __init__(self, state_size,action_size,his_length, max_steps, device):
        self.device = device
        self.state_size = state_size
        binary_action_size = int(np.ceil(np.log2(action_size)))
        self.action_size = action_size
        self.max_steps = max_steps
        self.ptr_step = 0
        self.his_length = his_length
        if his_length > 1:
            self.s = np.zeros((max_steps, his_length, state_size+binary_action_size), dtype=np.float32);
            self.s_next = np.zeros((max_steps, his_length, state_size+binary_action_size), dtype=np.float32);
        else:
            self.s = np.zeros((max_steps, state_size), dtype=np.float32);
            self.s_next = np.zeros((max_steps, state_size), dtype=np.float32);

        self.a_mask = np.zeros((max_steps,self.action_size),dtype = np.bool_)
        self.a= np.zeros((max_steps, 1), dtype= np.int64);
        self.logprob_a = np.zeros((max_steps,1),dtype = np.float32);
        self.r= np.zeros((max_steps, 1), dtype=np.float32);

        self.done = np.zeros((max_steps, 1), dtype=np.bool_);
        self.dw= np.zeros((max_steps, 1), dtype=np.bool_);


    def add(self, state, action,action_mask,logprob, reward, next_state, done,dw):
        valid_index = np.arange(self.ptr_step,min(self.ptr_step+len(state),self.max_steps))
        if self.his_length == 1:
            self.s[valid_index,  :] = state[:len(valid_index)]
            self.s_next[valid_index, :] = next_state[:len(valid_index)]
        else:
            self.s[valid_index,:,:] = state[:len(valid_index)]
            self.s_next[valid_index,:,:] = next_state[:len(valid_index)]

        self.a[valid_index,:] = action[:len(valid_index)]
        self.a_mask[valid_index,:] = action_mask[:len(valid_index)]
        self.logprob_a[valid_index,:] = logprob[:len(valid_index)]
        self.r[valid_index,:] = reward[:len(valid_index), np.newaxis]

        self.done[valid_index,:] = done[:len(valid_index), np.newaxis]
        new_dw = np.logical_or(done,dw)
        self.dw[valid_index,:] = new_dw[:len(valid_index), np.newaxis]
        self.ptr_step = min(self.ptr_step+len(state),self.max_steps)

    def get_data(self):
        merge_s = torch.from_numpy(self.s[:self.ptr_step]).to(self.device)
        merge_a= torch.from_numpy(self.a[:self.ptr_step]).to(self.device)
        merge_a_mask = torch.from_numpy(self.a_mask[:self.ptr_step]).to(self.device)
        merge_logprob_a = torch.from_numpy(self.logprob_a[:self.ptr_step]).to(self.device)
        merge_r= torch.from_numpy(self.r[:self.ptr_step]).to(self.device)
        merge_s_next= torch.from_numpy(self.s_next[:self.ptr_step]).to(self.device)
        merge_done = torch.from_numpy(self.done[:self.ptr_step]).to(self.device)
        merge_dw = torch.from_numpy(self.dw[:self.ptr_step]).to(self.device)

        self.ptr_step = 0
        return merge_s,merge_a,merge_a_mask,merge_logprob_a,merge_r,merge_s_next,merge_done,merge_dw
def compress_file_name(trial):
    kwargs_tune = trial.config['kwargs_tune']
    new_kwargs_tune = kwargs_tune.copy()
    new_kwargs_tune['agent_tune'].update(**new_kwargs_tune['env_tune'])
    filename = " ".join([f"{k}_{v}" for k,v in new_kwargs_tune['agent_tune'].items()])
    return filename


def moving_average(data,window_size):
    return np.array([np.sum(data[i:i + window_size])/window_size for i in range(len(data) - window_size + 1)])

def save_results(rewards_average,rewards,model,name,plt,**kwargs,):
    new_folder_path = os.path.join(os.getcwd(),name);
    os.makedirs(new_folder_path,exist_ok=True)
    rewards = np.array(rewards);
    rewards_average = np.array(rewards_average);
    rewards = rewards[:,np.newaxis];
    rewards_average = rewards_average[:,np.newaxis];
    np.savetxt(os.path.join(new_folder_path,'rewards.csv'),rewards);
    np.savetxt(os.path.join(new_folder_path,'rewards_average.csv'),rewards_average);
    file_path = os.path.join(new_folder_path, 'hyperparameters.txt')
    with open(file_path,'w') as f:
        for key,value in kwargs.items():
            f.write(f'{key}:{value}\n')
    torch.save(model.actor.state_dict(), os.path.join(new_folder_path,'actor.pth'));
    torch.save(model.critic_target.state_dict(), os.path.join(new_folder_path,'critic_target.pth'));
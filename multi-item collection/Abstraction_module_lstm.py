import copy
import os
import numpy as np
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from utils import param_init,NoisyLinear

class phi_net(nn.Module):
    def __init__(self, state_dim, output_dim, neu_size,sigma_init=0.2):
        super(phi_net, self).__init__()
        self.state_dim = state_dim
        self.output_dim = output_dim
        self.neu_size = neu_size
        # self.fc1 = NoisyLinear(state_dim, neu_size,sigma_init)
        # self.fc2 = NoisyLinear(neu_size, neu_size,sigma_init)
        # self.fc3 = NoisyLinear(neu_size, output_dim,sigma_init)
        self.fc1 = nn.Linear(state_dim, neu_size)
        self.fc2 = nn.Linear(neu_size, neu_size)
        self.fc3 = nn.Linear(neu_size, output_dim)

    def forward(self, state):
        state = torch.tanh(self.fc1(state))
        state = torch.tanh(self.fc2(state))
        state = self.fc3(state)
        return state
class phi_net_lstm(nn.Module):
    def __init__(self, state_dim,action_dim, output_dim, neu_size,sigma_init=0.2):
        super(phi_net_lstm, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.output_dim = output_dim
        self.neu_size = neu_size
        # self.pre_process = NoisyLinear(state_dim+action_dim, neu_size,sigma_init)
        # self.fc2 = NoisyLinear(state_dim, neu_size,sigma_init)
        self.pre_process = nn.Linear(state_dim + action_dim,neu_size)
        self.fc2 = nn.Linear(state_dim,neu_size)
        self.lstm_layer = nn.LSTM(neu_size, neu_size, batch_first=True)
        # self.mu = NoisyLinear(neu_size*2, output_dim,sigma_init)
        self.mu = nn.Linear(neu_size*2,output_dim)

    def forward(self, state):
        combine_state = state[:, :-1, :]
        combine_state = torch.relu(self.pre_process(combine_state))
        last_state = state[:,-1,:]
        last_state = last_state[:,:self.state_dim]
        _, (out_hx, out_cx) = self.lstm_layer(combine_state)
        a = torch.relu(out_hx.squeeze(0))
        b = torch.relu(self.fc2(last_state))
        c = torch.cat((a,b),1)
        x = self.mu(c)
        # x = torch.tanh(x)
        return x

class transition_net(nn.Module):
    def __init__(self, abstraction_dim, action_dim, neu_size):
        super(transition_net, self).__init__()
        self.abstraction_dim = abstraction_dim
        self.action_dim = action_dim
        self.neu_size = neu_size
        self.fc1 = nn.Linear(abstraction_dim + action_dim, neu_size)
        self.fc2 = nn.Linear(neu_size, neu_size)
        self.mu = nn.Linear(neu_size, abstraction_dim)
        self.log_std = nn.Linear(neu_size, abstraction_dim)

    def forward(self, state, action):
        combine_state = torch.cat((state, action), dim=1)
        x = F.relu(self.fc1(combine_state))
        x = F.relu(self.fc2(x))
        mu = self.mu(x)
        return mu

class reward_net(nn.Module):
    def __init__(self, abstraction_dim, action_dim, reward_size, neu_size):
        super(reward_net, self).__init__()
        self.fc1 = nn.Linear(abstraction_dim * 2 + action_dim, neu_size)
        self.fc2 = nn.Linear(neu_size, neu_size)
        self.mu = nn.Linear(neu_size, reward_size)

    def forward(self, state, action, next_state):
        combine_state = torch.cat((state, action, next_state), dim=1)
        x = F.relu(self.fc1(combine_state))
        x = F.relu(self.fc2(x))
        mu = self.mu(x)
        return mu


class abstraction_module():
    def __init__(self, input_size, output_size, neu_size, action_size, lr,his_length, device,noise_level = 0.1,sigma_init = 0.2,loss_reg = 0.2,is_target = True,tau=0.05):
        action_size = int(np.ceil(np.log2(action_size)))
        self.mask = 2 ** torch.arange(action_size-1,-1,-1,dtype = torch.int64,device = device).unsqueeze(0)
        if his_length == 1:
            self.phi_net = phi_net(input_size,output_size, neu_size,sigma_init).to(device)
        else:
            self.phi_net = phi_net_lstm(input_size,action_size, output_size, neu_size,sigma_init).to(device)
        self.phi_net.apply(param_init('xavier_init'))
        self.noise_level = noise_level
        self.loss_reg = loss_reg
        self.s_target = torch.FloatTensor([1.0]).to(device)
        self.is_target = is_target
        self.tau = tau
        self.phi_net_optimizer = torch.optim.Adam(self.phi_net.parameters(), lr=lr)
        if is_target:
            self.phi_net_target = copy.deepcopy(self.phi_net)
            for p in self.phi_net_target.parameters():
                p.requires_grad = False
        # scheluler = CosineAnnealingLR(self.phi_net_optimizer,T_max = 2000 ,eta_min=5e-6)

        # self.replay_buffer = SAC_ReplayBuffer(input_size,action_size,int(1e6),device)
        # self.tau = 0.1
        # self.phi_net_target = copy.deepcopy(self.phi_net)
        # for p in self.phi_net.parameters():
        #     p.requires_grad = False
        # self.phi_net_decoder = phi_net_decoder(output_size,input_size,neu_size).to(device)
        # self.phi_net_decoder_optimizer = torch.optim.Adam(self.phi_net_decoder.parameters(), lr=lr)

        self.transition_net = transition_net(output_size, action_size, neu_size).to(device)
        self.transition_net.apply(param_init('xavier_init'))
        self.transition_net_optimizer = torch.optim.Adam(self.transition_net.parameters(), lr=lr)
        self.reward_net = reward_net(output_size, action_size, 1, neu_size).to(device)
        self.reward_net.apply(param_init('xavier_init'))
        self.reward_net_optimizer = torch.optim.Adam(self.reward_net.parameters(), lr=lr)

    def data_enhancement(self, s, s_, noise_level=0.01):
        noise = torch.randn_like(s) * noise_level
        return s + noise, s_ + noise

    def compute_state_loss(self,s_abs):
        squared_sum = torch.sum(s_abs**2,dim = 1)
        constraint_error = (squared_sum) ** 2
        return torch.mean(constraint_error)
    def train_with_data(self,s,a,r,s_next,batch_size = 128):
        perm = np.arange(s.shape[0])
        np.random.shuffle(perm)
        s,a,r,s_next = s[perm],a[perm],r[perm],s_next[perm]
        s,s_next = self.data_enhancement(s,s_next,self.noise_level)
        a = (a & self.mask) // self.mask
        itera_num = int(math.ceil(s.shape[0] / batch_size))
        for i in range(itera_num):
            index = slice(i * batch_size, min((i + 1) * batch_size, s.shape[0]))
            with torch.no_grad():
                if self.is_target:
                    s_next_abs = self.phi_net_target(s_next[index])
                else:
                    s_next_abs = self.phi_net(s_next[index])
            s_abs = self.phi_net(s[index])
            S_loss = self.compute_state_loss(s_abs)
            predict_s_next = self.transition_net(s_abs, a[index])
            predict_r = self.reward_net(s_abs, a[index],s_next_abs)
            R_loss = F.mse_loss(predict_r,r[index])
            P_loss = F.mse_loss(predict_s_next,s_next_abs)
            loss =  P_loss + R_loss #+ self.loss_reg*S_loss
            for name,param in self.phi_net.named_parameters():
                if 'weight' in name:
                    loss += param.pow(2).sum()*self.loss_reg

            self.transition_net_optimizer.zero_grad();
            self.reward_net_optimizer.zero_grad();
            self.phi_net_optimizer.zero_grad();
            loss.backward();
            self.phi_net_optimizer.step();
            self.transition_net_optimizer.step()
            self.reward_net_optimizer.step()
        if self.is_target:
            for param,target_param in zip(self.phi_net.parameters(),self.phi_net_target.parameters()):
                target_param.data.copy_(self.tau * param + (1 - self.tau)*target_param)
        return {'Abs_p_loss':np.mean(P_loss.detach().cpu().numpy()),'Abs_r_loss':np.mean(R_loss.detach().cpu().numpy()),'Abs_s_loss':np.mean(S_loss.detach().cpu().numpy())}

    def update_lr(self,lr):
        for param_group in self.phi_net_optimizer.param_groups:
            param_group['lr'] = lr
        for param_group in self.transition_net_optimizer.param_groups:
            param_group['lr'] = lr
        for param_group in self.reward_net_optimizer.param_groups:
            param_group['lr'] = lr
    def save(self, path):
        torch.save(self.phi_net.state_dict(), os.path.join(path,f'phi_net.pth'))
        torch.save(self.transition_net.state_dict(), os.path.join(path, f'transition_net.pth'))
        torch.save(self.reward_net.state_dict(), os.path.join(path , f'reward_net.pth'))
        # torch.save(self.phi_net_decoder.state_dict(),path+f'phi_net_decoder{num}.pth')

    def load(self, path, device):
        self.phi_net.load_state_dict(torch.load(os.path.join(path,f'phi_net.pth'),map_location=device))
        self.transition_net.load_state_dict(torch.load(os.path.join(path, f'transition_net.pth'),map_location=device))
        self.reward_net.load_state_dict(torch.load(os.path.join(path , f'reward_net.pth'),map_location=device))
        # self.phi_net_decoder.load_state_dict(torch.load(path + f'phi_net_decoder{num}.pth'))
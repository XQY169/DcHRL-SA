import os

from utils import PPO_Actor, V_Critic,PPO_ReplayBuffer,PPO_Actor_lstm,V_Critic_lstm,param_init
from Abstraction_module_lstm import abstraction_module
from torch.distributions import Categorical
import numpy as np
import copy
import torch
import math

import time

class PPO_agent(object):
	def __init__(self, kwargs,config):
		# Init hyperparameters for PPO agent, just like "self.gamma = opt.gamma, self.lambd = opt.lambd, ..."
		self.scheduler = None
		print(kwargs,config)
		self.__dict__.update(kwargs)
		self.__dict__.update(config)
		self.train_iter = 0
		# Choose distribution for the actor
		if self.abs:
			self.abs_module = abstraction_module(self.raw_state_size, self.abs_state_size, self.abs_neu_size,
												 self.action_size,self.abs_lr * (1e-4), self.his_length,self.device,noise_level=self.noise_level,loss_reg=self.loss_reg)
			self.actor = PPO_Actor(self.abs_state_size, self.action_size, self.neu_size).to(self.device)
			self.critic = V_Critic(self.abs_state_size, self.neu_size).to(self.device)
		else:
			if self.his_length == 1:
				self.actor = PPO_Actor(self.raw_state_size, self.action_size, self.neu_size).to(self.device)
				self.critic = V_Critic(self.raw_state_size, self.neu_size).to(self.device)
			else:
				self.actor = PPO_Actor_lstm(self.raw_state_size, self.action_size, self.neu_size).to(self.device)
				self.critic = V_Critic_lstm(self.raw_state_size, self.action_size, self.neu_size).to(self.device)

		self.replay_buffer = PPO_ReplayBuffer(self.raw_state_size,self.action_size,self.his_length, self.max_steps, self.device)
		# self.actor.apply(param_init('xavier_init'))
		# self.critic.apply(param_init('xavier_init'))
		self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
		self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
		# Build Critic


	# def act(self, state,mask, deterministic,with_logprob = True):
	# 	with torch.no_grad():
	# 		mask = torch.tensor(mask, dtype=torch.bool).to(self.device)
	# 		state = torch.FloatTensor(state).unsqueeze(0).to(self.device);
	# 		if self.abs:
	# 			if self.is_target:
	# 				state = self.abs_module.phi_net_target(state).unsqueeze(0)
	# 			else:
	# 				state = self.abs_module.phi_net(state).squeeze(0)
	# 		if deterministic:
	# 			a = self.actor.get_act(state,mask, deterministic, with_logprob = False);
	# 			return a.cpu().numpy().item()
	# 		else:
	# 			a, logprob_a = self.actor.get_act(state,mask, deterministic, with_logprob);
	# 			return a.cpu().numpy().item(),logprob_a.detach().cpu().numpy().item()

	def data_enhancement(self,s,s_,noise_level = 0.01):
		noise = torch.randn_like(s) * noise_level
		return s + noise,s_ + noise

	def train(self):
		# self.entropy_coef*=self.entropy_coef_decay

		'''Prepare PyTorch data from Numpy data'''
		s,a,a_mask,logprob_a,r,s_next,done,dw = self.replay_buffer.get_data()
		# s,s_next = self.data_enhancement(s,s_next,self.noise_level)
		# self.actor.train()
		# self.critic.train()
		# s,s_next = process_his_state(s,s_next,dw,his_length=32,device = self.device)
		# print(s.shape[0])
		loss = {}
		if self.abs:
			# self.abs_module.replay_buffer.add(s,a,r,s_next,done)
			if self.train_abs >= 1:
				for _ in range(self.train_abs):
					# self.abs_module.train(self.abs_train_size)
					loss = self.abs_module.train_with_data(s,a,r,s_next,batch_size=self.abs_train_size)
			else:
				self.train_iter += 1
				step_per_train = int(1/self.train_abs)
				if self.train_iter % step_per_train == 0:
					loss = self.abs_module.train_with_data(s, a, r, s_next, batch_size=self.abs_train_size)
			with torch.no_grad():
				s = self.abs_module.phi_net(s)
				s_next = self.abs_module.phi_net(s_next)
		''' Use TD+GAE+LongTrajectory to compute Advantage and TD target'''
		with torch.no_grad():
			vs = self.critic(s)
			vs_ = self.critic(s_next)

			'''dw for TD_target and Adv'''
			deltas = r + self.gamma * vs_ * (~dw) - vs
			deltas = deltas.cpu().flatten().numpy()
			adv = [0]

			'''done for GAE'''
			for dlt, mask in zip(deltas[::-1], dw.cpu().flatten().numpy()[::-1]):
				advantage = dlt + self.gamma * self.lambd * adv[-1] * (~mask)
				adv.append(advantage)
			adv.reverse()
			adv = copy.deepcopy(adv[0:-1])
			adv = torch.tensor(adv).unsqueeze(1).float().to(self.device)
			td_target = adv + vs
			adv = (adv - adv.mean()) / ((adv.std()+1e-4))  #sometimes helps


		"""Slice long trajectopy into short trajectory and perform mini-batch PPO update"""

		optim_iter_num = int(math.ceil(s.shape[0] / self.optim_batch_size))
		for _ in range(self.K_epochs):
			# Shuffle the trajectory, Good for training
			perm = np.arange(s.shape[0])
			np.random.shuffle(perm)  # shuffle函数返回none，不会有返回值
			perm = torch.LongTensor(perm).to(self.device)
			s, a,a_mask, td_target, adv, logprob_a = \
				s[perm].clone(), a[perm].clone(),a_mask[perm].clone(), td_target[perm].clone(), adv[perm].clone(), logprob_a[perm].clone()

			'''mini-batch PPO update'''
			for i in range(optim_iter_num):
				index = slice(i * self.optim_batch_size, min((i + 1) * self.optim_batch_size, s.shape[0]))

				'''actor update'''
				# valid_rows = a_mask[index].all(dim = 1)
				# keep_rows = ~valid_rows
				# a_mask_filter = a_mask[index][keep_rows]
				# s_filter = s[index][keep_rows]

				# prob = self.actor.pi(s[index][keep_rows],a_mask[index][keep_rows],softmax=1)
				# prob_a = prob.gather(1, a[index][keep_rows])
				# ratio = torch.exp(torch.log(prob_a) - logprob_a[index][keep_rows])  # a/b == exp(log(a)-log(b))
				# surr1 = ratio * adv[index][keep_rows]
				# surr2 = torch.clamp(ratio, 1 - self.clip_rate, 1 + self.clip_rate) * adv[index][keep_rows]
				prob = self.actor.pi(s[index],a_mask[index],softmax=1)
				prob_a = prob.gather(1, a[index])
				ratio = torch.exp(torch.log(prob_a) - logprob_a[index])  # a/b == exp(log(a)-log(b))
				surr1 = ratio * adv[index]
				surr2 = torch.clamp(ratio, 1 - self.clip_rate, 1 + self.clip_rate) * adv[index]
				a_loss = -torch.min(surr1, surr2) # 熵作为正则化项，用来探索
				# print(torch.isnan(a_loss).sum()) - self.entropy_coef * entropy
				self.actor_optimizer.zero_grad()
				a_loss.mean().backward()
				torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 40)
				self.actor_optimizer.step()

				'''critic update'''
				c_loss = (self.critic(s[index]) - td_target[index]).pow(2).mean()
				for name, param in self.critic.named_parameters():
					if 'weight' in name:
						c_loss += param.pow(2).sum() * self.l2_reg

				self.critic_optimizer.zero_grad()
				c_loss.backward()
				self.critic_optimizer.step()

		loss['Actor_loss'] = np.mean(a_loss.detach().cpu().numpy())
		loss['Critic_loss'] = np.mean(c_loss.detach().cpu().numpy())
		loss['Target_v'] = np.mean(td_target.detach().cpu().numpy())

		return loss



	def save(self, path):
		torch.save(self.actor.state_dict(), os.path.join(path , f'ppo_actor.pth'))
		torch.save(self.critic.state_dict(), os.path.join(path , f'ppo_critic.pth'))
		if self.abs:
			self.abs_module.save(path)

	def load(self, path, device):
		self.actor.load_state_dict(torch.load(os.path.join(path , f'ppo_actor.pth'),map_location=device))
		self.critic.load_state_dict(torch.load(os.path.join(path , f'ppo_critic.pth'),map_location=device))
		if self.abs:
			self.abs_module.load(path,device)




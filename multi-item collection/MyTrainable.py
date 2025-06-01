import os
from typing import Optional

from ray import tune
import numpy as np
import ray
import time
import copy
from PPO import PPO_agent
from Envs import MyEnv
# from Envs_with_no_hierarchical import MyEnv
class MyTrainable(tune.Trainable):

    def setup(self, config):
        self.train_param = config['kwargs_train']
        self.train_iterations = 0
        self.model = PPO_agent( config['kwargs_agent'],config['kwargs_tune']['agent_tune'],)
        self.envs = [MyEnv.remote(config['kwargs_env'],config['kwargs_tune']['env_tune']) for _ in range(self.train_param.get('num_envs', 1))]


    def step(self):
        self.train_iterations += 1
        train_steps = 0
        rewards = []
        scores = []
        kwargs_remote = {
            'actor':copy.deepcopy(self.model.actor).cpu(),
            'phi_net':copy.deepcopy(self.model.abs_module.phi_net).cpu() if self.model.abs else None,
            'his_length':self.model.his_length,
            'abs':self.model.abs
        }
        while train_steps < self.train_param['train_freq']:
            episode_datas = ray.get([
                env.get_data.remote(kwargs_remote,self.train_param['steps'])
                for env in self.envs
            ])
            mean_steps = np.mean([episode_data['infos'][0] for episode_data in episode_datas])
            mean_eliminate_chars = np.mean([4*episode_data['infos'][1] for episode_data in episode_datas])
            mean_collect_chars = np.mean([episode_data['infos'][2] for episode_data in episode_datas])
            states, actions,actions_mask, logprob_as, next_states,scores_batch, rewards_batch, dones, dws = self.process_episode_datas(
                episode_datas)
            reward = np.sum(rewards_batch) / len(episode_datas)
            score = np.sum(scores_batch) / len(episode_datas)
            rewards.append(reward)
            scores.append(score)
            self.model.replay_buffer.add(states, actions,actions_mask, logprob_as, rewards_batch, next_states, dones, dws)
            train_steps += len(rewards_batch)
        # self.model.transfer_to_device(torch.device('cuda'))
        # 注意：此处调用的 self.model.train() 方法应实现实际的训练更新逻辑

        for i in range(self.train_param['train_epoch']):
            loss = self.model.train()
        loss['reward'] = np.mean(rewards)
        loss['score'] = np.mean(scores)
        loss['mean_steps'] = mean_steps
        loss['mean_eliminate_chars'] = mean_eliminate_chars
        loss['mean_collect_chars'] = mean_collect_chars

        return loss

    def save_checkpoint(self, checkpoint_dir: Optional[str] = None):
        if checkpoint_dir:
            self.model.save(checkpoint_dir)
            return checkpoint_dir
        else:
            pass

    def load_checkpoint(self, checkpoint_path: Optional[str] = None):
        if checkpoint_path:
            self.model.load(checkpoint_path,self.train_param['device'])
        else:
            pass

    def process_episode_datas(self, episode_datas):
        states = np.concatenate([episode_data['states'] for episode_data in episode_datas], axis=0)
        next_states = np.concatenate([episode_data['next_states'] for episode_data in episode_datas], axis=0)
        actions = np.concatenate([episode_data['actions'] for episode_data in episode_datas], axis=0)
        actions_mask = np.concatenate([episode_data['actions_mask'] for episode_data in episode_datas], axis=0)
        scores = np.concatenate([episode_data['scores'] for episode_data in episode_datas], axis=0)
        rewards = np.concatenate([episode_data['rewards'] for episode_data in episode_datas], axis=0)
        logprob_as = np.concatenate([episode_data['logprob_as'] for episode_data in episode_datas], axis=0)
        dones = np.concatenate([episode_data['dones'] for episode_data in episode_datas], axis=0)
        dws = np.concatenate([episode_data['dws'] for episode_data in episode_datas], axis=0)
        return states, actions,actions_mask, logprob_as, next_states,scores, rewards, dones, dws

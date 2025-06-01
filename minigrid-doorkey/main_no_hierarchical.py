import logging
from datetime import datetime
import torch
import ray
from ray import tune
from ray.tune.tuner import Tuner
from ray.air import RunConfig
from ray.tune import with_resources, CheckpointConfig
from utils import compress_file_name
from MyTrainable import MyTrainable
import os
dev = torch.device("cpu")
timestamp = datetime.now().strftime("%Y%m%d-%H%M")
experiment_path = os.path.join(os.getcwd(), f"raytune_result/{timestamp}")
experiment_names = "custom_trial"
os.makedirs(experiment_path, exist_ok=True)
# Remote Newbase(10)
obs_size = 5
base_kwargs_agent = {
    'action_size': 5,
    'device': dev,
    'lr': 0.0001,
    'gamma': 0.997,
    'lambd': 0.95,
    'max_steps': 3000,
    'K_epochs': 10,
    'clip_rate': 0.2,
    'l2_reg': 0.001,
    'entropy_coef': 0.0,
    'neu_size': 128,
    'optim_batch_size': 256
}
base_kwargs_env = {'action_size': base_kwargs_agent['action_size'],'obs_size':obs_size}
base_kwargs_train = {
    'steps': 300,
    'train_epoch': 1,
    'train_freq': 2048,
    'num_envs': 4,
    'device':dev,
}
# {
#     'agent_tune': {
#         'raw_state_size': 25 + 21 + 2,
#         'abs': False,
#         'his_length': 4
#     },
#     'env_tune': {
#         'pomdp': True,
#     }
# },
# 自定义参数组合
# kwargs_tunes = [
#
#     {
#         'agent_tune': {
#             'raw_state_size': 144 + 21 + 2,
#             'abs_state_size':60,
#             'abs_neu_size':256,
#             'abs_lr':1,
#             'abs': False,
#             'his_length': 1
#         },
#         'env_tune': {
#             'pomdp': False,
#         }
#     },
#
# ]
# configs = [{
#     'kwargs_tune': kwargs_tune,
#     'kwargs_env': base_kwargs_env,
#     'kwargs_agent': base_kwargs_agent,
#     'kwargs_train': base_kwargs_train,
# } for kwargs_tune in kwargs_tunes]
kwargs_tune = {
        'agent_tune': {
            'raw_state_size':  25+1+2+9,
            # 'abs_state_size':15,
            # 'abs_neu_size':256,
            # 'abs_train_size':384,
            # 'abs_lr':1.0,
            # # 'loss_reg':0.5,
            # 'train_abs':30,
            'abs': False,
            'noise_level':0.1,
            'his_length': 15,
        },
        'env_tune': {
            'pomdp': True,
        }
}

configs = {
    'kwargs_tune': kwargs_tune,
    'kwargs_env': base_kwargs_env,
    'kwargs_agent': base_kwargs_agent,
    'kwargs_train': base_kwargs_train,
}
#####################################################################
ray.init(logging_level=logging.ERROR,)
tuner = Tuner(
    trainable=with_resources(
        MyTrainable,
        resources={"CPU": 4}#, "GPU": 0.5
    ),
    # param_space=tune.grid_search(configs),  # 使用grid_search明确指定网格搜索
    param_space=configs,
    tune_config=tune.TuneConfig(
        num_samples=1,  # 每个预定义配置运行一次
        metric="reward",
        mode = "max",
        # scheduler=tune.schedulers.ASHAScheduler(
        #     time_attr="training_iteration",
        #     metric="reward",
        #     mode="max",
        # ),
        trial_name_creator=compress_file_name,
        trial_dirname_creator=compress_file_name,

        # search_alg=tune.search.BasicVariantGenerator()
    ),
    run_config=RunConfig(
        name = experiment_names,
        storage_path=experiment_path,
        checkpoint_config=CheckpointConfig(
            checkpoint_frequency=100,
            num_to_keep=3,

        ),
        verbose=0,
    )
)
try:
    results = tuner.fit()
    # 分析结果
    best_result = results.get_best_result(metric="reward", mode="max")
    print(f"最佳配置: {best_result.config}")
    print(f"最佳奖励: {best_result.metrics['reward']}")
    for i, result in enumerate(results):
        print(f"试验 {i + 1}:")
        print(f"配置: {result.config}")
        print(f"奖励: {result.metrics.get('reward', 'N/A')}")
        print("-" * 50)
finally:
    ray.shutdown()
## multi-item collection的网格环境

* 本代码基于ray tune调参，每个trial开启4个env，可同时运行10个trial，寻找最佳参数。
* main函数中可以通过参数设置是否选择pomdp模式(pomdp=True)、abstraction模块(abs=True)、是否使用lstm模块(his_length=1)，但需要手动更换envs文件来运行无分层方法。
* Envs是实现的远程环境类，内部包括环境的加载、step、局部观测的产生、历史序列的保存、以及规则动作序列的产生。因此，不分层与分层使用的不是一个envs
* Envs_with_no_hierarchical.py 是不分层的envs，在MyTrainable.py中进行更换，除此之外，不分层的策略还需要在main中设置好对应地参数，比如action_size
* Abstraction_module_lstm.py是状态抽象模块，不同于在actor和critic中直接嵌入一个对应lstm模块，状态抽象模块与强化学习独立训练，在实验中
观察到当状态抽象模块误差小到一定程度后，强化学习模块才会开始学习。
* 本实验只使用了一张地图，因此pickle_datas中只放了一张地图。
* MyTrainable.py定义了一个Trainable类，定义了每个trial的行为。
# lh_robot

轮足机器人的强化学习训练与真机部署源码。

| 目录 | 内容 | 入口 |
| --- | --- | --- |
| [training](training/) | 基于 Isaac Lab 和 RSL-RL 的训练环境、奖励、地形与策略网络 | [train.py](training/train.py) |
| [deployment](deployment/) | 基于 ROS 2 Humble 的板端控制，包含策略推理、IMU、电机与手柄的接入 | [robot_start.sh](deployment/robot_start.sh) |

训练用机器人 USD 资产和真机推理用的 ONNX 策略权重需要另行准备。资产路径见[训练配置](training/lh_robot/robot_cfg.py)，板端目录及策略文件名见[启动脚本](deployment/robot_start.sh)。

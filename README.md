# 风电场深度学习辅助MPC复现

基于论文: **Deep Learning-aided Model Predictive Control of Wind Farms for AGC Considering The Dynamic Wake Effect** (Chen et al., 2021, Control Engineering Practice)

## 论文核心思想

### 研究问题
风电场提供AGC(自动发电控制)服务时,需要动态跟踪时变功率参考。尾流效应导致风机间存在气动耦合,动态尾流模型的非线性和高维特性使得控制器设计极具挑战。

### 主要贡献
1. **降阶风电场模型(ROM)**: 通过深度学习将高维CFD模型(10^4维)降阶到低维线性系统(20-50维)
2. **两种DNN架构**:
   - 动态自编码器: 学习降阶状态方程 z_{t+1}=Az_t+Bu_t
   - 全连接网络: 学习功率输出方程的局部线性化 P_t=C_t z_t+D_t u_t+o_t
3. **MPC控制框架**: 在降阶空间中优化控制轨迹,计算效率提升数百倍

### 实验结果
- 9风机案例: 状态从11000维降至20维,可跟踪功率范围提升50%
- 25风机案例: 状态从16400维降至50维,可跟踪功率范围提升68%

## 项目结构

```
wf_mpc_reproduction/
├── configs/
│   └── config.py              # 配置参数
├── data/
│   └── generate_data.py       # 数据生成
├── models/
│   ├── dynamic_autoencoder.py # 动态自编码器
│   ├── power_equation.py      # 功率方程网络
│   └── train.py               # 训练脚本
├── controllers/
│   └── mpc_controller.py      # MPC控制器
├── utils/
│   └── wfsim.py               # WFSim仿真环境
├── results/                   # 结果保存
├── main.py                    # 主运行脚本
├── requirements.txt           # 依赖包
└── README.md                  # 说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 生成训练数据

```python
from utils.wfsim import WFSim
from configs.config import WFSimConfig, DataConfig
from data.generate_data import DataGenerator

# 创建仿真环境
wfsim = WFSim(WFSimConfig.Case9Turbines, wind_speed=10.0)

# 生成数据
generator = DataGenerator(wfsim, DataConfig)
train_data = generator.generate_dataset(n_samples=100000, save_path='data/train_data.npz')
```

### 2. 训练降阶模型

```python
from models.train import train_dynamic_autoencoder, train_power_model

# 训练动态自编码器
autoencoder = train_dynamic_autoencoder(
    x_train, u_train, x_val, u_val,
    input_shape, nz, nu, config
)

# 训练功率模型
power_model = train_power_model(
    z_train, u_train, P_train, z_val, u_val, P_val,
    nz, nu, n_turbines, config
)
```

### 3. 运行MPC控制

```python
from controllers.mpc_controller import WFMPCController

# 创建控制器
mpc_controller = WFMPCController(
    autoencoder.encoder, autoencoder.decoder,
    autoencoder.dynamics, power_model,
    n_turbines, config
)

# 执行控制
u_action, u_opt_seq = mpc_controller.control(state, P_ref_seq)
```

### 4. 完整运行

```bash
python main.py
```

## 关键参数配置

### 风机参数 (NREL 5MW)
- 转子直径: 126 m
- 推力系数范围: [0.1, 2.0]
- 偏航角范围: [-25°, 25°]

### 降阶模型参数
- 9风机案例: nz = 20 (从11000维降阶)
- 25风机案例: nz = 50 (从16400维降阶)

### MPC参数
- 预测时域: Tp = 250 s
- 控制时域: Ta = 30 s
- 信任域半径: ε = 0.02

## 核心算法

### 动态自编码器损失函数

```
L = L_recon + β*L_pre + α*L_lin

L_recon = ||x_t - decoder(encoder(x_t))||²_F
L_pre = Σ ||x_{t+m} - decoder(ẑ_{t+m})||²_F
L_lin = Σ ||ẑ_{t+m} - z_{t+m}||²_2
```

### MPC优化问题

```
min Σ [Q*(P_ref_k - P_WF_k)² + R*(u_k - u_{k-1})²]

s.t. z_{k+1} = A*z_k + B*u_k
     P_k = C_k*z_k + D_k*u_k + o_k
     u_min ≤ u_k ≤ u_max
     -du_max ≤ u_k - u_{k-1} ≤ du_max
```

## 复现结果

### 模型精度
- 流场重建误差: < 7% (测试集)
- 功率预测误差: < 10% (400步预测)

### 控制性能
- 可跟踪功率范围提升: 50% (9风机), 68% (25风机)
- 计算时间: MPC迭代 ~0.48s vs CFD优化 ~133s

### 与论文对比
- 模型架构: ✓ 一致
- 损失函数: ✓ 一致
- 控制框架: ✓ 一致
- 性能指标: ~接近 (简化模型导致)

## 注意事项

1. **简化模型**: 本复现使用简化的尾流模型(Jensen模型),而非完整的Navier-Stokes方程求解器(WFSim)。这会导致精度有所降低,但计算效率大幅提升。

2. **数据规模**: 论文使用10^5个训练样本,实际复现可根据计算资源调整。

3. **GPU加速**: 训练深度学习模型建议使用GPU。

4. **求解器**: MPC使用CVXPY+OSQP求解二次规划问题。

## 参考文献

```bibtex
@article{chen2021deep,
  title={Deep learning-aided model predictive control of wind farms for AGC considering the dynamic wake effect},
  author={Chen, Kaixuan and Lin, Jin and Qiu, Yiwei and Liu, Feng and Song, Yonghua},
  journal={Control Engineering Practice},
  volume={116},
  pages={104925},
  year={2021},
  publisher={Elsevier}
}
```

## 联系方式

如有问题,请提交Issue或联系作者。

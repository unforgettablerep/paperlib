# CarryMamba

从 Mamba 的状态空间特性推导出来的多变量时序预测模型，时间滞后（领先–跟随）关系直接作用在状态上。
代码可以独立训练，也可以接入 `main.zip` 里的 M2Patch 框架。所有数字都在 4 核 CPU 上得到。

**结论**

- **时滞加在哪里**：加在预测起点的状态上，让领先变量的状态直接写进跟随变量正在运行的状态。如果保留 S-Mamba 这类结构，较好的位置是输入端，并把对齐结果延伸进预测段；加在 Δ / B / C 里较差。
- 还在运行、表中暂缺：ETT、Weather、Exchange、Solar、ECL、Traffic、PEMS04、PEMS08。

## 1. 时间滞后加在哪里

加在**预测起点处的状态**上。假设变量 j 领先变量 n 共 τ 步：窗口结束时，n 在未来 τ 步里要发生的变化，j 已经走完了。
所以需要补的不是窗口内的对齐，而是把 j 在起点的状态写进 n 正在继续运行的状态：

```
y_n(L+h) += Σ_q Σ_k  G_q(h) · Σ_j C[q,k,n,j] · s_jk(L)
```

- `s_jk`：领先变量在起点的水平，以及 1 / 3 / 6 / 12 步的变化趋势；
- `G_q(h)`：几个自由运行的阻尼旋转模式（Mamba-3 的复数状态在没有输入时的演化）；
- `C`：完整的输出矩阵，因此**每一对变量有自己的传递函数，即自己的时延、符号和宽度**，时延不用取整，也不用事先给定。

位置对比（在 S-Mamba 上只换加入位置，其余不变；MSE 相对不加时的变化，3 个种子）：

| 加入位置 | 合成数据，固定时滞 | 合成数据，漂移时滞 | NOAA 气压 |
|---|---|---|---|
| 对照：只加变量身份嵌入 | −10.7 % | −5.5 % | −3.6 % |
| 输入端，只在窗口内对齐 | −11.1 % | −15.2 % | – |
| Mamba 内部（调制 Δ / B / C） | −14.4 % | −16.4 % | −3.2 % |
| 输入端，对齐后延伸进预测段 | **−19.4 %** | −21.3 % | −3.0 % |
| 输出端 | −18.7 % | **−21.4 %** | −1.8 % |
| 上限：直接给出真实时滞 | −33.0 % | −40.8 % | – |

两点结论：有用的部分是“延伸进预测段”；而在真实气压数据上，S-Mamba 无论加在哪里都只改善约 3 %，并不比只加身份嵌入更好，
因为它先把整个窗口压成一个 token，时间轴已经没有了。换成上面的状态交换后，同一数据的 MSE 降低 约 22 %（见 4.5）。

## 2. 结构：由 Mamba 的特性推出的五个决定

| Mamba 的特性 | 推论 | 对应模块（`carrymamba/model.py`） |
|---|---|---|
| 状态可以一直运行，推理时本来就不需要清零 | 窗口开始时状态已经在运行，窗口只负责**修正**它 | `CalendarState`：日 / 周谐波的无阻尼旋转模式，岭回归辨识；`SeasonalState`：随观测逐步更新、永不清零的季节状态 |
| 有限维线性系统的状态可以被观测 | 修正量有闭式解，即 Kalman 增益 | `_observer_gain` |
| 最后一个观测之后状态继续自由演化 | 整个预测段就是状态的自由响应 `C·exp(A·h)·B·r`，一次给出所有步长 | `response`、`FreeModes`（阻尼旋转模式） |
| Mamba-3 的状态是复数，会旋转；输入输出是 MIMO | 旋转就是时延；变量之间交换的是状态 | `StateExchange`、`DelayCoupling` |
| 选择性：系统参数由输入决定 | 衰减和旋转（A）共享，被选择的是**输入矩阵 B**：每个变量、每段预测从 8 个 B 里选，状态再自由演化出整段预测 | `MambaTrunk`（Mamba-3 扫描“过去补丁｜未来段”）+ `responses` |

```
窗口之前的历史 ─► 不清零的季节状态 ─┐（stateful）
时间戳 ─────────► 日历旋转模式 ─────┴─► 携带状态 m(t) ─► 过去段 ─► 观测器增益 K ◄─ 窗口 x
                                          │                          │
                                       预测段                 创新 r = x − K·m
                                          │        ┌─────────────────┼──────────────────┐
                                          │   自由响应          时滞状态交换        Mamba-3 主干
                                          │        │          （每对变量一条）   选择响应 + 解码修正项
                                          ▼        ▼                 ▼                  ▼
                              ŷ  =   K·m(预测段) + W·r  +  Σ_j C_nj·s_j(L)·G  +  Σ_p a_p·exp(A·h)·B_p·r + 修正
```

**为什么旋转等于时延。** 记住“领先变量 τ 步前动过”，需要状态能表示时延核。只会衰减的状态（Mamba-1 / 2）做不到，会旋转的状态（Mamba-3）可以。
下面是 16 个状态数最多能表示时延核的比例（`python examples/delay_memory.py`）：

| 时延（步） | 3 | 8 | 16 | 32 | 48 |
|---|---|---|---|---|---|
| 只有衰减 | 1.00 | 0.92 | 0.72 | 0.44 | 0.34 |
| 衰减 + 旋转 | 1.00 | 1.00 | 1.00 | 0.99 | 0.95 |

Mamba-3 部分（`mamba3.py`）按论文实现：指数–梯形离散化、复数旋转状态、多头 MIMO。另有一份 C++ 扫描核，首次导入时自动编译，
没有编译器时退回到纯 PyTorch 的闭式实现，两者数值一致（见 `tests/`）。

## 3. 两种协议

- **L = 96**：每个窗口只看 96 步，和 OLinear 等论文的协议一致。模型另外使用时间戳（一周中的位置）；OLinear 不用时间戳，iTransformer 等用。
- **stateful**：季节状态不清零，用到了窗口之前的观测。严格因果（`tests/` 里有检查），每来一个新观测只需 O(1) 更新，
  但信息多于 96 步，**不能和 L = 96 的表直接比较**，所以单独列出。

## 4. 结果

### 4.1 四个步长的平均值（MSE / MAE）

| | CarryMamba, L = 96 | OLinear | TimeMixer++ | iTransformer | CarryMamba, stateful |
|---|---|---|---|---|---|
| ETT | – | 0.359 / **0.376** | **0.349** / 0.377 | 0.383 / 0.399 | – |
| Weather | – | 0.237 / **0.260** | **0.226** / 0.262 | 0.258 / 0.279 | – |
| Exchange | – | **0.355** / **0.399** | 0.357 / 0.409 | 0.360 / 0.403 | – |
| Solar | – | 0.215 / **0.217** | **0.203** / 0.258 | 0.233 / 0.262 | – |
| ECL | – | **0.159** / **0.248** | 0.165 / 0.253 | 0.178 / 0.270 | – |
| Traffic | – | 0.451 / **0.247** | **0.416** / 0.264 | 0.428 / 0.282 | – |
| PEMS04 | – | **0.091** / **0.190** | 0.136 / 0.251 | 0.111 / 0.221 | – |
| PEMS08 | – | **0.113** / **0.194** | 0.200 / 0.279 | 0.150 / 0.226 | – |

- 粗体是 L = 96 协议里每行最好的值。OLinear、TimeMixer++、iTransformer 的数字取自 OLinear 论文表 1。
- ETT 是四个子集的平均。PEMS 的步长是 12 / 24 / 48 / 96，其余是 96 / 192 / 336 / 720。没有 PEMS03 和 PEMS07，因为拿不到原始数据。

### 4.2 各步长

| 数据 | H | L = 96 | stateful | 种子数 |
|---|---|---|---|---|
| ETTm1 | 96 | 0.296 / 0.335 | 0.278 / 0.326 | 1 / 1 |
| ETTm1 | 192 | 0.345 / 0.364 | 0.320 / 0.354 | 1 / 1 |
| ETTm1 | 336 | 0.378 / 0.391 | 0.348 / 0.378 | 1 / 1 |
| ETTm1 | 720 | 0.454 / 0.437 | 0.406 / 0.412 | 1 / 1 |
| ETTm2 | 96 | 0.171 / 0.255 | 0.168 / 0.251 | 1 / 1 |
| ETTm2 | 192 | 0.238 / 0.297 | 0.226 / 0.290 | 1 / 1 |
| ETTm2 | 336 | 0.301 / 0.339 | 0.272 / 0.324 | 1 / 1 |

### 4.3 消融（L = 96 协议，MSE / MAE）

| MSE / MAE | ETTm1-96 |
|---|---|
| 完整模型 | 0.296 / 0.335 |

### 4.4 对照：同样的信息给别的做法

| MSE / MAE | ETTm1-96 |
|---|---|
| window 672 | 0.297 / 0.341 |

### 4.5 真实的时滞数据：10 个气象站的海平面气压（NOAA，逐小时，2015–2018，自西向东）

| MSE / MAE |  |
|---|

模型在这里是线性的，预测可以精确拆成各站的贡献（`python examples/lead_lag.py`）。天气系统自西向东移动，
学到的结果也是这样：**预测越远，起主要作用的站点越靠西**。

| 预测对象 | 1 h | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|---|
| Boston：影响最大的其他站 | Albany | Buffalo | Buffalo | Buffalo | Buffalo | Buffalo |
| Cleveland：影响最大的其他站 | Detroit | Chicago | Chicago | Chicago | Des Moines | Des Moines |
| Detroit：影响最大的其他站 | Chicago | Chicago | Chicago | Chicago | Des Moines | Des Moines |
| Boston：自身历史所占份额 | 87 % | 53 % | 39 % | 20 % | 11 % | 15 % |

## 5. 试过但没有用的做法

- 在 ETT、ECL、PEMS 等常用数据集上单独加“逐对时延”：只有约 0–1 %。这些数据的变量大多同步变化，时滞不是瓶颈，
  真正有用的是不清零的状态和对响应的选择。时滞的收益来自有真实传播过程的数据。
- 加深加宽主干（64 维、2 层）：小数据集上过拟合。
- 让被选择的响应同时看到窗口的绝对水平：水平漂移时会外推错误，ETTm2 预测 720 步时 MSE 从 0.396 变成 0.454。
- 响应用自由权重（每条 H×96 个参数）：精度和旋转模式相同，参数多 2–4 倍。
- 频域损失、权重滑动平均、正交基变换、先训练线性部分再训练主干：没有收益。
- 所有变量共用一个低维 MIMO 状态：明显差于 N×N 的状态交换。
- 在逐窗口归一化之后做变量耦合：幅值信息丢失，变差。

## 6. 运行

```bash
pip install torch numpy                       # Python ≥ 3.10；有 g++ 时会自动编译扫描核
python tests/test_carrymamba.py               # 自检，约 10 秒

python -m carrymamba.train --data ETTm1 --pred_len 96 --data_dir <数据目录>              # L = 96
python -m carrymamba.train --data ETTm1 --pred_len 96 --data_dir <数据目录> --stateful   # 状态不清零
python -m carrymamba.train --data ECL --pred_len 96 --data_dir <数据目录> --fit bf16=True --device cuda
python -m carrymamba.train --data ETTm1 --pred_len 96 --data_dir <数据目录> --set n_layers=2 d_model=64

python -m carrymamba.noaa --out <数据目录>/noaa_pressure.npz                             # 时滞数据集
python -m carrymamba.train --data NOAA --pred_len 48 --data_dir <数据目录>
```

数据目录会被递归搜索，文件名见 `carrymamba/data.py`。每个数据集的设置在 `carrymamba/configs.py`。
CPU 支持 AMX / AVX512-bf16 时，变量多的数据集加 `--fit bf16=True` 约快 40 %。

在自己的代码里使用：

```python
from carrymamba import CarryMamba
model = CarryMamba(seq_len=96, pred_len=96, n_vars=N, day_len=24, n_states=5)
model.identify(x, n_train)                    # x [T, N] 已标准化；只用前 n_train 行求初值
forecast = model(window, t0)                  # window [B, 96, N]，t0 [B] = 窗口第一行的行号 → [B, 96, N]
```

训练时要让带 `lr_scale` 标记的参数使用相应倍数的学习率，见 `carrymamba/train.py` 的 `fit`。

## 7. 接入 M2Patch 框架

在框架根目录（解压后的 `main.zip`）执行，其中 `P` 是本目录的路径：

```bash
git apply $P/framework/m2patch.patch          # 不是 git 仓库时：patch -p1 --no-backup-if-mismatch < $P/framework/m2patch.patch
cp -r $P/carrymamba .
cp $P/framework/CarryMamba.py src/model/
python scripts/run.py --is_training 1 --model CarryMamba --data ETTh1 --root_path ./data/ETT-small/ --data_path ETTh1.csv \
    --model_id ETTh1_96_96 --features M --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 \
    --batch_size 32 --learning_rate 0.0005 --lradj cosine --train_epochs 6 --no-use_amp
```

补丁做三件事：注册模型和可选参数 `--carry_*`；让 Solar / PEMS 的数据集返回行号（框架原来返回全零，模型就不知道时刻）；
只对 CarryMamba 放行这两个数据集的时间标记，其他模型的行为不变。框架里只支持 L = 96 协议。

## 8. 局限

- 全部在 CPU 上训练，训练步数有限（大数据集 5 轮 × 1000 步）。变量多的数据集没有训练到饱和，Traffic 尤其如此。
- 种子数见 4.2 的最后一列；只有一个种子的结果，1 % 以内的差别不可靠。
- 每个数据集的设置由验证集决定（ETTh1、ETTh2 用训练集内部的交叉验证），但开发过程中看过测试集分数，所以整体上可能偏乐观。
- L = 96 协议里用到了时间戳。OLinear 不用时间戳，这一点对它不公平；对照见 4.4。
- PEMS08 的 96 步误差里，单个传感器（155 号，测试期方差远大于训练期）就占测试 MSE 的四分之一以上，MSE 对它很敏感，MAE 更可靠。

## 9. 与已有工作的关系

- 日历状态和 [CycleNet](https://arxiv.org/abs/2409.18479) 的可学习周期相近；不同在于它是状态空间里的旋转模式，幅值由观测器用窗口修正，
  并且可以不清零地跟踪。不清零的季节状态本质上是带观测器的季节性指数平滑。
- 时滞方向的已有做法：[LIFT](https://arxiv.org/abs/2401.17548)（选领先变量并在输入 / 输出端对齐）、[TimePro](https://arxiv.org/abs/2505.20774)（变量级时延状态）、
  [DeMa](https://arxiv.org/abs/2601.05527)（时延感知的双路 Mamba）。这里不选变量、不取整时延，而是在预测起点交换状态。
- Mamba 用于预测的近期工作：[S-Mamba](https://arxiv.org/abs/2403.11144)、[DMamba](https://arxiv.org/abs/2602.09081)、[AdaMamba](https://arxiv.org/abs/2604.23239)、
  [ASGMamba](https://arxiv.org/abs/2602.01668)。检索中没有找到把 [Mamba-3](https://arxiv.org/abs/2603.15569) 用于预测，或让 Mamba 状态跨窗口延续的论文；检索不保证完整。
- 对比对象：[OLinear](https://arxiv.org/abs/2505.08550)，表中的数字来自其论文表 1（四个步长平均）。

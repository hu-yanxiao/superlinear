# C++ 原生训练：分组物理输入

> Historical paths, branch labels, and evidence identifiers in this document are anonymized aliases, not current installation locations. Use the installation entry points in the repository README.

维护分支 `main` 的开发版 `mlp-sus2` 现在支持
分组 YAML 和物理语义 CLI。它是现有 `init-sh` / `train` 的输入适配层，
复用现有模型方程、参数布局和训练实现，不新增求值算法。
支持配位自适应、Effect 配位环境调制和无配位修正的静态径向模型；模型方程不变。

```bash
mlp-sus2 train run.yaml --check-config
mpirun -n 40 mlp-sus2 train run.yaml
mlp-sus2 init-sh model.yaml
mlp-sus2 train --config continue.yaml
```

`--check-config` 只检查输入、数值范围和参数翻译，不读取训练数据或模型，
不校验文件内容，不创建目录，也不开始训练。实际运行仍会检查模型、数据和输出。
日志会列出翻译后的原生选项；主 MPI rank 输出一次。

## 从物理过程组织参数

`coordination` 表示原子周围的局域配位环境描述，不是一个整数配位数。
它可以包含不同角动量和多体相关信息。避免让客户把 `two-layer-gate`
理解为通用神经网络的“两层门控”：

```text
邻居距离/角度 → coordination 配位环境 → response 径向系数响应
                                      → interaction 多体相互作用 → readout 原子能
```

三个通道数分别是 `K=radial_channels`（原始径向通道）、
`R=coordination.channels`（配位投影通道，旧文档也写作 G）和
`O=interaction.channels`（相互作用通道）。启用配位层时要求 `1 <= R,O <= K`；
关闭后不再有 R，仍要求 `1 <= O <= K`。R 不是径向基函数数 N。
CLI 也支持简写 `--L / --K / --R / --O`，含义与长名称相同。

| 分组字段 | 原生选项 | 含义 / 允许值 / 默认值 |
|---|---|---|
| `model.kind` | `superlinear-mode` | 默认 `coordination-adaptive`；`coordination-effect`（可简写 `effect`）选择 Effect；`static-radial` 默认关闭配位层；显式 `coordination.enabled: false` 也可选择静态模型 |
| `model.name` | `potential-name` | 模型名称；原生默认名称 |
| `model.elements` 或顶层 `elements` | `elements` | 按 CFG type 0,1,… 顺序指定元素，用于推导元素数和初始化径向 scaling |
| `model.scaling_init` | `scaling-init` | `auto`（默认）、`element-radii` 或 `legacy` |
| `model.species_count` | `species-count` | 不提供元素表时可单独指定；默认 2；和元素表冲突时报错 |
| `model.l_max` | `l-max` | 最大角动量 L；C++ 支持 0..6；默认 3 |
| `model.radial_channels` | `k-max` | K；默认 3 |
| `model.neighbor_cutoff` | `cutoff` | 邻域截断，单位 Å；默认 7.5 |
| `model.angular_cutoff` | `angular-cutoff` | l>0 截断；省略等于 neighbor_cutoff，须满足 0 < angular_cutoff <= neighbor_cutoff |
| `model.radial.layout` | `effect-radial-layout` | Effect 和 Adaptive 可选 `legacy`（默认）或 `mix-basis`，同时选择内层和外层的径向参数布局 |
| `model.radial.basis` | `radial-basis-type` | `chebyshev-sss`（默认）、`chebyshev-sss-asym`、`laguerre-log1p` |
| `model.radial.basis_size` | `radial-basis-size` | 径向基函数数 N；默认 10 |
| `model.radial.basis_scale` | `scaling` | 全局径向基缩放；默认 0.01 |
| `model.radial.reference_min_distance` | `min-dist` | 径向基参考下界，单位 Å；默认 1.5；不是强制排斥或数据过滤阈值 |
| `model.radial.warp_sharing` | `scaling-map` | `L`、`K`、`LK`（默认）；兼容 `angular`→L、`channel`→K、`channel-angular`→LK；只控制距离坐标变换的共享方式 |
| `model.coordination.enabled` | 输入适配层开关 | 默认 true；false 选择无 gate 的静态径向模型，不是冻结已有 U |
| `model.coordination.gate_projection` | `effect-gate-projection` | Effect 专用；`linear`（默认）或 `tanh-gate` |
| `model.coordination.channels` | `two-layer-gate-k-rank` | R；默认 K |
| `training.directional_limits` | `directional-limits` | Effect 端点角阶及耦合阶上限。单个 `3` 等价于 `"3,3,3"`。例如 L=4 时可取 `"2,3,4"`。原标量 gate 已含 (0,0,0)，方向项始终排除它。保留正阶 J=H 耦合到 λ=0 的项。不与其他方向选择器或分块开关合用。默认写入 1.22.0，续训时重传相同设置。详见[角阶选择](directional-gate.md#angular-limits) |
| `model.coordination.directional` | `directional-gate` | Effect 累计到指定级别 D、T、A、X、P。开启后默认到 X，包含 D、T、A、X。新建模型省略角阶时取 min(4,L) |
| `training.directional_channels` | `directional-channels` | 新建 Effect 模型时与 directional_limits 共用。默认 `same` 共用两端径向通道。选择 `cross` 时展开不同径向通道对，写入 1.24.0，续训直接继承文件中的角阶上限及通道布局。详见[双端径向通道](directional-gate.md#independent-endpoint-radial-channels) |
| `training.directional_terms` | `directional-terms` | Effect 精确选择。`DX` 只训练 D 和 X 的方向修正。其余原有模型参数照常训练。与前一选项和旧展开开关互斥 |
| `model.coordination.directional_cross` | `directional-gate-cross` | 默认 false。自动启用按磁量子数绝对值拆分的横向项，并加入不同角阶之间的同扇区耦合。1 ≤ directional_l_max ≤ min(4,l_max)。Effect 写为 1.20.0，Adaptive 写为 1.21.0 |
| `model.coordination.directional_joint` | `directional-gate-joint` | 默认 false。自动启用 directional_cross，另加两端轴向投影的对称乘积。与 readout.joint 独立。Effect 写为 1.22.0，Adaptive 写为 1.23.0 |
| `model.coordination.directional_azimuth` | `directional-gate-azimuth` | 默认 false。设为 true 需满足 1 ≤ directional_l_max ≤ min(4,l_max)。自动启用双端横向项，按磁量子数绝对值展开。Effect 写为 1.18.0，Adaptive 写为 1.19.0 |
| `model.coordination.directional_transverse` | `directional-gate-transverse` | 默认 false。设为 true 需同时指定正的 directional_l_max，启用双端横向配位，Effect 写为 1.16.0，Adaptive 写为 1.17.0 |
| `model.coordination.directional_l_max` | `directional-gate-l-max` | 使用 directional_limits 时取前两个上限的最大值。无选择器时默认 0。Effect 和 Adaptive 的 mix-basis 可取 1 到 l_max，详见[方向配位](directional-gate.md) |
| `model.coordination.body_order` | `two-layer-gate-body-order` | 配位环境多体阶数，2..6；默认相互作用多体阶数 |
| `model.coordination.channel_coupling` | `two-layer-gate-factor-pruning` | `cross`→q-total（默认），`diagonal`→same-k |
| `model.coordination.distance_warp` | `two-layer-gate-decoupled-scaling` | `shared`（默认）或 `independent`；shared 时不传这个存在即启用的旧开关 |
| `model.coordination.tensor_l_max` | `tensor-message-lmax` | 0（默认）、1、2，且不超过 L |
| `model.interaction.channel_block_size` | `outer-channel-block-size` | 可选正整数，须整除 O；启用 grouped-cross 外层图，可允许 O>K |
| `model.interaction.channels` | `outer-k-rank` | O；必须显式提供，避免误用旧架构的默认 0 |
| `model.interaction.body_order` | `body-order` | 相互作用多体阶数，2..6；默认 5 |
| `model.interaction.channel_coupling` | `sh-factor-pruning` | Adaptive / Effect 默认 `diagonal`→same-k，可选 `cross`→q-total；静态 ranked 模式仅 `cross`，也是该模式的默认值 |
| `model.angular_limit_by_body_order` | `body-l-max` | 如 `{2: 3, 3: 3, 4: 2, 5: 1}`；2..5 必须齐全，六体模型还需 6；也作用于配位图，保持原生语义 |
| `model.response.layout` | `adaptive-radial-projection` | `full`（默认）、`shared-n`、`shared-o`（跨 O 共享）；兼容 `share-o`→shared-o、 `per-basis`→full、`shared-latent`→shared-n |
| `model.response.latent_channels` | `adaptive-radial-shared-n-rank` | 共享投影数 d；默认 1；full/shared-o 只能 1，shared-n 要求 1..N |
| `model.response.activation` | `adaptive-radial-activation` | `linear`→none（默认）、`tanh` |
| `model.response.element_mode` | `adaptive-radial-amplitude-mode` | `shared`（默认）、`source-element`→species；响应幅度按来源邻居元素区分 |
| `model.readout.element_mode` | `readout-mode` | `shared`（默认）、`per-element`→species；能量读出按中心原子元素区分 |
| `model.readout.joint` | `joint-readout` | false（默认）或 true；联合读出遵守现有 L/张量约束 |

选择 `model.radial.basis: chebyshev-sss-asym` 会按物理通道从小到大取固定的
`eta[k] = 0.75 * (2*k/(K-1) - 1)`（k 从 0 开始，K=1 时取 0）。
以原有距离变量 z 为输入，Chebyshev 的自变量变为
`tanh(z + eta[k]*log(cosh(z)))`。同一 k 的所有元素对、角阶和多项式阶共享 eta。
模型文件通过 `radial_basis_type = RBChebyshev_sss_asym` 记录此选择，续训沿用模型中的定义。

距离 scaling 直接写 `L` / `K` / `LK`（区分大小写）：

```yaml
model:
  radial:
    warp_sharing: LK
```

每个元素对中，`L` 按角动量 l 区分、跨 k 共享；`K` 按径向通道 k 区分、
跨 l 共享；`LK` 对每个 (l,k) 单独设置。它不改变径向基数 N，也不控制
U 的 n 维度；U 仍由独立的 `model.response.layout` 设置。

U 的现有实现直接用以下三种配置（不是新增模型算法）：

```yaml
# 完整 U：U[l,o,n,q]，每个径向基 n 独立投影（默认）
model:
  response:
    layout: full
```

```yaml
# 单组跨 n 共享 U：U[l,o,q]，幅度 a[l,o,n] 仍依赖 n
model:
  response:
    layout: shared-n
    latent_channels: 1
```

```yaml
# 多组跨 n 共享 U：U[l,o,t,q]，幅度 a[l,o,n,t] 仍依赖 n
# 此处 d=2；允许 1 <= d <= radial.basis_size
model:
  response:
    layout: shared-n
    latent_channels: 2
```

跨 n 共享不删除径向基 n。`latent_channels` 增大也不自动变成 `full`，
两者仍是不同参数布局。以上结构在新模型初始化时确定；续训继承 checkpoint。

## 按元素对初始化径向 scaling

在新模型的 YAML 中写 `model.elements: [H, O]`，即指定 CFG type 0 对应 H、type 1 对应 O。默认 `auto` 在给定元素且未手动指定半径或斜率区间时启动元素半径初始化。平面 CLI 的对应参数是 `--elements=H,O`。

对 `scal × (r − s)`，令 `C` 为两个元素的共价半径之和，`V` 为自由原子 vdW 半径之和，单位均为 Å。对于共享方式 `K` 或 `LK`，当 `K > 1` 时令 `t = k/(K−1)`，其中 k 从零起算。每个通道取 `scal = 3−2t`，`s = (1−t)C+tV`。同一 k 的各个 l 使用相同初值。`L`、`pair` 和 `K=1` 取 `t=0`。新模型的独立内层 scaling 也采用同一规则。训练可以继续更新这些初值，径向截断仍由模型的截断参数决定。

例如 H–O 在 `K=6` 下的 `scal` 为 3、2.6、2.2、1.8、1.4、1；`s` 从 0.95 Å 等距增至 3.38922 Å。改动 CFG type 顺序时，相应调整输入元素列表。

若只给 `species_count`，`auto` 沿用原初始化。提供已有的 `--scal-range` 或 `--s-range` 时，`auto` 采用旧式自定义区间；显式 `element-radii` 与这两个选项冲突。`legacy` 可显式选择原有行为。续训直接使用模型保存的系数。

两端内置同一份 H–Og 共 118 元素的数据。共价半径取单键值，vdW 半径取自由原子平衡值；Lv 用后续文献的中性原子极化率 76.0 a.u. 按 vdW 论文式 (9) 换算。[共价半径](https://doi.org/10.1002/chem.200800987) · [vdW 半径，补充表 S1](https://doi.org/10.1021/acs.jctc.4c00784) · [Lv 极化率，表 X](https://doi.org/10.1103/7nqz-3ddv)

## Effect 配位模型

完整示例见 [Effect 训练输入](../examples/grouped-native-effect-train.yaml)。
`model.kind: coordination-effect` 使用已有配位环境仿射调制方程，不生成 Adaptive 的 U。
K/R/O、L/K/LK 距离 scaling、截断、多体阶数和各阶角动量上限与 Adaptive 使用同一命名。

```yaml
model:
  kind: coordination-effect
  l_max: 3
  radial_channels: 8
  coordination:
    channels: 4
    channel_coupling: cross       # cross / diagonal，内层独立选择
  interaction:
    channels: 4
    channel_coupling: diagonal    # cross / diagonal，外层独立选择
  readout:
    element_mode: per-element    # shared / per-element
training:
  profile: native-effect-v1
```

四种内/外层组合都支持；cross 允许同一层不同通道的标量乘积，diagonal 只保留
同一通道内的乘积。两层各自构建乘积图，改变一层不强制改变另一层。历史未使用
新分组入口的旧 CLI 默认不变。Effect 不支持 `response.*`、非零张量层或 joint readout。

记 Phi_iq 为外层标量、Z 为中心元素、s_Z 为能量平移、h_Z 为旧元素系数：

```text
shared:      E_i = s_Z + h_Z + h_Z * sum_q d_q Phi_iq
per-element: E_i = s_Z + h_Z + sum_q d_Zq Phi_iq
```

独立读出只索引中心元素这一行，不计算所有元素的读出再筛选。旧共享模型可以精确
转换为 `d_Zq = h_Z * d_q`，h_Z 为零或负数也成立。它与按邻居元素区分径向响应
不同。Effect 的独立读出或新增 diagonal 图布局使用 `version = 1.8.0`，避免旧读取器
误解参数；**当前正式 GPUMD 尚不支持这些新 Effect 布局**，本次支持范围为 C++ 和 PT。

新分组入口默认内层 cross、外层 diagonal；`native-effect-v1` 保留原生 rescale / 线性
warmup，但不插入历史额外 75 步 pretraining。Effect 续训显式指定该 profile 并省略
`model.*`；不会隐式改写 checkpoint 的结构。新模型支持 same / random 初始化。
径向平滑及 readout/gate L2 可调，省略时保留原生默认；Adaptive 固定协议不变。

### 可选的 tanh-gate 投影

只在新 Effect 模型初始化时设置 `model.coordination.gate_projection: tanh-gate`。
省略仍使用旧 `linear` 投影；续训继承保存的结构，不能用此选项切换已有模型。
标准 neighbor / additive-node、单层 full scalar gate 使用无 bias 的公式：

```text
S_j ∈ R^Q
h_j = tanh(Wdown S_j)                 Wdown: [K,Q]
f_j = Wup h_j                         Wup:   [D,K]
v_j = v0_j + alpha_j ⊙ f_j
```

Q 是配位图的标量数，K 是原始 `radial_channels`，不是配位投影 R；
D 是径向信号宽度 `radial_funcs_count`。`v0_j` 与 `alpha_j` 是已有 additive-node
元素系数；它们不属于 MLP bias。tanh 只作用于隐藏层。两矩阵均可训练，并以非零、
打破隐藏通道对称性的 fan-in 缩放初始化。参数段顺序为 row-major Wdown 后 Wup，
总数 KQ+DK；非默认模型显式写 `effect_gate_projection = tanh-gate` 和版本 1.11.0。

以下可独立用于 `init-sh`；元素顺序仍需与之后的 CFG type 对应：

```yaml
schema_version: 1
model:
  kind: coordination-effect
  elements: [H, O]
  l_max: 1
  radial_channels: 4
  neighbor_cutoff: 6.5
  angular_cutoff: 5.0             # 省略或设为 6.5 即单截断
  radial:
    basis_size: 4
  coordination:
    gate_projection: tanh-gate
    channels: 2
    body_order: 3
  interaction:
    channels: 4
    channel_block_size: 2        # 可省略；此处启用真实 grouped-cross
    body_order: 3
    channel_coupling: cross
  readout:
    element_mode: per-element   # shared 也支持，只改变中心元素能量读出
output:
  model: effect-tanh.sus2
```

保存为 `effect-tanh.yaml` 后运行 `bin/mlp-sus2 init-sh effect-tanh.yaml`。
双截断分别作用于 l=0 与全部 l>0，两层共用这对截断；它们与 gate 投影、
shared/per-element 能量读出独立选择。原生旧 CLI 对应
`--effect-gate-projection=tanh-gate --cutoff=6.5 --angular-cutoff=5.0 --readout-mode=species`，
还需按原用法提供 ranked full scalar Effect 的其他初始化选项。

### Mix-basis 径向层

在 Effect 训练输入的 `model.radial` 中加入 `layout: mix-basis` 和
`warp_sharing: K` 或 `LK`。下面的局部配置可合入前面的 Effect 示例。

```yaml
model:
  kind: coordination-effect
  radial:
    layout: mix-basis
    warp_sharing: LK
```

内层与外层各自训练一个完整径向权重张量。记 `B_in`、`B_out` 为按元素对和
K/LK 规则变换的径向基，`p_in` 为内层元素乘子，`g_ij` 为包含元素乘子的
Effect 配位调制。每条有向邻接边对球谐矩的贡献为

```text
inner[l,r,m] += Y[l,m](rhat_ij) * sum_{k,n} W_in[l,r,k,n] * B_in[l,k,n](r_ij) * p_in[ij,l,k]
outer[l,o,m] += Y[l,m](rhat_ij) * sum_{k,n} W_out[l,o,k,n] * B_out[l,k,n](r_ij) * g_ij[l,k]
```

`W_in` 的形状为 `[L+1,R,K,N]`，`W_out` 为 `[L+1,O,K,N]`。
外层调制对同一 `(l,k)` 的所有 n 共用。两层支持各自的 cross/diagonal 乘积图、
共享或独立距离变换，以及单截断或双截断。Effect gate 可用 `linear` 或
`tanh-gate`，外层能量读出可用 `shared` 或 `per-element`。C++ runtime 支持
L=0..4，R 和 O 可大于 K。

原生 CLI 使用 `--effect-radial-layout=mix-basis --scaling-map=LK`。
`initialization.parameters: same` 从现有分解形式的 0.01 径向系数初始化，
当 R 或 O 大于 K 时按 K 循环分配额外通道；`random` 使用带 fan-in 缩放的
随机矩阵。模型用 `version = 1.12.0` 保存两块完整权重。续训沿用 checkpoint 中
保存的布局。该格式支持原生 C++ 和 PT，现有 GPUMD 与嵌入式 LAMMPS 读取器尚未支持。

## 不使用配位效应层

新训练只需设置开关，并删除配位层和 response 的其他字段：

```yaml
model:
  l_max: 3
  radial_channels: 8
  neighbor_cutoff: 6.5
  radial:
    basis_size: 10
    warp_sharing: LK
  coordination:
    enabled: false
  interaction:
    channels: 4
    body_order: 4
    channel_coupling: cross
```

也可以写 `model.kind: static-radial`，省略 enabled；不能同时写 enabled: true。
显式 enabled: false 优先于 `kind: coordination-adaptive` 的默认配位行为。
完整可运行输入见 [静态模式示例](../examples/grouped-native-static-train.yaml)。

该模式的径向系数仍然可训练，但不再依赖原子的局域配位环境。它复用已有的
gate-free SH/ranked outer 路径：静态径向系数加环境无关的 K→O 投影 W，
没有配位图、U 或自适应响应幅度。O=1 时加载器会把 W 吸收到径向系数中，
O>1 时保留独立 W；不要把静态 W 误认成配位响应 U。

| 参数 | 关闭配位层后 |
|---|---|
| 元素、L、K、cutoff、径向基种类/N/scale/参考下界 | 可用，含义不变 |
| `radial.warp_sharing: L/K/LK` | 可用，仍可训练；不是环境修正开关 |
| `interaction.channels` O、多体阶数、各阶角动量上限 | 可用；1≤O≤K，多体阶数 2..6 |
| `interaction.channel_coupling` | 仅 `cross`；显式 `diagonal` 会报错，不会被自动替换 |
| `coordination.*` 除 enabled | 不可用，必须省略；G、配位多体阶数、独立配位 scaling、张量信息均不存在 |
| `response.*` | 不可用，必须省略；full/shared-n、latent_channels、activation、element_mode 都不再有作用 |
| `readout.element_mode/joint` | shared 或 per-element / false；joint:true 不支持；per-element 采用新 Effect 1.8 格式 |
| `initialization.parameters` | 新模型可用 same（默认）或 random；续训仅 same |
| `initialization.seed` | 仅新模型显式 parameters:random 时可用，避免静默接受无效 seed |
| slope/shift 初始化端点 | 可用，沿用原生距离 scaling 初始化 |
| BFGS iterations/收敛阈值、E/F/virial 权重、train/valid、全部输出路径 | 可用；CPU/FP64；不添加 test |
| 径向平滑系数/网格、energy_readout_l2 | 可调；默认 1e-6 / 128 / 0，均为非负（网格为正整数） |
| `coordination_response_l2` | 不可用，必须省略，包括显式写 0 |
| `training.trainable_groups` | 不可用；当前分组选择性训练仅支持自适应 checkpoint |
| Adam 的 lr/batch/epochs | 不可用；分组 C++ 入口仍是 BFGS |

静态模式自动选择 `native-static-v1`：物理径向参数化、原生 vibrations 加权；
新模型保留原生 rescale + 线性读出 warmup，不使用自适应 fixed-RMS 标定。
为使 iterations 与主 BFGS 步数对应并隔离输出目录，这个新分组 profile
显式跳过历史额外 75 步 pretraining（不生成工作目录的 ini.sus2）。对应旧 CLI
加 `--skip-preinit` 即可得到相同路径；历史 CLI 本身的默认行为未修改。

静态模型续训必须显式声明 `training.profile: native-static-v1`，并省略所有
`model.*`。见 [静态续训示例](../examples/grouped-native-static-continue.yaml)。
省略 profile 的续训仍默认 native-adaptive-v1，实际加载后检查与 checkpoint
匹配。不允许以这个开关改变已有 checkpoint 的结构；新建模型才可选开关。

## 训练、损失和输出

参考 [完整示例](../examples/grouped-native-train.yaml)。示例的 20/20/5
是显式选择，不是被本次修改引入的新默认值。

| 字段 | 原生选项 / 语义 |
|---|---|
| `initialization.seed` | `init-random-seed`；uint64；平衡初始化默认 seed=1 |
| `initialization.parameters` | 自适应训练固定 same；Effect / 静态新模型支持 same/random；续训保持已有物理系数 |
| `initialization.warp_slope_endpoints` | `scal-range`；两个端点列表；保持原生端点方向语义，不自动排序 |
| `initialization.warp_shift_endpoints` | `s-range`；两个端点列表 |
| `training.engine/device/dtype` | 仅 `native/cpu/float64`；可省略 |
| `training.profile` | `native-adaptive-v1`、`native-effect-v1` 或 `native-static-v1`；新训练按模型选择；Effect / 静态续训必须显式声明 |
| `training.optimizer` | 分组入口仅 `bfgs`；其他优化器可用性以历史 CLI 为准 |
| `training.iterations` | `max-iter`；BFGS 迭代上限，不是 Adam epoch；默认 1000 |
| `training.convergence_tolerance` | `optimizer-conv-tol`；非负收敛阈值，保持原生默认 |
| `training.trainable_groups` | 仅完整 checkpoint 续训；`shift/readout/radial/adaptive_amplitude/adaptive_weight` |
| `training.freeze_radial_shifts` | 默认 `false`。`true` 固定所有径向映射 `scal × (r − s)` 的中心 `s`，包括独立的内层映射。新训练固定初始化值，续训固定载入模型中的值。`scal` 仍按原有训练组选项优化。 |
| `loss.profile` | 仅 `sus2-legacy`；不改变损失平均方式 |
| `loss.energy_weight/force_weight/virial_weight` | `energy-weight/force-weight/stress-weight`；默认 1/0.01/0.001；不转换 virial/stress 单位或数据 |
| `data.train/valid` | 训练 CFG / 可选验证 CFG；不读取或自动添加 test |
| `data.model` | 完整 Adaptive / Effect 或无 gate ranked SH checkpoint，用于续训；profile 必须匹配 |
| `output.directory` | 可选；训练省略时自动生成 `runs/<模型类型>-lL-kK-rR-oO-<唯一运行标记>`，静态模式不含 R；续训按 checkpoint 名称生成新目录。日志打印 `output_directory`；检查配置时不创建目录 |
| `output.initial_model/current/best/final/optimizer_trace` | 可分别指定；省略时在运行目录生成 `initial.sus2/current.sus2/best.sus2/final.sus2/optimizer.csv`，续训不生成 initial。无 directory 时，全部不写采用自动目录；若选独立路径则需全部写全，避免混淆 |
| `output.model` | 仅 init-sh 的拓扑输出路径；也可从 directory 默认生成 initial.sus2 |

自适应模式的归一化及正则化沿用现有原生自适应训练协议，不因采用 YAML 而变动。
以下四项可以省略，也可以显式写出固定值用于说明；不能修改其数值：

```yaml
regularization:
  radial_smoothness: 1e-6
  radial_smoothness_grid: 128
  energy_readout_l2: 1e-5
  coordination_response_l2: 1e-4
```

原生 CPU 会用全部训练配置做固定 RMS 标定；这不保证和 PT 有上限的标定子集
逐项数值相同。见 [现有训练协议](adaptive-pytorch-training-profile.md)。
分组输入不会增加 GPU/Adam 支持；`lr/batch/epochs` 等 PT 参数会直接报错。
`--std-weight`、`--stdd-weight` 仍可追加为非负原生正则参数。

## CLI 短名称和严格检查

所有分组标量也可以用 `--group.key=value` 或 `--group.key value`。
新增常用短名如下，不删除旧参数名：

```bash
mlp-sus2 train train.cfg \
  --radial-channels 8 --coord-channels 4 --interaction-channels 4 \
  --neighbor-cutoff 6.5 --coord-body-order 4 --interaction-body-order 4 \
  --coord-coupling cross --interaction-coupling diagonal \
  --distance-warp-sharing LK --response-layout full \
  --response-activation linear --iterations 2000 --virial-weight 5 \
  --output.directory runs/new-run --check-config
```

静态新模型 CLI 示例（不附带任何 coord-channels/response 设置）：

```bash
mlp-sus2 train train.cfg --coord-enabled false \
  --radial-channels 8 --interaction-channels 4 --neighbor-cutoff 6.5 \
  --interaction-body-order 4 --distance-warp-sharing LK \
  --iterations 2000 --output.directory runs/new-static --check-config
```

若同时给出 YAML、新 CLI 和允许的旧 CLI，对同一设置要求一致，不会隐式覆盖。
分组模式拒绝未支持的旧选项；复杂旧训练选项请单独使用历史 CLI。
不混用 YAML 的 data 路径和位置参数，允许位置数据路径搭配 CLI output.directory。

YAML 路径相对 YAML 所在目录解析；仅通过 CLI 新添的路径相对启动目录。
自动目录也位于 YAML 所在目录的 `runs/` 下。MPI 由 rank 0 生成唯一运行标记并
广播，所有进程使用同一目录；用户仍可显式指定 `output.directory`。
新模型输出（包括初始化、检查点、临时原子写入和归档）必须以 `.sus2` 结尾；
历史模型文件仍可读取，不修改内部模型格式或已有文件。
续训从 checkpoint 继承架构和系数。可选的 `model.elements` 用于核对已保存的 type 顺序，`model.scaling_init` 可用于核对已保存的策略。其余架构字段只在新建模型时指定。
实际执行前拒绝复用或覆盖已存在的输出文件，拒绝输出互相重名或等于输入。
该检查用于避免意外覆盖，不是并发作业锁；两个作业应使用不同输出目录。
MPI 启动时，所有进程完成这些检查后才开始执行命令，避免较慢进程把
本次主进程新写的 `initial.sus2` 误判为旧输出。非主进程异常会标明 rank。
输入数据和 checkpoint 永远不因配置翻译而改写。

本入口支持明确、无需外部依赖的 YAML 子集：缩进映射、标量、单/双引号、
注释、上述列表的行内或块列表，以及多体角动量的行内或块映射。
不支持 anchors、tags、tabs、多行标量、文档分隔符、任意嵌套 flow maps。
未知字段、重复字段、空组、非有限数字和非法通道数都报错。

## 回归检查

```bash
bash dev_test/grouped_input_check.sh
python dev_test/grouped_native_cli_check.py /absolute/path/to/mlp-sus2
bash dev_test/sh_train_cli_compatibility_check.sh /absolute/path/to/mlp-sus2
python dev_test/grouped_mpi_startup_check.py /absolute/path/to/mlp-sus2 \
  --mpi-command 'mpiexec.hydra -n 4' --ranks 4
```

第一个检查不依赖 MKL/MPI。第二个对真实可执行程序检查 YAML/旧 CLI
拓扑一致、单步 BFGS 最终模型一致、续训和拒绝覆盖；需在计算资源上执行。
MPI 启动回归会故意延迟一个进程，检查正常/延迟/旧 CLI 的模型与优化器 CSV
逐字节一致，并确认拒绝覆盖和只读检查仍有效。测试专用 MPI interposer
不随训练程序部署；可加 `--old-binary` 对修复前程序复现竞态。

2026-10-03 qualification（CPU 队列 33；没有 GPU 或生产训练）：

- Clang 和 GCC C++11 严格编译的输入测试：36 项通过。
- 真实 MPI/MKL 可执行程序：21 项通过，包括 2-rank 输入检查。
- YAML 与旧 CLI 的拓扑、初始化模型、单步 BFGS 最终模型、优化器 CSV、
  预测能量/力/应力输出均逐字节相同。
- 历史 `sh_train_cli_compatibility_check.sh` 与
  `adaptive_selective_train_check.py --mpi-command 'mpiexec.hydra -n 2'` 通过。
- 服务端资格记录：
  `/work/phy-weigw/20260321_Test/superlinear-grouped-cli-20261003/logs/`。

同日直接选项名称扩展的资格检查：

- 输入检查 59 项、真实 CLI 检查 45 项（含 2-rank 检查）通过。
- `L/K/LK`、`full`、单组与多组 `shared-n` 的 YAML、兼容别名和旧 CLI
  生成的拓扑逐字节相同；单步 BFGS 和预测输出的等价检查继续通过。
- 历史 CLI 与选择性自适应训练 MPI 回归通过；模型求值算法未修改。
- 服务端资格记录：
  `/work/phy-weigw/20260321_Test/superlinear-grouped-options-20261003/logs/`。

同日无配位层模式的资格检查（CPU 队列 33；资格作业 4309286）：

- 输入检查 90 项、真实 CLI 检查 71 项通过，含静态双进程单步 BFGS。
- 静态 L/K/LK 拓扑、初始化/最终模型、优化器 CSV 和 E/F/stress 预测
  与对应旧 CLI（含 skip-preinit）逐字节一致。
- 静态默认初始化、续训、profile/无效字段拒绝检查通过。
- `sh_outer_k_rank_no_gate_check.sh` 的 rank 1/2/3、恒等映射和 E/F/stress
  方向导数检查通过；历史 CLI、自适应选择性训练 MPI 回归继续通过。
- 服务端资格记录：
  `/work/phy-weigw/20260321_Test/superlinear-grouped-static-qualified-20261003/logs/`。

2026-10-04 MPI 启动同步修复的资格检查（CPU 队列 33；作业 4310133）：

- 故意延迟 rank 3：修复前程序在主进程写出初始模型后退出；修复后正常训练。
- 4-rank 正常启动、延迟启动和对应旧 CLI 的初始/最终模型、优化器 CSV
  逐字节相同。已有输出仍拒绝覆盖，MPI `--check-config` 仍只读。
- 输入 90 项、真实 CLI 71 项、无配位层导数检查、历史 CLI 和选择性训练
  MPI 回归全部通过。只增加启动同步和 rank 异常信息，未修改训练数学。
- 服务端资格记录：
  `/work/phy-weigw/20260321_Test/superlinear-grouped-mpi-qualified-20261004/logs/`。


Adaptive 的 `model.radial.layout=mix-basis` 使用 1.13.0 模型格式。内层系数按
`[l,r,k,n]` 排列。外层基线 W 按 `[l,o,k,n]` 排列，响应幅度 A 按
`[species 或 1,l,o,k,n,t]` 排列。每个 k 使用自己的元素因子和径向基，
再对 k、n 求和。full、shared-o、shared-n 保持原有响应投影维度。
支持 K 和 LK 两种距离映射，R 和 O 可以大于 K。

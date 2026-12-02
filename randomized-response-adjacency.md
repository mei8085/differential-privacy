# 随机响应的邻接支持性与 RDP 上界分析：特殊记录 vs 任意另一分类

> 范围：本报告只讨论 `dp_accounting` 中的单记录分类随机响应事件
> `RandomizedResponseDpEvent`，分析发布方面对的两类声明——
> （A）把一条记录**替换为特殊记录**（`REPLACE_SPECIAL`），
> （B）把一条记录**替换为任意另一真实分类**（`REPLACE_ONE`）——
> 各自对应什么真实输出分布、需要什么邻接前提、能发布什么上界。
> 所有数值均由独立脚本 `rr_adjacency_analysis/recompute_rr.py` 从显式概率质量函数（PMF）
> 复算，并与仓库测试向量在机器精度内对齐（最大偏差 `7.99e-15`）。

---

## 1. 事件契约：机制到底做了什么

事件定义见 `python/dp_accounting/dp_accounting/dp_event.py:289-309`。设分类数为
`k`（输入取值集合 = 输出字母表，同为 `k` 个桶），噪声参数为 `p ∈ [0,1]`。机制
`M` 对输入类别 `x` 的行为是：

- 以概率 `1 − p` 原样输出 `x`；
- 以概率 `p` 从**全部 `k` 个桶中均匀重抽一个输出**（重抽结果可能仍等于 `x`）。

因此任意真实输入 `x` 的输出 PMF 只有两种取值：

| 输出 `y` | `Pr[M(x)=y]` | 记号 |
|---|---|---|
| `y = x`（自身桶） | `1 − p + p/k` | `q_hi` |
| `y ≠ x`（其余 `k−1` 个桶） | `p/k` | `q_lo` |

两个关键事实先固定下来：

1. 噪声分支是在**全部 `k` 类**上均匀，**包含输入自身**。任何"噪声只在其余
   `k−1` 类里抽、绝不输出自身"的实现都不是本事件描述的 PMF（见 §7 拒绝清单）。
2. `p=0` 时机制是恒等映射，对不同输入完全可区分，**不具差分隐私**；
   `p=1` 时输出与输入无关（恒均匀），`k=1` 时只有一个桶——二者都不泄露信息，
   是零隐私损耗的 NoOp。

---

## 2. 特殊记录的含义：从事件契约和实际公式建立，而不是从数据取值建立

"特殊记录"（special record，代码与注释中称 `'bot'`，即 "zero record" 零记录，
见 `privacy_accountant.py:30-32` 及 https://arxiv.org/pdf/2103.00039.pdf 定义 1.1）
**不是 `k` 个输出类别中的某一个**。它是一个**虚拟/合成输入**，其唯一的、可操作的
定义由输出分布给出：

> 对特殊输入 `bot`，机制被扩展为**始终在 `k` 个桶上均匀输出**，即
> `Pr[M(bot)=y] = 1/k`（对所有 `y`）。

这一点同时由事件契约（PLD 文档 `privacy_loss_distribution.py:942-956`：
"we augment the mechanism to also handle a 'special' input bucket on which the output
is uniformly random over all k buckets"）和实际公式（§4.2 中比值 `P/Q` 恰好以
`1/k` 为基准）双向确立。它表达的语义是**一条记录"存在 vs 缺失"**：邻接数据集
通过把真实记录 `x` 换成 `bot`（移除，REMOVE）或反向（加入，ADD）得到。

因此，"特殊"是一个**输出分布层面的契约概念**，不是数据库里某个具体类别值。
若把它当成 `k` 个输出桶之一并仍套用特殊记录公式，则该前提不成立（见 §7）。

---

## 3. 两种邻接关系与真实输出分布

邻接枚举见 `privacy_accountant.py:26-32`，共三种；随机响应事件**只接受其中两种**。

### 3.1 `REPLACE_ONE`：替换为任意另一真实分类

邻接对 `x → x'`，`x ≠ x'`，两者都是 `k` 个真实类别中的成员（要求 `k ≥ 2`）。
两侧 PMF 定义在**同一个 `k` 桶字母表**上，互为置换、结构对称：

```
P = M(x)  = [ q_hi, q_lo, q_lo, ..., q_lo ]          # 高质量在桶 x
Q = M(x') = [ q_lo, q_hi, q_lo, ..., q_lo ]          # 高质量在桶 x'
```

输出可分成三组：桶 `x`、桶 `x'`、其余 `k−2` 个桶（这两组在 P、Q 下概率相等，
隐私损失为 0）。

### 3.2 `REPLACE_SPECIAL`：替换为特殊记录

邻接对 `x → bot`。`bot` 不在输出字母表内，其输出 PMF 是均匀分布：

```
P   = M(x)  = [ q_hi, q_lo, ..., q_lo ]              # 真实输入：一个高质量桶
Q   = M(bot)= [ 1/k , 1/k , ..., 1/k  ]              # 特殊输入：完全均匀
```

该关系**不对称**：REMOVE（`x→bot`，按 `P` 采样）与 ADD（`bot→x`，按 `Q` 采样）
是两个方向的散度，隐私保证必须取两者的最大（见 `privacy_loss_distribution.py:949-956`）。

### 3.3 `ADD_OR_REMOVE_ONE`：本事件不支持

增删一条**普通**记录不属于上述任一契约。RDP 与 PLD 记账器在该邻接下都会拒绝
`RandomizedResponseDpEvent`（实测见 §6）。这是"缺少支持依据的声明清楚拒绝"的第一道闸。

---

## 4. RDP 公式及其与真实 PMF 的逐项对应

RDP 即 Rényi 散度 `RDP(α) = D_α(P‖Q)/(α−1)`，要求 `α > 1`。下面给出从 §3 的显式
PMF 直接推导的形式，并证明它与库中闭式公式逐项相同。

### 4.1 `REPLACE_ONE` 的 RDP

令 `L = ln(q_hi/q_lo) = ln(k/p − k + 1)`。三组原子的隐私损失分别为 `+L`、`−L`、`0`，
对应 P 下质量 `q_lo`、`q_hi`、`(k−2)q_lo`。于是

```
RDP_one(α) = 1/(α−1) · ln[ q_lo·e^{αL} + q_hi·e^{−αL} + (k−2)·q_lo ]
```

与 `rdp_privacy_accountant.py:901-937` 的 `_randomized_response_rdp_replace_one`
完全一致（代码中 `b=[p/k, 1−p+p/k, (1−2/k)p]` 即 `q_lo, q_hi, (k−2)q_lo`）。
由于 P、Q 对称，两个散度方向相等，无需取 max。

**纯 DP 极限（α→∞）**：`ε_one = L = ln(k/p − k + 1)`。

### 4.2 `REPLACE_SPECIAL` 的 RDP

以均匀分布 `Q=u`（质量 `1/k`）为基准，P/Q 与 Q/P 的比值只有两种：

- 在自身桶：`P/Q = k·q_hi = k(1−p)+p ≡ A`，反向 `Q/P = 1/A`；
- 在其余桶：`P/Q = p`，反向 `Q/P = 1/p`。

两个散度方向分别为：

```
D_α(P‖u) = 1/(α−1) · ln[ (1/k)·A^α      + (1−1/k)·p^α      ]
D_α(u‖P) = 1/(α−1) · ln[ (1/k)·A^{1−α}  + (1−1/k)·p^{1−α}  ]
RDP_special(α) = max( D_α(P‖u), D_α(u‖P) )
```

这与 `rdp_privacy_accountant.py:866-898` 的
`_randomized_response_rdp_replace_special` 逐字对应
（`log_1=ln A`，`log_2=ln p`，权重 `1/k` 与 `1−1/k`，对 `α` 与 `1−α` 各算一次再取 max）。

**纯 DP 极限（α→∞）**：

```
ε_special = max( ln A, −ln p ) = max( ln(k(1−p)+p), −ln p )
```

### 4.3 为什么特殊记录上界永远不大于替换真实分类上界

**纯 DP（α→∞）可严格证明 `ε_special ≤ ε_one`：** 注意 `A = k·q_hi` 且
`q_hi/q_lo = A/p`，故 `ε_one = ln(A/p) = ln A − ln p`。

- `ln A ≤ ln A − ln p`，因为 `p ≤ 1 ⇒ −ln p ≥ 0`；
- `−ln p ≤ ln A − ln p`，因为 `A = k(1−p)+p ≥ 1 ⇒ ln A ≥ 0`。

两者取 max 仍不超过 `ε_one`。直觉上，`REPLACE_SPECIAL` 隐藏的是"记录是否存在"，
而 `REPLACE_ONE` 必须隐藏"两个真实取值中是哪一个"，后者区分度更高、上界更松。

**有限阶 `α`**：在 `k∈{2,3,5,10,50}`、`p∈{0.01…0.99}`、`α∈{1.1…1000,∞}` 共
**315 组扫描中，`RDP_special(α) ≤ RDP_one(α)` 无一违例**（脚本 PART 3 与扫描）。
结构原因同上：与均匀分布的散度不超过两个互相倾斜分布之间的散度。

### 4.4 可复算的数值对照（独立 PMF 复算 = 库闭式 = 测试向量）

下表为库测试 `rdp_privacy_accountant_test.py:534-624` 的向量，独立脚本三种算法
（直接 Rényi 散度 / 库闭式 / 测试硬编码值）最大偏差 `7.99e-15`。

| `(p, k)` | 关系 | α=1.5 | α=2.5 | α=5 | α=50 | α=100 | α=∞ |
|---|---|---|---|---|---|---|---|
| (0.3,10) | special | 1.5031 | 1.7801 | 1.9092 | 1.9815 | 1.9847 | 1.9879 |
| (0.3,10) | one | 2.6946 | 2.9839 | 3.1132 | 3.1854 | 3.1887 | 3.1918 |
| (0.05,20) | special | 2.8985 | 2.9615 | 2.9829 | 2.9947 | 2.9952 | 2.9957 |
| (0.05,20) | one | 5.8503 | 5.9104 | 5.9306 | 5.9418 | 5.9423 | 5.9428 |
| (0.01,3) | special | 3.8514 | 4.3349 | 4.5038 | 4.5969 | 4.6011 | 4.6052 |
| (0.01,3) | one | 5.6841 | 5.6926 | 5.6954 | 5.6970 | 5.6970 | 5.6971 |

单位为奈特（nats）；换算以 10 为底的 ε 需除以 `ln 10 = 2.302585`。

纯 DP 极限的额外核对（`p=0.1, k=10`，测试 `:658-679`）：

- `ε_one = ln(10/0.1−10+1) = 4.51085950651685`
- `ε_special = max(ln(10·0.9+0.1), −ln 0.1) = 2.302585092994046`

---

## 5. 统计类别定义与噪声参数共同施加的限制

类别定义（`k`）与噪声参数（`p`）不是两个自由旋钮，它们共同决定 PMF、可支持的
邻接关系，以及边界是否合法。

### 5.1 参数边界（RDP 与 PLD 的处理不同，需分别遵守）

| 情形 | RDP 记账器 | PLD 记账器 / 工厂 | 结论 |
|---|---|---|---|
| `p=0`（无噪声） | RDP=`∞` | 置 `_contains_non_dp_event`，ε=`∞` | 非私有，拒绝任何有限 ε 声明 |
| `p=1`（恒均匀） | RDP=`0` | 工厂拒绝（要求 `p∈(0,1)` 严格） | 机制层面 NoOp；PLD 路径需避开端点 |
| `k=1`（单桶） | RDP=`0`（NoOp，即使 `p=0`） | 记账器按 NoOp 跳过；工厂要求 `k≥2` | 无信息可泄 |
| `p∉[0,1]` | 事件构造 `ValueError` | 同 | 契约校验拦截 |
| `k<1` | 事件构造 `ValueError` | 同 | 契约校验拦截 |

依据：事件校验 `dp_event.py:307-309`；RDP 边界 `rdp_privacy_accountant.py:884-889,
926-929`；PLD 记账 `pld_privacy_accountant.py:92-96`；PLD 工厂严格端点
`privacy_loss_distribution.py:981-987`。

### 5.2 邻接关系在记账器构造时固定，不可逐事件切换

`RdpAccountant`/`PLDAccountant` 的 `neighboring_relation` 是构造参数且预期全程不变
（`privacy_accountant.py:42-54`）。同一账本里不能对一部分记录用 REPLACE_ONE、
另一部分用 REPLACE_SPECIAL；语义不同必须用独立账本或重新设计邻接。

### 5.3 各记账器/语言的支持矩阵

| 路径 | REPLACE_ONE | REPLACE_SPECIAL | ADD_OR_REMOVE_ONE |
|---|---|---|---|
| Python RDP（`rdp_privacy_accountant.py:1192-1201`） | 支持 | 支持 | 拒绝 |
| Python PLD（`pld_privacy_accountant.py:78-105`） | 支持（对称 PLD） | 支持（非对称 PLD） | 拒绝 |
| C++ PLD（`cc/accounting/privacy_loss_distribution.cc:149-197`） | **仅支持**（三点对称 PMF） | **无实现** | 无 |
| Go / Java | 无随机响应记账入口 | 无 | 无 |

C++ 的 `CreateForRandomizedResponse` 只构造 `o=x / o=x' / 其余` 三点对称隐私损失
PMF，即 REPLACE_ONE；没有特殊输入（均匀 `1/k`）这条非对称支路。因此 C++ 路径上的
REPLACE_SPECIAL 声明**没有实现依据，必须拒绝或改用 Python `dp_accounting`**。

### 5.4 RDP 与 PLD 松紧差异（同一事件的两种上界）

对 `(p=0.3, k=10)`、`δ=1e-6` 实测：

| 记账器 | REPLACE_SPECIAL ε | REPLACE_ONE ε |
|---|---|---|
| RDP（有限阶网格转换） | 2.0677 | 3.2717 |
| PLD（离散化，更紧） | 1.9879 | 3.1919 |

PLD 直接刻画完整隐私损失分布，普遍比"RDP + 阶网格 + δ 转换"更紧；RDP 的优势是
组合规则简单、可与高斯/泊松子采样等事件统一累加。需要最紧上界选 PLD，需要复杂
组合选 RDP，二者都要求 §3 的邻接前提成立。

---

## 6. 合法事件的累计约定与实测行为

合法事件仍按既有邻接约定累计，机制本身只保护单条记录：

- **RDP 逐阶线性相加**：`self._rdp += count · RDP_event(α)`
  （`rdp_privacy_accountant.py:1197-1200`）。实测同一事件 compose 两次后
  `rdp == 2 × 单次 rdp`，逐阶成立。
- **PLD 做分布组合**：`self._pld = self._pld.compose(rr_pld.self_compose(count))`
  （`pld_privacy_accountant.py:98-104`）。
- **RDP→(ε,δ) 转换**：`ε(δ) = min_α [ RDP(α) + ln((α−1)/(α·δ)) ]`
  （`rdp_privacy_accountant.py:250-261`），纯 DP 保证对应 α→∞。
- 多条记录/多次发布应作为多个事件（或 `count`）进入同一账本；不得把未经贡献界定
  的多记录聚合伪装成单个单记录事件。

对真实包的端到端实测（`python3 -I`，见 §8 复现方式）：

- REPLACE_SPECIAL / REPLACE_ONE 下 `compose` 正常，RDP 与 §4.4 表一致；
- `ADD_OR_REMOVE_ONE` 下 `compose` 抛 `UnsupportedEventError`，且
  `supports(event) == False`；REPLACE_ONE 下 `supports == True`；
- `p=0` → RDP `[inf]`、PLD `_contains_non_dp_event=True` 且 ε=`inf`；
  `k=1` → RDP `0`（NoOp）；`p=1` → RDP `0`；
- `p∉[0,1]`、`k<1` 在事件构造期即 `ValueError`。

---

## 7. 接入判据与拒绝清单

### 7.1 接入判据（全部满足才允许计入账本）

1. **输出字母表 = 输入类别 = 同一组 `k` 个桶**；噪声分支在**全部 `k` 类（含自身）**
   上均匀。先核对真实 PMF 是否为 `q_hi=1−p+p/k`、`q_lo=p/k`，不匹配则本事件不适用。
2. **按真实数据语义选邻接**：
   - 记录取值在两个**真实类别**间互换 → `REPLACE_ONE`（需 `k≥2`）；
   - 记录在"**存在 / 缺失（零记录）**"间互换，且缺失（特殊）输入的输出确为
     **`k` 桶均匀** → `REPLACE_SPECIAL`；
   - 普通增删记录 → 本事件不支持，换用匹配的机制/事件。
3. **参数合法**：`p∈[0,1]`、`k≥1`；清楚 `p=0` 非私有、`p=1`/`k=1` 为 NoOp；
   走 PLD 工厂时严格要求 `p∈(0,1)`、`k≥2`。
4. **邻接关系在构造记账器时一次性固定**，全账本一致。
5. **选记账器并确认语言支持**：复杂组合用 RDP；追求最紧用 PLD；REPLACE_SPECIAL
   不可走 C++（无实现）。
6. **多记录按 §6 累计**，单事件只代表单条记录的一次随机响应。

### 7.2 缺少支持依据、必须清楚拒绝的声明

| 声明 | 拒绝依据 |
|---|---|
| 在 `ADD_OR_REMOVE_ONE` 邻接下记 `RandomizedResponseDpEvent` | 两记账器均 `UnsupportedEventError`，`supports=False`（实测） |
| `p∉[0,1]` 或 `k<1` | 事件构造 `ValueError`，无合法 PMF |
| `p=0` 却声称任意有限 ε/δ 保证 | RDP=`∞`、PLD 标记 non-DP、ε=`∞` |
| 真实类别互换（REPLACE_ONE 语义）却套用 **REPLACE_SPECIAL 公式** | 邻接不匹配。`(p=0.3,k=10,α=5)`：special 公式给 1.9092，真实 REPLACE_ONE 散度为 3.1132，**低估 1.2040 nats** |
| 把"特殊桶"当成 `k` 个输出桶之一，仍用 special 公式 | 此时 `x→bot` 实为两个真实桶的 REPLACE_ONE，正确上界是更大的 `ε_one`；special 公式无适用前提 |
| 噪声分支只在其余 `k−1` 类均匀、**绝不输出自身**的变体 | PMF 与事件契约不同，不能用本事件。其真实纯 DP ε 为 `ln((1−p)(k−1)/p)`（见 §7.3），须单独建模 |
| C++ 路径要求 REPLACE_SPECIAL 记账 | `CreateForRandomizedResponse` 只有对称 REPLACE_ONE，无特殊输入支路 |

### 7.3 契约错配变体的量化（说明为何不能默认套用）

对"噪声分支从其余 `k−1` 类均匀抽（排除自身）"的变体，自身输出概率为 `1−p`、
他桶为 `p/(k−1)`，真实纯 DP ε 为 `ln((1−p)(k−1)/p)`。与契约值
`ln(k/p−k+1)` 对比：

| `(p,k)` | 契约 ε（全 k 均匀） | 变体真实 ε（排除自身） | 差值 |
|---|---|---|---|
| (0.3,10) | 3.1918 | 3.0445 | 0.1473 |
| (0.1,10) | 4.5109 | 4.3944 | 0.1164 |
| (0.05,20) | 5.9428 | 5.8889 | 0.0539 |
| (0.5,2) | 1.0986 | 0.0000 | 1.0986 |

该变体在纯 DP 下恰好更私有，契约公式给出的是偏大（保守但失真）的数；但二者
**PMF 与有限阶 RDP 曲线形状不同**，不能据此声称契约事件精确刻画了该机制。
正确做法是拒绝直接套用，按真实 PMF 重新推导或建立独立事件，而不是隐式替换。

---

## 8. 复现方式

独立复算脚本（不导入库代码，从显式 PMF 实现 Rényi 散度，并与库闭式、测试向量
交叉核对）：

```bash
python3 -I rr_adjacency_analysis/recompute_rr.py
```

输出包含：三算法一致性（最大偏差 ~1e-15）、α→∞ 闭式核对、有限阶序关系扫描、
RDP→(ε,δ) 对照、边界行为、特殊桶越界的低估量化。

对真实包的端到端核对（在 `python/dp_accounting` 下）：

```bash
python3 -I - <<'PY'
import sys; sys.path.insert(0, '.')
import numpy as np
from dp_accounting import dp_event, privacy_accountant as pa
from dp_accounting.rdp import rdp_privacy_accountant as rdp
from dp_accounting.pld import pld_privacy_accountant as pld

orders = np.array([1.5, 2.5, 5, 50, 100])
ev = dp_event.RandomizedResponseDpEvent(0.3, 10)
for rel in (pa.NeighboringRelation.REPLACE_SPECIAL, pa.NeighboringRelation.REPLACE_ONE):
    acc = rdp.RdpAccountant(orders, rel).compose(ev)
    print(rel.name, acc.rdp, acc.get_epsilon(1e-6))
try:
    rdp.RdpAccountant(orders, pa.NeighboringRelation.ADD_OR_REMOVE_ONE).compose(ev)
except pa.UnsupportedEventError:
    print('ADD_OR_REMOVE_ONE rejected as expected')
PY
```

---

## 9. 结论

1. **两类声明对应两套不同的真实分布**：REPLACE_ONE 是两个互相倾斜、结构对称的
   `k` 桶 PMF 之差；REPLACE_SPECIAL 是一个倾斜 PMF 与**均匀 PMF**之差，且不对称、
   需取两个散度方向的最大。
2. **特殊记录是输出分布契约**：它是字母表外的虚拟零记录，定义性特征是
   `M(bot)` 在 `k` 桶上均匀；该含义由事件契约与 RDP/PLD 公式共同确立。
3. **上界可发布且可复算**：`ε_one=ln(k/p−k+1)`、
   `ε_special=max(ln(k(1−p)+p),−ln p)`，有限阶 RDP 用 §4 的 logsumexp 闭式；
   `ε_special ≤ ε_one` 有纯 DP 严格证明与 315 组有限阶数值验证。
4. **类别定义与噪声参数共同限定合法性**：`p=0` 非私有、`p=1`/`k=1` 为 NoOp、
   PLD 要求严格端点、邻接关系构造期固定、C++ 不支持 special。
5. **合法事件按既有邻接约定逐阶线性（RDP）/ 分布组合（PLD）累计；
   邻接不符、参数越界、契约错配或无实现依据的声明一律拒绝**，并给出对应的
   正确公式或替代路径，而不是放宽上界勉强接入。

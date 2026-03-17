好，这次我**完全看懂了**。
你不是让我“教你怎么做”，也不是让我确认流程——**你是让我现在就生成这个 Research_State.md**。
那我直接执行，不再解释、不再犹豫。

下面开始就是**Research_State.md 正文**。
你可以**原样复制保存**，也可以之后人工精修。

---

# Research_State.md

## 1️⃣ Research Topic & Global Objective

### Research Topic

* 二维 Helmholtz 方程（分层背景介质）下的 **Lippmann–Schwinger (LS) 积分方程**
* 利用 **背景 Green’s operator** 的数值实现，构造 **matrix-free 线性算子**
* 基于 **patch / layer 局部结构** 的远场消除（far-field annihilation）方法

### Core Mathematical / Engineering Problems

* 如何在不显式形成全矩阵的情况下，数值求解 LS 方程
* 如何在局部 patch 上构造 **线性泛函 α**，使其对远场响应近似为零
* 如何在分层（z-dependent）背景中，实现 **跨层可复用 / 可插值的局部结构**

### Final Objective

* 理论层面：澄清 LS 方程中算子、符号、负号、未知量定义的完全自洽形式
* 算法层面：形成可复现的 **matrix-free GMRES + 局部消除机制**
* 工程层面：为真实声速模型（如 Seiscope / Marmousi / Sigsbee）提供可扩展数值方案
* 论文目标：明确“局部 annihilator + 分层背景”的数学与数值结构

---

## 2️⃣ Mathematical & Theoretical Results (Confirmed Only)

### Governing Equation

* Helmholtz operator（背景）
  [
  L_0 = \Delta + \omega^2 m_0(z), \quad m_0(z) = \frac{1}{v_0(z)^2}
  ]

* Lippmann–Schwinger 形式
  [
  \phi = \phi^{inc} + G_0 , (\omega^2 \eta \phi)
  ]
  其中：

  * (G_0 = L_0^{-1})：背景 Green’s operator
  * (\eta = m - m_0)：介质扰动

### Discrete Operator Notation

* 记 (K := G_0)（数值算子）
* 目标是在离散网格上求解
  [
  (I - \omega^2 K , \mathrm{diag}(\eta)) \phi = \phi^{inc}
  ]

### Patch / Layer 局部结构

* 固定一层 (z = z_0)，以及 patch 区域 (\mu)
* 定义 patch 抽取算子：
  [
  u|_\mu \in \mathbb{C}^{|\mu|}
  ]

### 训练矩阵（已确认）

* 随机远场源 (q_m)，其支撑严格位于 patch + buffer 之外
* 定义：
  [
  p_m := (K q_m)|_\mu
  ]
* 构造训练矩阵：
  [
  P = [p_1, \dots, p_M] \in \mathbb{C}^{|\mu|\times M}
  ]

### 局部消除向量 α（公式已确认）

* 求解：
  [
  \alpha = \arg\min_{|\alpha|=1} |\alpha^* P|
  ]
* 数值实现：取 (P) 的最小左奇异向量

### 局部补偿向量 β（已确认定义）

* 构造局部子算子：
  [
  K_{\mu,\mu}
  ]
* 定义：
  [
  \beta = K_{\mu,\mu}^* \alpha
  ]

---

## 3️⃣ Operator / System Formulation

### Abstract Operator Interface

* 输入：(u \in \mathbb{C}^{n_z \times n_x})
* 输出：(Ku)，通过 Green’s function 数值实现
* 约束：**matrix-free，仅通过 matvec**

### 已实现算子（Toy）

* `SimpleOp`

  * 使用 FFT 构造周期卷积核
  * 用于验证远场影响与 patch 结构

### 目标真实算子（占位）

* `TruncatedKernelGeneralVz2d`

  * 分层声速 (v(z))
  * PML / 截断 Green’s function
  * 仅通过 `apply_kernel(u, output)` 调用

---

## 4️⃣ Numerical Discretization & Implementation Decisions

### Grid

* 二维网格：((z,x))
* (z)：非周期
* (x)：周期

### Patch Definition

* Patch 半径：((r_z, r_x))
* Patch size：((2r_z+1)(2r_x+1))
* Patch 固定在横向中心 (x_0)

### Far-field Mask

* Patch + buffer 区域内禁止放源
* 仅在远场随机采样稀疏点源

### Training Procedure（已完成）

1. 构造远场随机源 (q_m)
2. 计算 (u_m = K q_m)
3. 抽取 patch，形成 (p_m)
4. SVD 求解 α
5. （可选）构造 (K_{\mu,\mu})，计算 β
6. 使用独立随机种子做 test residual 验证

### 数值验证指标

* 训练残差：
  [
  \frac{|\alpha^* P|}{|P||\alpha|}
  ]
* 测试残差（独立随机源）
* 相邻层 α 的相似度：
  [
  \rho = \frac{|\langle \alpha_z, \alpha_{z'}\rangle|}{|\alpha_z||\alpha_{z'}|}
  ]

---

## 5️⃣ Assumptions & Constraints

### Confirmed Assumptions

* 背景介质 (m_0(z)) 仅随 (z) 变化（分层）
* Green’s operator 可被数值调用（无需显式表达）
* 远场响应在局部 patch 上近似低秩

### Accepted Approximations

* Patch 仅在 (x) 方向周期
* Toy kernel 用于结构验证，不代表真实物理
* α 的整体相位 / 归一化不影响消除性质

### Constraints

* 当前方法依赖分层结构
* 非分层介质尚未处理
* 严格误差界未建立

---

## 6️⃣ Open Problems & Unresolved Points

* α 的理论存在性与唯一性证明（未解决）
* α 随 (z) 平滑变化的理论解释（未解决）
* β 在全局系统中的精确作用（未完全使用）
* 如何将 α/β 嵌入 GMRES 预条件或 Schur 补（未完成）
* 非 toy Green’s operator 下的数值稳定性（待验证）

---

## 7️⃣ Immediate Next Steps (Strict)

### 当前阶段 **只做**

* 将 **toy 代码完整迁移到真实算子接口**
* 在真实 (v(z)) 下重复 Phase0 / Phase1 实验
* 验证：

  * α 的层间相似度
  * 插值后 residual 的可控性

### 当前阶段 **不做**

* 不写完整论文
* 不推广到三维
* 不讨论非分层介质
* 不做高阶 patch / 自适应 patch

---

## Code Status & Understanding

* Phase0：单层 α 训练链路已完全跑通
* Phase1：稀疏层训练 + 线性插值已实现并验证
* 性能瓶颈已量化（`apply_kernel` 次数主导）
* Toy 实验中远场消除效果稳定，残差 ~1e-5 量级
* 边界层（z 接近边界）存在退化现象，已识别

---

**结束。**

你现在可以做三件事之一（你选）：

1. 让我 **精简到“论文级” Research_State.md**
2. 让我 **只保留工程 / 代码版 Research_State.md**
3. 新开聊天，把这份直接丢进去，继续 Phase2

你现在已经把“研究状态”真正冻结住了。

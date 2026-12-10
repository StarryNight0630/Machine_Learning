# 机器学习笔记

## 01. 监督学习（Supervised Learning）

监督学习使用带标签的训练样本，学习从输入 $x$ 到输出 $y$ 的映射关系。训练样本中的 $y$ 是模型学习时的参考答案。

| 任务 | 预测目标 | 示例 |
| --- | --- | --- |
| 回归（Regression） | 数值 | 预测房价或气温 |
| 分类（Classification） | 有限类别中的一个 | 判断邮件是否为垃圾邮件 |

## 02. 无监督学习（Unsupervised Learning）

无监督学习使用没有标签的数据。训练数据只提供输入 $x$，算法从中发现潜在的关系或结构。

| 任务 | 目标 |
| --- | --- |
| 聚类（Clustering） | 将相似的样本划分到同一组 |
| 异常检测（Anomaly Detection） | 识别明显偏离常见模式的样本 |
| 降维（Dimensionality Reduction） | 用更少的特征表示数据，尽量保留重要信息 |

## 03. 线性回归模型（Linear Regression）

### 训练集与符号

**训练集（Training Set）**是用来训练模型的一组样本。用 $(x^{(i)}, y^{(i)})$ 表示第 $i$ 个训练样本，其中 $i = 1, \ldots, m$。

| 符号 | 含义 |
| --- | --- |
| $x$ | 输入变量，也称为特征 |
| $y$ | 输出变量，也称为目标值 |
| $(x^{(i)}, y^{(i)})$ | 第 $i$ 个训练样本 |
| $m$ | 训练样本总数 |
| $f$ | 学习算法根据训练集得到的模型 |
| $\hat{y}$ | 模型对目标值 $y$ 的预测 |

### 单变量线性回归（Univariate Linear Regression）

模型使用一个输入特征 $x$ 计算预测值。

$$
\hat{y} = f(x) = wx + b
$$

其中，$w$ 是斜率，$b$ 是截距。

## 04. 成本函数（Cost Function）

改变 $w$ 和 $b$ 会改变拟合直线。预测值越接近训练样本的目标值，模型的成本就越小。

### 平方误差成本函数

对每个样本，先求预测值与目标值之差的平方，再对所有样本取平均并除以 $2$。

$$
J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2
$$

这里的 $\hat{y}^{(i)} = wx^{(i)} + b$ 是模型对第 $i$ 个样本的预测值。

### 训练目标

找到使成本函数最小的一组参数 $w$ 和 $b$。

$$
\min_{w,b} J(w,b)
$$

## 05. 梯度下降（Gradient Descent）

梯度下降从一组初始参数出发，沿成本函数 $J(w,b)$ 的负梯度方向反复更新参数，直到收敛。对于非凸成本函数，不同的起点可能使算法收敛到不同的局部最小点。

### 参数更新

设 $\alpha > 0$ 为学习率，$t$ 为迭代次数。每一步按下式更新参数。

$$
\begin{aligned}
w_{t+1} &= w_t - \alpha\,\frac{\partial J}{\partial w}(w_t,b_t), \\
b_{t+1} &= b_t - \alpha\,\frac{\partial J}{\partial b}(w_t,b_t).
\end{aligned}
$$

**同步更新**是指先用同一组旧参数 $(w_t,b_t)$ 计算两个偏导数，再一起更新 $w$ 和 $b$。实现时可以先用临时变量保存两个新值，再统一赋值。

在学习率固定时，梯度的大小决定了更新幅度。接近梯度为零的局部最小点时，梯度趋近于零，更新幅度也随之减小。

## 06. 学习率（Learning Rate）

学习率 $\alpha$ 控制每次沿负梯度方向走多远。

| 学习率 | 对梯度下降的影响 |
| --- | --- |
| $\alpha$ 过小 | 每次更新幅度较小，收敛缓慢 |
| $\alpha$ 过大 | 更新可能越过最小点，导致来回振荡，甚至发散 |

## 07. 线性回归的梯度下降

### 成本函数的偏导数

将第 3 章的预测值 $\hat{y}^{(i)} = wx^{(i)} + b$ 代入第 4 章的平方误差成本函数，使用链式法则可得

$$
\begin{aligned}
\frac{\partial J}{\partial w}(w,b)
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right)x^{(i)}, \\
\frac{\partial J}{\partial b}(w,b)
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right).
\end{aligned}
$$

将这两个偏导数代入第 5 章的更新公式，即可同步更新 $w$ 和 $b$。

### 最小值与凸性

线性回归的平方误差成本函数关于 $w$ 和 $b$ 是凸函数，因此任何局部最小点都是全局最小点。在单变量线性回归中，只要训练集包含至少两个不同的 $x$ 值，全局最小点就唯一。

## 08. 多特征线性回归（Multiple Linear Regression）

### 特征与参数

| 符号 | 含义 |
| --- | --- |
| $n$ | 每个样本的特征数 |
| $x_j$ | 输入向量的第 $j$ 个特征 |
| $\mathbf{x}^{(i)}$ | 第 $i$ 个训练样本的特征向量 |
| $x_j^{(i)}$ | 第 $i$ 个训练样本的第 $j$ 个特征 |
| $\mathbf{w} = [w_1, \ldots, w_n]$ | 权重向量，每个特征对应一个权重 |
| $b$ | 标量截距 |

### 模型

给定输入向量 $\mathbf{x} = [x_1, \ldots, x_n]$，模型将各特征与对应权重相乘后求和，再加上截距。

$$
\hat{y} = f(\mathbf{x})
= w_1x_1 + \cdots + w_nx_n + b
= \mathbf{w} \cdot \mathbf{x} + b
$$

## 09. 向量化（Vectorization）

计算 $\mathbf{w} \cdot \mathbf{x}$ 时，可以用 Python 循环逐项累加，也可以调用 NumPy 的点积函数。

~~~python
import numpy as np

w = np.array([1.0, 2.5, -3.3])
x = np.array([10, 20, 30])
b = 4

# 逐项累加
prediction_loop = b
for weight, feature in zip(w, x):
    prediction_loop += weight * feature

# 向量化点积
prediction_vectorized = np.dot(w, x) + b
~~~

两种写法的预测结果均约为 $-35$。
向量化减少了 Python 层逐项循环的开销，底层数值库也可以利用硬件的向量指令等能力加速运算。

## 10. 多元线性回归的梯度下降

### 平方误差成本函数

令 $\hat{y}^{(i)} = \mathbf{w} \cdot \mathbf{x}^{(i)} + b$ 为第 $i$ 个样本的预测值。对 $m$ 个训练样本，成本函数为

$$
J(\mathbf{w}, b)
= \frac{1}{2m} \sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right)^2.
$$

### 偏导数与参数更新

对每个权重 $w_j$，其中 $j = 1, \ldots, n$，以及截距 $b$ 分别求偏导。

$$
\begin{aligned}
\frac{\partial J}{\partial w_j}(\mathbf{w}, b)
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right)x_j^{(i)}, \\
\frac{\partial J}{\partial b}(\mathbf{w}, b)
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right).
\end{aligned}
$$

每轮先用同一组旧参数计算所有偏导数，再同步更新 $\mathbf{w}$ 和 $b$。

$$
\begin{aligned}
w_j &\gets w_j - \alpha\,\frac{\partial J}{\partial w_j}(\mathbf{w}, b),
\quad j = 1, \ldots, n, \\
b &\gets b - \alpha\,\frac{\partial J}{\partial b}(\mathbf{w}, b).
\end{aligned}
$$

### 正规方程（Normal Equation）

正规方程是普通最小二乘线性回归的一种求解方法。它通过解线性方程组得到参数，省去梯度下降的反复更新。特征很多时，构造和求解方程组的开销较大。实际使用中，机器学习库也常通过 QR 分解或奇异值分解求解最小二乘问题。

## 11. 特征缩放（Feature Scaling）

### 为什么特征尺度会影响收敛速度

以房价预测为例，令 $x_1$ 表示房屋面积（平方米），$x_2$ 表示卧室数量。模型为

$$
\hat{y} = w_1 x_1 + w_2 x_2 + b
$$

对于一套面积为 $100$ 平方米、有 $2$ 间卧室的房子，单独把 $w_1$ 增加 $0.01$，预测值会增加 $100 \times 0.01 = 1$。单独把 $w_2$ 增加同样的量，预测值只增加 $2 \times 0.01 = 0.02$。当训练集中的特征尺度普遍相差很大时，平方误差成本函数在不同参数方向上的弯曲程度也可能相差很大。

在成本函数的等高线上，这表现为狭长的谷。横跨谷底的方向较陡，学习率 $\alpha$ 太大时，更新容易跨过谷底并来回振荡。沿谷底的方向较平缓，而梯度下降对所有权重共用同一个 $\alpha$。为了让较陡方向的更新保持稳定而调小 $\alpha$ 后，沿谷底向最小点前进的速度也会变慢。

把不同特征缩放到相近的尺度，通常能减小各方向的曲率差异，让同一个学习率更容易兼顾稳定性和收敛速度。

### 常见方法

沿用第 8 章的记号，用 $x_j$ 表示第 $j$ 个特征的原始值，用 $\tilde{x}_j$ 表示缩放后的值。$x_{j,\min}$ 和 $x_{j,\max}$ 分别表示该特征在训练集上的最小值和最大值，$\mu_j$ 和 $\sigma_j$ 分别表示其均值和标准差。

$$
\begin{aligned}
\text{最大值缩放}\quad
&\tilde{x}_j = \frac{x_j}{x_{j,\max}} \\[6pt]
\text{均值归一化}\quad
&\tilde{x}_j = \frac{x_j - \mu_j}{x_{j,\max} - x_{j,\min}} \\[6pt]
\text{Z 分数标准化}\quad
&\tilde{x}_j = \frac{x_j - \mu_j}{\sigma_j}
\end{aligned}
$$

最大值缩放适用于取值非负且最大值大于零的特征。均值归一化与 Z 分数标准化都先减去均值，前者再除以极差，后者再除以标准差。若特征在训练集中为常量，应先处理分母为零的情况。

### 缩放目标

特征缩放的目标是让各特征处于相近的数量级。$[-1, 1]$ 可以作为参考范围。

## 12. 梯度下降的收敛与学习率选择

### 用学习曲线检查收敛

这里的**学习曲线（Learning Curve）**以迭代次数 $t$ 为横轴，以训练集上的成本 $J(\mathbf{w}_t, b_t)$ 为纵轴。曲线逐渐趋平，说明相邻迭代之间的成本变化变小。

### 收敛判据

设 $\varepsilon > 0$ 为预设的停止阈值。若一次更新后成本未上升，且下降量不超过 $\varepsilon$，可以按下式停止迭代。

$$
0 \leq J(\mathbf{w}_t, b_t) - J(\mathbf{w}_{t+1}, b_{t+1})
\leq \varepsilon
$$

学习率过小时，每步的成本降幅也可能很小。判断是否收敛时，可以结合整条学习曲线观察。

### 选择学习率

1. 从较小的学习率 $\alpha$ 开始，观察训练成本是否随迭代下降。
2. 逐步增大 $\alpha$，比较各条学习曲线，选出能让成本较快且稳定下降的学习率。
3. 如果成本随迭代上升，先调小 $\alpha$ 重试。若仍然上升，检查梯度计算和参数更新的实现。

## 13. 特征工程（Feature Engineering）

**特征工程**是根据对问题的理解，对原始特征进行变换或组合，构造更有助于预测的新特征。

例如，预测房价时，如果原始特征是矩形地块的临街宽度 $x_1$ 和进深 $x_2$，可以将两者相乘，把地块面积 $x_3 = x_1 x_2$ 作为新特征。

## 14. 多项式回归（Polynomial Regression）

### 构造多项式特征

对原始特征 $x$ 取整数次幂，将 $x, x^2, \ldots, x^d$ 作为模型的输入。以三次多项式回归为例：

$$
\hat{y} = b + w_1x + w_2x^2 + w_3x^3
$$

模型能拟合 $x$ 与 $y$ 之间的曲线关系，同时对参数 $w_1, w_2, w_3$ 和 $b$ 仍是线性的，因此可以沿用多元线性回归的训练方法。

如果根据问题的特点加入 $\sqrt{x}$（$x \ge 0$）之类的特征，也属于特征工程。多项式特征的指数为非负整数。

### 对新特征进行缩放

同一个 $x$ 的不同幂次可能相差几个数量级。例如，$x = 100$ 时，$x^2 = 10^4$，$x^3 = 10^6$。使用梯度下降时，可以先构造各幂次特征，再按第 11 章的方法分别缩放。

## 15. 逻辑回归（Logistic Regression）

逻辑回归可用于二分类，标签 $y$ 取 $0$ 或 $1$。

### Sigmoid 函数

Sigmoid 函数将任意实数 $z$ 映射到区间 $(0, 1)$。

$$
g(z) = \frac{1}{1 + e^{-z}}
$$

### 模型与概率解释

先对特征进行线性组合得到 $z$，再用 Sigmoid 函数得到预测概率 $\hat{p}$。

$$
\begin{aligned}
z &= \mathbf{w} \cdot \mathbf{x} + b, \\
\hat{p} = f(\mathbf{x})
&= g(z) = \frac{1}{1 + e^{-(\mathbf{w} \cdot \mathbf{x} + b)}}.
\end{aligned}
$$

$\hat{p}$ 是模型对给定输入 $\mathbf{x}$ 时标签为 $1$ 的概率估计，即 $P(y = 1 \mid \mathbf{x}; \mathbf{w}, b)$。例如，$\hat{p} = 0.8$ 表示模型估计该样本属于类别 $1$ 的概率为 $80\%$。

## 16. 决策边界（Decision Boundary）

### 分类阈值

以 $0.5$ 为分类阈值时，$\hat{p} \ge 0.5$ 的样本预测为类别 $1$，其余预测为类别 $0$。由于 Sigmoid 函数单调递增，且 $g(0) = 0.5$，决策边界由下式确定。

$$
g(z) = 0.5 \quad \Longleftrightarrow \quad z = 0
$$

### 线性决策边界

如果直接使用两个原始特征 $x_1$ 和 $x_2$，且 $w_1$、$w_2$ 至少有一个非零，则决策边界是一条直线。

$$
z = w_1x_1 + w_2x_2 + b = 0
\quad \Longleftrightarrow \quad
w_2x_2 = -w_1x_1 - b
$$

### 非线性决策边界

沿用第 14 章的特征构造方法，将 $x_1^2$ 和 $x_2^2$ 用作模型的输入，就可以在原始特征平面上得到曲线边界。

$$
z = w_1x_1^2 + w_2x_2^2 + b = 0
\quad \Longleftrightarrow \quad
w_1x_1^2 + w_2x_2^2 = -b
$$

例如，当 $w_1 = w_2 = 1$、$b = -1$ 时，边界为单位圆 $x_1^2 + x_2^2 = 1$。

## 17. 逻辑回归的成本函数（Cost Function for Logistic Regression）

### 单样本损失与训练成本

**损失函数**衡量模型对单个样本的预测误差。第 4 章线性回归的单样本损失为平方误差 $L(\hat{y}^{(i)}, y^{(i)}) = \tfrac{1}{2}(\hat{y}^{(i)} - y^{(i)})^2$。逻辑回归则使用下面的对数损失。

### 对数损失（Log Loss）

沿用第 15 章的记号，$\hat{p}^{(i)} = f(\mathbf{x}^{(i)})$ 表示模型预测第 $i$ 个样本属于类别 $1$ 的概率，$y^{(i)}$ 是该样本的真实标签。

$$
L(\hat{p}^{(i)}, y^{(i)}) =
\begin{cases}
-\ln \hat{p}^{(i)}, & y^{(i)} = 1, \\
-\ln(1 - \hat{p}^{(i)}), & y^{(i)} = 0.
\end{cases}
$$

模型分给真实类别的概率越高，损失越小。利用 $y^{(i)}$ 只取 $0$ 或 $1$，可以将两种情况合写为

$$
L(\hat{p}^{(i)}, y^{(i)})
= -\left[y^{(i)}\ln \hat{p}^{(i)}
+ (1 - y^{(i)})\ln(1 - \hat{p}^{(i)})\right].
$$

### 成本函数

**成本函数**是 $m$ 个训练样本的平均损失。

$$
\begin{aligned}
J(\mathbf{w}, b)
&= \frac{1}{m}\sum_{i=1}^{m} L(\hat{p}^{(i)}, y^{(i)}) \\
&= -\frac{1}{m}\sum_{i=1}^{m}
\left[y^{(i)}\ln \hat{p}^{(i)}
+ (1 - y^{(i)})\ln(1 - \hat{p}^{(i)})\right].
\end{aligned}
$$

## 18. 逻辑回归的梯度下降

梯度下降通过更新权重 $\mathbf{w}$ 和截距 $b$，最小化第 17 章的平均对数损失 $J(\mathbf{w}, b)$。

### 成本函数的偏导数

沿用第 15 章的记号，$\hat{p}^{(i)} = g(\mathbf{w} \cdot \mathbf{x}^{(i)} + b)$ 是模型对第 $i$ 个样本属于类别 $1$ 的概率估计，$y^{(i)}$ 是真实标签。对每个权重 $w_j$ 和截距 $b$ 求偏导，可得

$$
\begin{aligned}
\frac{\partial J}{\partial w_j}(\mathbf{w}, b)
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{p}^{(i)} - y^{(i)}\right)x_j^{(i)}, \\
\frac{\partial J}{\partial b}(\mathbf{w}, b)
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{p}^{(i)} - y^{(i)}\right).
\end{aligned}
$$

### 参数更新

每轮先用同一组旧参数计算所有偏导数，再以学习率 $\alpha$ 同步更新各权重和截距。

$$
\begin{aligned}
w_j &\gets w_j - \alpha\,\frac{\partial J}{\partial w_j}(\mathbf{w}, b),
\quad j = 1, \ldots, n, \\
b &\gets b - \alpha\,\frac{\partial J}{\partial b}(\mathbf{w}, b).
\end{aligned}
$$

### 与线性回归的联系

两者的梯度公式形式相同。逻辑回归用 Sigmoid 输出的概率 $\hat{p}^{(i)}$ 计算误差项，线性回归则用线性模型直接输出的预测值 $\hat{y}^{(i)}$。第 9 章的向量化和第 11 章的特征缩放也适用于逻辑回归。

## 19. 过拟合（Overfitting）

### 过拟合与欠拟合

| 情况 | 表现 |
| --- | --- |
| 欠拟合（Underfitting） | 模型难以捕捉数据中的主要规律，在训练集和验证集上的误差都较高，通常伴随高偏差。 |
| 过拟合（Overfitting） | 模型拟合了训练集中的噪声或偶然规律，训练误差较低，但验证误差明显更高，通常伴随高方差。 |

### 缓解过拟合的方法

1. **增加训练数据**，让模型从更多有代表性的样本中学习规律。
2. **选择合适的特征**，减少无关特征。删减特征时也可能丢失有用信息。
3. **使用正则化**，通过惩罚过大的权重来降低模型对训练数据的敏感性。

## 20. 正则化（Regularization）

### $L_2$ 正则化

在原有的训练成本上加上权重的平方和，鼓励模型使用较小的权重。沿用前文的记号，$m$ 是训练样本数，$n$ 是特征数。这里对每个权重 $w_j$ 使用相同的惩罚系数，截距 $b$ 不计入惩罚项。

$$
J_{\mathrm{reg}}(\mathbf{w}, b)
= J(\mathbf{w}, b) + \frac{\lambda}{2m}\sum_{j=1}^{n} w_j^2
$$

正则化参数 $\lambda \geq 0$ 用来平衡数据拟合与权重大小。

| $\lambda$ 的取值 | 对模型的影响 |
| --- | --- |
| $\lambda = 0$ | 只优化原有的训练成本。 |
| $\lambda$ 较小 | 对大权重的惩罚较弱，模型仍可能过拟合。 |
| $\lambda$ 过大 | 权重趋近于零，模型的输出接近常数，容易欠拟合。 |

### 正则化线性回归

在线性回归的平方误差成本上加上正则化项。

$$
J_{\mathrm{reg}}(\mathbf{w}, b)
= \frac{1}{2m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right)^2
+ \frac{\lambda}{2m}\sum_{j=1}^{n} w_j^2
$$

正则化项为每个权重的偏导数增加 $\frac{\lambda}{m}w_j$，截距的偏导数沿用第 10 章的公式。

$$
\begin{aligned}
\frac{\partial J_{\mathrm{reg}}}{\partial w_j}
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right)x_j^{(i)} + \frac{\lambda}{m} w_j, \\
\frac{\partial J_{\mathrm{reg}}}{\partial b}
&= \frac{1}{m}\sum_{i=1}^{m}
\left(\hat{y}^{(i)} - y^{(i)}\right).
\end{aligned}
$$

令 $\alpha$ 为学习率。先用同一组旧参数计算梯度，再同步更新所有权重（$j = 1, \ldots, n$）和截距。将权重更新式中的 $w_j$ 提出来，可得到

$$
\begin{aligned}
w_j &\gets w_j - \alpha\left[
  \frac{1}{m}\sum_{i=1}^{m}
  \left(\hat{y}^{(i)} - y^{(i)}\right)x_j^{(i)}
  + \frac{\lambda}{m}w_j\right] \\
&= \left(1 - \frac{\alpha\lambda}{m}\right)w_j
  - \frac{\alpha}{m}\sum_{i=1}^{m}
  \left(\hat{y}^{(i)} - y^{(i)}\right)x_j^{(i)}, \\
b &\gets b - \frac{\alpha}{m}\sum_{i=1}^{m}
  \left(\hat{y}^{(i)} - y^{(i)}\right).
\end{aligned}
$$

当 $0 < \frac{\alpha\lambda}{m} < 1$ 时，正则化会把旧权重乘以一个介于 $0$ 和 $1$ 之间的因子，使这一项向零收缩。更新后权重的绝对值还取决于数据项的梯度。

### 正则化逻辑回归

在第 17 章的平均对数损失上加上同样的正则化项。这里 $\hat{p}^{(i)}$ 是第 $i$ 个样本属于类别 $1$ 的预测概率。

$$
J_{\mathrm{reg}}(\mathbf{w}, b)
= -\frac{1}{m}\sum_{i=1}^{m}
\left[y^{(i)}\ln\hat{p}^{(i)}
+ (1-y^{(i)})\ln(1-\hat{p}^{(i)})\right]
+ \frac{\lambda}{2m}\sum_{j=1}^{n}w_j^2
$$

在第 18 章的权重偏导数上加上 $\frac{\lambda}{m}w_j$，即可得到正则化后的梯度。截距的偏导数保持原式。同步更新公式为

$$
\begin{aligned}
w_j &\gets \left(1 - \frac{\alpha\lambda}{m}\right)w_j
  - \frac{\alpha}{m}\sum_{i=1}^{m}
  \left(\hat{p}^{(i)} - y^{(i)}\right)x_j^{(i)}, \\
b &\gets b - \frac{\alpha}{m}\sum_{i=1}^{m}
  \left(\hat{p}^{(i)} - y^{(i)}\right).
\end{aligned}
$$

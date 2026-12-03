# imgstitchseam

## 题面（可直接粘贴）

接缝查找（重叠区代价 + 动态规划 + 多图拼接）。约束：必须用动态规划在重叠区找最小代价接缝，代价与暴力枚举路径最优一致（宽度 ≤10 时，≤1e-12）；接缝必须 8 连通且每列恰好一条（逐列可测）；接缝两侧像素来自不同图且拼接后无重复像素（可测）；三图拼接必须按重叠顺序链式求解（≤1e-12）；100 万像素不超过 900 ms；非法重叠宽度与非法图数可区分报错。 工作目录为仓库内的 imgstitchseam/。 验收：cd imgstitchseam && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgstitchseam && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

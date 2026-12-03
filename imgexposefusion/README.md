# imgexposefusion

## 题面（可直接粘贴）

曝光融合（多曝光权重 + 金字塔融合）。约束：必须按曝光适度与对比度构造权重并归一（≤1e-12），融合后无过曝/欠曝像素（可测）；必须用拉普拉斯金字塔逐带融合（层数 = floor(log2(min))+1，≤1e-12）；全等输入融合后与输入一致（≤1e-9）；融合结果与逐像素加权平均的差异随层数增加单调下降（可测）；100 万像素不超过 900 ms；非法曝光数与非法层数可区分报错。 工作目录为仓库内的 imgexposefusion/。 验收：cd imgexposefusion && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgexposefusion && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

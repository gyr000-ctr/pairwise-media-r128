# imghisttrans

## 题面（可直接粘贴）

直方图变换（分段线性映射 + 分位约束）。约束：必须用分位点构造分段线性映射表，映射后各分位点位置与参考分位点差 ≤1e-6；映射必须单调且分段连续（≤1e-12）；分位点数为 1 时必须退化为线性拉伸（可测）；分位点增加时映射残差单调下降；100 万像素不超过 700 ms；非法分位点数与非法分位顺序可区分报错。 工作目录为仓库内的 imghisttrans/。 验收：cd imghisttrans && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghisttrans && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

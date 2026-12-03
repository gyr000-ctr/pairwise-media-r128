# imgtontransfer

## 题面（可直接粘贴）

色调迁移（色调曲线匹配 + 直方图约束）。约束：必须构建源与参考的累积分布并做单调映射，映射后直方图与参考的累计差 ≤1e-6；映射必须单调不减（≤1e-12）；参考与源相同时必须恒等（≤1e-9）；映射曲线必须经过两个端点（≤1e-6）；100 万像素不超过 700 ms；非法直方图与非法分位可区分报错。 工作目录为仓库内的 imgtontransfer/。 验收：cd imgtontransfer && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgtontransfer && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

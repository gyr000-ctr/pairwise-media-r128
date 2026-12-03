# imgrectify

## 题面（可直接粘贴）

透视校正（四角检测 + 单应 + 反向映射）。约束：必须从图像中检测四角并求解单应，检测角点与真值差 ≤1 像素（可测）；单应必须重投影误差 ≤1e-6 且可逆；校正后四角映射到矩形角点（≤1e-6）；反向映射必须用双线性插值（≤1e-6）；100 万像素不超过 900 ms；非法角点顺序与非法输出尺寸可区分报错。 工作目录为仓库内的 imgrectify/。 验收：cd imgrectify && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgrectify && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

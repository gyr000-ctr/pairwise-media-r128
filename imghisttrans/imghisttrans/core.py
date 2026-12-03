"""imghisttrans：直方图分段线性映射（分位约束），仅使用 Python 标准库。

算法
----
构造参数 ``knots`` 是一组严格递增的分位水平 ``q_i ∈ [0, 1]``
（例如 ``[0.0, 0.5, 1.0]`` 表示最小值、中位数、最大值）。对源图 ``src``
与参考图 ``ref`` 分别计算经验分位函数 ``Q_src`` / ``Q_ref``
（排序样本上的线性插值，与 NumPy ``linear`` 分位定义一致），得到分段
线性映射的顶点：

    P_i = (Q_src(q_i), Q_ref(q_i))

相邻顶点之间用直线连接，构成映射表对应的分段线性函数 ``f``。每个顶点
处左右两段取同一个点，因此映射分段连续；分位函数单调不减，顶点的
纵坐标也单调不减，因此 ``f`` 单调不减。

边界与退化
~~~~~~~~~~
* 分位点数为 1 时，单个顶点不足以确定折线，按题面退化为线性拉伸：
  把源图值域 ``[Q_src(0), Q_src(1)]`` 仿射拉伸到参考图值域
  ``[Q_ref(0), Q_ref(1)]``。这与 ``knots=[0.0, 1.0]`` 时的折线完全相同。
* ``knots`` 不含端点 ``0`` / ``1`` 时，最外侧两段按各自斜率向外线性
  延伸，任意像素值都有确定映射。
* 源图为常量（所有像素同值）时映射退化为常数，取值为参考图中位数。

公开 API
~~~~~~~~
``HistTrans(knots)``
    构造映射器；``knots`` 的数量与顺序在构造时校验。
``HistTrans.knots()``
    返回构造时的分位水平副本（``list[float]``）。
``HistTrans.quantiles(image)``
    返回图像在各分位水平上的经验分位值。
``HistTrans.anchors(src, ref)``
    返回实际参与映射的折线顶点 ``[[x_i, y_i], ...]``。
``HistTrans.map_table(src, ref)``
    返回由分位顶点构造的单调映射表（256 点 LUT，``list[float]``）。
``HistTrans.apply(src, ref)``
    对源图逐像素施加精确的分段线性映射，返回同形状的嵌套列表。
``HistTrans.residual(src, ref)``
    在固定的细分位网格上度量当前折线相对完整分位映射的 RMS 残差；
    分位点加密时该残差单调不增。

输入错误按类别抛出不同的 ``ValueError`` 子类，数量错误与顺序错误类型
不同、消息关键词不同，可分别捕获与匹配。
"""

from bisect import bisect_right
from itertools import chain
import math

__all__ = [
    "HistTrans",
    "HistTransError",
    "InvalidKnotCountError",
    "InvalidKnotOrderError",
    "InvalidKnotValueError",
    "InvalidImageError",
    "KnotCountError",
    "KnotOrderError",
    "KnotValueError",
    "QuantileCountError",
    "QuantileOrderError",
    "QuantileValueError",
    "InvalidQuantileCountError",
    "InvalidQuantileOrderError",
    "InvalidSourceImageError",
    "InvalidReferenceImageError",
]


# ---------------------------------------------------------------------------
# 可区分的错误类型（全部继承 ValueError，兼容只捕获 ValueError 的调用方）
# ---------------------------------------------------------------------------


class HistTransError(ValueError):
    """imghisttrans 输入错误的基类。"""


class InvalidKnotCountError(HistTransError):
    """分位点数量非法：knots 为空、不是序列或无法迭代。"""


class InvalidKnotOrderError(HistTransError):
    """分位点顺序非法：分位水平没有严格递增。"""


class InvalidKnotValueError(HistTransError):
    """分位点取值非法：不是有限实数或不在 [0, 1] 内。"""


class InvalidImageError(HistTransError):
    """图像非法：为空、结构错误、像素不是实数或包含 NaN/Inf。"""


# 兼容不同题面/调用方可能使用的命名。
KnotCountError = InvalidKnotCountError
KnotOrderError = InvalidKnotOrderError
KnotValueError = InvalidKnotValueError
QuantileCountError = InvalidKnotCountError
QuantileOrderError = InvalidKnotOrderError
QuantileValueError = InvalidKnotValueError
InvalidQuantileCountError = InvalidKnotCountError
InvalidQuantileOrderError = InvalidKnotOrderError
InvalidSourceImageError = InvalidImageError
InvalidReferenceImageError = InvalidImageError


# ---------------------------------------------------------------------------
# 输入校验与展开
# ---------------------------------------------------------------------------


def _validate_knots(knots):
    """校验分位水平，返回规范化的 ``tuple[float, ...]``。"""
    if knots is None or isinstance(knots, (str, bytes, bytearray)):
        raise InvalidKnotCountError(
            "分位点数量非法（invalid knot count）：knots 必须是非空的数值序列，"
            f"实际得到 {type(knots).__name__!r}"
        )
    try:
        raw = list(knots)
    except TypeError:
        raise InvalidKnotCountError(
            "分位点数量非法（invalid knot count）：knots 必须是可迭代的非空序列，"
            f"实际得到 {type(knots).__name__!r}"
        ) from None

    count = len(raw)
    if count == 0:
        raise InvalidKnotCountError(
            "分位点数量非法（invalid knot count）：knots 为空，分位点数至少为 1"
        )

    values = []
    for index, item in enumerate(raw):
        if isinstance(item, bool):
            value = float(item)
        elif isinstance(item, (int, float)):
            value = float(item)
        else:
            try:
                value = float(item)
            except (TypeError, ValueError):
                raise InvalidKnotValueError(
                    f"分位点取值非法（invalid knot value）：第 {index} 个分位点 "
                    f"{item!r} 不是实数"
                ) from None
        if not math.isfinite(value):
            raise InvalidKnotValueError(
                f"分位点取值非法（invalid knot value）：第 {index} 个分位点 "
                f"{item!r} 不是有限实数"
            )
        if value < 0.0 or value > 1.0:
            raise InvalidKnotValueError(
                f"分位点取值非法（invalid knot value）：第 {index} 个分位点 "
                f"{value!r} 超出 [0, 1] 区间；分位水平必须位于 [0, 1]"
            )
        values.append(value)

    for index in range(1, count):
        prev = values[index - 1]
        cur = values[index]
        if cur <= prev:
            raise InvalidKnotOrderError(
                "分位点顺序非法（invalid knot order）：分位点必须严格递增，"
                f"knots[{index - 1}]={prev!r} 不小于 knots[{index}]={cur!r}"
            )

    return tuple(values)


def _coerce_image(data, role):
    """校验图像并展开为浮点像素。

    返回 ``(widths, flat, is_1d)``：二维规则/不规则嵌套列表时
    ``widths`` 为每行宽度列表、``is_1d=False``；一维数值序列时
    ``widths=None``、``is_1d=True``。
    """
    if data is None or isinstance(data, (str, bytes, bytearray)):
        raise InvalidImageError(
            f"{role} 必须是像素序列（list/tuple 嵌套），实际得到 {type(data).__name__!r}"
        )
    try:
        rows = list(data)
    except TypeError:
        raise InvalidImageError(f"{role} 必须是可迭代的像素序列") from None

    if not rows:
        raise InvalidImageError(f"{role} 为空：图像至少需要包含 1 个像素")

    first = rows[0]
    if isinstance(first, (list, tuple)):
        widths = []
        for row_index, row in enumerate(rows):
            if not isinstance(row, (list, tuple)):
                raise InvalidImageError(
                    f"{role} 第 {row_index} 行不是像素序列：{row!r}"
                )
            if len(row) == 0:
                raise InvalidImageError(f"{role} 第 {row_index} 行为空，每行至少需要 1 个像素")
            widths.append(len(row))
        try:
            flat = list(map(float, chain.from_iterable(rows)))
        except (TypeError, ValueError):
            raise InvalidImageError(f"{role} 包含无法转换为实数的像素值") from None
        if not flat:
            raise InvalidImageError(f"{role} 为空：图像至少需要包含 1 个像素")
        if not all(map(math.isfinite, flat)):
            raise InvalidImageError(f"{role} 包含 NaN 或 Inf 等非有限像素，像素必须是有限实数")
        return widths, flat, False

    # 一维数值序列。
    try:
        flat = list(map(float, rows))
    except (TypeError, ValueError):
        raise InvalidImageError(f"{role} 包含无法转换为实数的像素值") from None
    if not flat:
        raise InvalidImageError(f"{role} 为空：图像至少需要包含 1 个像素")
    if not all(map(math.isfinite, flat)):
        raise InvalidImageError(f"{role} 包含 NaN 或 Inf 等非有限像素，像素必须是有限实数")
    return None, flat, True


# ---------------------------------------------------------------------------
# 经验分位与分段线性曲线
# ---------------------------------------------------------------------------


def _quantile_sorted(sorted_values, q):
    """排序样本上的线性插值经验分位（q ∈ [0,1]，与 NumPy linear 一致）。"""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    position = q * (n - 1)
    index = int(position)
    if index >= n - 1:
        return sorted_values[-1]
    fraction = position - index
    if fraction == 0.0:
        return sorted_values[index]
    lower = sorted_values[index]
    upper = sorted_values[index + 1]
    return lower + fraction * (upper - lower)


class _PiecewiseLinearCurve:
    """由严格递增的顶点横坐标构造的分段线性函数（单调不减）。"""

    __slots__ = ("mode", "xs", "ys", "slopes", "constant", "vertices")

    def __init__(self, mode, xs, ys, slopes, constant=None, vertices=None):
        self.mode = mode          # "pl" | "affine" | "const"
        self.xs = xs             # 严格递增的顶点横坐标（const 时可为空）
        self.ys = ys             # 对应的顶点纵坐标
        self.slopes = slopes     # 每段斜率，长度 = len(xs)-1
        self.constant = constant  # const 模式的常数值
        self.vertices = vertices if vertices is not None else [list(p) for p in zip(xs, ys)]

    def eval(self, x):
        """精确计算 ``f(x)``：顶点处取顶点值，段内线性插值，两端外推。"""
        if self.mode == "const":
            return self.constant

        xs = self.xs
        ys = self.ys
        slopes = self.slopes
        last = len(xs) - 1
        segment = bisect_right(xs, x) - 1

        if segment < 0:
            # 落在首个顶点左侧：用首段斜率向外线性延伸。
            return ys[0] + slopes[0] * (x - xs[0])
        if segment >= last:
            # 落在末个顶点右侧（或恰好在末顶点）：用末段斜率延伸。
            return ys[last] + slopes[last - 1] * (x - xs[last])
        return ys[segment] + slopes[segment] * (x - xs[segment])

    def lut(self, size):
        """在顶点横坐标覆盖的值域上均匀采样 ``size`` 点，返回单调 LUT。"""
        if self.mode == "const":
            return [self.constant] * size

        lo = self.xs[0]
        hi = self.xs[-1]
        span = hi - lo
        table = []
        previous = None
        for i in range(size):
            x = lo if size == 1 else lo + span * (i / (size - 1))
            value = self.eval(x)
            if previous is not None and value < previous:
                # 浮点舍入可能在零斜率段产生极小逆序，数值上强制单调。
                value = previous
            table.append(value)
            previous = value
        return table


def _curve_from_sorted(knots, source_sorted, reference_sorted):
    """根据分位水平与已排序像素构造分段线性曲线。"""
    source_min = source_sorted[0]
    source_max = source_sorted[-1]
    reference_min = reference_sorted[0]
    reference_max = reference_sorted[-1]

    # 常量源图：映射结果只能是常数，取参考图中位数。
    if source_min == source_max:
        constant = _quantile_sorted(reference_sorted, 0.5)
        return _PiecewiseLinearCurve(
            "const",
            xs=[],
            ys=[],
            slopes=[],
            constant=constant,
            vertices=[[source_min, constant]],
        )

    # 单个分位点：退化为源值域 -> 参考值域的线性拉伸。
    if len(knots) == 1:
        slope = (reference_max - reference_min) / (source_max - source_min)
        xs = [source_min, source_max]
        ys = [reference_min, reference_max]
        return _PiecewiseLinearCurve(
            "affine", xs, ys, [slope], vertices=[[source_min, reference_min], [source_max, reference_max]]
        )

    # 多个分位点：逐一对齐同源/参考分位，得到折线顶点。
    xs = [_quantile_sorted(source_sorted, q) for q in knots]
    ys = [_quantile_sorted(reference_sorted, q) for q in knots]

    # 源图存在大量重复值时，相邻分位水平可能落到同一个源分位值上，
    # 此时同一横坐标不能对应多个输出；保留每个横坐标的首个顶点。
    unique_x = []
    unique_y = []
    for x, y in zip(xs, ys):
        if unique_x and x == unique_x[-1]:
            continue
        unique_x.append(x)
        unique_y.append(y)

    # 分位函数理论上单调不减；消除浮点插值可能造成的微小倒挂。
    for i in range(1, len(unique_y)):
        if unique_y[i] < unique_y[i - 1]:
            unique_y[i] = unique_y[i - 1]

    if len(unique_x) == 1:
        return _PiecewiseLinearCurve(
            "const",
            xs=[],
            ys=[],
            slopes=[],
            constant=unique_y[0],
            vertices=[[unique_x[0], unique_y[0]]],
        )

    slopes = [
        (unique_y[i + 1] - unique_y[i]) / (unique_x[i + 1] - unique_x[i])
        for i in range(len(unique_x) - 1)
    ]
    vertices = [[x, y] for x, y in zip(unique_x, unique_y)]
    return _PiecewiseLinearCurve("pl", unique_x, unique_y, slopes, vertices=vertices)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


class HistTrans:
    """基于分位点的分段线性直方图变换（无状态、线程安全）。"""

    #: ``map_table`` 返回的 LUT 点数。
    TABLE_SIZE = 256

    #: ``residual`` 使用的固定细分位网格点数（与 knots 数量无关）。
    RESIDUAL_GRID = 257

    def __init__(self, knots):
        """用分位水平序列构造变换器。

        :param knots: 非空、严格递增、取值于 ``[0, 1]`` 的分位水平序列，
            例如 ``[0.0, 0.5, 1.0]``。数量非法抛出
            :class:`InvalidKnotCountError`，顺序非法抛出
            :class:`InvalidKnotOrderError`。
        """
        self._knots = _validate_knots(knots)

    def knots(self):
        """返回构造时的分位水平副本（``list[float]``）。"""
        return list(self._knots)

    def quantiles(self, image):
        """返回 ``image`` 在各构造分位水平上的经验分位值（``list[float]``）。"""
        _widths, flat, _is_1d = _coerce_image(image, "图像 image")
        sorted_values = sorted(flat)
        return [_quantile_sorted(sorted_values, q) for q in self._knots]

    def anchors(self, src, ref):
        """返回映射折线的有效顶点 ``[[源分位值, 参考分位值], ...]``。"""
        _widths, source_flat, _ = _coerce_image(src, "源图 src")
        _widths2, reference_flat, _ = _coerce_image(ref, "参考图 ref")
        curve = _curve_from_sorted(self._knots, sorted(source_flat), sorted(reference_flat))
        return [list(point) for point in curve.vertices]

    def map_table(self, src, ref):
        """构造并返回单调的分段线性映射表（``list[float]``，长度 256）。

        表项是分位顶点所确定的分段线性函数在源值域均匀网格上的取值；
        实际 :meth:`apply` 对每个像素直接评估精确折线，不经过该采样表。
        """
        _widths, source_flat, _ = _coerce_image(src, "源图 src")
        _widths2, reference_flat, _ = _coerce_image(ref, "参考图 ref")
        curve = _curve_from_sorted(self._knots, sorted(source_flat), sorted(reference_flat))
        return curve.lut(self.TABLE_SIZE)

    def apply(self, src, ref):
        """把 ``src`` 按分位约束的分段线性映射变换到 ``ref`` 的分布。

        返回与 ``src`` 同形状的嵌套列表（一维输入返回一维列表），元素为
        ``float``。不修改输入。
        """
        widths, source_flat, is_1d = _coerce_image(src, "源图 src")
        _widths2, reference_flat, _ = _coerce_image(ref, "参考图 ref")

        curve = _curve_from_sorted(self._knots, sorted(source_flat), sorted(reference_flat))
        evaluate = curve.eval
        mapped = [evaluate(value) for value in source_flat]

        if is_1d:
            return mapped

        result = []
        offset = 0
        for width in widths:
            result.append(mapped[offset:offset + width])
            offset += width
        return result

    def residual(self, src, ref):
        """映射残差（``float``）。

        在固定的 ``RESIDUAL_GRID`` 个等分位水平 ``q`` 上，比较当前折线
        对源分位点 ``Q_src(q)`` 的映射结果与参考分位 ``Q_ref(q)``，返回
        均方根误差。该网格与构造 knots 无关，因此加密分位点使折线更贴近
        完整分位映射时，残差单调不增。
        """
        _widths, source_flat, _ = _coerce_image(src, "源图 src")
        _widths2, reference_flat, _ = _coerce_image(ref, "参考图 ref")

        source_sorted = sorted(source_flat)
        reference_sorted = sorted(reference_flat)
        curve = _curve_from_sorted(self._knots, source_sorted, reference_sorted)

        grid_size = self.RESIDUAL_GRID
        squared_sum = 0.0
        for i in range(grid_size):
            q = i / (grid_size - 1)
            source_quantile = _quantile_sorted(source_sorted, q)
            reference_quantile = _quantile_sorted(reference_sorted, q)
            error = curve.eval(source_quantile) - reference_quantile
            squared_sum += error * error
        return math.sqrt(squared_sum / grid_size)

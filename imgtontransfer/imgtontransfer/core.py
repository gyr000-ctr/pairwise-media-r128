"""imgtontransfer 核心 API（色调曲线匹配 + 直方图约束，仅标准库）。

色调迁移流程：
1. 分别统计源图与参考图的直方图，并构建累积分布函数（CDF）；
2. 通过 CDF 匹配构造单调不减的色调映射曲线（两端固定为 0 与 1）；
3. 用该曲线对源图像素做插值映射，使映射后的直方图逼近参考图。
"""

import math

__all__ = ["TonTransfer", "HistogramError", "QuantileError"]


class HistogramError(ValueError):
    """非法直方图 / 非法图像数据（空数据、非数值、NaN、越界等）。"""


class QuantileError(ValueError):
    """非法分位（分位参数不在 [0, 1] 或不是有限数值）。"""


def _validate_image(img, name):
    """校验图像为「非空二维数值序列，像素值 ∈ [0, 1] 且有限」。"""
    if img is None or isinstance(img, (str, bytes)):
        raise HistogramError("%s 必须是非空二维数值序列" % name)
    try:
        rows = list(img)
    except TypeError:
        raise HistogramError("%s 必须是非空二维数值序列" % name)
    if not rows:
        raise HistogramError("%s 不能为空" % name)
    for row in rows:
        if row is None or isinstance(row, (str, bytes)):
            raise HistogramError("%s 的每一行必须是非空数值序列" % name)
        try:
            vals = list(row)
        except TypeError:
            raise HistogramError("%s 的每一行必须是非空数值序列" % name)
        if not vals:
            raise HistogramError("%s 的行不能为空" % name)
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise HistogramError("%s 含有非数值像素: %r" % (name, v))
            if math.isnan(v) or math.isinf(v):
                raise HistogramError("%s 含有非有限像素: %r" % (name, v))
            if v < 0.0 or v > 1.0:
                raise HistogramError("%s 像素越界（须在 [0, 1]）: %r" % (name, v))
    return rows


class TonTransfer:
    """基于直方图 CDF 匹配的色调迁移器。"""

    def __init__(self, bins):
        """构造：bins 为直方图分桶数，必须是正整数。"""
        if isinstance(bins, bool) or not isinstance(bins, int):
            raise ValueError("bins 必须是正整数，得到: %r" % (bins,))
        if bins <= 0:
            raise ValueError("bins 必须是正整数，得到: %r" % (bins,))
        self.bins = bins

    # ---- 直方图 / 累积分布 ----

    def _histogram(self, img):
        """统计图像直方图（长度为 bins 的整数计数列表）。"""
        n = self.bins
        hist = [0] * n
        scale = n  # 像素 1.0 归入最后一桶
        for row in img:
            for v in row:
                i = int(v * scale)
                if i >= n:
                    i = n - 1
                hist[i] += 1
        return hist

    def cdf(self, img):
        """返回图像的累积分布函数（长度为 bins、单调不减、末值为 1.0 的列表）。"""
        rows = _validate_image(img, "img")
        hist = self._histogram(rows)
        total = 0
        for h in hist:
            total += h
        if total <= 0:
            raise HistogramError("直方图总计数为零")
        out = []
        acc = 0
        inv = 1.0 / total
        for h in hist:
            acc += h
            out.append(acc * inv)
        out[-1] = 1.0  # 消除浮点累计误差，保证端点精确
        return out

    def quantile(self, img, q):
        """返回图像 CDF 的 q 分位（q ∈ [0, 1]），结果 ∈ [0, 1]。"""
        if isinstance(q, bool) or not isinstance(q, (int, float)):
            raise QuantileError("分位必须是数值，得到: %r" % (q,))
        if math.isnan(q) or math.isinf(q) or q < 0.0 or q > 1.0:
            raise QuantileError("分位必须在 [0, 1] 内，得到: %r" % (q,))
        c = self.cdf(img)
        n = self.bins
        if n == 1:
            return 0.0
        for j, cv in enumerate(c):
            if cv >= q:
                return j / (n - 1)
        return 1.0

    # ---- 色调映射曲线 ----

    def curve(self, src, ref):
        """构造把 src 色调映射到 ref 色调的单调不减曲线。

        返回长度为 bins 的列表，curve[i] 表示源桶 i（x = i/(bins-1)）
        映射后的色调值。曲线必过 (0, 0) 与 (1, 1) 两个端点；
        src 与 ref 分布相同时退化为恒等映射。
        """
        cs = self.cdf(src)
        cr = self.cdf(ref)
        n = self.bins
        if n == 1:
            return [0.0]

        # 分布完全一致 → 恒等映射（严格满足恒等约束）
        if cs == cr:
            return [i / (n - 1) for i in range(n)]

        inv = 1.0 / (n - 1)
        curve = [0.0] * n
        j = 0
        for i in range(n):
            c = cs[i]
            # 最小的 j 使 cr[j] >= c（双指针，整体 O(n)）
            while j < n - 1 and cr[j] < c:
                j += 1
            curve[i] = j * inv
        # 强制经过两个端点（不破坏单调性）
        curve[0] = 0.0
        curve[-1] = 1.0
        return curve

    # ---- 应用迁移 ----

    def apply(self, src, ref):
        """把 src 的色调迁移到 ref，返回与 src 同形状的浮点二维列表。

        采用计数排序得到每个像素的（近似）全局秩，再按参考 CDF 的
        目标计数把秩区间精确切分到各输出桶，因此映射后直方图与参考
        的累积差 ≤ 0.5/N（N 为像素数），仅受取整误差影响。
        """
        from bisect import bisect_right

        rows = _validate_image(src, "src")
        rrows = _validate_image(ref, "ref")
        cs = self.cdf(rows)
        cr = self.cdf(rrows)
        n = self.bins

        # 分布完全一致 → 恒等（严格满足恒等约束）
        if cs == cr:
            return [[float(v) for v in row] for row in rows]

        total = 0
        for row in rows:
            total += len(row)

        # 每个输出桶的目标累计计数（与参考 CDF 对齐，单调，末值 = total）
        cumt = [0] * n
        for j in range(n):
            cumt[j] = int(cr[j] * total + 0.5)
        cumt[-1] = total
        cstart = [0] * n
        tgt = [0] * n
        prev = 0
        for j in range(n):
            cstart[j] = prev
            tgt[j] = cumt[j] - prev
            prev = cumt[j]

        # 第一遍：细桶计数（计数排序），细桶边界跨输出桶的走慢速路径
        fscale = n * 16 if n >= 256 else 4096
        cnt = [0] * fscale
        for row in rows:
            for v in row:
                i = int(v * fscale)
                if i >= fscale:
                    i = fscale - 1
                cnt[i] += 1

        # 每细桶预计算 y = cur + B*k（k 为桶内到达序号）；None 标记慢速桶
        cur = [0.0] * fscale
        step = [0.0] * fscale
        base = [0] * fscale
        inv_n = 1.0 / n
        acc = 0
        j = 0
        for i in range(fscale):
            c = cnt[i]
            base[i] = acc
            if c:
                r0 = acc
                while cumt[j] <= r0:
                    j += 1
                if cumt[j] >= r0 + c:
                    # 整个细桶落在输出桶 j 内：y 是 k 的线性函数
                    tj = tgt[j]
                    step[i] = inv_n / tj
                    cur[i] = (j + (r0 - cstart[j] + 0.5) / tj) * inv_n
                else:
                    step[i] = None  # 跨输出桶边界 → 慢速路径
            acc += c

        # 第二遍：按秩赋值输出值
        out = []
        for row in rows:
            orow = []
            ap = orow.append
            for v in row:
                i = int(v * fscale)
                if i >= fscale:
                    i = fscale - 1
                b = step[i]
                if b is None:
                    r = base[i]
                    base[i] = r + 1
                    jj = bisect_right(cumt, r)
                    ap((jj + (r - cstart[jj] + 0.5) / tgt[jj]) * inv_n)
                else:
                    y = cur[i]
                    cur[i] = y + b
                    ap(y)
            out.append(orow)
        return out

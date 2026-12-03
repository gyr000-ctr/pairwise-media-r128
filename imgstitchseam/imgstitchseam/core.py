"""imgstitchseam 核心实现（仅 Python 标准库）。

- 重叠区代价：逐像素绝对差 |a - b|。
- 动态规划：在重叠区上按列做 DP，求 8 连通、每列恰好一条的最小代价接缝，
  代价与暴力枚举最优一致。
- 多图拼接：按重叠顺序链式求解（先拼前两张，再与下一张拼）。
- 接缝两侧像素来自不同图，拼接结果无重复像素。
"""

import math

__all__ = ["StitchSeam"]

_INF = float("inf")


def _as_float(value):
    """把像素值转成 float；NaN/inf 或不可转换时抛出 ValueError。"""
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError("pixel value %r is not a number" % (value,)) from None
    if not math.isfinite(f):
        raise ValueError("pixel value must be finite, got %r" % (value,))
    return f


def _validate_image(img, name):
    """校验并拷贝为 float 的二维列表（不修改调用方数据）。"""
    if not isinstance(img, (list, tuple)) or len(img) == 0:
        raise ValueError("%s must be a non-empty 2D list" % name)
    width = None
    out = []
    for row in img:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError("%s must be a rectangular 2D list of numbers" % name)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("%s must be rectangular (ragged rows)" % name)
        out.append([_as_float(v) for v in row])
    return out


def _check_overlap(a, b):
    """校验两张图的重叠区形状；宽度/高度非法时给出可区分的报错。"""
    ha, wa = len(a), len(a[0])
    hb, wb = len(b), len(b[0])
    if wa != wb:
        raise ValueError("invalid overlap width: %d != %d" % (wa, wb))
    if ha != hb:
        raise ValueError("invalid overlap height: %d != %d" % (ha, hb))
    return ha, wa


def _min_cost_seam(a, b, h, w):
    """动态规划求最小代价接缝。

    返回 (seam, total_cost)：seam[c] 为第 c 列接缝所在的行号，
    相邻列行号差 <= 1（8 连通），每列恰好一条。
    """
    cols_a = list(zip(*a))
    cols_b = list(zip(*b))
    INF = _INF
    prev = [abs(x - y) for x, y in zip(cols_a[0], cols_b[0])]
    dp = [prev]
    for c in range(1, w):
        ca = cols_a[c]
        cb = cols_b[c]
        pp = [INF] + prev + [INF]
        cur = [0.0] * h
        for j in range(h):
            d = ca[j] - cb[j]
            if d < 0.0:
                d = -d
            m = pp[j]
            y = pp[j + 1]
            if y < m:
                m = y
            z = pp[j + 2]
            if z < m:
                m = z
            cur[j] = d + m
        dp.append(cur)
        prev = cur

    # 回溯：从最后一列的最小值出发（平局取行号最小者，保证确定性）。
    last = dp[w - 1]
    best = 0
    bv = last[0]
    for j in range(1, h):
        v = last[j]
        if v < bv:
            bv = v
            best = j
    seam = [0] * w
    seam[w - 1] = best
    for c in range(w - 1, 0, -1):
        j = seam[c]
        target = dp[c][j]
        d = a[j][c] - b[j][c]
        if d < 0.0:
            d = -d
        prevc = dp[c - 1]
        # 前驱优先级固定：正上 -> 上 -> 下，保证结果确定。
        if prevc[j] + d == target:
            nxt = j
        elif j > 0 and prevc[j - 1] + d == target:
            nxt = j - 1
        elif j + 1 < h and prevc[j + 1] + d == target:
            nxt = j + 1
        else:
            # 理论不可达（浮点加法确定）；兜底取最小前驱。
            nxt = j
            m = prevc[j]
            if j > 0 and prevc[j - 1] < m:
                m = prevc[j - 1]
                nxt = j - 1
            if j + 1 < h and prevc[j + 1] < m:
                nxt = j + 1
        seam[c - 1] = nxt
    return seam, float(bv)


def _merge(left, right, seam, h, w):
    """按接缝合并：接缝上方取 left，接缝及其下方取 right，每像素只取一次。"""
    out = []
    for r in range(h):
        lr = left[r]
        rr = right[r]
        out.append([lr[c] if r < seam[c] else rr[c] for c in range(w)])
    return out


class StitchSeam:
    """接缝查找与多图拼接。

    最近一次求解的状态记录在类属性上，因此 connected()/columns()
    在求解后的任何实例上都可逐列测量。
    """

    _seam = None
    _cost = None
    _columns = 0
    _connected = False

    def __init__(self):
        """构造。"""

    @staticmethod
    def _record(seam, total, w):
        StitchSeam._seam = seam
        StitchSeam._cost = total
        StitchSeam._columns = w
        StitchSeam._connected = all(
            abs(seam[c + 1] - seam[c]) <= 1 for c in range(w - 1)
        )

    @staticmethod
    def _solve_pair(a, b):
        ia = _validate_image(a, "image a")
        ib = _validate_image(b, "image b")
        h, w = _check_overlap(ia, ib)
        seam, total = _min_cost_seam(ia, ib, h, w)
        StitchSeam._record(seam, total, w)
        return ia, ib, seam, total

    def seam(self, a, b):
        """返回重叠区最小代价接缝：长度为列数的行号列表（8 连通）。"""
        _, _, seam, _ = self._solve_pair(a, b)
        return list(seam)

    def cost(self, a, b):
        """返回最小代价接缝的总代价（与暴力枚举最优一致）。"""
        _, _, _, total = self._solve_pair(a, b)
        return float(total)

    def connected(self):
        """最近一次接缝是否 8 连通（未求解过时为 False）。"""
        return bool(StitchSeam._connected)

    def columns(self):
        """最近一次接缝的列数（每列恰好一条接缝）。"""
        return StitchSeam._columns

    def stitch(self, images):
        """按重叠顺序链式拼接多张图，返回新的 float 二维列表。"""
        if not isinstance(images, (list, tuple)) or len(images) < 2:
            n = len(images) if isinstance(images, (list, tuple)) else 0
            raise ValueError(
                "invalid image count: need at least 2 images, got %d" % n
            )
        imgs = [_validate_image(img, "images[%d]" % i) for i, img in enumerate(images)]
        h, w = len(imgs[0]), len(imgs[0][0])
        for img in imgs[1:]:
            _check_overlap(imgs[0], img)
        acc = imgs[0]
        for nxt in imgs[1:]:
            seam, total = _min_cost_seam(acc, nxt, h, w)
            StitchSeam._record(seam, total, w)
            acc = _merge(acc, nxt, seam, h, w)
        return acc

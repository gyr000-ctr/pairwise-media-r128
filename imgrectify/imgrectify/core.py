"""imgrectify 核心 API（仅标准库）。

透视校正：四角检测 + 单应求解 + 反向映射（双线性插值）。

可区分报错：
- OutputSizeError   —— 非法输出尺寸（构造参数）
- CornerOrderError  —— 非法角点顺序 / 退化四边形
- DetectionError    —— 图像中检测不到前景区域
均为 ValueError 子类，既可按类型也可按消息区分。
"""

import math

__all__ = [
    "Rectify",
    "OutputSizeError",
    "CornerOrderError",
    "DetectionError",
]

_MIN_SIDE = 4  # 检测四角所需的最小图像边长


class OutputSizeError(ValueError):
    """非法输出尺寸。"""


class CornerOrderError(ValueError):
    """非法角点顺序（自交、共线或退化四边形）。"""


class DetectionError(ValueError):
    """角点检测失败。"""


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _check_output_size(w, h):
    for name, v in (("width", w), ("height", h)):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise OutputSizeError(
                "illegal output size: %s must be a positive integer, got %r"
                % (name, v))
        if not math.isfinite(v) or v < 1 or int(v) != v:
            raise OutputSizeError(
                "illegal output size: %s must be a positive integer, got %r"
                % (name, v))
    return int(w), int(h)


def _inspect(image):
    """校验图像并返回 (width, height, vmin, vmax)。O(N)，逐行用 C 级 min/max/sum。"""
    if not isinstance(image, (list, tuple)) or len(image) < _MIN_SIDE:
        raise ValueError(
            "image must be a rectangular list of rows with at least %d rows"
            % _MIN_SIDE)
    width = None
    total = 0.0
    vmin = math.inf
    vmax = -math.inf
    for row in image:
        if not isinstance(row, (list, tuple)):
            raise ValueError("image rows must be lists or tuples of numbers")
        n = len(row)
        if width is None:
            if n < _MIN_SIDE:
                raise ValueError(
                    "image must have at least %d columns" % _MIN_SIDE)
            width = n
        elif n != width:
            raise ValueError("image rows must all have the same length")
        rmin = min(row)
        rmax = max(row)
        if rmin < vmin:
            vmin = rmin
        if rmax > vmax:
            vmax = rmax
        total += sum(row)
    if not (math.isfinite(vmin) and math.isfinite(vmax)
            and math.isfinite(total)):
        raise ValueError("image contains non-finite (NaN/inf) pixel values")
    return width, len(image), vmin, vmax


# ---------------------------------------------------------------------------
# 四角检测
# ---------------------------------------------------------------------------

def _validate_corner_order(pts):
    """四点必须构成非退化的凸四边形（顺序一致、无自交、不共线）。"""
    pos = neg = 0
    for k in range(4):
        x0, y0 = pts[k]
        x1, y1 = pts[(k + 1) % 4]
        x2, y2 = pts[(k + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if cross > 0.0:
            pos += 1
        elif cross < 0.0:
            neg += 1
    if pos and neg:
        raise CornerOrderError(
            "illegal corner order: points do not form a convex quadrilateral")
    if pos + neg < 3:
        raise CornerOrderError(
            "illegal corner order: corners are collinear or coincident")


def _detect_corners(image, width, height, vmin, vmax):
    """从图像中检测前景四边形的四角。

    返回 [TL, TR, BR, BL]，每个为 [x, y] 浮点坐标。
    策略：阈值分割出前景掩膜，逐行取最左/最右前景点，
    再按 x+y / x-y 的极值定位四个角点（对凸四边形精确）。
    """
    if vmax - vmin < 1e-12:
        # 均匀图像：整幅即前景
        return [[0.0, 0.0],
                [width - 1.0, 0.0],
                [width - 1.0, height - 1.0],
                [0.0, height - 1.0]]

    thr = (vmin + vmax) * 0.5
    # 边界均值判断前景在阈值的哪一侧（默认暗背景亮目标）
    bsum = sum(image[0]) + sum(image[height - 1])
    for y in range(1, height - 1):
        row = image[y]
        bsum += row[0] + row[width - 1]
    border_mean = bsum / (2 * width + 2 * (height - 2))
    fg_above = border_mean < thr

    tl = tr = br = bl = None
    k_tl = k_br = k_tr = k_bl = None
    lastx = width - 1
    for y in range(height):
        row = image[y]
        if fg_above:
            first = -1
            for x in range(width):
                if row[x] > thr:
                    first = x
                    break
            if first < 0:
                continue
            last = lastx
            while row[last] <= thr:
                last -= 1
        else:
            first = -1
            for x in range(width):
                if row[x] < thr:
                    first = x
                    break
            if first < 0:
                continue
            last = lastx
            while row[last] >= thr:
                last -= 1
        s = first + y          # 左缘：TL(min x+y) / BL(min x-y)
        if k_tl is None or s < k_tl:
            k_tl = s
            tl = (first, y)
        d = first - y
        if k_bl is None or d < k_bl:
            k_bl = d
            bl = (first, y)
        s = last + y           # 右缘：BR(max x+y) / TR(max x-y)
        if k_br is None or s > k_br:
            k_br = s
            br = (last, y)
        d = last - y
        if k_tr is None or d > k_tr:
            k_tr = d
            tr = (last, y)

    if tl is None:
        raise DetectionError("no foreground region detected in image")

    pts = [tl, tr, br, bl]
    _validate_corner_order(pts)
    return [[float(x), float(y)] for x, y in pts]


# ---------------------------------------------------------------------------
# 单应矩阵
# ---------------------------------------------------------------------------

def _solve8(mat, rhs):
    """高斯消元（部分主元）解 8x8 线性系统。"""
    n = 8
    aug = [mat[r][:] + [rhs[r]] for r in range(n)]
    for col in range(n):
        piv = col
        pmax = abs(aug[col][col])
        for r in range(col + 1, n):
            v = abs(aug[r][col])
            if v > pmax:
                pmax = v
                piv = r
        if pmax < 1e-12:
            raise CornerOrderError(
                "illegal corner order: degenerate quadrilateral, "
                "homography is singular")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        prow = aug[col]
        inv = 1.0 / prow[col]
        for r in range(col + 1, n):
            f = aug[r][col] * inv
            if f != 0.0:
                rrow = aug[r]
                for k in range(col, n + 1):
                    rrow[k] -= f * prow[k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        rrow = aug[r]
        s = rrow[n]
        for k in range(r + 1, n):
            s -= rrow[k] * x[k]
        x[r] = s / rrow[r]
    return x


def _homography(src, dst):
    """由四对对应点求 3x3 单应 H（h33=1），使 H*src ≈ dst。"""
    mat = []
    rhs = []
    for (x, y), (u, v) in zip(src, dst):
        mat.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        mat.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    h = _solve8(mat, rhs)
    return [[h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0]]


def _invert3(m):
    """3x3 矩阵求逆（伴随法）。不可逆时抛 CornerOrderError。"""
    (a, b, c), (d, e, f), (g, h, i) = m
    ca = e * i - f * h
    cb = c * h - b * i
    cc = b * f - c * e
    cd = f * g - d * i
    ce = a * i - c * g
    cf = c * d - a * f
    cg = d * h - e * g
    ch = b * g - a * h
    ci = a * e - b * d
    det = a * ca + b * cd + c * cg
    if det == 0.0:
        raise CornerOrderError(
            "illegal corner order: homography is not invertible")
    inv = 1.0 / det
    return [[ca * inv, cb * inv, cc * inv],
            [cd * inv, ce * inv, cf * inv],
            [cg * inv, ch * inv, ci * inv]]


def _reprojection_error(hmat, src, dst):
    """四角经 H 投影后与目标角点的最大绝对误差。"""
    (a, b, c), (d, e, f), (g, h, _) = hmat
    err = 0.0
    for (x, y), (u, v) in zip(src, dst):
        dn = g * x + h * y + 1.0
        pu = (a * x + b * y + c) / dn
        pv = (d * x + e * y + f) / dn
        du = pu - u
        dv = pv - v
        if du < 0.0:
            du = -du
        if dv < 0.0:
            dv = -dv
        if du > err:
            err = du
        if dv > err:
            err = dv
    return err


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class Rectify:
    """透视校正器：检测图像四角，求单应，反向映射到 w×h 矩形。"""

    def __init__(self, w, h):
        """构造。非法输出尺寸抛 OutputSizeError（ValueError 子类）。"""
        self._w, self._h = _check_output_size(w, h)
        # 输出矩形四角（TL, TR, BR, BL）
        self._dst = [[0.0, 0.0],
                     [self._w - 1.0, 0.0],
                     [self._w - 1.0, self._h - 1.0],
                     [0.0, self._h - 1.0]]

    @staticmethod
    def validate_corners(corners):
        """校验四角顺序（TL,TR,BR,BL 凸四边形），非法抛 CornerOrderError。"""
        pts = [(float(p[0]), float(p[1])) for p in corners]
        if len(pts) != 4:
            raise CornerOrderError(
                "illegal corner order: exactly 4 corners required")
        _validate_corner_order(pts)
        return True

    def _prepare(self, image):
        width, height, vmin, vmax = _inspect(image)
        corners = _detect_corners(image, width, height, vmin, vmax)
        hmat = _homography(corners, self._dst)
        return corners, hmat, width, height

    def corners(self, image):
        """检测图像四角，返回 [TL, TR, BR, BL]（浮点像素坐标）。"""
        width, height, vmin, vmax = _inspect(image)
        return _detect_corners(image, width, height, vmin, vmax)

    def homography(self, image):
        """返回把检测四角映射到输出矩形四角的 3x3 单应矩阵。"""
        _, hmat, _, _ = self._prepare(image)
        return hmat

    def reprojection_error(self, image):
        """单应的重投影误差（四角最大绝对偏差）。"""
        corners, hmat, _, _ = self._prepare(image)
        return float(_reprojection_error(hmat, corners, self._dst))

    def rectify(self, image):
        """透视校正：反向映射 + 双线性插值，返回 h 行 w 列的浮点列表。"""
        corners, hmat, width, height = self._prepare(image)
        inv = _invert3(hmat)
        (a, b, c), (d, e, f), (g, hh, ii) = inv
        ow = self._w
        oh = self._h
        wm1 = width - 1
        hm1 = height - 1
        wm2 = width - 2
        hm2 = height - 2
        sxmax = float(wm1)
        symax = float(hm1)
        out = []
        for y in range(oh):
            sxn = b * y + c
            syn = e * y + f
            dn = hh * y + ii
            row = []
            ap = row.append
            for _x in range(ow):
                if dn != 0.0:
                    sx = sxn / dn
                    sy = syn / dn
                else:
                    sx = -1.0
                    sy = -1.0
                if sx < 0.0:
                    sx = 0.0
                elif sx > sxmax:
                    sx = sxmax
                if sy < 0.0:
                    sy = 0.0
                elif sy > symax:
                    sy = symax
                x0 = int(sx)
                fx = sx - x0
                if x0 >= wm1:
                    x0 = wm2
                    fx = 1.0
                y0 = int(sy)
                fy = sy - y0
                if y0 >= hm1:
                    y0 = hm2
                    fy = 1.0
                r0 = image[y0]
                r1 = image[y0 + 1]
                p00 = r0[x0]
                p01 = r0[x0 + 1]
                p10 = r1[x0]
                p11 = r1[x0 + 1]
                gx = 1.0 - fx
                ap((p00 * gx + p01 * fx) * (1.0 - fy)
                   + (p10 * gx + p11 * fx) * fy)
                sxn += a
                syn += d
                dn += g
            out.append(row)
        return out

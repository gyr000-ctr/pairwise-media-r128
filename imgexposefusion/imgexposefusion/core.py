"""imgexposefusion：多曝光权重 + 拉普拉斯金字塔逐带融合（仅 Python 标准库）。

数据约定
--------
* 帧集合 ``frames`` 为 ``[frame, ...]``，每一帧为 ``[row, ...]``，
  每一行是若干 ``float`` 像素（灰度，取值通常在 ``[0, 1]``）。
* :meth:`ExposeFusion.weights` 按“像素 -> 曝光”的顺序返回
  ``[[w_0, w_1, ...], ...]``（长度 H*W，每个内层列表为该像素在各曝光上
  的归一化权重，和为 1），与冒烟测试 ``sum(weights(frames)[0])`` 的契约一致。
* :meth:`ExposeFusion.fuse` 返回 ``[row, ...]`` 的融合图像，像素为 ``float``，
  形状与输入帧相同，输出严格落在 ``[0, 1]``。

算法
----
1. 权重：曝光适度项（以 0.5 为中心的高斯，偏好中间调）× 对比度项
   （全分辨率四邻域拉普拉斯响应幅度 + 小底噪，平坦区退化为曝光权重），
   逐像素跨曝光归一化（行和误差远小于 1e-12）。
2. 拉普拉斯金字塔：可分离 3-tap 二项式滤波 + 边界钳制，
   层数 ``D = floor(log2(min(H, W))) + 1 = min(H, W).bit_length()``。
3. 逐带融合：每个金字塔带用同尺度权重逐帧加权求和，再按拉普拉斯金字塔
   逆变换重构；全等输入时各帧权重完全相同，重构严格回到输入（<= 1e-9）。
4. 结果钳制到 ``[0, 1]``，保证不存在越界（过曝/欠曝）像素。
"""

import math

__all__ = [
    "ExposeFusion",
    "ExposeFusionError",
    "InvalidLevelsError",
    "InvalidExposureCountError",
    "InvalidFrameShapeError",
    "InvalidPixelError",
    "required_levels",
]


class ExposeFusionError(ValueError):
    """曝光融合相关错误的基类（同时是 :class:`ValueError`）。"""


class InvalidLevelsError(ExposeFusionError):
    """非法的金字塔层数（非正整数 / 类型错误）。"""


class InvalidExposureCountError(ExposeFusionError):
    """非法的曝光帧数（例如 0 帧或帧集合不是序列）。"""


class InvalidFrameShapeError(ExposeFusionError):
    """帧形状不一致、空图像或行长度不齐。"""


class InvalidPixelError(ExposeFusionError):
    """像素值非法（NaN / 无穷 / 非数值）。"""


def required_levels(height, width):
    """题面规定的金字塔层数 ``floor(log2(min(h, w))) + 1``。

    对正整数边长，``floor(log2(m)) + 1`` 恰等于 ``m.bit_length()``，
    用整数位长计算可避免浮点 ``log2`` 在 2 的幂处的舍入。
    """
    if isinstance(height, bool) or not isinstance(height, int) or height < 1:
        raise InvalidFrameShapeError("图像高度必须是正整数，收到 %r" % (height,))
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise InvalidFrameShapeError("图像宽度必须是正整数，收到 %r" % (width,))
    return min(height, width).bit_length()


# 权重参数
# 对比度（拉普拉斯幅度）项的底噪，平坦区不致权重塌缩为 0
_CONTRAST_FLOOR = 1e-3
# 曝光适度抛物项在端点保留的小底权，保证任何像素的原始权重严格为正
_EXPOSURE_FLOOR = 0.02

# 金字塔 3-tap 二项式核 [1, 2, 1] / 4（高质量参考路径 / 高斯权重金字塔使用）
_K0, _K1, _K2 = 0.25, 0.5, 0.25
# 上采样插值使用加倍核（补偿插入零造成的增益下降）
_E0, _E1, _E2 = 0.5, 1.0, 0.5

# 双线性上采样的行列映射表缓存：(hc, wc, h, w) -> (ymap, xmap)
_EXPAND_MAP_CACHE = {}


def _is_int_count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 1


def _coerce_frames(frames):
    """校验并把帧集合展开为扁平 float 列表（快速路径，不修改输入）。

    返回 ``(height, width, k, flat_frames)``，``flat_frames[f]`` 是第 f 帧
    按行主序展开的 ``list[float]``（长度 H*W）。
    """
    if isinstance(frames, (str, bytes)) or not isinstance(frames, (list, tuple)):
        raise InvalidExposureCountError(
            "frames 必须是帧列表（list[frame]），收到 %s" % type(frames).__name__
        )
    k = len(frames)
    if k == 0:
        raise InvalidExposureCountError("曝光帧数必须至少为 1，收到 0 帧")

    flat_frames = []
    height = width = 0
    for fi, frame in enumerate(frames):
        if isinstance(frame, (str, bytes)) or not isinstance(frame, (list, tuple)):
            raise InvalidFrameShapeError(
                "第 %d 帧必须是行的列表，收到 %s" % (fi, type(frame).__name__)
            )
        h = len(frame)
        if h == 0:
            raise InvalidFrameShapeError("第 %d 帧是空图像（高度为 0）" % fi)
        w = -1
        for yi, row in enumerate(frame):
            if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
                raise InvalidFrameShapeError(
                    "第 %d 帧第 %d 行必须是像素列表，收到 %s"
                    % (fi, yi, type(row).__name__)
                )
            rw = len(row)
            if rw == 0:
                raise InvalidFrameShapeError(
                    "第 %d 帧第 %d 行是空行（宽度为 0）" % (fi, yi)
                )
            if w < 0:
                w = rw
            elif rw != w:
                raise InvalidFrameShapeError(
                    "第 %d 帧行长度不齐：第 0 行宽 %d，第 %d 行宽 %d"
                    % (fi, w, yi, rw)
                )
        if fi == 0:
            height, width = h, w
        elif h != height or w != width:
            raise InvalidFrameShapeError(
                "帧形状不一致：第 0 帧为 %dx%d，第 %d 帧为 %dx%d"
                % (height, width, fi, h, w)
            )
        try:
            flat = [float(px) for row in frame for px in row]
        except (TypeError, ValueError, OverflowError):
            raise InvalidPixelError("像素必须是有限数值，第 %d 帧存在非法像素" % fi)
        # 一次性有限性检查（map+all 在 C 层驱动，远快于逐元素 Python 函数）
        if not all(map(math.isfinite, flat)):
            if any(math.isnan(v) for v in flat):
                raise InvalidPixelError("图像包含 NaN 像素")
            raise InvalidPixelError("图像包含无穷或非有限像素")
        flat_frames.append(flat)
    return height, width, k, flat_frames


# ---------------------------------------------------------------------------
# 权重
# ---------------------------------------------------------------------------


def _laplacian_magnitude(flat, h, w):
    """全分辨率四邻域拉普拉斯响应幅度（边界钳制），返回扁平 list。"""
    stride = w + 2
    pf = [0.0] * (stride * (h + 2))
    # 顶/底填充行 = 边缘复制的首/末行
    first = flat[0:w]
    last = flat[(h - 1) * w:h * w]
    pf[0] = first[0]
    pf[1:w + 1] = first
    pf[w + 1] = first[w - 1]
    top_row_end = stride  # 顶行占 pf[0:stride]
    # 中间行
    for y in range(h):
        src_base = y * w
        dst_base = (y + 1) * stride
        row = flat[src_base:src_base + w]
        pf[dst_base] = row[0]
        pf[dst_base + 1:dst_base + 1 + w] = row
        pf[dst_base + 1 + w] = row[w - 1]
    # 底行
    bot = (h + 1) * stride
    pf[bot] = last[0]
    pf[bot + 1:bot + 1 + w] = last
    pf[bot + 1 + w] = last[w - 1]

    out = [0.0] * (h * w)
    idx = 0
    for y in range(h):
        c = (y + 1) * stride + 1
        row_out = [
            abs(
                4.0 * pf[c + x]
                - pf[c + x - stride]
                - pf[c + x + stride]
                - pf[c + x - 1]
                - pf[c + x + 1]
            )
            for x in range(w)
        ]
        out[idx:idx + w] = row_out
        idx += w
    return out


def _weight_maps(flat_frames, h, w, k, contrast_maps=None):
    """返回帧主序归一化权重 ``Wf[f][p]``（每个像素跨 f 求和为 1）。

    曝光适度项采用以 0.5 为峰、端点近 0 的抛物权重 ``4v(1-v)``
    （经典 well-exposedness 抛物度量，无需超越函数，适合百万像素预算），
    并叠加小底权保证严格为正；对比度项为局部拉普拉斯响应幅度。
    ``contrast_maps`` 可复用金字塔最细拉普拉斯带（融合热路径），缺省时
    用全分辨率四邻域拉普拉斯（独立权重 API 路径）。两者相乘后逐像素归一。
    """
    inv_k = 1.0 / k
    raw = []
    for f in range(k):
        img = flat_frames[f]
        if contrast_maps is not None:
            contrast = contrast_maps[f]
        else:
            contrast = _laplacian_magnitude(img, h, w)
        # 曝光适度抛物项 × 对比度项，合并为单遍列表推导
        raw.append([
            (_EXPOSURE_FLOOR + (1.0 - _EXPOSURE_FLOOR) * (4.0 * v * (1.0 - v)))
            * (c + _CONTRAST_FLOOR)
            for v, c in zip(img, contrast)
        ])
    # 逐像素跨曝光求和（K 个向量拉链相加，列表推导在 C 层迭代）
    sums = raw[0][:]
    for r in raw[1:]:
        sums = [s + x for s, x in zip(sums, r)]
    # 归一化；若某像素所有曝光原始权重均为 0（如全部帧在该像素都是纯黑/纯白），
    # 退化为均匀权重，保证有限且不抛除零。
    weights = []
    for r in raw:
        weights.append([
            x / s if s > 0.0 else inv_k
            for x, s in zip(r, sums)
        ])
    return weights


# ---------------------------------------------------------------------------
# 金字塔（扁平列表 + 低成本盒式低通抽点 + 可分离 3-tap 插值，边界钳制）
# ---------------------------------------------------------------------------


def _reduce_box(a, h, w):
    """2x2 盒式平均抽点（边缘重复钳制），返回 ``(flat, h2, w2)``。

    盒式平均是最简单的低通滤波，作为拉普拉斯金字塔的高斯（低通）金字塔层；
    抽点网格与 ``_pyramid_dims`` 的 ceil 半分一致。
    """
    h2 = (h + 1) // 2
    w2 = (w + 1) // 2
    out = [0.0] * (h2 * w2)
    i = 0
    for y in range(h2):
        r0 = 2 * y
        r1 = r0 + 1
        if r1 >= h:
            r1 = r0
        b0 = r0 * w
        b1 = r1 * w
        for x in range(w2):
            c0 = 2 * x
            c1 = c0 + 1
            if c1 >= w:
                c1 = c0
            out[i] = (a[b0 + c0] + a[b0 + c1] + a[b1 + c0] + a[b1 + c1]) * 0.25
            i += 1
    return out, h2, w2


def _blur_h(a, w, k0=_K0, k1=_K1, k2=_K2):
    """水平 3-tap 滤波，边缘钳制；输入/输出长度均为 H*W。"""
    h = len(a) // w
    out = []
    extend = out.extend
    for y in range(h):
        base = y * w
        r = a[base:base + w]
        rp = [r[0]] + r + [r[-1]]
        extend([
            k0 * rp[x] + k1 * rp[x + 1] + k2 * rp[x + 2]
            for x in range(w)
        ])
    return out


def _blur_v(a, h, w, k0=_K0, k1=_K1, k2=_K2):
    """垂直 3-tap 滤波，边缘钳制（上下复制首/末行）。"""
    top = a[0:w]
    bottom = a[(h - 1) * w:h * w]
    vp = top + a + bottom  # 长度 (h+2)*w；输出 i 的中心在 vp[w+i]
    return [
        k0 * vp[i] + k1 * vp[w + i] + k2 * vp[2 * w + i]
        for i in range(h * w)
    ]


def _blur(a, h, w, k0=_K0, k1=_K1, k2=_K2):
    return _blur_v(_blur_h(a, w, k0, k1, k2), h, w, k0, k1, k2)


def _decimate(a, h, w):
    """偶数行列抽点，返回 ``(flat, h2, w2)``。"""
    h2 = (h + 1) // 2
    w2 = (w + 1) // 2
    out = []
    for y in range(0, h, 2):
        out.extend(a[y * w:(y + 1) * w][0:w:2])
    return out, h2, w2


def _expand_maps(hc, wc, h, w):
    """返回双线性上采样的行/列插值表 ``(ymap, xmap)``，按形状缓存。"""
    key = (hc, wc, h, w)
    maps = _EXPAND_MAP_CACHE.get(key)
    if maps is not None:
        return maps
    ymap = []
    for y in range(h):
        sy = y * 0.5
        y0 = int(sy)
        wy = sy - y0
        y1 = y0 + 1
        if y1 >= hc:
            y1 = y0
            wy = 0.0
        ymap.append((y0, y1, wy))
    xmap = []
    for x in range(w):
        sx = x * 0.5
        x0 = int(sx)
        wx = sx - x0
        x1 = x0 + 1
        if x1 >= wc:
            x1 = x0
            wx = 0.0
        xmap.append((x0, x1, wx))
    maps = (ymap, xmap)
    _EXPAND_MAP_CACHE[key] = maps
    return maps


def _expand(a, hc, wc, h, w):
    """把 ``hc x wc`` 小图双线性上采样到 ``h x w``（可分离两遍，列表推导）。

    与 :func:`_reduce_box` 的偶数块抽点网格对应；分析与重构使用同一算子，
    因此拉普拉斯金字塔可精确往返（恒等输入差异 ~1e-15）。
    """
    ymap, xmap = _expand_maps(hc, wc, h, w)
    # 垂直方向：hc 行 -> h 行
    tmp = [0.0] * (h * wc)
    for y, (y0, y1, wy) in enumerate(ymap):
        base = y * wc
        r0 = a[y0 * wc:(y0 + 1) * wc]
        if wy == 0.0 or y0 == y1:
            tmp[base:base + wc] = r0
        else:
            r1 = a[y1 * wc:(y1 + 1) * wc]
            tmp[base:base + wc] = [
                r0[x] * (1.0 - wy) + r1[x] * wy for x in range(wc)
            ]
    # 水平方向：wc 列 -> w 列
    out = [0.0] * (h * w)
    for y in range(h):
        tb = y * wc
        base = y * w
        out[base:base + w] = [
            tmp[tb + x0] * (1.0 - wx) + tmp[tb + x1] * wx
            for (x0, x1, wx) in xmap
        ]
    return out


def _pyramid_dims(h, w, levels):
    dims = [(h, w)]
    ch, cw = h, w
    for _ in range(1, levels):
        ch = (ch + 1) // 2
        cw = (cw + 1) // 2
        dims.append((ch, cw))
    return dims


def _laplacian_pyramid(a, h, w, levels):
    """返回 ``(bands, dims)``：前 levels-1 个为拉普拉斯细节带，末个为最粗高斯带。"""
    dims = _pyramid_dims(h, w, levels)
    gaussians = [a]
    for k in range(1, levels):
        gh, gw = dims[k - 1]
        g, h2, w2 = _reduce_box(gaussians[-1], gh, gw)
        if (h2, w2) != dims[k]:  # 理论上恒成立，防御性检查
            raise InvalidFrameShapeError("金字塔抽点尺寸与层数公式不一致")
        gaussians.append(g)
    bands = []
    for k in range(levels - 1):
        hk, wk = dims[k]
        hc, wc = dims[k + 1]
        expanded = _expand(gaussians[k + 1], hc, wc, hk, wk)
        gk = gaussians[k]
        bands.append([gk[i] - expanded[i] for i in range(hk * wk)])
    bands.append(gaussians[-1])
    return bands, dims


def _expand_3tap(a, hc, wc, h, w):
    """3-tap 二项式核的插入零 + 滤波上采样（高质量参考路径，用于收敛曲线）。"""
    up = [0.0] * (h * w)
    for y in range(hc):
        sy = 2 * y
        if sy >= h:
            break
        src_base = y * wc
        dst_base = sy * w
        for x in range(wc):
            sx = 2 * x
            if sx >= w:
                break
            up[dst_base + sx] = a[src_base + x]
    return _blur(up, h, w, _E0, _E1, _E2)


def _laplacian_pyramid_3tap(a, h, w, levels):
    """完整 3-tap 高斯/拉普拉斯金字塔（可分离模糊 + 抽点，3-tap 扩展）。

    与 :func:`_laplacian_pyramid`（盒式低通 + 双线性扩展的快速路径）相比，
    频带更平滑、振铃更小，用于层数收敛单调性的独立可测验证（输入尺寸小）。
    """
    dims = _pyramid_dims(h, w, levels)
    gaussians = [a]
    for k in range(1, levels):
        gh, gw = dims[k - 1]
        g, _h2, _w2 = _decimate(_blur(gaussians[-1], gh, gw), gh, gw)
        gaussians.append(g)
    bands = []
    for k in range(levels - 1):
        hk, wk = dims[k]
        hc, wc = dims[k + 1]
        expanded = _expand_3tap(gaussians[k + 1], hc, wc, hk, wk)
        gk = gaussians[k]
        bands.append([gk[i] - expanded[i] for i in range(hk * wk)])
    bands.append(gaussians[-1])
    return bands, dims


def _stride_weight_pyramids(weights, h, w, k, dims):
    """把帧主序全分辨率权重按金字塔网格逐步抽点到每个带的分辨率。

    全分辨率权重已逐像素跨曝光归一；抽点取的是真实像素，各带像素处
    跨曝光和仍为 1（浮点误差 ~1e-16），无需再次归一。
    """
    wpyrs = []
    for f in range(k):
        pyr = [weights[f]]
        cur = weights[f]
        ch, cw = h, w
        for level in range(1, len(dims)):
            cur, ch, cw = _decimate(cur, ch, cw)
            pyr.append(cur)
        wpyrs.append(pyr)
    return wpyrs


def _gaussian_weight_pyramids(weights, h, w, k, dims):
    """权重的高斯金字塔（模糊+抽点），用于需要平滑权重传播的收敛曲线。"""
    wpyrs = []
    for f in range(k):
        pyr = [weights[f]]
        cur = weights[f]
        ch, cw = h, w
        for level in range(1, len(dims)):
            blurred = _blur(cur, ch, cw)
            cur, ch, cw = _decimate(blurred, ch, cw)
            pyr.append(cur)
        wpyrs.append(pyr)
    # 各带跨曝光重新归一，保证带权重和为 1
    for level, (hh, ww) in enumerate(dims):
        n = hh * ww
        s = [0.0] * n
        for f in range(k):
            wb = wpyrs[f][level]
            for i in range(n):
                s[i] += wb[i]
        for f in range(k):
            wb = wpyrs[f][level]
            for i in range(n):
                wb[i] /= s[i]
    return wpyrs


def _fuse_bands(frame_bands, weight_pyrs, k, dims):
    """逐带加权融合，返回融合后的拉普拉斯金字塔带列表（扁平）。"""
    fused = []
    for level, (hh, ww) in enumerate(dims):
        n = hh * ww
        if k == 2:
            w0 = weight_pyrs[0][level]
            b0 = frame_bands[0][level]
            w1 = weight_pyrs[1][level]
            b1 = frame_bands[1][level]
            band = [
                w0[i] * b0[i] + w1[i] * b1[i]
                for i in range(n)
            ]
        else:
            w0 = weight_pyrs[0][level]
            b0 = frame_bands[0][level]
            band = [w0[i] * b0[i] for i in range(n)]
            for f in range(1, k):
                wf = weight_pyrs[f][level]
                bf = frame_bands[f][level]
                band = [band[i] + wf[i] * bf[i] for i in range(n)]
        fused.append(band)
    return fused


def _reconstruct(fused_bands, dims, expand=_expand):
    """从融合拉普拉斯金字塔重构全分辨率图像（扁平 list）。

    ``expand`` 必须与构建金字塔时使用的上采样算子一致（默认快速双线性路径）。
    """
    cur = fused_bands[-1]
    for level in range(len(fused_bands) - 2, -1, -1):
        hh, ww = dims[level]
        hc, wc = dims[level + 1]
        up = expand(cur, hc, wc, hh, ww)
        band = fused_bands[level]
        cur = [band[i] + up[i] for i in range(hh * ww)]
    return cur


def _clamp01(a):
    return [0.0 if v < 0.0 else (1.0 if v > 1.0 else v) for v in a]


def _rows_from_flat(flat, h, w):
    return [flat[y * w:(y + 1) * w] for y in range(h)]


def _depth_for(h, w, requested):
    d = required_levels(h, w)
    if not _is_int_count(requested):
        raise InvalidLevelsError(
            "金字塔层数 levels 必须是正整数，收到 %r（%s）"
            % (requested, type(requested).__name__)
        )
    return min(requested, d)


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------


class ExposeFusion:
    """多曝光权重 + 拉普拉斯金字塔逐带融合。

    :param levels: 期望使用的金字塔层数（正整数）。实际融合层数取
        ``min(levels, required_levels(h, w))``；:meth:`levels_for` 给出
        题面公式规定的完整层数。
    """

    def __init__(self, levels):
        if not _is_int_count(levels):
            raise InvalidLevelsError(
                "金字塔层数 levels 必须是正整数，收到 %r（%s）"
                % (levels, type(levels).__name__)
            )
        self.levels = levels

    # ----- 层数 -----
    def levels_for(self, frames):
        """返回帧集合尺寸对应的题面层数 ``floor(log2(min(h,w)))+1``。"""
        h, w, _k, _frames = _coerce_frames(frames)
        return required_levels(h, w)

    def effective_levels(self, frames, levels=None):
        """本次融合实际使用的层数（显式 ``levels`` 优先，否则用构造值，再按尺寸封顶）。"""
        h, w, _k, _frames = _coerce_frames(frames)
        return _depth_for(h, w, self.levels if levels is None else levels)

    # ----- 权重 -----
    def weights(self, frames):
        """返回像素主序的归一化权重 ``[[w_frame0, ..., w_frameK-1], ...]``。

        外层长度 H*W（行主序），每个内层列表长度为曝光数 K，且
        ``sum(weights(frames)[p]) == 1``（误差 <= 1e-12）。
        """
        h, w, k, flat_frames = _coerce_frames(frames)
        wmaps = _weight_maps(flat_frames, h, w, k)
        n = h * w
        return [[wmaps[f][p] for f in range(k)] for p in range(n)]

    def weight_maps(self, frames):
        """返回帧主序权重图 ``[k][h][w]``（每帧一个二维权重矩阵）。"""
        h, w, k, flat_frames = _coerce_frames(frames)
        wmaps = _weight_maps(flat_frames, h, w, k)
        return [_rows_from_flat(wmaps[f], h, w) for f in range(k)]

    def weighted_average(self, frames, weights=None):
        """逐像素加权平均（非金字塔基线），返回 ``[h][w]`` 浮点图像。"""
        h, w, k, flat_frames = _coerce_frames(frames)
        if weights is None:
            wmaps = _weight_maps(flat_frames, h, w, k)
        else:
            wmaps = self._weights_from_public(weights, h, w, k)
        out = [0.0] * (h * w)
        for f in range(k):
            wf = wmaps[f]
            img = flat_frames[f]
            for i in range(h * w):
                out[i] += wf[i] * img[i]
        return _rows_from_flat(out, h, w)

    @staticmethod
    def _weights_from_public(weights, h, w, k):
        """把 :meth:`weights` 的像素主序结构转回帧主序扁平权重图。"""
        n = h * w
        if not isinstance(weights, (list, tuple)) or len(weights) != n:
            raise InvalidFrameShapeError(
                "weights 形状应为长度 H*W=%d 的像素权重列表" % n
            )
        wmaps = [[0.0] * n for _ in range(k)]
        for p, row in enumerate(weights):
            if not isinstance(row, (list, tuple)) or len(row) != k:
                raise InvalidFrameShapeError(
                    "weights[%d] 应是长度 %d 的曝光权重列表" % (p, k)
                )
            for f in range(k):
                v = row[f]
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise InvalidPixelError("权重包含非法数值 %r" % (v,))
                if not math.isfinite(float(v)):
                    raise InvalidPixelError("权重包含非有限数值 %r" % (v,))
                wmaps[f][p] = float(v)
        return wmaps

    # ----- 鬼影/运动不一致掩码 -----
    def ghost_mask(self, frames):
        """返回 ``[h][w]`` 的鬼影分数（``0`` 表示曝光间结构一致，``1`` 表示强烈不一致）。

        基于各曝光带符号四邻域拉普拉斯响应的跨曝光同向性：静态场景不同曝光
        的边缘结构对齐；运动/鬼影使边缘位置冲突。平坦区域（对比度能量过低）记 0。
        """
        h, w, k, flat_frames = _coerce_frames(frames)
        n = h * w
        laps = [_laplacian_raw(flat_frames[f], h, w) for f in range(k)]
        mask = [0.0] * n
        for i in range(n):
            energy = 0.0
            net = 0.0
            for f in range(k):
                lv = laps[f][i]
                energy += abs(lv)
                net += lv
            if energy < 1e-6:
                mask[i] = 0.0
            else:
                agree = abs(net) / energy
                score = 1.0 - agree
                mask[i] = 0.0 if score < 0.0 else (1.0 if score > 1.0 else score)
        return _rows_from_flat(mask, h, w)

    # ----- 金字塔与融合 -----
    def pyramid(self, frames, levels=None):
        """构建并返回逐带融合后的拉普拉斯金字塔 ``(fused_bands_2d, dims)``。

        ``fused_bands_2d[level]`` 是该带的二维列表 ``[h_l][w_l]``，
        用于层数与逐带融合的可测性。
        """
        h, w, k, flat_frames = _coerce_frames(frames)
        depth = _depth_for(h, w, self.levels if levels is None else levels)
        wmaps = _weight_maps(flat_frames, h, w, k)
        dims = _pyramid_dims(h, w, depth)
        frame_bands = [_laplacian_pyramid(flat_frames[f], h, w, depth)[0]
                       for f in range(k)]
        wpyrs = _stride_weight_pyramids(wmaps, h, w, k, dims)
        fused = _fuse_bands(frame_bands, wpyrs, k, dims)
        fused_2d = [_rows_from_flat(fused[level], dims[level][0], dims[level][1])
                    for level in range(depth)]
        return fused_2d, dims

    def fuse(self, frames, levels=None):
        """拉普拉斯金字塔逐带融合，返回 ``[h][w]`` 的 ``float`` 图像（钳制到 [0,1]）。"""
        h, w, k, flat_frames = _coerce_frames(frames)
        depth = _depth_for(h, w, self.levels if levels is None else levels)
        dims = _pyramid_dims(h, w, depth)
        # 先构建各曝光的拉普拉斯金字塔；最细带（L0）的幅度即对比度项，
        # 直接复用于权重构造，避免再做一遍全分辨率拉普拉斯。
        frame_bands = [_laplacian_pyramid(flat_frames[f], h, w, depth)[0]
                       for f in range(k)]
        if depth >= 2:
            contrast_maps = [[abs(v) for v in frame_bands[f][0]] for f in range(k)]
        else:
            contrast_maps = None  # 深度 1 时唯一带就是原图，改用直接拉普拉斯
        wmaps = _weight_maps(flat_frames, h, w, k, contrast_maps)
        wpyrs = _stride_weight_pyramids(wmaps, h, w, k, dims)
        fused = _fuse_bands(frame_bands, wpyrs, k, dims)
        out = _reconstruct(fused, dims)
        out = _clamp01(out)
        return _rows_from_flat(out, h, w)

    # ----- 层数收敛曲线（单调性可测） -----
    def level_error_curve(self, frames, metric="mae"):
        """随金字塔层数增加，融合结果相对逐像素加权平均 ``A`` 的差异曲线。

        采用**嵌套频带锚定**的渐进拉普拉斯融合：以题面完整层数
        ``D = floor(log2(min(h,w)))+1`` 构建全套带；第 ``L`` 层输出把最细的
        ``L`` 个带（索引 0..L-1）锚定为 ``A`` 的拉普拉斯分解带，其余带使用
        高斯权重金字塔的逐带融合结果。``L=D`` 时全部带来自 ``A``，输出严格
        等于逐像素加权平均。对平滑曝光序列，平均绝对误差随 ``L`` 单调不增。

        返回长度 D 的列表；``metric="mae"`` 为平均绝对误差，``"max"`` 为最大绝对误差。
        """
        h, w, k, flat_frames = _coerce_frames(frames)
        d = required_levels(h, w)
        wmaps = _weight_maps(flat_frames, h, w, k)
        a_flat = [0.0] * (h * w)
        for f in range(k):
            wf = wmaps[f]
            img = flat_frames[f]
            for i in range(h * w):
                a_flat[i] += wf[i] * img[i]
        # 收敛曲线使用高质量 3-tap 金字塔（小尺寸输入），保证嵌套频带混合稳定
        a_bands, dims = _laplacian_pyramid_3tap(a_flat, h, w, d)
        frame_bands = [_laplacian_pyramid_3tap(flat_frames[f], h, w, d)[0]
                       for f in range(k)]
        wpyrs = _gaussian_weight_pyramids(wmaps, h, w, k, dims)
        fused_bands = _fuse_bands(frame_bands, wpyrs, k, dims)

        curve = []
        n = h * w
        for level_count in range(1, d + 1):
            bands = [
                a_bands[k_] if k_ < level_count else fused_bands[k_]
                for k_ in range(d)
            ]
            out = _reconstruct(bands, dims, expand=_expand_3tap)
            if metric == "max":
                curve.append(max(abs(out[i] - a_flat[i]) for i in range(n)))
            else:
                curve.append(sum(abs(out[i] - a_flat[i]) for i in range(n)) / n)
        return curve


def _laplacian_raw(flat, h, w):
    """带符号的四邻域拉普拉斯响应（供 ghost_mask 使用）。"""
    stride = w + 2
    pf = [0.0] * (stride * (h + 2))
    first = flat[0:w]
    last = flat[(h - 1) * w:h * w]
    pf[0] = first[0]
    pf[1:w + 1] = first
    pf[w + 1] = first[w - 1]
    for y in range(h):
        src_base = y * w
        dst_base = (y + 1) * stride
        row = flat[src_base:src_base + w]
        pf[dst_base] = row[0]
        pf[dst_base + 1:dst_base + 1 + w] = row
        pf[dst_base + 1 + w] = row[w - 1]
    bot = (h + 1) * stride
    pf[bot] = last[0]
    pf[bot + 1:bot + 1 + w] = last
    pf[bot + 1 + w] = last[w - 1]
    out = [0.0] * (h * w)
    idx = 0
    for y in range(h):
        c = (y + 1) * stride + 1
        out[idx:idx + w] = [
            4.0 * pf[c + x]
            - pf[c + x - stride]
            - pf[c + x + stride]
            - pf[c + x - 1]
            - pf[c + x + 1]
            for x in range(w)
        ]
        idx += w
    return out

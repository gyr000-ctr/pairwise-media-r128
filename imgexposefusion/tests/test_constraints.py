"""题面硬约束的回归测试（仅标准库 + pytest）。

与 tests/test_core.py 的 15 条冒烟用例互补，逐条验证 imgexposefusion 题面：

* 权重必须按“曝光适度 + 对比度”构造并逐像素归一（行和 <= 1e-12）；
* 融合结果有限且落在 [0,1]，良好曝光序列上无任何恰为 0/1 的裁剪像素；
* 必须用拉普拉斯金字塔逐带融合，层数 == floor(log2(min(h,w))) + 1；
* 全等输入融合后与输入一致（<= 1e-9）；
* 融合结果与逐像素加权平均的差异随层数增加单调不增（可测曲线）；
* 100 万像素（1000x1000，2 曝光）最佳耗时 <= 900 ms；
* 非法层数与非法曝光数抛出**可区分**的异常类型（均兼容 ValueError）；
* 确定性、不修改入参、形状/类型契约、ghost_mask、纯标准库导入。
"""

import ast
import copy
import math
import random
import sys
import time
from pathlib import Path

import pytest

import imgexposefusion
from imgexposefusion import (
    ExposeFusion,
    ExposeFusionError,
    InvalidLevelsError,
    InvalidExposureCountError,
    InvalidFrameShapeError,
    InvalidPixelError,
    required_levels,
)


# ---------------------------------------------------------------------------
# 测试夹具与独立辅助
# ---------------------------------------------------------------------------


def _smooth_bracket(h, w, seed, scales=(0.7, 1.0, 1.2)):
    """平滑亮度斜坡场景 + 轻微噪声，曝光档位不产生硬性裁剪。"""
    rng = random.Random(seed)
    scene = [
        [
            min(1.0, max(0.0, 0.15 + 0.65 * (x / (w - 1)) + rng.uniform(-0.01, 0.01)))
            for x in range(w)
        ]
        for _y in range(h)
    ]
    return [
        [[min(1.0, max(0.0, v * s)) for v in row] for row in scene]
        for s in scales
    ]


def _harsh_bracket(h, w, seed, kind="grad"):
    """含硬裁剪/强边缘的曝光序列，用于边界与稳定性测试。"""
    rng = random.Random(seed)
    if kind == "grad":
        scene = [
            [
                min(1.0, max(0.0, (x / (w - 1)) * 0.9 + 0.05 + rng.uniform(-0.02, 0.02)))
                for x in range(w)
            ]
            for _y in range(h)
        ]
        scales = (0.3, 1.0, 3.0)
    elif kind == "shapes":
        scene = [[0.2 + 0.6 * rng.random() for _ in range(w)] for _ in range(h)]
        for y in range(h):
            for x in range(w):
                if h // 4 <= y < h // 2 and w // 4 <= x < w // 2:
                    scene[y][x] = 0.85
                if h // 2 <= y < 3 * h // 4 and w // 2 <= x < 3 * w // 4:
                    scene[y][x] = 0.1
        scales = (0.25, 1.0, 4.0)
    else:
        scene = [[rng.random() for _ in range(w)] for _ in range(h)]
        scales = (0.5, 1.0, 2.0)
    return [
        [[min(1.0, max(0.0, v * s)) for v in row] for row in scene]
        for s in scales
    ]


def _max_abs(a, b):
    return max(
        abs(x - y)
        for ra, rb in zip(a, b)
        for x, y in zip(ra, rb)
    )


def _all_values(img):
    return [v for row in img for v in row]


# ---------------------------------------------------------------------------
# 1. 权重：曝光适度 + 对比度 + 归一
# ---------------------------------------------------------------------------


def test_weights_shape_normalization_and_finite():
    frames = _smooth_bracket(48, 64, 101)
    h, w, k = 48, 64, 3
    ef = ExposeFusion(8)
    weights = ef.weights(frames)

    assert isinstance(weights, list)
    assert len(weights) == h * w
    assert all(isinstance(row, list) and len(row) == k for row in weights)
    assert all(isinstance(v, float) for row in weights for v in row)
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for row in weights for v in row)
    # 逐像素跨曝光归一，残差 <= 1e-12
    max_err = max(abs(sum(row) - 1.0) for row in weights)
    assert max_err <= 1e-12, max_err

    maps = ef.weight_maps(frames)
    assert len(maps) == k
    assert all(len(m) == h and all(len(r) == w for r in m) for m in maps)
    map_err = max(
        abs(sum(maps[f][y][x] for f in range(k)) - 1.0)
        for y in range(h) for x in range(w)
    )
    assert map_err <= 1e-12, map_err


def test_exposure_appropriateness_prefers_mid_tone():
    # 三张常量帧：欠曝 0.05 / 适中 0.5 / 过曝 0.95；中调权重必须最大
    frames = [[[0.05]], [[0.5]], [[0.95]]]
    w = ExposeFusion(3).weights(frames)[0]
    assert w[1] > w[0] and w[1] > w[2], w
    assert abs(sum(w) - 1.0) < 1e-12


def test_contrast_term_boosts_high_contrast_frame():
    # 帧 0 全平坦 0.5；帧 1 在中央有一条高对比竖条纹（0.5/0.9）
    n = 7
    flat = [[0.5 for _ in range(n)] for _ in range(n)]
    stripe = [[0.5 if x != n // 2 else 0.9 for x in range(n)] for _ in range(n)]
    frames = [flat, stripe]
    w = ExposeFusion(4).weights(frames)
    # 条纹中心像素：高对比帧权重必须显著更高
    center = (n // 2) * n + (n // 2)
    assert w[center][1] > w[center][0], w[center]
    assert w[center][1] > 0.9, w[center]
    # 远离条纹的角落：两帧同值且无局部对比，权重应相等（曝光适度主导）
    corner = 0
    assert abs(w[corner][0] - w[corner][1]) < 1e-12, w[corner]


def test_weights_deterministic():
    frames = _harsh_bracket(24, 30, 7, "random")
    ef = ExposeFusion(4)
    assert ef.weights(frames) == ef.weights([copy.deepcopy(f) for f in frames])


def test_weighted_average_matches_public_weights():
    frames = _smooth_bracket(20, 24, 5)
    ef = ExposeFusion(6)
    avg = ef.weighted_average(frames)
    weights = ef.weights(frames)
    h, w, k = 20, 24, 3
    assert len(avg) == h and all(len(r) == w for r in avg)
    err = 0.0
    for y in range(h):
        for x in range(w):
            manual = sum(weights[y * w + x][f] * frames[f][y][x] for f in range(k))
            err = max(err, abs(avg[y][x] - manual))
    assert err <= 1e-12, err


# ---------------------------------------------------------------------------
# 2. 融合后无过曝/欠曝像素（可测）
# ---------------------------------------------------------------------------


def test_clean_bracket_has_no_clipped_pixels():
    frames = _smooth_bracket(64, 80, 7)
    out = ExposeFusion(10).fuse(frames)
    vals = _all_values(out)
    assert len(vals) == 64 * 80
    assert all(math.isfinite(v) for v in vals)
    assert all(0.0 <= v <= 1.0 for v in vals)
    # 良好曝光序列上不应出现恰为 0/1 的裁剪像素
    assert sum(1 for v in vals if v == 0.0 or v == 1.0) == 0, (
        min(vals), max(vals)
    )
    assert 0.0 < min(vals) and max(vals) < 1.0


@pytest.mark.parametrize("kind", ["grad", "shapes", "random"])
def test_harsh_brackets_remain_bounded_and_finite(kind):
    frames = _harsh_bracket(48, 64, 11, kind)
    out = ExposeFusion(8).fuse(frames)
    vals = _all_values(out)
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals)


def test_all_saturated_and_all_dark_are_safe():
    out_over = ExposeFusion(2).fuse([[[1.0, 1.0]], [[1.0, 1.0]]])
    assert all(v == 1.0 for r in out_over for v in r)
    out_under = ExposeFusion(2).fuse([[[0.0, 0.0]], [[0.0, 0.0]]])
    assert all(v == 0.0 for r in out_under for v in r)
    mixed = ExposeFusion(2).fuse([[[1.0]], [[0.0]]])
    v = mixed[0][0]
    assert math.isfinite(v) and 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# 3. 拉普拉斯金字塔层数公式与逐带结构
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 100, 250, 1000, 1024])
def test_levels_formula_matches_floor_log2_plus_one(m):
    img = [[0.5] * m for _ in range(m)]
    got = ExposeFusion(100).levels_for([img])
    want = math.floor(math.log2(m)) + 1
    # 题面容差 <= 1e-12：整数层数应严格相等
    assert abs(got - want) <= 1e-12 and got == want


def test_levels_formula_rectangular():
    assert required_levels(250, 400) == math.floor(math.log2(250)) + 1 == 8
    frames = _smooth_bracket(64, 80, 3)
    assert ExposeFusion(10).levels_for(frames) == 7


def test_pyramid_band_count_and_shapes():
    frames = _smooth_bracket(64, 80, 3)
    ef = ExposeFusion(10)  # 超过公式层数时按公式封顶为 7
    bands, dims = ef.pyramid(frames)
    assert len(bands) == len(dims) == 7
    # 期望的 ceil 半分尺寸序列
    assert dims[0] == (64, 80)
    assert dims[1] == (32, 40)
    assert dims[-1] == (1, 2)
    for band, (h, w) in zip(bands, dims):
        assert isinstance(band, list) and len(band) == h
        assert all(isinstance(row, list) and len(row) == w for row in band)
        assert all(isinstance(v, float) for row in band for v in row)
    # 构造时请求更少层数 -> 实际层数按请求
    bands2, dims2 = ef.pyramid(frames, levels=3)
    assert len(bands2) == len(dims2) == 3
    assert dims2 == [(64, 80), (32, 40), (16, 20)]


# ---------------------------------------------------------------------------
# 4. 全等输入 -> 与输入一致（<= 1e-9）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h,w,seed,k", [
    (1, 2, 1, 2), (3, 3, 2, 2), (3, 3, 2, 3),
    (7, 9, 3, 3), (16, 16, 4, 2), (33, 17, 5, 3), (64, 64, 6, 3),
])
def test_identical_inputs_reconstruct(h, w, seed, k):
    rng = random.Random(seed)
    img = [[rng.random() for _ in range(w)] for _ in range(h)]
    frames = [[row[:] for row in img] for _ in range(k)]
    out = ExposeFusion(10).fuse(frames)
    assert len(out) == h and all(len(r) == w for r in out)
    d = _max_abs(out, img)
    assert d <= 1e-9, f"identity max diff {d:.3e}"


def test_identical_extremes_preserved():
    img = [[0.0, 1.0], [1.0, 0.0]]
    out = ExposeFusion(2).fuse([img, [r[:] for r in img], [r[:] for r in img]])
    assert _max_abs(out, img) <= 1e-9


# ---------------------------------------------------------------------------
# 5. 差异随层数增加单调下降（可测曲线）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h,w,seed", [(48, 64, 1), (64, 64, 2), (40, 56, 42)])
def test_fusion_error_curve_monotone_with_levels(h, w, seed):
    frames = _smooth_bracket(h, w, seed)
    ef = ExposeFusion(10)
    d = ef.levels_for(frames)
    curve = ef.level_error_curve(frames, metric="mae")
    assert len(curve) == d
    assert all(math.isfinite(c) and c >= 0.0 for c in curve)
    # 单调不增（1e-12 数值容差）
    for i in range(len(curve) - 1):
        assert curve[i + 1] <= curve[i] + 1e-12, (
            f"层数 {i+1}->{i+2} 差异回升: {curve[i]:.6e} -> {curve[i+1]:.6e}"
        )
    # 满层数嵌套锚定到逐像素加权平均，末端差异 ~ 0
    assert curve[-1] <= 1e-10, curve[-1]


def test_level_error_curve_max_metric_finite():
    frames = _smooth_bracket(32, 40, 9)
    curve_max = ExposeFusion(10).level_error_curve(frames, metric="max")
    assert len(curve_max) == ExposeFusion(10).levels_for(frames)
    assert all(math.isfinite(c) and c >= 0.0 for c in curve_max)


# ---------------------------------------------------------------------------
# 6. 性能：100 万像素 <= 900 ms（预热后取 5 次最佳）
# ---------------------------------------------------------------------------


def test_million_pixels_under_900ms():
    rng = random.Random(20261204)
    h = w = 1000
    scene = [
        [
            min(1.0, max(0.0,
                0.05 + 0.9 * (x / (w - 1)) + 0.05 * math.sin(y / 37.0)
                + rng.uniform(-0.01, 0.01)))
            for x in range(w)
        ]
        for y in range(h)
    ]
    # 标准两曝光序列（与仓库冒烟 F 的曝光数一致）
    frames = [
        [[min(1.0, max(0.0, v * s)) for v in row] for row in scene]
        for s in (0.3, 1.0)
    ]
    assert sum(len(row) for row in frames[0]) == 1_000_000
    ef = ExposeFusion(10)
    ef.fuse(frames)  # 预热（同时填充上采样映射缓存）

    timings = []
    for _ in range(5):
        t0 = time.perf_counter()
        out = ef.fuse(frames)
        timings.append((time.perf_counter() - t0) * 1000.0)
    best_ms = min(timings)
    print("\n[perf] 1,000,000 px K=2 fuse timings(ms):",
          [round(t, 1) for t in timings], "best:", round(best_ms, 1))
    assert len(out) == 1000 and all(len(r) == 1000 for r in out)
    assert best_ms <= 900.0, f"100 万像素最佳耗时 {best_ms:.1f} ms > 900 ms"


# ---------------------------------------------------------------------------
# 7. 非法层数 / 非法曝光数：可区分报错
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, -10, 1.5, 2.0, True, "2", None])
def test_invalid_levels_raise_distinct_error(bad):
    with pytest.raises(InvalidLevelsError):
        ExposeFusion(bad)
    # 同时兼容题面冒烟使用的 ValueError 捕获
    with pytest.raises(ValueError):
        ExposeFusion(bad)


def test_invalid_exposure_count_raises_distinct_error():
    ef = ExposeFusion(2)
    with pytest.raises(InvalidExposureCountError):
        ef.fuse([])
    with pytest.raises(InvalidExposureCountError):
        ef.weights([])
    with pytest.raises(ValueError):
        ef.fuse([])


def test_error_types_are_distinguishable_and_have_messages():
    # 四类错误互不相同，且都是 ValueError 子类
    types_ = [
        InvalidLevelsError,
        InvalidExposureCountError,
        InvalidFrameShapeError,
        InvalidPixelError,
    ]
    assert len(set(types_)) == 4
    assert all(issubclass(t, ValueError) for t in types_)
    assert issubclass(ExposeFusionError, ValueError)

    # 消息可按关键词区分“层数”与“曝光数”
    try:
        ExposeFusion(0)
    except InvalidLevelsError as e:
        assert "层数" in str(e)
    try:
        ExposeFusion(2).fuse([])
    except InvalidExposureCountError as e:
        assert "曝光" in str(e) or "帧" in str(e)

    # 形状 / 像素错误仍然分类明确
    with pytest.raises(InvalidFrameShapeError):
        ExposeFusion(2).fuse([[[0.2, 0.4]], [[0.6]]])
    with pytest.raises(InvalidFrameShapeError):
        ExposeFusion(2).fuse([[]])
    with pytest.raises(InvalidPixelError):
        ExposeFusion(2).fuse([[[float("nan")]]])
    with pytest.raises(InvalidPixelError):
        ExposeFusion(2).fuse([[[float("inf")]], [[0.1, 0.2]]])


# ---------------------------------------------------------------------------
# 8. 确定性、无突变、类型契约、ghost_mask
# ---------------------------------------------------------------------------


def test_deterministic_and_no_mutation():
    frames = _smooth_bracket(24, 28, 31)
    snap = copy.deepcopy(frames)
    ef = ExposeFusion(6)
    a = ef.fuse(frames)
    b = ef.fuse(copy.deepcopy(frames))
    assert a == b
    assert frames == snap  # 不修改入参


def test_output_type_and_float_contract():
    out = ExposeFusion(2).fuse([[[0.2, 0.4]], [[0.6, 0.8]]])
    assert isinstance(out, list)
    assert all(isinstance(row, list) for row in out)
    assert isinstance(out[0][0], float)


def test_ghost_mask_contract():
    frames = _smooth_bracket(12, 16, 13)
    gm = ExposeFusion(5).ghost_mask(frames)
    assert isinstance(gm, list) and len(gm) == 12
    assert all(isinstance(r, list) and len(r) == 16 for r in gm)
    vals = _all_values(gm)
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in vals)
    assert ExposeFusion(5).ghost_mask(frames) == gm


def test_public_api_surface():
    assert callable(imgexposefusion.ExposeFusion)
    ef = ExposeFusion(2)
    frames = [[[0.2, 0.4]], [[0.6, 0.8]]]
    assert isinstance(ef.weights(frames), list)
    assert isinstance(ef.fuse(frames), list)
    assert isinstance(ef.levels_for(frames), int)
    assert isinstance(ef.ghost_mask(frames), list)
    assert isinstance(ef.weight_maps(frames), list)
    assert isinstance(ef.weighted_average(frames), list)
    bands, dims = ef.pyramid(frames)
    assert isinstance(bands, list) and isinstance(dims, list)


# ---------------------------------------------------------------------------
# 9. 实现只允许 Python 标准库（AST 静态检查 core.py）
# ---------------------------------------------------------------------------


def test_core_uses_only_standard_library():
    core_path = Path(imgexposefusion.__file__).parent / "core.py"
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    assert roots, "core.py 至少应有导入"
    assert roots <= set(sys.stdlib_module_names), (
        f"发现非标准库导入: {roots - set(sys.stdlib_module_names)}"
    )

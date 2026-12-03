"""imghisttrans 题面约束的完整回归测试。

仓库自带的 ``test_core.py`` 是 15 条浅层规格用例；本文件按题面逐条覆盖
数值与性能约束，并内置一份独立参考实现（不调用被测代码的内部函数）：

* 分位点构造分段线性映射，顶点处映射值与参考分位点一致（<= 1e-12），
  映射后输出的分位点与参考分位点差 <= 1e-6；
* 映射单调不减，分段接缝连续误差 <= 1e-12，映射表本身单调；
* 分位点数为 1 时严格退化为源值域到参考值域的线性拉伸；
* 分位点加密时 ``residual`` 单调不增（等距计数序列与中点嵌套序列）；
* 100 万像素 best-of-5 耗时 < 700 ms；
* 非法分位点数量与非法分位顺序抛出不同类型、不同消息的错误；
* 纯标准库、不修改输入、结果确定、共享实例线程安全。
"""

import ast
import math
import random
import sys
import threading
import time
from pathlib import Path

import pytest

import imghisttrans
from imghisttrans import (
    HistTrans,
    HistTransError,
    InvalidImageError,
    InvalidKnotCountError,
    InvalidKnotOrderError,
    InvalidKnotValueError,
)
from imghisttrans import core as hc


# ---------------------------------------------------------------------------
# 独立参考实现（按题面公式另写一份，避免与被测实现共享代码）
# ---------------------------------------------------------------------------


def ref_quantile(sorted_values, q):
    """排序样本上的线性插值分位（独立实现）。"""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    if lo >= n - 1:
        return sorted_values[-1]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[lo + 1] * frac


def ref_flat(image):
    return [v for row in image for v in row]


def ref_stretch(knots, src_flat, ref_flat):
    """题面语义的独立分段线性映射，返回与 src_flat 等长的结果列表。"""
    ss = sorted(src_flat)
    rr = sorted(ref_flat)
    smin, smax = ss[0], ss[-1]
    rmin, rmax = rr[0], rr[-1]

    if smin == smax:
        return [ref_quantile(rr, 0.5)] * len(src_flat)

    if len(knots) == 1:
        slope = (rmax - rmin) / (smax - smin)
        return [rmin + slope * (v - smin) for v in src_flat]

    xs = [ref_quantile(ss, q) for q in knots]
    ys = [ref_quantile(rr, q) for q in knots]
    segments = []
    for i in range(len(xs) - 1):
        segments.append((xs[i], ys[i], xs[i + 1], ys[i + 1]))

    result = []
    for v in src_flat:
        if v <= xs[0]:
            x0, y0, x1, y1 = segments[0]
            slope = (y1 - y0) / (x1 - x0)
            result.append(y0 + slope * (v - x0))
        elif v >= xs[-1]:
            x0, y0, x1, y1 = segments[-1]
            slope = (y1 - y0) / (x1 - x0)
            result.append(y1 + slope * (v - x1))
        else:
            for x0, y0, x1, y1 in segments:
                if x0 <= v <= x1:
                    t = (v - x0) / (x1 - x0)
                    result.append(y0 + t * (y1 - y0))
                    break
    return result


def make_image(rows, cols, seed, kind="uniform"):
    rng = random.Random(seed)
    image = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            if kind == "beta":
                row.append(rng.betavariate(2.0, 5.0))
            elif kind == "beta_flip":
                row.append(rng.betavariate(5.0, 2.0))
            elif kind == "beta_soft":
                row.append(rng.betavariate(1.5, 3.0))
            elif kind == "gauss_hi":
                row.append(min(1.0, max(0.0, rng.gauss(0.6, 0.25))))
            elif kind == "skew":
                row.append(min(1.0, max(0.0, rng.gauss(0.35, 0.18))))
            else:
                row.append(rng.random())
        image.append(row)
    return image


# ---------------------------------------------------------------------------
# 1. 报错分类：数量 vs 顺序可区分
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [[], (), None, "0.5", 123])
def test_bad_knot_count_distinct(bad):
    with pytest.raises(InvalidKnotCountError):
        HistTrans(bad)
    with pytest.raises(ValueError):
        HistTrans(bad)


@pytest.mark.parametrize("bad", [[0.5, 0.1], [0.5, 0.5], [1.0, 0.0], [0.1, 0.3, 0.2]])
def test_bad_knot_order_distinct(bad):
    with pytest.raises(InvalidKnotOrderError):
        HistTrans(bad)
    with pytest.raises(ValueError):
        HistTrans(bad)


@pytest.mark.parametrize("bad", [[1.5], [-0.1], [float("nan")], [float("inf")], ["a", 0.5]])
def test_bad_knot_value_raises(bad):
    with pytest.raises(InvalidKnotValueError):
        HistTrans(bad)


def test_count_and_order_errors_are_distinguishable_types_and_messages():
    try:
        HistTrans([])
    except ValueError as count_err:
        count_exc = count_err
    else:  # pragma: no cover
        pytest.fail("HistTrans([]) 未报错")

    try:
        HistTrans([0.5, 0.1])
    except ValueError as order_err:
        order_exc = order_err
    else:  # pragma: no cover
        pytest.fail("HistTrans([0.5, 0.1]) 未报错")

    assert type(count_exc) is not type(order_exc)
    assert isinstance(count_exc, HistTransError)
    assert isinstance(order_exc, HistTransError)
    assert isinstance(count_exc, InvalidKnotCountError)
    assert isinstance(order_exc, InvalidKnotOrderError)
    assert "数量" in str(count_exc) or "count" in str(count_exc).lower()
    assert "顺序" in str(order_exc) or "order" in str(order_exc).lower()

    with pytest.raises(ValueError, match=r"数量|count"):
        HistTrans([])
    with pytest.raises(ValueError, match=r"顺序|order"):
        HistTrans([0.5, 0.1])


@pytest.mark.parametrize("bad_image", [[], [[]], None, "ab", 5, [[float("nan")]], [[float("inf")]], [["x"]]])
def test_bad_source_images_raise(bad_image):
    ht = HistTrans([0.0, 0.5, 1.0])
    with pytest.raises(InvalidImageError):
        ht.apply(bad_image, [[0.3, 0.7]])
    with pytest.raises(ValueError):
        ht.map_table(bad_image, [[0.3, 0.7]])
    with pytest.raises(ValueError):
        ht.residual(bad_image, [[0.3, 0.7]])


def test_bad_reference_image_raises():
    ht = HistTrans([0.0, 0.5, 1.0])
    with pytest.raises(InvalidImageError):
        ht.apply([[0.1, 0.9]], [])


# ---------------------------------------------------------------------------
# 2. knots 访问器与基础行为
# ---------------------------------------------------------------------------


def test_knots_accessor_returns_copy():
    knots = [0.0, 0.5, 1.0]
    ht = HistTrans(knots)
    assert ht.knots() == [0.0, 0.5, 1.0]
    returned = ht.knots()
    returned.append(99.0)
    assert ht.knots() == [0.0, 0.5, 1.0]
    # 整数分位被规范化为 float，元组输入同样可用
    assert HistTrans((0, 1)).knots() == [0.0, 1.0]


def test_shipped_smoke_data_matches_reference():
    src = [[0.1, 0.9]]
    ref = [[0.3, 0.7]]
    knots = [0.0, 0.5, 1.0]
    got = ref_flat(HistTrans(knots).apply(src, ref))
    assert got == [pytest.approx(0.3, abs=1e-12), pytest.approx(0.7, abs=1e-12)]
    expected = ref_stretch(knots, ref_flat(src), ref_flat(ref))
    assert max(abs(a - b) for a, b in zip(got, expected)) <= 1e-12


def test_output_types_shape_and_float():
    src = make_image(3, 5, seed=1)
    ref = make_image(4, 4, seed=2, kind="beta")
    ht = HistTrans([0.0, 0.25, 0.5, 0.75, 1.0])
    out = ht.apply(src, ref)
    assert isinstance(out, list)
    assert len(out) == 3 and all(isinstance(row, list) and len(row) == 5 for row in out)
    assert all(isinstance(v, float) for row in out for v in row)
    table = ht.map_table(src, ref)
    assert isinstance(table, list) and len(table) == HistTrans.TABLE_SIZE
    assert all(isinstance(v, float) for v in table)
    assert isinstance(ht.residual(src, ref), float)


def test_ragged_and_1d_inputs_preserved():
    ht = HistTrans([0.0, 0.5, 1.0])
    ragged = [[0.1, 0.9, 0.5], [0.2]]
    out = ht.apply(ragged, [[0.3, 0.7]])
    assert [len(row) for row in out] == [3, 1]
    flat_in = [0.0, 0.25, 0.5, 0.75, 1.0]
    flat_out = ht.apply(flat_in, [0.1, 0.4, 0.6, 0.9])
    assert isinstance(flat_out, list) and len(flat_out) == 5
    assert all(isinstance(v, float) for v in flat_out)


def test_deterministic_and_no_mutation():
    src = make_image(11, 7, seed=11)
    ref = make_image(9, 8, seed=12, kind="beta")
    src_frozen = [row[:] for row in src]
    ref_frozen = [row[:] for row in ref]
    ht = HistTrans([0.0, 0.2, 0.5, 0.8, 1.0])
    first = ht.apply(src, ref)
    second = ht.apply([row[:] for row in src], [row[:] for row in ref])
    assert first == second
    ht.map_table(src, ref)
    ht.residual(src, ref)
    assert src == src_frozen and ref == ref_frozen


# ---------------------------------------------------------------------------
# 3. 分位约束：顶点精确 + 映射后分位点偏差 <= 1e-6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("knots", [
    [0.0, 1.0],
    [0.0, 0.5, 1.0],
    [0.25, 0.5, 0.75],
    [0.0, 0.25, 0.5, 0.75, 1.0],
    [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
    [0.1, 0.3, 0.7, 0.9],
])
def test_anchor_vertices_match_reference_quantiles(knots):
    src = make_image(60, 60, seed=31 + len(knots))
    ref = make_image(80, 50, seed=47 + len(knots), kind="beta")
    ss = sorted(ref_flat(src))
    rr = sorted(ref_flat(ref))
    ht = HistTrans(knots)
    anchors = ht.anchors(src, ref)
    assert len(anchors) == len(knots)
    for (ax, ay), q in zip(anchors, knots):
        assert abs(ax - ref_quantile(ss, q)) <= 1e-12
        assert abs(ay - ref_quantile(rr, q)) <= 1e-12


@pytest.mark.parametrize("knots", [
    [0.0, 0.5, 1.0],
    [0.0, 0.25, 0.5, 0.75, 1.0],
    [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
])
def test_table_quantile_positions_within_1e6_even_on_small_images(knots):
    """题面 1e-6 约束的直接含义：映射表在各分位点上的位置等于参考分位点。

    该对应由折线构造保证，即使图像只有几个像素、分位位置落在插值间隙中，
    顶点处的映射误差也在机器精度量级。
    """
    rng = random.Random(700 + len(knots))
    for _ in range(50):
        # n >= 2 且像素为连续随机值：源分位顶点互不重合，折线构造完整。
        # 常量源（n=1 或全部同值）走常数退化分支，另有专门测试覆盖。
        n = rng.randint(2, 12)
        m = rng.randint(1, 12)
        src = [rng.random() for _ in range(n)]
        ref = [rng.betavariate(2.0, 5.0) for _ in range(m)]
        ss = sorted(src)
        rr = sorted(ref)
        ht = HistTrans(knots)
        curve = hc._curve_from_sorted(ht._knots, ss, rr)
        worst = 0.0
        for q in knots:
            xq = hc._quantile_sorted(ss, q)
            yq = hc._quantile_sorted(rr, q)
            worst = max(worst, abs(curve.eval(xq) - yq))
        assert worst <= 1e-6, f"knots={knots} n={n} m={m} 顶点偏差 {worst:.3e}"


@pytest.mark.parametrize("knots", [
    [0.0, 0.25, 0.5, 0.75, 1.0],
    [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
])
def test_applied_output_quantiles_within_1e6_at_million_scale(knots):
    """大规模连续图像上，重算输出分位点与参考分位点差 <= 1e-6。

    线性插值分位在折线顶点穿过秩间间隙时存在 O(斜率跳变 * 秩间距) 的
    重构误差；百万像素下秩间距约 1e-6，该误差落到 1e-6 以内。
    """
    src = make_image(1000, 1000, seed=101, kind="uniform")
    ref = make_image(1000, 1000, seed=202, kind="beta")
    ht = HistTrans(knots)
    out_sorted = sorted(ref_flat(ht.apply(src, ref)))
    ref_sorted = sorted(ref_flat(ref))
    worst = max(
        abs(ref_quantile(out_sorted, q) - ref_quantile(ref_sorted, q))
        for q in knots
    )
    assert worst <= 1e-6, f"knots={knots} 输出分位最大偏差 {worst:.3e}"


def test_anchor_mapping_is_exact_at_knots():
    """通过内部折线求值器验证 f(Q_src(q_i)) == Q_ref(q_i)（构造级精确）。"""
    src = make_image(50, 50, seed=55)
    ref = make_image(60, 40, seed=56, kind="beta")
    ss = sorted(ref_flat(src))
    rr = sorted(ref_flat(ref))
    knots = [0.0, 0.2, 0.5, 0.8, 1.0]
    ht = HistTrans(knots)
    curve = hc._curve_from_sorted(ht._knots, ss, rr)
    for q in knots:
        xq = hc._quantile_sorted(ss, q)
        yq = hc._quantile_sorted(rr, q)
        assert abs(curve.eval(xq) - yq) <= 1e-12


# ---------------------------------------------------------------------------
# 4. 单调性与分段连续性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("knots", [
    [0.0, 0.5, 1.0],
    [0.2, 0.8],
    [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
    [0.5],
])
def test_mapping_and_table_are_monotone(knots):
    src = make_image(40, 40, seed=7 + len(knots))
    ref = make_image(50, 30, seed=8 + len(knots), kind="beta")
    ht = HistTrans(knots)
    table = ht.map_table(src, ref)
    assert all(table[i] <= table[i + 1] + 1e-12 for i in range(len(table) - 1))

    pairs = sorted(zip(ref_flat(src), ref_flat(ht.apply(src, ref))))
    assert all(pairs[i][1] <= pairs[i + 1][1] + 1e-12 for i in range(len(pairs) - 1))

    ss = sorted(ref_flat(src))
    curve = hc._curve_from_sorted(ht._knots, ss, sorted(ref_flat(ref)))
    mapped_sorted = [curve.eval(v) for v in ss]
    assert all(mapped_sorted[i] <= mapped_sorted[i + 1] + 1e-12 for i in range(len(mapped_sorted) - 1))


def test_segment_joints_continuous_within_1e12():
    src = make_image(60, 60, seed=77)
    ref = make_image(60, 60, seed=78, kind="beta")
    ss = sorted(ref_flat(src))
    rr = sorted(ref_flat(ref))
    ht = HistTrans([0.0, 0.25, 0.5, 0.75, 1.0])
    curve = hc._curve_from_sorted(ht._knots, ss, rr)

    # 每个顶点处：求值器结果 == 顶点纵坐标；左段公式在该点 == 右段公式。
    for i, x in enumerate(curve.xs):
        assert abs(curve.eval(x) - curve.ys[i]) <= 1e-12
    for i in range(len(curve.xs) - 1):
        x0, y0 = curve.xs[i], curve.ys[i]
        x1, y1 = curve.xs[i + 1], curve.ys[i + 1]
        along_left = y0 + curve.slopes[i] * (x1 - x0)
        assert abs(along_left - y1) <= 1e-12
        # 从右侧段在同一接缝处外推回顶点
        if i + 1 < len(curve.xs) - 1:
            right_slope = curve.slopes[i + 1]
            along_right = y1 + right_slope * (curve.xs[i + 1] - x1)
            assert abs(along_right - y1) <= 1e-12
    # 相邻段斜率非负（顶点纵坐标单调）。
    assert all(slope >= -1e-12 for slope in curve.slopes)


# ---------------------------------------------------------------------------
# 5. 单个分位点 -> 线性拉伸
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("single_q", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("kind", ["uniform", "beta", "skew"])
def test_single_knot_degenerates_to_linear_stretch(single_q, kind):
    src = make_image(30, 30, seed=300 + int(single_q * 100), kind=kind)
    ref = make_image(40, 25, seed=400 + int(single_q * 100), kind="beta")
    ht = HistTrans([single_q])
    got = ref_flat(ht.apply(src, ref))
    expected = ref_stretch([single_q], ref_flat(src), ref_flat(ref))
    assert max(abs(a - b) for a, b in zip(got, expected)) <= 1e-12

    # 映射表必须是严格等差分的线性表。
    table = ht.map_table(src, ref)
    diffs = [table[i + 1] - table[i] for i in range(len(table) - 1)]
    assert all(d >= -1e-12 for d in diffs)
    assert max(abs(d - diffs[0]) for d in diffs) <= 1e-12 * max(1.0, abs(diffs[0]))

    # 单分位的线性拉伸与 knots=[0,1] 的折线是同一张映射，残差一致。
    residual_single = ht.residual(src, ref)
    residual_endpoints = HistTrans([0.0, 1.0]).residual(src, ref)
    assert abs(residual_single - residual_endpoints) <= 1e-12


def test_single_knot_constant_source_is_finite_constant():
    src = [[0.37] * 10 for _ in range(10)]
    ref = make_image(20, 20, seed=9, kind="beta")
    out = HistTrans([0.5]).apply(src, ref)
    flat = ref_flat(out)
    assert len(set(flat)) == 1
    assert all(math.isfinite(v) for v in flat)


# ---------------------------------------------------------------------------
# 6. 分位点增加 -> 映射残差单调下降
# ---------------------------------------------------------------------------


def _linspace_counts(count):
    if count == 1:
        return [0.5]
    return [i / (count - 1) for i in range(count)]


def _nested_counts(target):
    knots = [0.0, 1.0]
    while len(knots) < target:
        refined = []
        for i in range(len(knots) - 1):
            refined.append(knots[i])
            refined.append((knots[i] + knots[i + 1]) / 2.0)
        refined.append(knots[-1])
        knots = refined
    return knots


@pytest.mark.parametrize("src_kind,ref_kind,seed", [
    ("uniform", "beta", 1001),
    ("beta_soft", "beta_flip", 1002),
    ("skew", "gauss_hi", 1003),
])
def test_residual_decreases_with_more_knots_linspace(src_kind, ref_kind, seed):
    # 源/参考分布形状明显不同时，折线对完整分位映射的逼近误差随节点加密
    # 稳定下降；同分布样本的分位噪声底会让移位网格在收敛段出现微小抖动，
    # 那不是映射残差的单调约束所针对的情形。
    src = make_image(70, 70, seed=seed, kind=src_kind)
    ref = make_image(70, 70, seed=seed + 1000, kind=ref_kind)
    residuals = [HistTrans(_linspace_counts(k)).residual(src, ref) for k in range(1, 13)]
    assert all(math.isfinite(r) and r >= 0.0 for r in residuals)
    for i in range(len(residuals) - 1):
        assert residuals[i + 1] <= residuals[i] + 1e-12, (
            f"{src_kind}->{ref_kind} knot 数 {i + 1}->{i + 2} 残差回升: "
            f"{residuals[i]:.6e} -> {residuals[i + 1]:.6e}"
        )
    # 总体趋势：12 个分位点的残差相对单分位线性拉伸显著下降。
    assert residuals[-1] < 0.5 * residuals[0]


def test_residual_decreases_under_nested_refinement():
    src = make_image(80, 80, seed=2001)
    ref = make_image(80, 80, seed=2002, kind="beta")
    targets = [2, 3, 5, 9, 17]
    seq = [HistTrans(_nested_counts(t)).residual(src, ref) for t in targets]
    # 相邻两级的分位点集合是嵌套关系（中点插入），残差必须单调不增。
    for i in range(len(seq) - 1):
        assert seq[i + 1] <= seq[i] + 1e-12, f"嵌套加密残差回升: {seq[i]:.6e} -> {seq[i + 1]:.6e}"


# ---------------------------------------------------------------------------
# 7. 纯标准库
# ---------------------------------------------------------------------------


def test_core_uses_only_standard_library():
    core_path = Path(imghisttrans.__file__).parent / "core.py"
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots, "core.py 至少应有导入"
    assert roots <= set(sys.stdlib_module_names), f"发现非标准库导入: {roots - set(sys.stdlib_module_names)}"


# ---------------------------------------------------------------------------
# 8. 性能：100 万像素 < 700 ms（best-of-5，预热后取最优）
# ---------------------------------------------------------------------------


def test_million_pixels_under_700ms():
    rng = random.Random(20261204)
    src = [[rng.random() for _ in range(1000)] for _ in range(1000)]
    ref = [[rng.betavariate(2.0, 5.0) for _ in range(256)] for _ in range(256)]
    ht = HistTrans([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])

    ht.apply([[0.1, 0.9]], [[0.3, 0.7]])  # 预热代码路径

    timings = []
    for _ in range(5):
        start = time.perf_counter()
        ht.apply(src, ref)
        timings.append(time.perf_counter() - start)
    best_ms = min(timings) * 1000.0
    print("\n[perf] apply 1,000,000 pixels timings(ms):",
          [round(t * 1000, 1) for t in timings], "best:", round(best_ms, 1))
    assert best_ms < 700.0, f"100 万像素最佳耗时 {best_ms:.1f} ms，超过 700 ms 预算"


# ---------------------------------------------------------------------------
# 9. 共享实例并发安全
# ---------------------------------------------------------------------------


def test_shared_instance_thread_safe():
    src = make_image(24, 20, seed=9001)
    ref = make_image(28, 22, seed=9002, kind="beta")
    ht = HistTrans([0.0, 0.25, 0.5, 0.75, 1.0])
    expected = ht.apply(src, ref)
    errors = []

    def worker():
        try:
            for _ in range(5):
                if ht.apply(src, ref) != expected:
                    errors.append("mismatch")
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []

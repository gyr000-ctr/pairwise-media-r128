"""imghisttrans 核心 API（初始未实现，仅标准库）。"""


class HistTrans:
    def __init__(self, knots):
        """构造"""
        raise NotImplementedError

    def map_table(self, src, ref):
        """映射表"""
        raise NotImplementedError

    def apply(self, src, ref):
        """应用"""
        raise NotImplementedError

"""imgtontransfer 核心 API（初始未实现，仅标准库）。"""


class TonTransfer:
    def __init__(self, bins):
        """构造"""
        raise NotImplementedError

    def curve(self, src, ref):
        """色调曲线"""
        raise NotImplementedError

    def apply(self, src, ref):
        """迁移"""
        raise NotImplementedError

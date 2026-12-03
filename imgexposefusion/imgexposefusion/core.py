"""imgexposefusion 核心 API（初始未实现，仅标准库）。"""


class ExposeFusion:
    def __init__(self, levels):
        """构造"""
        raise NotImplementedError

    def weights(self, frames):
        """权重"""
        raise NotImplementedError

    def fuse(self, frames):
        """融合"""
        raise NotImplementedError

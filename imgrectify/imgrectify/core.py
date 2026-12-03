"""imgrectify 核心 API（初始未实现，仅标准库）。"""


class Rectify:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def corners(self, image):
        """四角"""
        raise NotImplementedError

    def rectify(self, image):
        """校正"""
        raise NotImplementedError

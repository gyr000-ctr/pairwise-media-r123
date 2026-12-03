"""grassinstance 核心 API（初始未实现，仅标准库）。"""


class GrassInstance:
    def __init__(self, cell):
        """构造"""
        raise NotImplementedError

    def build(self, items):
        """建格"""
        raise NotImplementedError

    def visible(self, frustum):
        """可见集合"""
        raise NotImplementedError

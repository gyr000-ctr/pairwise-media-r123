"""lensflare 核心 API（初始未实现，仅标准库）。"""


class LensFlare:
    def __init__(self, ghosts):
        """构造"""
        raise NotImplementedError

    def visible(self, sun, depth):
        """是否可见"""
        raise NotImplementedError

    def chain(self, sun):
        """光斑链"""
        raise NotImplementedError

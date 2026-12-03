"""terrainclipmap 核心 API（初始未实现，仅标准库）。"""


class Clipmap:
    def __init__(self, levels, size):
        """构造"""
        raise NotImplementedError

    def move(self, eye):
        """移动视点"""
        raise NotImplementedError

    def block(self, level, i):
        """取块"""
        raise NotImplementedError

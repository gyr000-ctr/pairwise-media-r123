"""skyatmosphere 核心 API（初始未实现，仅标准库）。"""


class Atmosphere:
    def __init__(self, lut):
        """构造"""
        raise NotImplementedError

    def transmittance(self, h, mu):
        """透射率"""
        raise NotImplementedError

    def scatter(self, view, sun):
        """散射强度"""
        raise NotImplementedError

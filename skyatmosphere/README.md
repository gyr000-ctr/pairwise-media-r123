# skyatmosphere

## 题面（可直接粘贴）

大气散射（单次散射积分 + 透射率 LUT）。约束：必须预计算光学深度与透射率查找表并按视线参数查表插值，查表结果与逐点解析积分 ≤1e-6；单次散射强度与暴力沿视线积分 ≤1% ；太阳在地平线以下时天空亮度必须单调趋 0（可测）；LUT 分辨率增大时误差单调下降（可测）；1 万次求值不超过 700 ms；非法 LUT 分辨率与非法散射系数可区分报错。 工作目录为仓库内的 skyatmosphere/。 验收：cd skyatmosphere && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd skyatmosphere && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

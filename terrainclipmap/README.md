# terrainclipmap

## 题面（可直接粘贴）

地形裁剪贴图（环形层级环带 + 顶点重定位）。约束：必须用裁剪贴图维护同心层级环带，每级分辨率为上一级两倍且覆盖范围随级数收缩（逐级可测）；顶点必须按视点位置重定位到网格对齐点，重定位后层级间接缝无裂缝（相邻级边界顶点位置一致，≤1e-12）；环形块的索引映射与解析式 ≤1e-12 且块数恒定；1 万次更新不超过 600 ms；非法层级数与非法视点可区分报错。 工作目录为仓库内的 terrainclipmap/。 验收：cd terrainclipmap && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd terrainclipmap && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

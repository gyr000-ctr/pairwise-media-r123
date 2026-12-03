# waterfft

## 题面（可直接粘贴）

水面 FFT（频谱演化 + 逆变换 + 高度场）。约束：必须用高斯随机数与色散关系生成初始频谱，并按色散关系演化相位，演化后能量谱与解析式 ≤1e-9；逆变换得到高度场且与直接求和 ≤1e-6；时间 0 时演化不改变频谱（≤1e-12）；高度场均值必须为 0（≤1e-9）；1 万格不超过 800 ms；非法格边长（非 2 的幂）与非法时间可区分报错。 工作目录为仓库内的 waterfft/。 验收：cd waterfft && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd waterfft && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

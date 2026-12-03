# grassinstance

## 题面（可直接粘贴）

草地实例化（分块格 + 视锥剔除 + 距离退化）。约束：必须用分块格组织草叶实例并用视锥剔除整块，剔除结果与逐实例视锥测试一致（≤1e-12）且保守（不得剔除可见实例）；距离退化必须把远处整块合并为低模（合并比可测）；实例顺序在剔除后保持原序（稳定）；格尺寸变化不改变可见集合（逐次可测）；1 万实例不超过 500 ms；非法格尺寸与非法视锥可区分报错。 工作目录为仓库内的 grassinstance/。 验收：cd grassinstance && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd grassinstance && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

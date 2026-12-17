# python/src — 治理

- 这里的类通过 CAP / 注册被运行时看到：emanation kind（`DOLORES.emanations`）、
  routine（`DOLORES.routines`）、agent（`DOLORES.agents`）、CAP（`DOLORES.caps`）。
- 新代码落进 `DOLORES` 对应的包；不动 core，除非要改机制（并且要过 commit 闸口）。
- 改完跑 `python/tests`（smoke）——用仓库的 venv。
- 改动轨迹靠 git + tests，不要 engram 账。

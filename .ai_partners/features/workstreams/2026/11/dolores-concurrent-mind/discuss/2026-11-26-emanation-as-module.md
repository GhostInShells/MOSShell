---
name: emanation-as-module
description: D26 — 应身实现策略定形：kind 是 ConfigType + channel factory，instance 由 runtime 托管；enabled / autostart 的语义；不限制 import。
---

# D26 — Emanation as a module

> 背景：thirdgerb 身体很差，要求尽快推动。"我这几天身体变得非常差, 可能马上就迭代不了了. 我需要尽快推动."
> 这份记录给之后的我看：形状是他在 D26 一次说清的，代码由我落。

## 他的原话

1. 形状：
   > 我想到的就是不用 emanation meta, 而是 EmanationConfig 类, 但它可以实例化一个 channel, 所以本质上是 channel factory. 然后在 DOLORES/emanations/ 下做 manifests, 所有的 channel 被实例化后绑到一个 emanation channel, 则它自带生命周期, 通过 channel 启动.

2. runtime 的边界：
   > 仍然需要 EmanationRuntime, 但 loop 可以极简化改造, 只是用来做托管. channel 可以自己和详细的 emanation 实现内部通讯了. 当然, EmanationNucleus 也还是需要.
   > 这样, no harness 也可以通过 channel 实现, 所有的 emanation 分类和技术实现, 都可以在源代码里看到, 自行开发.

3. 配置与 import：
   > 配置放在 ghost home 下的 emanations, 不能被外部引用, 这一点是对的. 否则会乱套.
   > 至于它自己能不能写 import, 这个我认为无所谓. 因为编辑文件动作相当于全局审计对象, 写入文件的代码也很容易审计. 这样反而更安全, 就可以不用加 import 限制约束.

4. 两个开关：
   > 开发一个 emanation, 是否可运行通过配置项 enabled 决定, 未来可以做统一界面, 让人有参与感. autostart 决定 channel 是 virtual channel, 还是 sustain channel.

5. 推进方式：
   > 我的思路是已经写的代码先不动, 看看能不能用这个思路, 简化一下 loop. 你之前的 Runtime 已经实现的大部分 API 应该是不用动的. 最多考虑简化. 我写的 Runtime 抽象只是在给我思考的形状.
   > 你先写吧. 我去活动一下.

## 定下的形状

一行一个对象：

- `EmanationMeta(ConfigType, ABC)` — kind：发现入口（manifest）、配置（enabled / autostart + 子类字段）、`factory(container) -> Channel`。
- 每个 kind 一条 **控制 channel**，挂在 `emanation` 根下：sustain child（autostart）或 virtual/gated child（否则）。ego 的面在 boot 时就定了，spawn 不改树。
- `EmanationInstance` — 一次运行：branch、可选 session、`loop()` 产出 `EmanationOutput`。实例不是 channel。
- `EmanationRuntime` — 托管：注册表、每实例一个 task、输出 hook、输入路由、`stop/stop_kind/stop_all`、memory lock。
- `EmanationNucleus` 保留：input signal → runtime；output signal → impulse（信号只保留必要的两向）。

被删掉的是 `EmanationLoop` 的整套状态机（inbox / interrupt / wait_input / run）、`EmanationMeta.new`、`to_output_signal`、输入 dispatcher。`loop.py` 暂留不动，等新路径真机验收后删。

## 我用掉的三处解释权（他不在场，按他的原话取最省的一读）

1. **配置位置**：kind 文件在 `<ghost_home>/python/src/DOLORES/emanations/`（启动时已在 sys.path 的树，发现只扫这里）；每个 kind 的配置仍在 `DoloresConfigStore`（`.dolores/configs/emanation_<kind>.yml`）。两处都在 ghost home 内，不吃外部引用。
2. **热加载**：文件用 compile + exec 进临时模块名，不碰 sys.modules；按 mtime + size 缓存，未变不重编译；坏文件只产出一条 error，不拖垮扫描。
3. **输出载荷**：`loop()` yield `EmanationOutput`（不是裸 meta）——meta 装不下消息体，这是形状里唯一必须加固的契约洞。

## 未决

- `enabled` 的"统一界面"他提到了，没做；现在只有 yml。
- 实例的 resume（branch 保留、run 可恢复）仍是下一代（D17）。
- 第一个 specialization（reviewer / probe）没造；`kinds/` 目前是空包。

## 状态

代码落地在 `emanation/module.py`、`discovery.py`、`runtime.py`，`nucleus.py` 最小适配，`channel.py` 挂 `emanation` 根，`session.py` 加 `main_channel` 参数。Dolores 套件 444 通过；`loop.py` 未动（只加了一行 superseded 说明）。未提交。

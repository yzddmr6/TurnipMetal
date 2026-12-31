<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
<div align="center">

# TurnipMetal

**让 Apple 的 Metal 原生运行在高通 Adreno GPU 上**

面向 Adreno 的完整 Metal 驱动：用户态驱动、着色器编译器与内核调度核心。<br>
系统把它当作一块普通的 GPU 加载，桌面、应用与机器学习框架无需改动。

![Metal](https://img.shields.io/badge/Metal-3%20%7C%204-lightgrey) ![GPU](https://img.shields.io/badge/GPU-Adreno%20830-red) ![tests](https://img.shields.io/badge/conformance-360%2F360-brightgreen) [![license](https://img.shields.io/badge/license-BSD--2--Clause--Patent-blue)](LICENSE)

[支持状态](#支持状态) · [性能](#性能) · [架构](#架构) · [技术路线对比](#技术路线对比) · [移植](#移植) · [构建](#构建) · [English](README.en.md)

<a href="docs/images/metal.jpg"><img src="docs/images/tablet.jpg" alt="Metal 应用运行在骁龙 8 至尊版平板上" width="100%"></a>

<sub>屏幕画面为真机截图，机身为示意图</sub>

| 360 / 360 | 约 4,500 | 32 µs | 75 词/秒 |
| :---: | :---: | :---: | :---: |
| 真机一致性用例全部通过 | MotionMark 1.3.1（Safari） | 提交一个任务并等它完成 | 本地大模型 Qwen3 0.6B（MLX） |

</div>

## 特点

- **Metal 3 与 Metal 4**：硬件光线追踪、网格着色器、瓦片着色器、稀疏资源、函数指针与机器学习编码器；两套接口共用一个录制层，资源、屏障与同步规则只实现一次。
- **直接编译到机器码**：着色器从 Metal 的中间码（AIR）编译为 Adreno 机器码，不经过 SPIR-V 或 Vulkan 转译；编译在系统的编译服务中进行，结果进入系统的着色器缓存。
- **以 Mesa 为基础**：分块渲染、帧缓冲压缩与硬件勘误来自 Mesa 的 Turnip 与 ir3，由上游持续维护。
- **自带内核核心**：内存归还、跨进程时间线、多队列抢占与按用时公平调度均与芯片无关，硬件驱动只需实现一个头文件。
- **图形与计算**：支持 OpenGL、OpenCL 与 WebGPU，以及 PyTorch、MLX 与 llama.cpp。
- **代码精简**：用户态约 2.3 万行，没有运行时开关，除系统的合成器外，没有按应用或机型走的分支。

## 支持状态

✅ 支持　🟡 部分支持或移植中

### GPU 与设备

| GPU | 芯片 | 设备 | 状态 |
| --- | --- | --- | --- |
| Adreno 830 | 骁龙 8 至尊版（SM8750） | 一加平板 2 Pro、OPPO Pad 4 Pro、OnePlus Pad 3，macOS 27 | ✅ 日常使用 |
| Adreno 830 | 骁龙 8 至尊版（SM8750） | 一加 13，macOS 27 | 🟡 移植中 |

骁龙 8 至尊版各机型的 GPU 相同，共用同一份驱动包；硬件驱动位于 [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos)，新设备只需提供固件与接线代码，见[移植](#移植)。

### 功能

| 领域 | 状态 | 支持的功能 |
| --- | :---: | --- |
| 渲染 | ✅ | 曲面细分、最多 8 个采样的多重采样与自定义采样位置、可编程混合、光栅顺序组、重心坐标、可变光栅化率、顶点放大 |
| 网格着色器 | ✅ | 对象函数与网格函数，数量可由 GPU 给出 |
| 光线追踪 | ✅ | 由 GPU 的光线追踪单元求交：相交器、光线查询、相交函数、实例嵌套、加速结构更新与压缩 |
| 瓦片着色器与 imageblock | 🟡 | 隐式与显式布局（含多重采样和多层）、通道内的线程组内存；缺与附件共用内存的显式布局，以及和深度或模板一起返回的显式布局 |
| GPU 驱动的渲染 | ✅ | 间接命令缓冲，绘制与计算均可由 GPU 写入 |
| 计算 | ✅ | SIMD 组矩阵、64 位原子操作、函数指针与函数表、动态库 |
| 资源 | ✅ | 稀疏缓冲与稀疏贴图、参数缓冲、资源堆、跨进程共享的事件与表面 |
| Metal 4 | ✅ | 命令队列、参数表、编译器、归档、屏障、时间戳、纹理视图池、张量与机器学习编码器 |
| OpenGL、OpenCL | ✅ | 经系统自带的渲染器 |

GPU 家族报告为 Apple 1–6、Mac 1–2、Common 1–3 与 Metal 4。Apple 功能表里每一项的状态、缺口和正在做的人见[功能覆盖](docs/COVERAGE.md)，边界见[架构](docs/ARCHITECTURE.md#目前不支持)。

## 性能

一加平板 2 Pro，默认设置，同一版本的系统与驱动：

| 项目 | 结果 |
| --- | ---: |
| 网页滚动 | 115 帧/秒（屏幕 120 Hz） |
| MotionMark 1.3.1（Safari，browserbench.org） | 约 4,500 |
| 提交一个任务并等它完成 | 32 µs |
| 应用首次打开 GPU | 20 ms |
| MLX，Qwen3 0.6B（4 位量化） | 75 词/秒 |
| MLX 单精度矩阵乘法，2048 × 2048 | 286 GFLOPS |

测试方法见[测试](docs/TESTING.md)。

## 架构

```mermaid
flowchart TB
    subgraph app["应用进程"]
        framework["Metal.framework（系统）"] --> driver["driver<br/>Metal 的规则"]
        driver --> backend["backend<br/>Adreno 的规则，内含 Mesa Turnip"]
    end
    subgraph service["系统的 Metal 编译服务"]
        compiler["compiler<br/>AIR → NIR → 机器码"]
    end
    subgraph kernel["XNU 内核"]
        core["kernel<br/>内存、时间线、调度"]
        chip["硬件驱动（由系统项目提供）<br/>供电、命令环、恢复"]
        core -- "GpuHardware.h" --> chip
    end
    framework -- "缓存中没有的着色器" --> compiler
    compiler -- "shader_abi.h" --> driver
    backend -- "gpu_abi.h" --> core
    chip --> hw["Adreno"]
```

三条设计原则：

1. **每个事实只由一处掌管。** 内存能否收回只由内核判断，影响机器码的状态只由一个头文件定义。
2. **系统和上游已有的不重写。** 命令缓冲的状态、反射和缓存归 Metal.framework，硬件细节归 Mesa。
3. **差别只落在一处。** 换芯片、换系统、换设备各有固定的位置，其他代码不需要知道。

| 目录 | 职责 |
| --- | --- |
| `gpu_abi.h`、`shader_abi.h` | 两份接口：用户态与内核、编译器与驱动 |
| `driver/` | Metal 对象：资源、编码器、管线、屏障 |
| `backend/` | 把要画的内容变成 Adreno 命令 |
| `compiler/` | 着色器编译 |
| `mesa/` | 对 Mesa 的补丁 |
| `kernel/` | 内存、时间线、调度；对硬件的要求写在 `GpuHardware.h` |

## 技术路线对比

| | 转译到 Vulkan | 自写命令流 | **TurnipMetal** |
| --- | --- | --- | --- |
| 着色器 | AIR → SPIR-V → NIR → 机器码 | AIR → NIR → 机器码，自写解析与优化 | AIR → NIR → 机器码，解析用上游 LLVM |
| 编译位置 | 应用进程 | 应用进程 | 系统的编译服务，结果由系统缓存 |
| 硬件细节 | Mesa，中间隔着转译层 | 自行实现与维护 | Mesa，直接调用 |
| 命令缓冲、反射、缓存 | 自写 | 自写 | 由 Metal.framework 提供 |
| 用户态代码 | 约 5.4 万行 | 约 17.9 万行 | **约 2.3 万行** |
| 提交一个任务并等它完成 | 204 µs | 67 µs | **32 µs** |
| 适合 | 快速支持一款新 GPU | 针对单款 GPU 深度优化 | 完整的桌面系统，长期维护 |

数据取自同一台平板，测试条件见[架构](docs/ARCHITECTURE.md)。

## 移植

一加平板 2 Pro、OPPO Pad 4 Pro 与 OnePlus Pad 3 直接安装 [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos) 即可，驱动已包含在内。其他设备从[移植指南](docs/PORTING.md)开始：

| 目标 | 需要完成的部分 | 无需改动的部分 |
| --- | --- | --- |
| 另一台骁龙 8 至尊版设备 | GPU 固件与接线代码 | TurnipMetal 与硬件驱动 |
| 另一颗 Adreno | 硬件驱动，实现 `kernel/GpuHardware.h` | 驱动、编译器与调度；着色器与命令流的差别由 Mesa 处理 |
| 另一个 Apple 系统 | 实现 `gpu_abi.h` 的内核，可直接使用 `kernel/` | 编译器与后端 |

## 构建

```bash
tools/build            # 得到 build/TurnipMetal.bundle
tools/test             # 不需要设备的全部测试
```

在 Linux 上构建，工具链位于容器中，macOS SDK 需自行从 Xcode 提取。每个 [Release](../../releases) 附有在真机上通过全量测试的驱动包。

## 参与

欢迎提交新设备、新芯片和新系统的移植。开始前请阅读[参与贡献](CONTRIBUTING.md)：核心代码不认识具体设备，声称支持的功能需要附上真机测试结果。

## 致谢

TurnipMetal 建立在以下工作之上：

- [Mesa](https://mesa3d.org/) 与 freedreno：Turnip 和 ir3 完成了最困难的部分；
- [LLVM](https://llvm.org/)：读取 Metal 的中间码；
- UniXNU 的 [ArmSmmu4K](https://github.com/UniXNU/ArmSmmu4K)：页表；
- Shad0w23333 的 [Adreno830](https://github.com/Shad0w23333/Adreno830)：内核核心在它的硬件驱动上长成；
- Leo Zhang、HuJK、Thxsry、Snapintosh 和各位贡献者。

相关项目：[AetherMetal](https://github.com/AristraHane/AetherMetal) 将 TurnipMetal 移植到 iOS 27 与 Adreno 840。

完整清单见 [NOTICE](NOTICE)。

## 许可

[BSD-2-Clause-Patent](LICENSE)；`kernel/` 与 Mesa 补丁为 MIT，以各文件的 SPDX 标识为准。

本项目与 Apple、高通和 Mesa 项目无隶属关系。Metal、macOS 和 iOS 是 Apple Inc. 的商标，Adreno 和 Snapdragon 是 Qualcomm 的商标。

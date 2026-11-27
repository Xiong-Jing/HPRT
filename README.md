# HPRT

Source code accompanying **“Efficient ray tracing on Sunway supercomputer via task-priority scheduling and hierarchical parallelism”** by Jing Xiong, Yan Yao, Jinshan Zhao, and Jianguo Liang.

HPRT adapts Blender Cycles to the Sunway SW26010-Pro processor using MPI, CPE parallelism, task scheduling, and memory optimizations.

Repository: <https://github.com/Xiong-Jing/HPRT>

## Code

- `cycles/device/`: host-side rendering and MPI code.
- `cycles/slave/`: Sunway CPE routines.
- `cycles/kernel/`: rendering kernels.
- `cycles/render/`: rendering sessions and tasks.
- `cycles/app/`: standalone application and XML scene reader.

## Requirements

The implementation requires Sunway SW26010-Pro hardware, its compiler and runtime libraries, MPI, and a compatible Cycles/Blender build environment. The repository contains component-level CMake files; a complete build environment and cluster launch scripts are not included.

## Experimental data

The paper describes the following workloads and measurements:

- **Instrument**: optimization and scalability tests, using a resolution of 1080 × 1920 pixels, 128 samples, and default tiles of 64 × 64 pixels.
- **GUITAR and APPLE**: performance comparisons between Sunway and an NVIDIA RTX 3080 Ti GPU.
- **Measurements**: each benchmark configuration was run independently five times; reported times are the averages. Timing covers the optimized hotspot functions, including their internal communication, rather than the entire rendering process.

Blender and Cycles are cited at <https://www.blender.org/> and <http://www.cycles-renderer.org/> as software sources. The paper does not specify the original providers or download links for the three scenes.

The current repository provides source code. Scene packages and per-run timing data are not included as identifiable files.

## Contact

Jianguo Liang: <ljg258@qfnu.edu.cn>

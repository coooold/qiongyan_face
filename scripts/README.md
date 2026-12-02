# 开发与复现工具

当前发布模型为 **v18**。网页启动、开发环境、缓存生成和几何约束见 [AGENTS.md](../AGENTS.md)。`dist/` 是实际网页源码与资产目录，启动网页不需要运行拟合脚本。

本次源码整理保留当前模型、v18 的必要冻结输入、当前局部求解器，以及通用关键点/GNM 参数反求工具。旧试验候选、重复截图和无依赖的历史流水线已裁剪；文件名里的旧版本号有时表示仍被导入的共享算法，并不代表整套旧流水线仍可重跑。

## 三类入口

| 类别 | 主要入口 | 用途 |
| --- | --- | --- |
| 当前模型与验收 | `export_face_detail_runtime_v18.mjs`、`audit_face_details_v18.py`、`audit_browser_export_v16.py` | 导出真实运行时曲面，检查当前几何、贴图、闭眼/视线/睫毛及浏览器 GLB |
| 当前局部重做 | `refine_inner_canthus_v18.py`、`refine_eye_position_v18.py`、`refine_subnasal_shadow_v18.py`、闭眼复现入口 | 在冻结 v17 基线上重做选定 v18 局部修正 |
| 通用逆向拟合 | `fit_multiview.py`、`fit_dense_multiview.py`、`refine_residual.py` | 使用二维标注求解 GNM 参数、相机及平滑残差；详见 [INVERSE_FITTING.md](INVERSE_FITTING.md) |

所有新结果写入新的 `.work/` 目录。保留 `baseline-*`、已接受的 `final/` 和原报告不动；新开发版本应建立自己的候选、输入指纹和验收记录。

## 准备缓存

先完成 [AGENTS.md 的离线环境与缓存步骤](../AGENTS.md)。其中模型数组、L0/S1/S2 算子、L2 镜像映射和三角形交叉检查程序用于离线流程。`RasterBackend` 首次使用时从 `texture_raster.cpp` 编译本地缓存。

细分算法、welded/render 索引区别和导出格式见 [SUBDIVISION.md](SUBDIVISION.md)。缓存中的 `vertices` 只是生成时的快照；新曲面始终重新计算 `stencil @ controls`。

## 当前 v18 的运行时与几何检查

导出生产代码实际计算的九组状态，不生成替代浏览器 GLB：

```bash
node scripts/export_face_detail_runtime_v18.mjs \
  --candidate dist/assets \
  --output .work/development-v18/runtime
```

对当前中立曲面进行几何审计，结果写入新目录：

```bash
python scripts/audit_face_details_v18.py \
  --geometry dist/assets \
  --atlas dist/assets/skin-reference-v18.png \
  --geometry-audit --allow-eye-position \
  --out .work/development-v18/geometry-audit
```

其余审计选项先看 `python scripts/audit_face_details_v18.py --help`。运行时审计需要分别导出冻结基线和候选的真实缓冲区；外观审计要绑定当前曲面、贴图与实际审查图片。修改资产后，旧报告的通过状态不能直接转移到新版本。

`audit_browser_export_v16.py` 的文件名沿用旧版本，但它读取当前网页资产。输入必须是从网页实际下载的 GLB 与设置 JSON；固定检查条件见 [AGENTS.md](../AGENTS.md)。这些大型临时下载与运行时缓冲区需要重新导出，不属于源码包。

## 精确复现当前闭眼修正

```bash
python scripts/data/v18/eye-position/final/reproduce_medial_closure_v18.py \
  --out .work/development-v18/closure
```

该入口使用 `closure-source05`、前向/斜内侧约束与非穿透约束，重建已接受的修正并校验其 SHA-256。`--skip-final-runtime` 可跳过最后一次九态导出。冻结依赖说明见 [CLOSURE_REPRODUCTION.md](data/v18/eye-position/final/CLOSURE_REPRODUCTION.md)。

复现所用的旧名资源仍有实际作用：`dist/assets/skin-reference-v16.png`、`face-animation-symmetry-v17.json` 是稀疏候选目录的导出回退；`blink-clearance-corrective.bin` 是整合前的基线检查对象。不要因为当前网页使用 v18 名称而删除它们。

## 重做当前局部提案

以下命令重新生成候选；它们不会自动代替新的多视角审查。

```bash
python scripts/refine_inner_canthus_v18.py \
  --diagnose --out .work/v18/canthus/diagnosis
python scripts/refine_inner_canthus_v18.py \
  --candidate --limit-mm .42 --out .work/development-v18/canthus

python scripts/refine_eye_position_v18.py \
  --out .work/development-v18/eye-position \
  --depths 0 3.5 --canthus scripts/data/v18/canthus/final

python scripts/refine_subnasal_shadow_v18.py \
  --build-final --out .work/development-v18/nose
```

眼位命令默认使用已接受的内眼角提案；如果同时开发新的内眼角，改用自己的候选目录，并重新验证两者组合后的闭眼和睫毛间隙。鼻部脚本使用保留的真实鼻孔语义标签、保护域、侧面目标及 UV 支持，不以贴图代替几何轮廓。

`integrate_face_details_v18.py --stage prepare` 会写正式 `dist/assets` 和 v18 整合目录；`finalize` 要求实际运行时、浏览器导出及导出前 fit 快照相互匹配。它们不是启动或预览命令。新一轮开发先建立新版本的整合目录与入口，再执行明确的整合和发布步骤。

## 为什么保留少量旧版本数据

当前流程仍实际读取下列稳定输入：v9 固定表面保护集，v10 鼻部和 L2 镜像对应，v13 耳朵保护域与口腔环，v14 侧面目标，v15 鼻孔几何/UV 支持，以及 v17 的三份全局接触对集合。它们是当前算法依赖，不能按版本号批量删除。

相反，`fitted.json` 中的 `historicalComparisons`、旧提案的失败候选路径和历次说明里的分数属于来源记录，不要求所有旧截图、贴图副本和候选缓存继续存在。当前发布记录与验收证据保留其原始内容；新测量应另写新报告。

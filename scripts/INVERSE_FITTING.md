# 关键点标注与 GNM 参数反求

保留的工具可以把多视角二维标注反推为共享的 GNM 身份/表情参数，再求解相机和局部平滑残差。它们适合开发新拟合任务；**当前 v18 的局部重做与闭眼复现走 [scripts/README.md](README.md) 中的独立入口**。

## 工具与输入

| 工具 | 主要输入 | 输出与作用 |
| --- | --- | --- |
| `fit_multiview.py` | 官方模型数组、身份初始化、手工点/轮廓，可选 MediaPipe 与对应表 | 初始身份、表情、六组正交相机、观测与纹理输入 |
| `fit_dense_multiview.py` | 基线 fit/原生顶点、原始观测、可编辑对应标注、照片及可选细分算子 | 联合优化 173 个身份参数、140 个表情参数与相机；可选共享残差 |
| `refine_residual.py` | 一次新拟合输出的 `fitted.json`、`texture_inputs.npz`、`observations.json` | 平滑三维残差与更新后的原生顶点；内部眼球/口腔组件随邻近区域刚性平移 |
| `audit_fit_geometry.py` | 新候选、比较基线、模型、参考图、细分缓存 | 同一观测下的误差和曲面方向、面积等几何诊断 |
| `check_fit_forward.mjs` | 候选 fit 与官方 GNM 模型 | 用 JavaScript 前向计算核对原生顶点与 bind-space 残差 |

示例输入保留在以下位置：

- `data/reference_landmarks.json`：原参考图的手工解剖点与轮廓行。
- `data/mediapipe_landmarks.json`：原参考图已有的二维检测点；不使用其估计深度作为真实三维约束。
- `data/face_correspondence.json`：可选检测点到 GNM 顶点的对应。
- `data/female_mean_identity.json`：原实验使用的初始化先验。
- `data/v2/annotations.json`：可编辑的明确稀疏对应与目标坐标。
- `data/v2/excluded-correspondences.json`：原实验排除的歧义对应说明。
- `data/v1-baseline/`：仅保留示例需要的 `fitted.json`、`fitted-vertices.bin`、`observations.json`，不再依赖旧候选与截图。

这些输入描述原来提供的参考图。换人物或更换照片时，需要提供新照片并重新测量二维点、轮廓和置信度；不能把原人物的检测点或初始化当成新图片的测量结果。

## 标注格式

`data/v2/annotations.json` 的 `observations` 列表使用以下字段：

| 字段 | 含义 |
| --- | --- |
| `view` | 六张 512×512 图块的索引 0–5：正面、左前、左侧、背面、右侧、右前 |
| `target` | 当前图块内的 `[x, y]` 像素坐标，左上原点、Y 向下 |
| `weight` | 观测的相对可信度；不是拟合后的准确率 |
| `enabled` | 是否参与该明确点对应的求解 |
| `ids`、`weights` | 该点对应的原生控制顶点与重心/细分插值权重 |
| `gnm68`、`name` | 存在时用于说明语义地标或观测名称 |

一般修改 `target`、`weight`、`enabled`，保持已经验证的 `ids/weights`。同一观测在不同视角中必须指向同一解剖位置；可见轮廓极值会随视角变化，应由轮廓项处理。生成新的拓扑对应时，需要重新核对语义和细分后的实际曲面。

## 当前镜像参考策略的边界

三个通用求解器保留历史的六相机独立求解形式。当前 v18 将右侧、右前定义为左侧、左前的镜像，两个派生视图的独立拟合权重为零；通用脚本尚未自动执行这一策略。

**仅禁用标注中的 4/5 号点并不会关闭对应视图的轮廓项。** 将这些工具接入当前镜像策略前，应为点、轮廓和相机一起增加明确的视图筛选/权重与镜像耦合，并单独验证。以下示例是原始六视图数据上的参数拟合开发示例，不是更新 v18 正式模型的流程。

## 环境与缓存

安装和通用缓存准备见 [AGENTS.md](../AGENTS.md)。细分算子见 [SUBDIVISION.md](SUBDIVISION.md)。如使用下列通用命令的短路径，再生成模型数组：

```bash
python scripts/prepare_fit_assets.py \
  --model dist/assets/gnm_head_web.bin.gz --out .work/gnm.npz
python scripts/build_subdivision.py --max-level 2
```

## 参数拟合开发示例

先把 `data/v2/annotations.json` 复制到新的工作目录再编辑，以免覆盖原始标注。`--annotations` 改为自己的文件；下例展示保留输入的完整参数组合，不依赖已删除的旧 checkpoint。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/fit_dense_multiview.py \
  --model .work/gnm.npz \
  --baseline scripts/data/v1-baseline \
  --reference scripts/data/reference_landmarks.json \
  --mediapipe scripts/data/mediapipe_landmarks.json \
  --original-observations scripts/data/v1-baseline/observations.json \
  --image dist/assets/reference.png \
  --subdivision .work/refine-v2/subdivision \
  --annotations scripts/data/v2/annotations.json \
  --iterations 24 --residual \
  --out .work/generic-fitting/new-trial
```

去掉 `--residual` 可以先检查 GNM 原生参数能表达的部分。`--resume` 只应指向自己保留且来源明确的新 checkpoint；源码整理后不再提供旧 `v2/native-checkpoint`。

也可以先用手工关键点/轮廓建立初始拟合，再追加平滑残差：

```bash
python scripts/fit_multiview.py \
  --model .work/gnm.npz \
  --prior scripts/data/female_mean_identity.json \
  --reference scripts/data/reference_landmarks.json \
  --mediapipe scripts/data/mediapipe_landmarks.json \
  --correspondence scripts/data/face_correspondence.json \
  --out .work/generic-fitting/initial --iterations 30

python scripts/refine_residual.py \
  --fit .work/generic-fitting/initial \
  --model .work/gnm.npz \
  --reference scripts/data/reference_landmarks.json \
  --out .work/generic-fitting/residual
```

`texture_inputs.npz` 和本次 `observations.json` 由初始拟合生成，因此无需携带过去每一版的重复文件。拟合不会自动生成新的真实照片贴图，也不会自动保留 v18 的鼻孔、眼位、闭眼、睫毛及全部局部修正。

## 结果检查与接入

```bash
python scripts/audit_fit_geometry.py \
  --candidate .work/generic-fitting/new-trial \
  --baseline scripts/data/v1-baseline \
  --model .work/gnm.npz \
  --reference dist/assets/reference.png \
  --subdivision .work/refine-v2/subdivision \
  --out .work/generic-fitting/new-trial/audit

node scripts/check_fit_forward.mjs \
  --fit .work/generic-fitting/new-trial \
  --model dist/assets/gnm_head_web.bin.gz
```

先在统一观测集合上比较关键点和真实外轮廓，再检查白模凹凸、面片方向/面积、双侧对称、口腔与眼睑接触，以及绑定和表情的一致性。上述工具检查的范围各自有限，不等于完整自相交证明。

`fitted-displacement.bin` 加到 GNM template 后，再计算身份、表情与骨骼，随后使用同一 Catmull–Clark 算子。不要把残差在最终世界坐标重复相加，也不要让纹理、导出形态和网页显示使用不同的曲面。

标注残差是对参与拟合数据的误差，不能直接解释为独立验证、扫描精度或全照片逐像素一致。新结果先保留在 `.work/`，完成相应当前版本的整合、运行时和实际浏览器导出检查后，再决定是否替换正式资产。

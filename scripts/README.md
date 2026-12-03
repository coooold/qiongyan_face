# 开发与复现工具

当前发布模型为 **v36**。网页启动、开发环境、缓存生成和几何约束见 [AGENTS.md](../AGENTS.md)。`dist/` 是实际网页源码与资产目录，启动网页不需要运行拟合脚本。

本次源码整理保留当前模型、v18 的必要冻结输入、当前局部求解器，以及通用关键点/GNM 参数反求工具。旧试验候选、重复截图和无依赖的历史流水线已裁剪；文件名里的旧版本号有时表示仍被导入的共享算法，并不代表整套旧流水线仍可重跑。

## GIF 参考表情

表情滑杆以当前形态端点为 100%。微笑端点为原闭唇微笑的 55%，愤怒端点为原愤怒的 80%。导出 GLB 的微笑与愤怒形态使用同一上限。网页保留已保存的滑杆百分比，并按当前端点重放。[网页滑杆、循环峰值与 GLB 端点对照](data/reference-strength/verification.json)

表情面板的微笑、愤怒和自豪使用同一套中立网格。闭唇微笑的增量以米为单位，按 native 控制点存储在 `dist/assets/reference-smile.bin`。在已有细分、GNM 数组缓存及三角形相交检查器的离线环境中，安装 `osqp==1.1.3` 后运行 `python scripts/fit_reference_smile.py`，即可将复算结果写入 `.work/reference-expressions/`。冻结输入保存口周的目标位置以及 GNM 运行时与落盘中立坐标之间的舍入差。

眉眼动作和共享区域限幅在 `dist/vendor/ReferenceExpressions.js`。愤怒使用连续帧中下压的主眉线。自豪使用较轻的嘴角上提和下睑抬起。[参考帧与网页峰值对照](data/reference-expressions/comparison.jpg)

眨眼使用 GNM 双侧闭眼、原睑缘修正及 `dist/assets/reference-blink-rim.bin` 中的对称几何增量。增量以米为单位，按 native 控制点存储，随眨眼权重在头型滑杆之前应用。拟合采样随睑缘移动的眼线，排除留在原位的断线。闭眼时用中立曲面上的同一批点约束卧蚕的高度和位置。用 `scripts/export_face_detail_runtime_v18.mjs` 导出九态基线后，运行 `python scripts/audit_blink_rim.py --runtime <导出目录>` 可复核。[侧光白模与肤色对照](data/blink-rim-motion/comparison.jpg) · [曲面点追踪](data/blink-rim-motion/ridge-tracking.json) · [逐帧图像误差](data/blink-rim-motion/image-metrics.json) · [浏览器导出](data/blink-rim-motion/browser-export.json)

眨眼时，眉带采用同一平移量。`scripts/build_blink_brow_mask.py` 通过三级曲面的可见表面和细分权重确定眉带，沿网格平滑过渡到周围皮肤，并保护睫毛根部。GLB 的 `angerBrow`、`prideBrow` 权重补回闭眼时两种表情的眉部位移。[眉形对照](data/blink-brow-motion/comparison.jpg) · [组合及位移核验](data/blink-brow-motion/verification.json)

## 中分披发

毛发模块用 74 条头皮绑定曲线驱动 466 片发片和 11,207 根有直径、向发梢渐细的发丝。四张参考图用于拟合发际线、轮廓和局部发流。肩侧散发中有四束沿正面照片描出中心线，梳理曲线保存它们相对主体发束的毫米偏移。运行时材质从发丝切线、光源及视线方向计算毛鳞片反射、内部反射和逆光透射。参考照模式使用在相机坐标中标定的轮廓光和四个侧前方发光点，其余模式读取场景灯。发束覆盖深度参与遮蔽计算。细发在 WebGL 和 Canvas 中均按投影直径计算像素覆盖率。WebGL 逐片元着色，Canvas 在顶点求光后插值。[四种灯光的网页截图](data/center-part-drape/lighting.jpg)

其中 6,880 根可见边缘发丝独立绑定原生头皮三角形。发根前 12 毫米按实际曲线和直径生成局部密度场，配合随引导束更新的发量密度场，计算头皮接触阴影和沿光向的透射。发片边缘使用渐变覆盖率，实体发束先写深度，再合成边缘和细丝。六个视角的开关恢复、同灯光前后对照和风场测试见[发根过渡核验](data/groom-root-contact/verification.json)。

引导曲线梳理与模拟的分工参考 Houdini 和 Unreal 的 Groom 工作流。光学实现采用适合实时计算的反射与透射近似。[Houdini 梳理](https://www.sidefx.com/docs/houdini/fur/index.html) · [Unreal 毛发物理](https://dev.epicgames.com/documentation/en-us/unreal-engine/hair-physics-in-unreal-engine---overview) · [PBRT 毛发散射](https://pbr-book.org/4ed/Reflection_Models/Scattering_from_Hair)

在仓库根目录运行 `node scripts/test_hair_groom.mjs` 可检查正反侧风、发束长度、头部碰撞、风停收敛和头皮绑定。使用原始六视图拼图重新生成几何时，先创建新的工作目录，再执行以下命令。

```bash
node scripts/export_hair_guides.mjs .work/hair/neutral-guides.json
python scripts/bake_center_part.py sheet.png --guides .work/hair/neutral-guides.json --out .work/hair/center-part-offsets.bin
node scripts/export_hair_guides.mjs .work/hair/bound.json --bound .work/hair/center-part-offsets.bin
python scripts/bake_hair_flow.py sheet.png --surface .work/hair/bound.json --out .work/hair/center-part-comb.bin
```

启动网页后，可用 `python scripts/audit_hair_preview.py --photo sheet.png --out .work/hair/webgl` 复测。使用 `--browser` 指定 Chromium，使用 `--software` 测试 Canvas。几何校准保存在 `data/center-part-drape/outline-cage.json`，单位为毫米。发流资产保存两侧各 65 × 65 个有符号曲线偏移。照片误差按四个拟合视角的 512 × 512 图块计算，发流误差取共同毛发掩码内纹理清晰处的方向夹角。披发外缘另外记录固定照片范围内的灰度误差，包含细发及其间的白色间隙。开关恢复检查六个视角的原始 RGBA 缓冲。换灯测试记录最亮 10% 毛发区域的重心和重叠率，独立细丝测试记录亚像素发丝在七个位置与两个角度下的连续性。[验证记录](data/center-part-drape/verification.json)

## v36 下颌后方颈侧轮廓

运行 `python scripts/refine_subjaw_neck.py`，从冻结的 v35 在 `.work/subjaw-neck/candidate/` 重建本轮资产。测量相机与原图边缘采样保存在 `data/subjaw-neck/outline-view.json`。求解器按扫描行找出完整 S2 网格的最外侧交点，对镜像控制点施加等量内收，并核对对侧外轮廓。头姿核验使用 `python scripts/audit_sternocleidomastoid.py --baseline scripts/data/subjaw-neck/baseline-v35 --out .work/subjaw-neck/geometry`。[白模与叠加图](data/subjaw-neck/outline-comparison.png) · [核验记录](data/subjaw-neck/release-v36.json)

## v35 胸锁乳突肌与转头

准备细分缓存后运行 `python scripts/refine_sternocleidomastoid.py`，从冻结的 v34 在 `.work/scm-turn/candidate/` 重建中立网格、bind 和配对的转头修正。肌腹沿中立颈面定义，偏航角控制收紧程度。运行 `node scripts/test_head_tracking.mjs` 检查收缩方向、肩部锚点和 UV 接缝。完成相交检查器的准备后，`python scripts/audit_sternocleidomastoid.py` 可复核当前 v35 资产的左右镜像、三级细分接触以及逐度转头采样间线性插值的三角形面积下界。[白模侧光对照](data/sternocleidomastoid/neck-turn.jpg) · [核验记录](data/sternocleidomastoid/release-v35.json)

## v34 唇周明暗过渡

准备细分缓存、光栅后端和三角形相交检查器后，运行 `python scripts/refine_perioral_shading.py`。默认从冻结的 v33 复算到 `.work/perioral-shading/candidate/`。脚本固定内口环、闭唇线和鼻底，对两侧可见唇周皮肤施加配对的深度修正。[肤色与白模对照](data/perioral-shading/perioral-comparison.png) · [核验记录](data/perioral-shading/release-v34.json)

## v33 面颊与后颈侧光修整

准备细分缓存、光栅后端和三角形相交检查器后，在仓库根目录运行 `python scripts/refine_profile_shading.py`。脚本从冻结的 v32 生成 `.work/profile-shading/candidate/`，核对 native 与 bind 增量、变动曲面的镜像误差、三级网格接触与六个视角的外轮廓。[白模侧光对照](data/profile-shading/left-profile-comparison.png) · [核验记录](data/profile-shading/release-v33.json)

## v32 左前颈部轮廓

准备细分缓存后，在仓库根目录运行 `python scripts/refine_oblique_neck.py`。输出位于 `.work/oblique-neck/candidate/`，输入为冻结的 v31。左前照片偶数行用于拟合，奇数行用于同图复核。右前镜像相机用于核对最终外缘。[验收记录](data/oblique-neck/release-v32.json)

## v31 双侧侧颈与后颈

准备细分和光栅缓存后，在仓库根目录运行 `python scripts/refine_neck_fairing.py`，从冻结 v30 重建 `.work/neck-fairing/candidate/`。本次修整在正面颈侧轮廓处保留约束，先处理双侧侧颈，再处理后颈；镜像的是增量，原基线的微小不对称没有被重新拟合。[发布记录](data/neck-fairing/release-v31.json) · [白模对照](data/neck-fairing/neck-clay-comparison.jpg)

## v30 双侧面颊与口周

准备细分、栅格化及相交检查缓存后，运行 `python scripts/refine_cheek_perioral.py`。输入为冻结的 v29，默认输出至 `.work/face-curves/candidate/`。求解器固定可见外轮廓、口缝和原生口环，分别核验两侧面颊和口周的细分曲率。[几何与表情检查](../dist/assets/cheek-perioral.json) · [发布清单](data/cheek-perioral/release-v30.json)

## v29 正面颈侧轮廓

准备细分与相交检查缓存后运行 `python scripts/refine_frontal_neck.py`。输入为冻结的 v28，输出位于 `.work/front-neck/`。正面图第 346 至 424 行的偶数行用于拟合，奇数行用于同图复核。[验收记录](data/front-neck/release-v29.json)

## v28 鼻孔孔缘

运行 `python scripts/refine_rounded_nostril.py` 从归档的 v27 复现候选。该入口回滚 v23 鼻部位移，按侧图红圈合拢孔角，再应用已选定的双侧原生孔缘控制点修形。底视圆度按固定视角、同一张皮肤贴图的可见暗边计算。[底视对照](data/rounded-nostril/bottom-comparison.png) · [侧光白模](data/rounded-nostril/bottom-clay.png) · [验收记录](data/rounded-nostril/release-v28.json)

## v27 前颈至胸口侧影

在细分、栅格及相交检查缓存就绪后依次运行 `python scripts/refine_neck_profile.py` 和 `python scripts/audit_neck_profile.py`，结果位于 `.work/neck-profile/`。左侧原图用于拟合，照片下边界以外沿末段切线平缓延伸。[验收记录](data/neck-profile/release-v27.json)

## v26 颈根与上胸

准备细分、栅格化及相交检查缓存后，运行 `python scripts/refine_neck_chest.py` 和 `python scripts/audit_neck_chest.py`。两者默认使用 `.work/neck-chest/candidate/`，以 `data/v25/baseline-v24/` 中的 v24 快照为输入。几何报告中的两组 RMS 依次为原模型与候选在同图留出行上的误差，单位为像素。[发布记录](data/neck-chest/release-v26.json) · [实际改色像素](data/neck-chest/changed-texels.png)

## v24 耳下轮廓与侧颈

准备以下细分缓存后运行。求解器在冻结的 v21 上拟合双侧可见轮廓，并将耳颈结果整合到 v23。验收对照原照片，独立栅格化完整网格，并在三个细分级别检查相交与退化。

```bash
python scripts/refine_ear_neck_v24.py
python scripts/audit_ear_neck_v22.py --v24 --candidate .work/ear-neck-v24/candidate --out .work/ear-neck-v24/audit
```

[发布清单](data/v24/release-v24.json) · [网页同角度对照](data/v24/ear-neck-review.jpg)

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

## v23 鼻孔后缘

运行 `python scripts/refine_posterior_nostril.py` 可从冻结的 v22 基线重建候选，核对缩短距离、镜像、外轮廓与三级曲面接触。结果写入 `.work/posterior-nostril/reproduced/`。[当前验收记录](data/posterior-nostril/release-v23.json)

## v21 侧面鼻孔

准备好细分缓存、光栅化和相交检查程序后，以下两个命令从冻结的 v20 基线生成并审计候选。默认输出位于 `.work/profile-nostril-v21/`。

```bash
python scripts/refine_profile_nostril_v21.py
python scripts/audit_profile_nostril_v21.py
```

[外轮廓与镜像核验](data/v21/profile-nostril-audit.json) · [网页肤色与侧光白模对照](data/v21/profile-nostril-comparison.jpg)

## v20 耳下至下巴

完成细分缓存、光栅化和相交检查程序的准备后，以下命令从冻结的 v19 几何生成候选并审计。输出位于 `.work/jaw-ear-v20/`。

```bash
python scripts/refine_ear_jaw_v20.py
python scripts/audit_ear_jaw_v20.py
```

左前中段使用可见网格边界，耳下后段使用可见曲面的法线转折。固定正面相机复用 v19 的 147 条测量射线。[v20 验收记录](data/v20/release-v20.json)

## v19 正面下颌曲线

准备细分缓存和三角形相交检查程序后，运行以下命令。第一个入口从归档 v18 中立几何与 bind 生成候选；第二个入口核对 L0/S1/S2 接触、连续形变路径、保护域和镜像。默认输出在 `.work/jaw-v19/`。

```bash
python scripts/refine_front_jaw_v19.py
python scripts/audit_front_jaw_v19.py
```

原始正面照片只计一次。两侧用同一组形变系数，奇数角度射线留作同图复核。原相机上的测量和实际网页 GLB 审计见 [v19 发布记录](data/v19/release-v19.json)。

## v18 基线的运行时与几何检查

导出生产代码实际计算的九组状态，不生成替代浏览器 GLB：

```bash
node scripts/export_face_detail_runtime_v18.mjs \
  --candidate dist/assets \
  --output .work/development-v18/runtime
```

对当前中立曲面进行几何审计，结果写入新目录：

```bash
python scripts/audit_face_details_v18.py \
  --geometry scripts/data/v18/integration/final \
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

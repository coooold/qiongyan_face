# GNM Head Studio 开发约定

本文件适用于整个仓库。开始修改前，先阅读本文件、根目录 `README.md`，以及涉及区域的最新复现记录。用户本次明确提出的需求优先于下列默认约束。

## 1. 项目和当前基线

- 这是基于 Google GNM Head 3.0 的无发头雕工作台，采用原生 JavaScript、Three.js 和静态资源，无前端框架构建步骤。
- `dist/` 同时是可直接编辑的网页源码和可部署目录；不要因为目录名称而把它当作可删除的构建缓存。
- 本仓库是清理后的当前开发源码。历史文件按实际依赖保留，范围见 `SOURCE_SCOPE.md`；不要按版本号删除仍被使用的输入。
- 当前模型为 `2026-12-03-subjaw-neck-v36`，下颌后方颈侧外轮廓与镜像核验见 `scripts/data/subjaw-neck/release-v36.json`。v35 胸锁乳突肌位置、转头形变和浏览器导出核验见 `scripts/data/sternocleidomastoid/release-v35.json`。v34 唇周曲面、闭唇线与表情核验见 `scripts/data/perioral-shading/release-v34.json`。v33 面颊与后颈的侧光修整和镜像核验见 `scripts/data/profile-shading/release-v33.json`。v32 左前图颈部轮廓与镜像核验见 `scripts/data/oblique-neck/release-v32.json`。v31 的双侧侧颈与后颈的局部修整见 `scripts/data/neck-fairing/release-v31.json`。双侧面颊、耳前颊面与口周衔接的局部修整见 `scripts/data/cheek-perioral/release-v30.json`。正面颈侧轮廓见 `scripts/data/front-neck/release-v29.json`。v28 撤销 v23 的鼻孔前移，局部修圆孔缘，见 `scripts/data/rounded-nostril/release-v28.json`。前颈至胸口侧影见 `scripts/data/neck-profile/release-v27.json`。颈根与上胸修整见 `scripts/data/neck-chest/release-v26.json`。耳下轮廓和侧颈修整以 `scripts/data/v24/release-v24.json` 为准。鼻孔后缘修整记录在 `scripts/data/posterior-nostril/release-v23.json`。鼻部 v21 与耳颈 v22 的记录分别位于 `scripts/data/v21/` 和 `scripts/data/v22/`。
- `package.json` 的版本是项目元数据，不是模型修订号。旧脚本和旧报告中的 v1–v17 记录属于历史状态。
- 没有本次需求时，不重新拟合身份、基础表情、相机或全头形状；从当前已验收模型开始局部修改。

## 2. 本地启动

在仓库根目录运行：

```bash
python3 -m http.server 8080 --directory dist
```

打开 `http://localhost:8080/`。也可使用能正确提供 ES Modules 和二进制资源的静态服务器。不要直接双击 `index.html` 使用 `file://`。

网页运行不需要 `npm install`、打包或 Python 数值库。`package.json` 没有 `dev`、`build` 或 `test` 脚本，不要猜测这些命令存在。使用带托管预览能力的开发环境时，遵循该环境已提供的预览流程。

## 3. 主要文件

| 路径 | 用途 |
| --- | --- |
| `dist/index.html`、`dist/styles.css` | 页面结构与样式 |
| `dist/app.js` | UI、相机、渲染、头型微调、表情组合、导出 |
| `dist/vendor/GNMModel.js` | 官方 GNM 前向计算适配 |
| `dist/vendor/SubdivisionSurface.js` | 浏览器与离线拟合共用的曲面细分 |
| `dist/vendor/SymmetricDeformation.js` | 原生控制点的表情/局部形变镜像 |
| `dist/vendor/EyeGaze.js` | 完整眼球转动、延迟眼跳及角度限制 |
| `dist/vendor/EyeAppearance.js`、`EyelashGeometry.js` | 眼球材质、瞳孔类型与真实管状睫毛 |
| `dist/assets/fitted.json` | 当前身份、表情、相机、资产指针和验证来源 |
| `dist/assets/fitted-vertices.bin` | 当前中立 native 顶点，little-endian Float32 XYZ |
| `dist/assets/fitted-displacement.bin` | 在 GNM 前向计算之前加入的 bind 修正 |
| `scripts/` | 拟合、贴图、细分、几何审计、浏览器导出核验工具 |
| `scripts/data/v18/` | 必要冻结输入、复现约束和当前正式验收记录 |
| `.work/` | 可重建的缓存、候选和大型临时运行时缓冲区，不进入提交 |

## 4. 模型和参考约束

1. **保持无头皮毛发。** 眉毛外观和独立睫毛属于现有模型功能，不等同于添加头发。
2. **保持双侧几何镜像。** 使用已有 native/细分拓扑对应，不以最近邻重新猜测对应，也不直接将世界 X 当作零对称面。
3. **参考图不重复计权。** 右侧、右前视图来自左侧、左前的照片及相机镜像，不是新的独立观测。原正面、左前、左侧和背面图的来源与相机默认保持固定。
4. **真实曲面负责轮廓。** 不用贴图涂黑、投影覆盖或隐藏一侧来伪造轮廓改善。用实际完整网格的可见边界比较，排除背面、被遮挡边线和内部接触线。
5. **native 与 bind 一起维护。** 保持局部修正增量一致，确认网页前向重建与保存的中立几何一致。坐标单位为米，报告中的毫米需显式换算。
6. **保护拓扑、组件与 UV。** 原生模型有 17,821 个控制点；最高 S2 为 283,198 个 welded 顶点、565,184 个头部三角面。渲染顶点包含 UV 副本，不能混用 render 与 welded 索引。
7. **眼球整体变换。** 每眼两层共 771 个 native 点及其显示副本共同刚性移动/旋转，保留层间关系、虹膜尺度和瞳孔设置。不要只移动虹膜贴片。
8. **眼睑与睫毛跟随一致。** 睫毛绑定到实际眼睑表面。眼位变化后检查闭眼公式对虹膜中心的依赖；不要把眼内后壁的射线间隙当成向前鼓起的修正量。
9. **视线保持睑裂与会聚限制。** 眼球水平 ±36°、上 7°、下 24°，大角度侧看时俯仰范围向下偏移。镜头跟随使用独立的椭圆范围，水平 ±42°、上 42°、下 30°，由 `EyeGaze.js` 统一处理。追视采用短暂停留后快速眼跳，不改回每帧即时指向或持续慢速拖尾。
10. **鼻部默认保护。** v18 的鼻背、鼻尖和鼻翼外轮廓保持固定；鼻孔造型与鼻下根部过渡是分别限定的修改域。后续没有相关需求时不要扩大到鼻子主体。
11. **贴图按真实 UV 支持修改。** 保存实际像素差异掩码，核对材质归属；范围外像素保持原样。两套眼部贴图、嘴环和耳根有各自保护域，不能靠图像矩形框替代曲面归属。
12. **头眼协同追视。** 手动头姿与追视时的实际头姿分别保存。颈根和头部使用当前身份的 GNM 关节及原生镜像权重。头部跟随以胸像坐标检测镜头，头眼协同范围为水平 ±84°、上 54°、下 46°，目光在当前头部坐标中补偿剩余角度。

## 5. 并行开发与候选管理

- 开始一轮拟合时，冻结共同基线及其 SHA-256，所有子任务都从同一版本计算增量。
- 给各子任务明确的文件所有权和几何/贴图支持域。局部提案写入各自新的候选目录，不直接并行覆盖 `dist/assets` 或 `fitted.json`。
- 几何支持域无交集时才可按控制点合并；有重叠时先共同求解或明确顺序，不能直接相加两个独立最终网格。
- 贴图按相对共同基线的真实 changed texels 合并，拒绝未经处理的重叠修改。
- 由一个整合者维护最终 native、bind、贴图、镜像数据及元数据，再对实际合并产物独立验收。
- 不覆盖已保留的冻结基线、发布输入或验收报告。新研究使用新的版本/候选目录，临时结果放入 `.work/`。部分保留的脚本默认写正式目录，运行前检查参数和默认输出。

## 6. 离线拟合环境和缓存

只调整网页 UI 时可跳过本节。离线流程已在 Linux、Python 3.12.16、Node 24.22.3、g++ 14.2.0 下执行；Node 脚本使用 `import.meta.dirname`，使用 Node 24。Windows 的离线数值/编译流程可在 WSL2 中运行。

`requirements-dev.txt` 记录本次已使用的数值与图像库版本。以下命令在仓库根目录执行，只创建开发环境和缓存：

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt

mkdir -p .work/refine-v10
mkdir -p .work/refine-v8
mkdir -p .work/refine-v7/appearance/symmetry

python scripts/prepare_fit_assets.py \
  --model dist/assets/gnm_head_web.bin.gz \
  --out .work/refine-v10/gnm_web_arrays.npz

python scripts/build_subdivision.py --max-level 2

cp scripts/data/v10/ears/final/subdivision-mirror-l2.npz \
  .work/refine-v7/appearance/symmetry/subdivision-mirror-l2.npz

g++ -O3 -std=c++17 scripts/anatomy_triangle_intersections_v8.cpp \
  -o .work/refine-v8/triangle-intersections-v8
```

`RasterBackend` 首次使用时自动编译仓库内的 `texture_raster.cpp`。细分缓存默认生成在 `.work/refine-v2/subdivision/`；其中 `vertices` 是生成时的模型快照，新候选必须重新计算 `stencil @ controls`。

v10 的旧外观候选及大型 NPZ 分片已经清理，不再提供该历史阶段的重放入口。上面的 v10 对称映射文件仍被当前开发流程实际使用，因此保留。

v18 闭眼修正的独立复现入口是：

```bash
python scripts/data/v18/eye-position/final/reproduce_medial_closure_v18.py
```

该入口使用归档依赖，默认不覆盖发布资产。本仓库不包含完整历史研究流水线。先看 `scripts/README.md` 中当前受支持的入口，不连续执行所有带版本号的辅助脚本。

## 7. 验证和发布数据

按实际改动选择验证，文档或简单 UI 文案变更不必重跑整个拟合流程。

- **几何变更：** 检查有限值、native/bind 增量、双侧镜像、保护域、L0/S1/S2 接触、连续路径退化，以及白模和侧光下的局部曲率。
- **纹理变更：** 检查真实材质/UV 归属、改动掩码、双侧过渡、保留区域和当前几何上的映射。
- **眼位、眼睑或睫毛变更：** 用实际生产代码导出中立、半闭、全闭和视线极限，检查干睑缘/睫毛净距及实际可见性。旧湿润内睑与眼球的界面接触需明确分类，不能用“所有接触必须为零”代替解剖判断，也不能掩盖新增自交。
- **导出逻辑或模型资产变更：** 从网页真正下载 GLB 和参数，独立解码四个表情端点、UV、材质及嵌入纹理；不要用脚本生成的替代 GLB 冒充浏览器导出。

导出当前真实九态缓冲区，不修改发布资产：

```bash
node scripts/export_face_detail_runtime_v18.mjs \
  --candidate dist/assets \
  --output .work/development-v18/runtime
```

v18 审查入口是 `scripts/audit_face_details_v18.py`；先查看 `--help` 并给新的 `--out`。浏览器二进制核验入口仍名为 `scripts/audit_browser_export_v16.py`，它读取当前资产，并非只能核验 v16。该审计器的固定验收设置是：S2、手动头型/表情全 0、照片眼部与默认睫毛、视线 12°/4°、镜头跟随关闭。

`scripts/integrate_face_details_v18.py --stage prepare` 会写入正式资产，`finalize` 绑定实际 runtime、浏览器导出和导出前 fit 快照；它们不是普通启动命令。新一轮改进应建立新的整合版本，不删除既有快照来绕过来源检查。

正式报告必须绑定当次 native、bind、atlas、blink、symmetry、fit 及运行时代码。保留原始失败候选和测量定义，不把旧报告改名后用于新资产。区分拟合样本误差、独立验证、白模改善和整幅照片像素误差。

v18 的 217 项检查属于已经归档的该版本；极斜内眼角仍保留原模型的小开口，侧照眼位改善也有左前视角的微小代价。不要将这些记录写成全视角像素级一致、完整生理仿真或任意滑条组合都已验证。

## 8. 源码交付与许可证

- 当前源码交付包含网页、实际依赖的模型资源与开发脚本、必要冻结输入和当前验收记录。过期候选、重复截图、大型历史外观场和无依赖资源已清理；清理范围与数量见 `SOURCE_SCOPE.md`。开发缓存、虚拟环境和浏览器临时导出不进入提交。
- `scripts/data/v18/source-compatibility/app-v17.js` 保存 v17 的原始 app 源码。无 `.git` 的下载包可使用该文件通过 v18 整合器的相同 SHA-256 检查；不要以取消哈希检查的方式解决缺少 Git 历史的问题。
- 保留 `dist/NOTICE.txt`、`dist/vendor/LICENSE-GNM.txt`、`dist/vendor/LICENSE-XRBlocks.txt` 和 `dist/vendor/LICENSE-Three.txt`。用户上传的参考图不因上游软件许可证而自动获得再分发许可。
- 托管配置位于 `.openai/hosting.json`。继续维护现有 Site 时沿用其项目身份和访问范围；源码下载或文档修改不构成修改网站分享权限的授权。
- 提交源码、必要复现输入和正式证据；不要提交密钥、`.venv/`、`.work/`、`node_modules/` 或无关临时文件。

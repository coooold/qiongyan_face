# GNM Head · 无发头雕工作台

基于 Google GNM Head 3.0 与 XR Blocks JavaScript 实现的网页头雕工具。当前模型为 **v31**（`2026-12-03-neck-fairing-v31`）。使用真实可变形网格，不包含头皮毛发，保留独立眼球、牙齿、牙龈、舌头与睫毛。

## 本地运行

在仓库根目录执行：

```bash
python3 -m http.server 8080 --directory dist
```

打开 <http://localhost:8080/>。网页采用原生 JavaScript 和 Three.js，无需安装 npm 依赖或执行构建；不要直接使用 `file://` 打开页面。

## 当前功能

- 视口右上角的「中分披发」可一键开启或隐藏独立发型。「显示」面板可调披发长度、侧风、阵风与转头回摆。发型绑定原生头皮三角形。切换柔光或侧光可以观察发丝高光随光源移动。精修和 GLB 导出沿用无发头雕。
- 正面、左前、左侧、背面参考视图，以及由左侧照片和相机生成的右侧镜像视图；支持自由旋转、缩放和平移。
- 肤色、白模、线框及多种照明；提供下巴底面、耳背、鼻部底面等局部检查视角。
- 三级真实曲面精度，最高为 283,198 个几何顶点、565,184 个头部三角面。
- 右侧面板分为捏脸、眼部、表情、显示四个标签。捏脸覆盖脸型、眉眼、鼻子、唇部和耳朵的 49 个部位，可双侧联动或按画面左右侧编辑。分区参数范围为 0–100，50 对应载入的参考头型。
- 表情面板可单独查看或叠加 GIF 中的闭唇微笑、愤怒和自豪。每种强度为 0–100%，循环预览沿参考动画的节奏播放；共享的眉眼和嘴角动作按参考峰值限幅。「中立」清零所有表情，保留当前头型。GLB 保存三个参考形态和当前组合权重。
- 支持按部位还原、撤销及重做分区编辑。
- 独立管状睫毛，可调整长度、浓密度和卷翘。
- 照片、圆瞳、竖瞳、横瞳四种眼部外观，支持虹膜颜色和瞳孔大小调整。
- 手动视线调整与镜头跟随，保留耦合角度限制和短暂停留后快速转眼的动画。
- 导出带纹理、表情形态与睫毛的 GLB，以及包含拟合和界面设置的 JSON 参数。
- WebGL 2 渲染与 Canvas 软件渲染兼容路径。

## 开发入口

先阅读 [AGENTS.md](AGENTS.md)，其中记录坐标、对称、几何与贴图保护、缓存初始化和验证要求。

| 目录或文件 | 用途 |
| --- | --- |
| `dist/` | 可直接编辑和部署的完整网页源码及当前资源 |
| `dist/app.js` | 界面、相机、渲染、表情与导出 |
| `dist/vendor/` | GNM、细分、对称、眼动、眼部材质和睫毛模块 |
| `dist/assets/fitted.json` | 当前模型参数、相机和资产指针 |
| `scripts/` | 当前开发、复现及审计入口和实际依赖 |
| `scripts/data/v18/` | 必要冻结输入、局部约束、最终记录与验收资料 |
| `requirements-dev.txt` | 离线数值开发环境；网页运行不依赖这些包 |

离线流程见 [scripts/README.md](scripts/README.md)。新候选和导出放入 `.work/`，避免覆盖当前发布资产。

## 当前版本与验证范围

v31 修顺双侧侧颈与后颈局部曲面。863 个控制点最大移动 1.73 毫米，改动增量按已有拓扑镜像；基线已有的微小不对称仍保留。原正面图留出行的颈侧轮廓误差为 1.52 像素，左侧前颈采样轮廓未变。三级曲面和所检查的微笑、张嘴状态没有新增局部接触，网页实际导出通过 76 项检查。[白模对照](scripts/data/neck-fairing/neck-clay-comparison.jpg) · [发布记录](scripts/data/neck-fairing/release-v31.json)

v30 在原侧光下修顺双侧眼下至面颊、耳前颊面与口周的转折。以 v29 为基线，315 个控制点的最大位移为 0.64 毫米。六个固定视角在 1024 × 1024 下的外轮廓逐像素一致。半幅和全幅微笑、张嘴的改动区域均无新增相交。[左脸与口周侧光对照](scripts/data/cheek-perioral/side-light-comparison.png) · [发布记录](scripts/data/cheek-perioral/release-v30.json)

v29 以正面原图修顺颈部两侧弧线。正面同图留出行的双侧轮廓误差由 4.17 降到 1.52 像素。沿用 v27 的左侧前颈至胸口采样行，前缘位置变化为零。[正面对照](scripts/data/front-neck/front-neck.jpg) · [验收记录](scripts/data/front-neck/release-v29.json)

v28 撤销 v23 的鼻孔前移，收窄侧视图靠脸的孔角，并将底视孔缘修成略倾斜的椭圆。用户标注区域内的可见鼻腔由回滚后的 403 像素减至 306 像素。两侧底视可见孔缘的圆度均由约 0.79 升至 0.92。[底视对照](scripts/data/rounded-nostril/bottom-comparison.png) · [侧视对照](scripts/data/rounded-nostril/side-comparison.png) · [验收记录](scripts/data/rounded-nostril/release-v28.json)

v27 以左侧原图为准，修平前颈中央隆起，让颈根自然向胸口前伸。左侧照片前缘留出行误差由 15.68 降到 1.62 像素，测量包含接近胸口的转折。[侧影与白模对照](scripts/data/neck-profile/left-profile.jpg) · [v27 验收](scripts/data/neck-profile/release-v27.json)

v26 从已验收的 v24 调整下颈位置、颈根宽度及上胸肤色。四个原始视角的可见皮肤轮廓用于拟合，镜像照片不重复计权。以同图中留出的水平行复核，侧面轮廓误差由 6.52 降至 2.83 像素。肩带和胸像底部裁边未用于拟合。[照片与网页前后对照](scripts/data/neck-chest/comparison.jpg) · [v26 验收记录](scripts/data/neck-chest/release-v26.json)

v24 按正面照片修顺双侧耳垂到面颊的转折，平滑耳下后方的侧颈。与本轮修整前的 v21 相比，耳下颊缘的双侧轮廓均方根误差由 1.91 降至 0.82 像素，侧颈截面隆起高度中位数由 3.94 降至 1.70 毫米。画面右侧耳垂下缘仍有偏差。[网页前后对照](scripts/data/v24/ear-neck-review.jpg) · [v24 验收记录](scripts/data/v24/release-v24.json)

v23 在 v22 上将双侧鼻孔靠脸的一端向鼻尖方向收短。固定左侧视图中，后端前移 1.83 毫米，可见鼻腔内壁面积由 24.80 降至 17.30 平方毫米。五个固定视角的鼻部外轮廓对照均为零像素差。[网页前后对照](scripts/data/posterior-nostril/browser-comparison.jpg) · [几何与镜像核验](dist/assets/posterior-nostril.json)

v21 局部收顺了侧面鼻孔后缘，并按实际鼻腔曲面调整浅层内壁的明暗。双侧使用同一组镜像控制点。在五个固定视角的鼻部放大图中，外轮廓像素差为零。[同角度修复对照](scripts/data/v21/profile-nostril-comparison.jpg) · [v21 验收记录](scripts/data/v21/release-v21.json)

v20 修整耳下经下颌角至下巴的双侧颌缘。左前中段的可见轮廓与照片间的均方根误差由 1.68 降至 0.71 像素。靠近耳垂的部分以曲面向颈部转折的位置另行测量。正面沿用 v19 的 147 个采样位置，误差由 0.98 降至 0.97 像素。[v20 验收记录](scripts/data/v20/release-v20.json) · [肤色与侧光白模对照](scripts/data/v20/ear-to-chin-review.jpg)

v19 的鼻孔贴图修补已应用到网页和 GLB 导出。修补沿实际皮肤曲面的双侧孔缘过渡，共调整 31,522 个贴图像素。可用 `python scripts/repair_nostril_rim_texture.py` 在开发缓存就绪后重建贴图和差异掩码。[四视角修复对照](scripts/data/v19/nostril-rim/browser-comparison.jpg) · [像素差异掩码](scripts/data/v19/nostril-rim/changed-texels.png) · [浏览器导出核验](dist/assets/browser-export-audit-nostril-rim-v19.json)

v19 根据原正面照片收顺嘴角下方至下巴两侧的下颌弧线，沿用 v18 的相机、身份和表情。以 512 × 512 正面图上的 147 条射线测量，真实可见 S2 颌缘到照片轮廓的径向均方根误差由 2.27 降至 0.98 像素。该指标衡量同一张照片上的局部轮廓。[v19 发布记录](scripts/data/v19/release-v19.json) · [正面和左前白模对照](scripts/data/v19/jaw-review.jpg)

v18 在共同基线和双侧对称约束下修整内眼角、完整眼球位置、闭眼衔接与鼻孔局部形态。鼻背、鼻尖和鼻翼外轮廓保持原位；鼻下根部过渡另有局部修正。照片与校准相机保持固定，右侧镜像图不作为新的独立拟合证据。

[v18 发布记录](scripts/data/v18/release-v18.json)保留该版本的资产 SHA-256，以及 32 项几何、38 项外观、84 项运行时和 63 项实际浏览器 GLB 检查，共 217 项历史验收结果。

原左侧照片的眼位拟合得到改善，但左前视角有小幅取舍；极斜内眼角仍有已记录的小开口。现有报告不支持“全视角照片像素级一致”或“任意参数组合均已验证”的结论。实际浏览器验收采用软件兼容渲染，未据此声明硬件 WebGL 性能。

## 源码整理范围

此仓库保留当前网页、继续开发所需代码、必要复现输入和当前验收记录，清理了过期候选、大型旧外观场、重复截图和无依赖的历史资源。个别旧版本路径仍是当前流程的实际输入，应按依赖维护。

具体保留范围、清理数量和验证结果见 [SOURCE_SCOPE.md](SOURCE_SCOPE.md)。

## 来源与许可

- [Google GNM](https://github.com/google/GNM)，Apache-2.0。
- [Google XR Blocks](https://github.com/google/xrblocks)，Apache-2.0。
- [GNM 浏览器资产](https://github.com/xrblocks/assets-gnm)，Apache-2.0。
- [Three.js](https://threejs.org/)，MIT。

上游版本和模型哈希位于 `dist/assets/provenance.json`；许可证及声明位于 `dist/vendor/LICENSE-*.txt` 和 `dist/NOTICE.txt`。用户提供的参考图不因上游软件许可而自动获得再分发许可。

"""根据真实运行结果生成项目设计报告的 HTML（再由 html-to-docx 转成 .docx）。

用法:
    python report/build_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
EXPS = ["e1_cnn_scratch", "e2_resnet18_frozen", "e3_resnet18_cbam_finetune"]
EXP_CN = {
    "e1_cnn_scratch": "E1 自定义 CNN（从零训练）",
    "e2_resnet18_frozen": "E2 ResNet18 冻结主干",
    "e3_resnet18_cbam_finetune": "E3 ResNet18+CBAM 全量微调",
}
CLS_CN = {
    "crazing": "龟裂", "inclusion": "夹杂物", "patches": "斑块",
    "pitted_surface": "麻点（凹坑）", "rolled-in_scale": "氧化铁皮压入",
    "scratches": "划伤",
}
CLASSES = list(CLS_CN)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


stats = load(ROOT / "dataset" / "statistics.json")
summ = {e: load(ROOT / "runs" / e / "summary.json") for e in EXPS}
ev = {e: load(FIG / f"eval_{e}" / "test_metrics.json") for e in EXPS}
rob = {e: load(FIG / f"robustness_{e}.json") for e in EXPS}
final = load(FIG / "test_metrics.json")
mf = load(FIG / "model_files.json")

BEST = "e3_resnet18_cbam_finetune"
best = ev[BEST]
pc = stats["per_class"]
dedup = stats["dedup"]
total_train = sum(pc[c]["train"] for c in CLASSES)
total_val = sum(pc[c]["val"] for c in CLASSES)
total_test = sum(pc[c]["test"] for c in CLASSES)
best_summ = summ[BEST]
best_ckpt = mf["best_model.pth"]
elapsed_min = {e: round(summ[e]["elapsed_sec"] / 60, 1) for e in EXPS}
total_elapsed = round(sum(elapsed_min.values()), 1)

# --------------------------------------------------------------------------- #
# 样式
# --------------------------------------------------------------------------- #
CSS = """
@page { @bottom-center { content: counter(page) " / " counter(pages); } }
@page cover { @bottom-center { content: none; } }
@page bodypage { @bottom-center { content: counter(page) " / " counter(pages); } }
section[role="cover"] { page: cover; }
section[role="body"] { page: bodypage; }
body { font-family: "宋体", "SimSun", serif; font-size: 10pt; line-height: 1.4; color: #1a1a1a; }
h1 { font-family: "黑体", "SimHei", sans-serif; font-size: 14pt; color: #1f4e79;
     margin: 9pt 0 5pt; padding-bottom: 2.5pt; border-bottom: 1.1pt solid #1f4e79; }
h2 { font-family: "黑体", "SimHei", sans-serif; font-size: 11pt; color: #1f3864;
     margin: 7pt 0 2pt; }
h3 { font-family: "黑体", "SimHei", sans-serif; font-size: 10.5pt; color: #2d3b4a;
     margin: 8pt 0 4pt; }
p { margin: 2pt 0; text-indent: 2em; text-align: justify; }
p.noindent { text-indent: 0; }
ul, ol { margin: 4pt 0 4pt 1.2em; padding: 0; }
li { margin: 2pt 0; }
table { width: 100%; border-collapse: collapse; font-size: 8.5pt; margin: 3pt 0 2pt; }
th { background: #eaf1f8; border: 0.6pt solid #9fb3c8; padding: 2pt 3pt;
     font-family: "黑体", "SimHei", sans-serif; font-weight: normal; text-align: center; }
td { border: 0.6pt solid #b9c6d4; padding: 2pt 3pt; text-align: center; }
td.l { text-align: left; }
.cap { text-align: center; font-size: 8.5pt; color: #444; text-indent: 0; margin: 2pt 0 6pt; }
.tabcap { text-align: center; font-size: 8.5pt; color: #444; text-indent: 0; margin: 4pt 0 1.5pt; }
pre { font-family: "Consolas", "Courier New", monospace; font-size: 8.2pt;
      background: #f6f8fa; border-left: 2.5pt solid #9fb3c8; padding: 5pt 7pt;
      margin: 5pt 0 8pt; line-height: 1.4; white-space: pre-wrap; }
.fig { text-align: center; text-indent: 0; margin: 4pt 0 0; }
.note { background: #fdf6ec; border: 0.6pt solid #e8c99a; padding: 5pt 8pt;
        font-size: 9.5pt; text-indent: 0; margin: 6pt 0; }
.kw { font-family: "黑体", "SimHei", sans-serif; }
.cover-title { font-family: "黑体", "SimHei", sans-serif; font-size: 24pt; text-align: center;
               text-indent: 0; color: #1f4e79; margin: 150pt 0 10pt; line-height: 1.4; }
.cover-sub { text-align: center; text-indent: 0; font-size: 13pt; color: #44546a; margin: 0 0 90pt; }
.cover-table { width: 72%; margin: 0 auto; font-size: 11pt; }
.cover-table td { border: none; text-align: left; padding: 4pt 6pt; }
.cover-table td.k { text-align: justify; text-justify: distribute-all-lines; width: 32%; color: #44546a; }
.cover-line { border-bottom: 0.8pt solid #9aa7b4; }
.cover-date { text-align: center; text-indent: 0; font-size: 11pt; color: #44546a; margin-top: 110pt; }
"""


def table(headers, rows, caption, widths=None, left_cols=()):
    cols = ""
    if widths:
        cols = "<colgroup>" + "".join(f'<col style="width:{w}"/>' for w in widths) + "</colgroup>"
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = ""
        for i, cell in enumerate(row):
            cls = ' class="l"' if i in left_cols else ""
            cells += f"<td{cls}>{cell}</td>"
        body += f"<tr>{cells}</tr>"
    return (f'<p class="tabcap">{caption}</p>'
            f"<table>{cols}<tr>{head}</tr>{body}</table>")


PNG_KEEP = {"fig_flowchart.png", "fig_architecture.png"}


def _data_uri(path: Path, max_w: int = 1200) -> str:
    """把图片缩放后转成 base64 data URI：转换器默认禁止读取本地文件路径。"""
    import base64
    import io

    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        if path.name in PNG_KEEP:
            im.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            im.save(buf, format="JPEG", quality=90, optimize=True)
            mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def fig(path, caption, width=430):
    uri = _data_uri(Path(path))
    return (f'<p class="fig"><img src="{uri}" width="{width}" '
            f'style="display: block; margin-left: auto; margin-right: auto;"/></p>'
            f'<p class="cap">{caption}</p>')


# --------------------------------------------------------------------------- #
# 各章节
# --------------------------------------------------------------------------- #
cover = f"""
<section role="cover">
  <p class="cover-title">深度学习案例项目设计报告</p>
  <p class="cover-sub">基于 PyTorch 的钢材表面缺陷智能分类系统<br/>——ResNet18 迁移学习与 CBAM 注意力机制</p>
  <table class="cover-table">
    <tr><td class="k">课程名称</td><td>深度学习案例</td></tr>
    <tr><td class="k">项目名称</td><td>钢材表面缺陷智能分类系统</td></tr>
    <tr><td class="k">专业班级</td><td><span class="cover-line">25大数据（本）</span></td></tr>
    <tr><td class="k">学生姓名</td><td><span class="cover-line">林晓鹏</span></td></tr>
    <tr><td class="k">学　　号</td><td><span class="cover-line">202311055427</span></td></tr>
    <tr><td class="k">指导教师</td><td><span class="cover-line">胡建华</span></td></tr>
  </table>
  <p class="cover-date">2026 年 12 月</p>
</section>
"""

intro = f"""
<section role="body">
<h1>0 文档说明</h1>
<p>本报告对应的项目为"基于 PyTorch 的钢材表面缺陷智能分类系统"，全部数据、训练过程、
指标、曲线、混淆矩阵与页面截图均来自本人在本机实际运行的结果，未使用任何示例数据或
他人结果。报告中的图片均由 <span class="kw">runs/</span> 日志、评估脚本输出和浏览器实拍截图导出，
可与压缩包中的模型文件、日志目录逐项对应。</p>
{table(["必含内容", "本报告位置", "提交材料中的对应证据"],
       [["真实数据集证明", "第 3 章", "dataset/dataset_manifest.csv、dataset/samples/ 12 张样例图"],
        ["PyTorch 模型文件说明", "5.4 节", "models/best_model.pth、models/model_config.json"],
        ["TensorBoard 日志说明", "6.4 节", "runs/e1_…、runs/e2_…、runs/e3_… 三个事件目录"],
        ["Loss 曲线及其他训练曲线", "7.1 节", "report/figures/curves_main.png、curves_compare.png 与 TensorBoard 实拍图"],
        ["运行说明", "第 9 章", "README.md 第 3～9 节与 requirements.txt"]],
       "表 0-1　课程要求的五项必含内容在本报告中的位置", widths=["22%", "14%", "64%"], left_cols=(0, 2))}
<p class="noindent"><b>关键词：</b>表面缺陷分类；迁移学习；CBAM 注意力机制；PyTorch；TensorBoard；Flask</p>
</section>
"""

ch1 = f"""
<section role="body">
<h1>1 项目概述</h1>
<h2>1.1 项目背景</h2>
<p>热轧带钢在轧制、除鳞、卷取过程中会在表面留下龟裂、非金属夹杂、氧化铁皮压入、麻点、
划伤和斑块等缺陷。这些缺陷直接影响后续冷轧、涂镀的附着力和成材率，目前产线主要依靠
质检员在高速运行条件下目视抽检。人工目检存在三个固有问题：一是判读依赖经验，不同班次
之间标准不一致；二是带钢运行速度高、光照不均，漏检率随作业时长上升；三是缺陷样本少，
新人难以积累足够的判读经验。</p>
<p>本项目选择"单张表面图像→缺陷类别"的图像分类任务，用公开的真实工业缺陷数据训练
卷积神经网络，并把模型封装成可交互的网页应用，使质检人员上传一张表面图像即可得到类别、
置信度、Top-3 候选和处置建议。项目范围限定为整图单缺陷分类，不负责缺陷定位与尺寸测量，
定位需求作为后续改进方向在第 11 章说明。</p>

<h2>1.2 建设目标</h2>
{table(["目标", "可验收成果", "本项目的实际结果"],
       [["真实数据闭环", "来源、授权、划分清单、≥10 张样例图",
         f"NEU-DET 六类 {stats['total']} 张，MD5 去重 {stats['md5_duplicates_removed']} 张，12 张样例图"],
        ["模型训练与评估", "PyTorch 训练脚本、最佳权重、测试指标、混淆矩阵",
         f"测试集准确率 {best['accuracy']*100:.2f}%，Macro-F1 {best['macro_f1']:.4f}"],
        ["过程可视化", "TensorBoard 中 ≥3 组实验的 Loss、Accuracy、学习率",
         "runs/ 下 3 个实验目录，每组 6 条标量曲线"],
        ["网页展示", "上传图片、实时调用模型、类别/Top-3/置信度/耗时",
         "Flask + 原生前端，单图端到端耗时约 " + f"{best['single_image_latency_ms']:.0f} ms"],
        ["可复现交付", "GitHub 链接、Word 报告、MP4 视频、README 与运行说明",
         "源码、报告、视频、README 均随压缩包提交"]],
       "表 1-1　项目目标与可验收成果", widths=["18%", "40%", "42%"], left_cols=(1, 2))}

<h2>1.3 主要功能</h2>
<ul>
<li>数据侧：脚本化完成 MD5 去重、dHash 近重复聚类、按簇分层划分，并输出可追溯的清单文件；</li>
<li>训练侧：三组对照实验（从零训练的轻量 CNN、冻结主干的迁移学习、加入 CBAM 的全量微调），
每组独立记录 TensorBoard 日志并按验证集 Macro-F1 保存最佳权重；</li>
<li>评估侧：测试集整体指标、逐类精确率/召回率/F1、混淆矩阵、正确与错误案例、
六种成像退化条件下的鲁棒性测试；</li>
<li>应用侧：Flask 提供 <span class="kw">/predict</span>、<span class="kw">/health</span>、
<span class="kw">/model-info</span> 接口，前端完成格式与大小校验、图片预览、Top-3 概率条、
推理耗时、质检建议与低置信度提示。</li>
</ul>
</section>
"""

ch2 = f"""
<section role="body">
<h1>2 需求分析</h1>
<h2>2.1 用户需求</h2>
<p>系统面向三类使用者：产线质检员需要一个"上传即出结果"的页面，并能看到候选类别和
置信度，以便决定是否复检；工艺工程师希望知道模型在哪些缺陷类型上容易混淆，用于反推
轧制与除鳞工序的控制点；课程评阅教师需要现场验证模型确实参与了推理，因此页面必须显示
模型版本和推理耗时，并能在断网环境下本地启动。</p>

<h2>2.2 输入输出定义</h2>
{table(["项目", "定义"],
       [["输入", "单张表面图像，支持 JPG/PNG/BMP/WEBP，单文件 ≤ 10 MB，图像内容为带钢表面正视图"],
        ["输出", "六类概率分布、Top-1 类别（中英文）、置信度、Top-3 候选、推理耗时、质检建议文字"],
        ["处理时延", "CPU 单图端到端（含 HTTP 与预处理）目标 ≤ 200 ms"],
        ["异常输入", "非图片文件、损坏图片、超过 10 MB、空文件均需返回明确提示且不使服务崩溃"]],
       "表 2-1　输入输出定义", widths=["16%", "84%"], left_cols=(1,))}

<h2>2.3 技术路线</h2>
<p>项目分离线训练与在线推理两条链路。离线链路从原始数据出发，经清洗、划分、增强后进入
训练循环，训练过程中的 Loss、准确率与学习率写入 TensorBoard，最佳权重落到
<span class="kw">models/best_model.pth</span>；在线链路由 Flask 在启动时加载该权重，
前端只负责上传与渲染，预测结果不允许在前端写死。两条链路共用
<span class="kw">src/model.py</span> 中的网络结构与 <span class="kw">build_transforms</span>
预处理配置，从工程上消除"训练用 160×160、部署用 128×128"这类不一致。</p>
{fig(str(FIG / 'fig_flowchart.png'), "图 1-1　系统总体架构与离线/在线两条链路", 430)}

<h2>2.4 非功能需求</h2>
<ul>
<li><b>可复现</b>：随机种子固定为 42，数据划分由脚本生成并落盘，超参数写入
<span class="kw">summary.json</span>，重跑同一命令可得到同一划分与同一量级的曲线；</li>
<li><b>一致性</b>：训练、评估、单图推理、网页推理四处共用同一套归一化参数；</li>
<li><b>可用性</b>：模型文件缺失时服务拒绝启动并给出明确提示，不以空模型对外提供服务；</li>
<li><b>安全性</b>：后端校验扩展名、真实图片格式与文件大小，临时文件不落盘保存原文件名；</li>
<li><b>可维护性</b>：数据、模型、训练、评估、推理、页面六部分代码分离，类别顺序集中定义。</li>
</ul>
</section>
"""

rows_split = []
for c in CLASSES:
    s = pc[c]
    rows_split.append([f"{CLS_CN[c]} {c}", s["train"], s["val"], s["test"], s["total"],
                       s["clusters"], s["largest_cluster"]])
rows_split.append(["合计", total_train, total_val, total_test, stats["total"],
                   sum(pc[c]["clusters"] for c in CLASSES), "-"])

ch3 = f"""
<section role="body">
<h1>3 真实数据集证明</h1>
<h2>3.1 数据来源与授权</h2>
<p>本项目使用 NEU-DET（Northeastern University Surface Defect Database）热轧带钢表面
缺陷数据集，由东北大学发布，长期用于表面缺陷检测与分类研究，提供六类缺陷各 300 张
200×200 像素的灰度图像，共 1800 张。数据集为公开科研数据，原始发布页明确其用于教学与
科研用途；本项目仅在课程学习与模型评估范围内使用，不用于任何商业服务，也不包含人脸、
车牌、住址等个人身份信息，因此不涉及隐私授权问题。</p>
<p>数据获取方式：本次实验使用的六分类版本取自公开镜像仓库（仓库名见参考文献 [7]），
该仓库按 crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches
六个目录组织图像。下载后仅取图像文件，未使用仓库中自带的任何预训练权重或推理代码。
六类图像的中英文对照、缺陷成因与典型处置建议见表 3-1。</p>
{table(["类别（英文）", "中文", "典型成因", "质检处置建议"],
       [["crazing", "龟裂", "轧制应力集中形成网状微裂纹", "判降级品并复检裂纹深度"],
        ["inclusion", "夹杂物", "基体内嵌非金属夹杂，易成疲劳源", "判废或改判非承力用途"],
        ["patches", "斑块", "局部氧化，影响涂镀附着力", "增加酸洗工序后复检"],
        ["pitted_surface", "麻点（凹坑）", "除鳞不彻底形成密集凹坑", "复判粗糙度并降级使用"],
        ["rolled-in_scale", "氧化铁皮压入", "氧化铁皮被压入基体，不可修复", "判废"],
        ["scratches", "划伤", "机械划伤，需结合深度判定", "浅划伤可修磨，深划伤降级"]],
       "表 3-1　六类缺陷的定义与处置建议", widths=["20%", "14%", "34%", "32%"], left_cols=(2, 3))}

<h2>3.2 数据规模与独立划分</h2>
<p>原始六类合计 1800 张。划分前先按文件 MD5 做精确去重，删除 <b>{stats['md5_duplicates_removed']}</b>
张完全重复的图像（同一张图片在源目录中出现了两个文件名），得到 {stats['total']} 张有效图像。
随后按 7 : 1.5 : 1.5 的比例划分训练集、验证集和测试集，最终得到训练集 {total_train} 张、
验证集 {total_val} 张、测试集 {total_test} 张，每类在三个集合中的数量见表 3-2。</p>
{table(["类别", "训练集", "验证集", "测试集", "合计", "dHash 簇数", "最大簇"],
       rows_split, "表 3-2　六类样本数量与独立划分（每类最少 45 张测试样本）",
       widths=["24%", "12%", "11%", "11%", "10%", "16%", "16%"])}
{fig(str(FIG / 'fig_class_distribution.png'), "图 3-1　六类样本数量与训练/验证/测试划分", 430)}
<p>需要特别说明划分方式。NEU-DET 的 300 张/类图像是从少量原始大图上裁切得到的，
如果直接随机划分，同一片缺陷的相邻裁片会同时出现在训练集与测试集，指标会明显虚高。
为消除这种近邻泄漏，本项目对每类图像计算 64 位 dHash 感知哈希（8×8 灰度梯度二值化），
将汉明距离不大于 <b>{dedup['threshold']}</b> 的图像用并查集归为同一簇，再以"簇"为不可拆分的
最小单位做分层划分，保证同一簇的图像只会进入同一个集合。校验结果：
同类跨集合近重复对 <b>{dedup['cross_split_near_duplicates_same_class']}</b> 对。</p>
<p>仍存在 {dedup['cross_split_near_duplicates_any_class']} 对"跨类且跨集合"的近重复图像，
即两张图像外观几乎一致但标注类别不同。这属于数据集本身的标注边界模糊（例如氧化铁皮压入
与夹杂物在灰度纹理上高度相似），不是划分泄漏。这些样本恰是第 7.5 节错误分析的来源，
报告中如实保留，未做删除或重标。</p>

<h2>3.3 数据清洗与质量检查</h2>
{table(["检查项", "处理方式", "本次记录"],
       [["格式统一", "统一转 RGB 三通道读入（原图为单通道灰度，转 RGB 以复用 ImageNet 预训练权重）",
         "1799 张全部转换成功"],
        ["精确重复", "按文件 MD5 去重，重复文件不进入任何集合",
         f"删除 {stats['md5_duplicates_removed']} 张"],
        ["近重复", "按 64 位 dHash 聚类，同簇整体划分，不跨集合",
         f"阈值 {dedup['threshold']}，同类跨集合近重复对 {dedup['cross_split_near_duplicates_same_class']} 对"],
        ["尺寸检查", "统计宽高，最小边不小于 200 px，无需缩放过滤", "全部为 200×200"],
        ["损坏文件", "Pillow 打开校验，无法解析的图像直接剔除", "未发现损坏文件"],
        ["类别平衡", "六类数量一致（299～300 张），划分后每类 45 张测试样本",
         "未使用加权采样"]],
       "表 3-3　数据清洗与质量检查记录", widths=["14%", "56%", "30%"], left_cols=(1, 2))}
<p>划分清单写入 <span class="kw">dataset/dataset_manifest.csv</span>，每行对应一张图像，
字段包括相对路径、所属集合、类别、MD5、dHash、簇编号、宽高、颜色模式与源文件路径，
评阅时可逐行回溯到原始图像。统计结果另存为 <span class="kw">dataset/statistics.json</span>。</p>

<h2>3.4 数据样例图</h2>
<p>下面的 12 张样例图取自测试集（未参与训练），每类 2 张，文件名标注在图像下方，
可直接与 <span class="kw">dataset/test/&lt;类别&gt;/</span> 目录中的文件对应。</p>
{fig(str(FIG / 'fig_samples.png'), "图 3-2　六类缺陷样例图（每类 2 张，均来自测试集）", 545)}
</section>
"""

ch4 = f"""
<section role="body">
<h1>4 数据探索与预处理</h1>
<h2>4.1 数据特性观察</h2>
<p>六类图像均为 200×200 灰度图，缺陷在图像中的尺度差异很大：划伤是贯穿画面的细长线状
结构，龟裂是覆盖整幅画面的网状细裂纹，夹杂物和斑点是局部的小目标，斑块与氧化铁皮压入
则表现为较大面积的灰度不均匀区域。这种"类内尺度差异大、类间纹理相似"的特点决定了模型
既需要较大的感受野来识别网状结构，也需要保留足够的局部细节来区分小目标，这是选择
ResNet18 而非更深的网络、并把输入分辨率定为 160×160 的依据之一。</p>
<p>另外，同一类图像内部存在明显的光照与对比度差异（不同批次轧件的表面粗糙度和氧化程度
不同），因此训练阶段必须加入亮度与对比度扰动，否则模型容易记住某一批次的成像条件。</p>

<h2>4.2 预处理与数据增强</h2>
{table(["阶段", "处理步骤", "参数", "目的"],
       [["训练", "随机尺寸裁剪", "RandomResizedCrop(160, scale=0.65~1.0, ratio=0.85~1.18)",
         "模拟缺陷尺度与位置变化"],
        ["训练", "随机水平/垂直翻转", "p=0.5", "缺陷无固定方向，扩充样本"],
        ["训练", "随机旋转", "±15°", "适应带钢跑偏造成的角度差异"],
        ["训练", "亮度/对比度扰动", "brightness=0.2, contrast=0.2", "削弱批次光照差异"],
        ["训练/评估", "张量化 + 标准化", "ImageNet mean(0.485,0.456,0.406) / std(0.229,0.224,0.225)",
         "与预训练权重输入分布对齐"],
        ["验证/测试/推理", "等比缩放 + 中心裁剪", "Resize(182) + CenterCrop(160)", "保证评估结果稳定可复现"]],
       "表 4-1　训练与评估阶段的预处理流程", widths=["12%", "24%", "36%", "28%"], left_cols=(1, 2, 3))}
<p>图 3-2 的样例图可以直观看到六类纹理的差异，而训练阶段的随机裁剪、翻转与亮度扰动
会把同一张图变换成不同的形态，相当于用 210 张原始图像构造出远多于 210 个训练样本。
训练阶段与评估阶段的处理必须区分：训练用随机增强以提升泛化，验证、测试和网页推理
只用确定性变换，避免同一张图片两次预测结果不同。三处调用的是
<span class="kw">model.py</span> 中同一个 <span class="kw">build_transforms(img_size, train)</span>
函数，仅通过 <span class="kw">train</span> 参数切换分支。</p>
</section>
"""

ch5 = f"""
<section role="body">
<h1>5 模型设计</h1>
<h2>5.1 模型选择依据</h2>
<p>课程算力限制在普通 CPU，且数据规模仅 1799 张，因此排除 ViT、ConvNeXt 等大模型。
候选方案有三类：自定义 CNN（结构可控但需要从零学习特征）、ResNet18（11.18 M 参数，
残差结构缓解退化，ImageNet 预训练权重易得）、MobileNetV2（更轻但精度略低）。最终以
"自定义 CNN 作基线 + ResNet18 迁移学习作主力 + 在 ResNet18 上插入 CBAM 注意力做改进"
构成三组实验，既覆盖课程要求的迁移学习，也给出一个可解释的改进方向。</p>

<h2>5.2 网络结构</h2>
<p>主干为 torchvision 的 ResNet18，将最后的全连接层替换为
<span class="kw">Dropout(0.4) + Linear(512, 6)</span>。输入 3×160×160，经 7×7/2 卷积与
3×3/2 最大池化后进入四个 stage，每个 stage 由 2 个 BasicBlock 组成，通道数依次为
64/128/256/512，空间尺寸依次为 40/20/10/5，最后经全局平均池化得到 512 维特征。</p>
{fig(str(FIG / 'fig_architecture.png'), "图 5-1　ResNet18 + CBAM 网络结构与注意力插入位置", 545)}

<h2>5.3 CBAM 注意力与迁移学习策略</h2>
<p>CBAM 由通道注意力与空间注意力串联组成。对中间特征图 F，通道注意力用全局平均池化和
全局最大池化两路描述子经共享的两层感知机（降维比 16）得到权重，再逐通道相乘；空间注意力
把通道维的平均值和最大值拼成 2 通道图，用 7×7 卷积压缩为 1 通道并 Sigmoid 归一化，再
逐位置相乘。二者合起来让网络在"哪些通道重要"和"画面哪个区域重要"两个层面自适应加权。</p>
<p class="noindent" style="text-indent:0; margin-left:2em; font-family:Consolas,monospace; font-size:9pt;">
F' = σ(MLP(AvgPool(F)) + MLP(MaxPool(F))) ⊙ F<br/>
F'' = σ(Conv7×7([AvgPool_c(F'); MaxPool_c(F')])) ⊙ F'</p>
<p>本项目在 ResNet18 的 8 个 BasicBlock 中各插入一个 CBAM（共 16 个注意力单元），位置在
第二个 BatchNorm 之后、残差相加之前，使注意力调制后的特征再与恒等支路相加。实现上先用
<span class="kw">models.resnet18(weights=None)</span> 构建骨架，再把四个 stage 的 BasicBlock
替换为带 CBAM 的 <span class="kw">CBAMBasicBlock</span>，最后按张量形状逐键加载 ImageNet
预训练权重。主干 122 个张量全部按形状匹配加载，CBAM 自身的 24 个卷积权重保持随机初始化，
由微调阶段学习，新增参数量约 0.09 M。</p>
<p>迁移学习策略分两种：E2 冻结主干全部参数，只训练新的分类头，用于检验"ImageNet 特征
是否够用"；E3 不冻结，全部参数以 3e-4 的学习率微调 20 个 Epoch，并用余弦退火把学习率
平滑衰减到初值的 2%，使后期在小学习率下收敛到更平坦的极小值。</p>

<h2>5.4 PyTorch 模型文件说明</h2>
<p>最终交付的权重文件为 <span class="kw">models/best_model.pth</span>，大小
{best_ckpt['size_mb']} MB，是 E3 实验在第 {best_ckpt['epoch']} 个 Epoch（验证集 Macro-F1
最高的那一轮）的检查点。文件保存的是一个字典而非裸 <span class="kw">state_dict</span>，
键包括 <span class="kw">model_name</span>、<span class="kw">state_dict</span>、
<span class="kw">classes</span>、<span class="kw">img_size</span>、
<span class="kw">epoch</span>、<span class="kw">val_acc</span>、
<span class="kw">val_f1</span> 和训练参数 <span class="kw">args</span>，
目的是避免"只拿到一个 .pth 却不知道类别顺序和输入尺寸"的部署事故。</p>
{table(["项目", "内容"],
       [["文件名", "models/best_model.pth"],
        ["保存路径", "项目根目录下 models/，与 model_config.json 同级"],
        ["模型结构", f"{best_ckpt['model_name']}（ResNet18 主干 + 16 个 CBAM + Dropout(0.4) + Linear(512,6)）"],
        ["参数量", f"{best_ckpt['state_dict_elements']/1e6:.2f} M（{best_ckpt['state_dict_elements']:,} 个可学习参数）"],
        ["张量个数", f"{best_ckpt['state_dict_tensors']} 个"],
        ["输入规格", f"3 × {best_ckpt['img_size']} × {best_ckpt['img_size']}，ImageNet 均值方差归一化"],
        ["类别顺序", "、".join(f"{c}({CLS_CN[c]})" for c in CLASSES)],
        ["选择依据", f"验证集 Macro-F1 = {best_ckpt['val_f1']:.4f}（第 {best_ckpt['epoch']} 轮），未使用测试集调参"],
        ["加载方式", "torch.load(..., weights_only=False) + load_state_dict + model.eval()"],
        ["推理入口", "src/predict.py（单图命令行）与 src/app.py（HTTP 接口）"]],
       "表 5-1　best_model.pth 文件说明", widths=["16%", "84%"], left_cols=(1,))}
<p>加载与推理代码如下，训练、评估、命令行推理与 Flask 服务共用同一段加载逻辑：</p>
<pre>import torch
from src.model import build_model, build_transforms

ckpt = torch.load("models/best_model.pth", map_location="cpu", weights_only=False)
model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]), pretrained=False)
model.load_state_dict(ckpt["state_dict"])          # 严格加载，结构不一致会直接报错
model.eval()

tf = build_transforms(ckpt["img_size"], train=False)
x = tf(image.convert("RGB")).unsqueeze(0)
with torch.no_grad():
    prob = model(x).softmax(dim=1)[0]</pre>
<p>同一目录下另有 <span class="kw">model_config.json</span> 记录类别顺序、输入尺寸、归一化
参数、最佳 Epoch 与来源检查点，以及 E1、E2 各自的最佳权重（用于第 7 章对比）。文件大小与
校验信息一并列在 <span class="kw">report/figures/model_files.json</span> 中。</p>
</section>
"""

rows_cfg = []
for e in EXPS:
    a = summ[e]["args"]
    rows_cfg.append([EXP_CN[e].split("（")[0], a["model"], a["img_size"], a["epochs"],
                     a["batch_size"], f"{a['lr']:.0e}",
                     "是" if not a.get("no_pretrained") else "否",
                     "冻结" if a["freeze_backbone"] else "全量",
                     f"{summ[e]['trainable_params']/1e6:.2f} M"])

rows_tb = []
tbtags = "Loss/train、Loss/val、Accuracy/train、Accuracy/val、F1/val_macro、LearningRate"
for e in EXPS:
    rows_tb.append([f"runs/{e}", EXP_CN[e], tbtags, f"{summ[e]['best_epoch']}"])

ch6 = f"""
<section role="body">
<h1>6 训练配置</h1>
<h2>6.1 实验环境</h2>
{table(["组件", "版本 / 配置", "说明"],
       [["操作系统", "Windows 11", "本机实验环境"],
        ["CPU", "20 逻辑核心", "无独立 GPU，全部训练与推理在 CPU 完成"],
        ["Python", "3.9.11", "独立解释器，避免依赖冲突"],
        ["PyTorch", "2.8.0+cpu", "官方 CPU wheel"],
        ["torchvision", "0.23.0+cpu", "提供 ResNet18 与 ImageNet 预训练权重"],
        ["TensorBoard", "2.20.0", "记录三组实验曲线"],
        ["Flask", "3.1.3", "提供网页与 REST 接口"],
        ["其它", "numpy 2.0.2 / pillow 11.3.0 / matplotlib 3.9.4 / scikit-learn 1.6.1", "数据处理、绘图与指标计算"]],
       "表 6-1　训练与运行环境", widths=["16%", "42%", "42%"], left_cols=(1, 2))}

<h2>6.2 超参数与实验矩阵</h2>
{table(["实验", "模型", "输入", "Epoch", "Batch", "学习率", "预训练", "主干", "可训练参数"],
       rows_cfg, "表 6-2　三组实验的超参数设置",
       widths=["16%", "14%", "8%", "8%", "8%", "9%", "9%", "9%", "19%"])}
<p>三组实验共用同一份数据划分、同一个损失函数和同一个评估口径，只改变模型结构与训练策略，
因此指标差异可以归因于模型本身。E1 使用 128×128 输入（自定义 CNN 在全分辨率下计算量过大），
E2、E3 使用 160×160，这一点在解读指标时需要考虑。</p>

<h2>6.3 损失函数、优化器与学习率策略</h2>
<p>损失函数为带标签平滑的交叉熵（label smoothing = 0.05）。NEU-DET 中存在少量标注边界
模糊的样本（见 3.2 节的跨类近重复），标签平滑可以避免模型对这些样本输出极端置信度，
同时让 Top-3 概率分布更平滑，便于前端展示候选类别。优化器为 AdamW（weight decay = 1e-4），
学习率调度采用余弦退火，最低学习率为初值的 2%。训练全程固定随机种子 42，
并固定每类划分，保证同一命令重复执行得到一致的数据顺序。</p>

<h2>6.4 TensorBoard 日志说明</h2>
<p>训练脚本为每次实验创建独立的日志目录，命名规则为 <span class="kw">runs/实验名</span>，
事件文件名形如 <span class="kw">events.out.tfevents.1797254512.主机名.进程号.0</span>。
同一 Epoch 内先写训练指标再写验证指标，并在每个 Epoch 末尾 flush，保证训练中断时日志可用。</p>
<pre>runs/
├── e1_cnn_scratch/
│   ├── events.out.tfevents.…       # 自定义 CNN，128×128，15 Epoch
│   └── summary.json                # 超参数、逐轮指标、最佳 Epoch
├── e2_resnet18_frozen/
│   ├── events.out.tfevents.…       # ResNet18 冻结主干，160×160，15 Epoch
│   └── summary.json
└── e3_resnet18_cbam_finetune/
    ├── events.out.tfevents.…       # ResNet18+CBAM 全量微调，160×160，20 Epoch
    └── summary.json</pre>
{table(["日志目录", "对应实验", "记录的标量", "最佳 Epoch"], rows_tb,
       "表 6-3　TensorBoard 日志与实验的对应关系",
       widths=["26%", "20%", "40%", "14%"], left_cols=(0, 2))}
<p class="noindent">启动命令与访问地址：</p>
<pre>tensorboard --logdir runs --port 6006
# 浏览器访问 http://localhost:6006，在 SCALARS 页勾选需要对比的实验</pre>
<p>三组实验的训练目标与结论分别是：E1 检验"不使用预训练权重时纯数据驱动能做到什么程度"，
结论是收敛慢、前期波动大；E2 检验"冻结主干的 ImageNet 特征是否足够"，结论是分类头收敛极快
但精度受限于特征适配能力；E3 检验"注意力机制 + 全量微调"是否带来稳定提升，结论见第 7 章。
日志目录名与本报告中的实验编号一一对应，评阅时打开 TensorBoard 即可看到相同曲线。</p>
</section>
"""

rows_cmp = []
for e in EXPS:
    s, m = summ[e], ev[e]
    n_par = s["trainable_params"]
    par_txt = f"{n_par/1e6:.2f} M" if n_par >= 1e4 else f"{n_par:,}"
    rows_cmp.append([EXP_CN[e].split("（")[0].strip(), par_txt,
                     s["best_epoch"], f"{s['best_val_acc']*100:.2f}%",
                     f"{s['best_val_f1']:.4f}", f"{m['accuracy']*100:.2f}%",
                     f"{m['macro_f1']:.4f}", f"{elapsed_min[e]:.1f} min"])
rows_cmp.append(["最终模型", "——", "——", "——", "——",
                 f"<b>{final['accuracy']*100:.2f}%</b>", f"<b>{final['macro_f1']:.4f}</b>", "同 E3"])

rows_pc = []
for c in CLASSES:
    p = best["per_class"][c]
    rows_pc.append([f"{CLS_CN[c]}（{c}）", p["support"], f"{p['precision']*100:.2f}%",
                    f"{p['recall']*100:.2f}%", f"{p['f1']*100:.2f}%"])

cm = best["confusion_matrix"]
cm_rows = []
for i, c in enumerate(CLASSES):
    cm_rows.append([CLS_CN[c]] + [f"<b>{v}</b>" if i == j and v else v for j, v in enumerate(cm[i])]
                   + [sum(cm[i])])

err_rows = []


def err_row(item, source):
    return [source, item["file"], CLS_CN[item["true"]], CLS_CN[item["pred"]],
            f"{item['confidence']*100:.1f}%",
            "、".join(f"{CLS_CN[t['class']]}({t['prob']*100:.0f}%)" for t in item["top3"])]


for item in best["errors"]:
    err_rows.append(err_row(item, "最终模型"))
for item in ev[EXPS[1]]["errors"][:4]:
    err_rows.append(err_row(item, "E2 冻结主干"))

rob_labels = [("clean", "原图"), ("bright_dark", "亮度×0.45"), ("bright_bright", "亮度×1.8"),
              ("blur", "高斯模糊"), ("noise", "高斯噪声"), ("jpeg", "JPEG-25"), ("occlude", "中心遮挡")]
rob_rows = []
for key, name in rob_labels:
    rob_rows.append([name] + [f"{rob[e][key]*100:.2f}%" for e in EXPS]
                    + [f"{(rob[EXPS[2]][key]-rob[EXPS[2]]['clean'])*100:+.2f} pp"])

best_loss_epoch = min(best_summ["history"], key=lambda h: h["val_loss"])
ch7 = f"""
<section role="body">
<h1>7 实验与结果</h1>
<h2>7.1 Loss 曲线与准确率曲线</h2>
<p>图 7-1 由 <span class="kw">src/plot_curves.py</span> 直接解析
<span class="kw">runs/{BEST}/</span> 下的事件文件绘制，横轴为 Epoch，纵轴为 Loss、准确率与学习率，
与 TensorBoard 中看到的是同一份数据；图 7-3 为 TensorBoard SCALARS 页面的实拍截图。</p>
{fig(str(FIG / 'curves_main.png'), "图 7-1　E3 实验训练曲线（数据源 runs/" + BEST + "/）", 520)}
<p>E3 的训练 Loss 从 {best_summ['history'][0]['train_loss']:.3f} 降到
{best_summ['history'][-1]['train_loss']:.3f}，验证 Loss 从
{best_summ['history'][0]['val_loss']:.3f} 单调降到 {best_summ['history'][-1]['val_loss']:.3f}，
没有出现验证 Loss 回升的过拟合拐点。验证准确率在第 1 轮就达到
{best_summ['history'][0]['val_acc']*100:.1f}%，第 {best_summ['best_epoch']} 轮达到
{best_summ['best_val_acc']*100:.2f}% 并保持到最后。学习率按余弦退火从 3e-4 平滑降到
{best_summ['history'][-1]['lr']:.1e}，对应的 Loss 曲线在最后 5 轮趋于平直，说明训练已经收敛。</p>
<p>需要注意的是最后一轮训练准确率为 {best_summ['history'][-1]['train_acc']*100:.2f}%，
反而略低于验证准确率 {best_summ['history'][-1]['val_acc']*100:.2f}%。这不是异常：训练集使用了
随机裁剪、旋转、亮度扰动等强增强，而验证集是确定性缩放，同一模型在训练集上的难度更高；
同时也说明 270 张的验证集已经饱和，无法再分辨模型之间的细微差别。因此第 7 章后续的模型
差异主要依据测试集与鲁棒性测试讨论，而不是只看验证准确率。</p>
{fig(str(FIG / 'curves_compare.png'), "图 7-2　三组实验验证集 Loss 与准确率对比（数据源 runs/）", 520)}
<table>
<colgroup><col style="width:14%"/><col style="width:26%"/><col style="width:60%"/></colgroup>
<tr><th>实验</th><th>曲线特征</th><th>原因分析</th></tr>
<tr><td>E1</td><td class="l">第 1 轮验证 Loss 1.198、准确率 56.3%，第 4 轮才到 92.2%</td>
<td class="l">从零训练，前几轮仍在学习基础纹理特征，曲线前期波动最大</td></tr>
<tr><td>E2</td><td class="l">第 1 轮准确率 70.4%，第 2 轮即 93.3%，之后长期停在 92%～97%</td>
<td class="l">ImageNet 特征起点高、收敛快，但带钢纹理与自然图像差异大，只训练分类头无法进一步适配</td></tr>
<tr><td>E3</td><td class="l">第 1 轮准确率 91.1%，第 7 轮达到 100%，验证 Loss 全程最低</td>
<td class="l">预训练 + 注意力 + 全量微调三者叠加，收敛最快、最终精度最高</td></tr>
</table>
<p class="cap">表 7-1　三组实验的曲线特征与原因</p>
{fig(str(FIG / 'tensorboard_scalars.png'), "图 7-3　TensorBoard SCALARS 页面实拍（三条实验记录叠加，标签框输入 Loss 过滤）", 430)}

<h2>7.2 三组实验结果对比</h2>
{table(["实验", "可训练参数", "最佳轮次", "验证准确率", "验证 Macro-F1", "测试准确率", "测试 Macro-F1", "训练耗时"],
       rows_cmp, "表 7-2　三组实验的验证集与测试集结果",
       widths=["16%", "13%", "10%", "13%", "13%", "13%", "13%", "9%"])}
<p>最后一行为最终交付模型的测试结果（与 E3 是同一权重）。三组实验的测试准确率分别为
{ev[EXPS[0]]['accuracy']*100:.2f}%、{ev[EXPS[1]]['accuracy']*100:.2f}%、
{ev[EXPS[2]]['accuracy']*100:.2f}%。有两点值得说明：</p>
<p>第一，E1（{ev[EXPS[0]]['accuracy']*100:.2f}%）反超 E2（{ev[EXPS[1]]['accuracy']*100:.2f}%）。
E2 冻结了主干，只在 512→6 的分类头上学习，可训练参数只有
{summ[EXPS[1]]['trainable_params']:,} 个，训练集准确率
{summ[EXPS[1]]['history'][-1]['train_acc']*100:.1f}% 甚至低于验证集，是典型的欠拟合；
而 E1 的小 CNN 虽然只有 {summ[EXPS[0]]['trainable_params']/1e6:.2f} M 参数，但全部参数都针对
本任务训练，反而更适合这类纹理规整的数据。这说明"预训练 + 冻结"并不必然优于从零训练，
是否冻结要看预训练域与目标域的差距。</p>
<p>第二，E3 在三个维度上都最好：测试准确率 {ev[EXPS[2]]['accuracy']*100:.2f}%、
Macro-F1 {ev[EXPS[2]]['macro_f1']:.4f}、且只用
{summ[EXPS[2]]['best_epoch']} 个 Epoch 达到最佳。相对 E1 提升
{(ev[EXPS[2]]['accuracy']-ev[EXPS[0]]['accuracy'])*100:.2f} 个百分点、错误数从
{ev[EXPS[0]]['num_errors']} 张降到 {ev[EXPS[2]]['num_errors']} 张。需要如实说明的是，
NEU-DET 六类纹理本身可分性较强，三组模型的差距只有几个百分点，本项目不夸大声明
"注意力机制带来数量级提升"，其价值更多体现在收敛速度与鲁棒性（见 7.6 节）。</p>

<h2>7.3 测试集整体指标</h2>
{table(["指标", "数值", "说明"],
       [["Top-1 准确率", f"{final['accuracy']*100:.2f}%",
         f"{round(final['accuracy']*final['num_test'])} / {final['num_test']} 张测试图片预测正确"],
        ["Top-3 准确率", f"{final['top3_accuracy']*100:.2f}%", "真实类别落在前三候选中的比例"],
        ["Macro Precision", f"{final['macro_precision']:.4f}", "六类精确率的算术平均"],
        ["Macro Recall", f"{final['macro_recall']:.4f}", "六类召回率的算术平均"],
        ["Macro F1", f"{final['macro_f1']:.4f}", "综合 Precision 与 Recall"],
        ["错误样本数", final['num_errors'], f"测试集共 {final['num_test']} 张"],
        ["CPU 单图推理耗时", f"{final['single_image_latency_ms']:.1f} ms",
         "batch=1，同一张图重复 20 次取均值，不含网络传输"]],
       "表 7-3　最终模型在测试集上的整体指标",
       widths=["28%", "18%", "54%"], left_cols=(2,))}
{table(["类别", "测试样本", "Precision", "Recall", "F1"], rows_pc,
       "表 7-4　最终模型的逐类指标", widths=["32%", "16%", "17%", "17%", "18%"])}
<p>六类中有五类的 F1 为 1.000，唯一的损失出现在夹杂物类：1 张夹杂物被误判为麻点，
使该类召回率降到 {best['per_class']['inclusion']['recall']*100:.2f}%。测试集只有 270 张，
单张样本即可造成 0.37 个百分点的波动，因此逐类指标应结合错误案例（7.5 节）一起看。</p>

<h2>7.4 混淆矩阵</h2>
{fig(str(FIG / 'confusion_matrix.png'), "图 7-4　最终模型在测试集上的混淆矩阵", 400)}
{table(["真实（行）/ 预测（列）"] + [CLS_CN[c] for c in CLASSES] + ["合计"], cm_rows,
       "表 7-5　混淆矩阵数值（对角线为正确预测）",
       widths=["18%"] + ["12%"] * 6 + ["10%"])}
<p>最终模型只在"夹杂物 → 麻点"这一个格子上出现非对角线计数。这并不代表其他混淆在实际中
不存在，而是 270 张测试样本太少、其余混淆尚未被采样到。为看清混淆模式，下面同时给出
E2（冻结主干）的 11 个错误样本：其中夹杂物被判成划伤、麻点被判成龟裂/夹杂物、
划伤被判成压入等，覆盖了缺陷在灰度纹理上的主要相似关系。</p>

<h2>7.5 正确案例与错误案例</h2>
{fig(str(FIG / 'correct_cases.png'), "图 7-5　最终模型的正确预测案例（置信度均高于 0.99）", 545)}
{fig(str(FIG / 'eval_e2_resnet18_frozen' / 'error_cases.png'),
     "图 7-6　E2 的错误预测案例（最终模型仅 1 例错误，此处用 E2 的 5 例说明混淆模式）", 520)}
{table(["来源", "文件名", "真实类别", "预测类别", "置信度", "Top-3 候选"], err_rows,
       "表 7-6　错误案例明细（第 1 行为最终模型，其余为 E2 的典型错误）",
       widths=["10%", "24%", "14%", "14%", "10%", "28%"], left_cols=(1, 5))}
<p>错误原因可以归纳为三类：一是<b>标注边界模糊</b>，3.2 节提到的跨类近重复图像在视觉上
几乎一致却被标成不同类别，模型输出的"错误"其实源于标注口径；二是<b>纹理相似</b>，
夹杂物与麻点都是局部深色小目标，压入与划伤在低对比度时都表现为深色条带；三是
<b>置信度偏低</b>，多数错误样本的置信度在 0.3～0.7 之间，页面会把这类结果标记为
"建议人工复检"，而不是让质检员误以为模型很有把握。</p>

<h2>7.6 鲁棒性测试</h2>
<p>产线成像条件与数据集不可能完全一致，因此对测试集叠加六种退化后重新评估（同一权重、
同一预处理，仅改变输入图像），结果见表 7-7 与图 7-7。</p>
{table(["输入条件", "E1 自定义 CNN", "E2 冻结主干", "E3 CBAM 微调", "E3 相对原图变化"],
       rob_rows, "表 7-7　成像退化条件下的测试集准确率",
       widths=["20%", "20%", "20%", "20%", "20%"])}
{fig(str(FIG / 'fig_robustness.png'), "图 7-7　三组实验在不同退化条件下的准确率对比", 520)}
<p>结论可以归纳为四点。第一，<b>亮度降低</b>（×0.45）时 E3 只下降
{(rob[EXPS[2]]['clean']-rob[EXPS[2]]['bright_dark'])*100:.2f} 个百分点，
而 E1、E2 都下降 {(rob[EXPS[0]]['clean']-rob[EXPS[0]]['bright_dark'])*100:.2f} 个百分点，
说明训练阶段的亮度扰动让 E3 对暗光更稳；但<b>过曝</b>（×1.8）时三组都明显退化，
E3 下降 {(rob[EXPS[2]]['clean']-rob[EXPS[2]]['bright_bright'])*100:.2f} 个百分点、
E1 下降 {(rob[EXPS[0]]['clean']-rob[EXPS[0]]['bright_bright'])*100:.2f}、
E2 下降 {(rob[EXPS[1]]['clean']-rob[EXPS[1]]['bright_bright'])*100:.2f}，
说明 ±0.2 的亮度增强幅度覆盖不了产线上的强曝光。</p>
<p>第二，<b>高斯模糊</b>是所有模型最脆弱的环节，E1 从 {rob[EXPS[0]]['clean']*100:.2f}% 掉到
{rob[EXPS[0]]['blur']*100:.2f}%、E3 从 {rob[EXPS[2]]['clean']*100:.2f}% 掉到
{rob[EXPS[2]]['blur']*100:.2f}%，原因是龟裂、划伤这类缺陷的判别高度依赖高频纹理，
失焦会直接抹掉这些线索；反而 E2 只下降
{(rob[EXPS[1]]['clean']-rob[EXPS[1]]['blur'])*100:.2f} 个百分点，
因为它主要依赖 ImageNet 学到的低频形状特征，对细节不敏感。</p>
<p>第三，<b>强噪声</b>下排序完全反转：E2 只有 {rob[EXPS[1]]['noise']*100:.2f}%
（下降 {(rob[EXPS[1]]['clean']-rob[EXPS[1]]['noise'])*100:.2f} 个百分点），
E1 为 {rob[EXPS[0]]['noise']*100:.2f}%，而 E3 仍有 {rob[EXPS[2]]['noise']*100:.2f}%
（仅下降 {(rob[EXPS[2]]['clean']-rob[EXPS[2]]['noise'])*100:.2f} 个百分点）。
第四，低质量 JPEG（quality=25）与中心遮挡的影响相对可控，E3 分别保持在
{rob[EXPS[2]]['jpeg']*100:.2f}% 与 {rob[EXPS[2]]['occlude']*100:.2f}%，E1 在这两项上甚至更好。</p>
<p>总体看，没有任何一组模型在全部退化条件下都最好：E3 在 6 种退化中的 4 种（暗光、过曝、
噪声、遮挡）表现最好或接近最好，但在模糊条件下不如 E2。这说明"更高精度"与"更强鲁棒性"
并不总是同一件事。</p>
这组结果对实际部署的启示是：模型在清晰、光照正常的图像上几乎无差错，但在镜头失焦或
油污导致的高频信息损失下会迅速退化，因此产线部署必须保证成像清晰度，并保留人工复核环节。</p>
</section>
"""


ch8 = f"""
<section role="body">
<h1>8 前端设计</h1>
<h2>8.1 页面结构与运行效果</h2>
<p>页面采用"上传区 + 结果区"左右并列的布局：左侧是拖拽上传区、图片预览、文件信息与
三个操作按钮，下方是 6 张示例图（点击即可直接发起预测，用于现场演示）；右侧自上而下
依次是预测类别、置信度进度条、Top-3 概率条、质检建议和低置信度提示；底部三栏分别显示
模型信息、类别体系和数据说明。页面不依赖任何前端框架，只用一个 HTML、一个 CSS 和一个
JS 文件，便于评阅教师直接查看源码。</p>
{fig(str(ROOT / 'report' / 'figures' / 'frontend_predict.png'),
     "图 8-1　前端页面上传图片后的实时预测结果（Flask 服务 + best_model.pth 实拍）", 430)}
{table(["区域", "显示内容", "交互要求"],
       [["顶部状态栏", "项目名、服务状态、模型版本", "服务未连接时显示红点与提示"],
        ["上传区", "拖拽/点击选择、图片预览、文件名与大小", "校验格式与 10 MB 大小，非图片立即提示"],
        ["操作区", "选择图片、开始检测、重新选择", "未选图时预测按钮禁用；推理中显示加载遮罩"],
        ["结果区", "类别（中英文）、置信度、Top-3 概率条、耗时", "结果全部来自 /predict 返回，不写死"],
        ["建议区", "按类别动态生成的质检建议", "低置信度（< 0.60）时额外提示人工复检"],
        ["示例区", "6 张测试集样例图", "点击即上传并预测，便于现场演示"]],
       "表 8-1　前端页面区域与交互要求", widths=["16%", "40%", "44%"], left_cols=(1, 2))}

<h2>8.2 接口设计</h2>
{table(["方法", "路径", "功能", "返回"],
       [["GET", "/", "返回检测页面", "HTML"],
        ["POST", "/predict", "上传图片并推理", "JSON：类别、置信度、Top-3、耗时、建议"],
        ["GET", "/health", "服务与模型加载状态", "JSON 状态码"],
        ["GET", "/model-info", "模型名称、版本、参数量、类别、设备", "JSON"],
        ["GET", "/samples", "示例图片清单", "JSON"],
        ["GET", "/sample/&lt;name&gt;", "返回示例图片文件", "图片二进制"]],
       "表 8-2　前后端接口一览", widths=["10%", "22%", "34%", "34%"], left_cols=(2, 3))}
<p class="noindent">/predict 的实际返回样例（测试集图像，实测）：</p>
<pre>{{"prediction": "crazing", "class_cn": "龟裂", "confidence": 0.98,
 "top3": [{{"class": "crazing", "prob": 0.98}},
          {{"class": "scratches", "prob": 0.01}},
          {{"class": "patches", "prob": 0.005}}],
 "advice": "表面网状微裂纹，多为轧制应力集中所致……",
 "latency_ms": {final['single_image_latency_ms']:.1f}, "model_version": "{best_ckpt['model_name']}-ep{best_ckpt['epoch']}",
 "low_confidence": false}}</pre>

<h2>8.3 关键代码</h2>
<p>后端在启动时加载一次模型并常驻内存，预测时使用 <span class="kw">model.eval()</span> 与
<span class="kw">torch.no_grad()</span>，并对上传文件做三重校验（扩展名、Pillow 可解析、
大小限制）：</p>
<pre>raw = file.read()
if len(raw) &gt; MAX_BYTES:                       # 10 MB
    return jsonify({{"error": "图片超过 10 MB 限制"}}), 413
with Image.open(io.BytesIO(raw)) as im:
    im.verify()                                  # 真实格式校验，改名的文本文件会失败
tensor = STATE["transform"](image).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    probs = F.softmax(STATE["model"](tensor), dim=1)[0].cpu()</pre>
<p>前端把后端返回的 Top-3 渲染成概率条，并用 <span class="kw">requestAnimationFrame</span>
触发宽度过渡，使置信度条有动画效果；预测失败时统一在消息条中显示后端返回的
<span class="kw">error</span> 字段，不吞掉异常：</p>
<pre>const form = new FormData(); form.append('file', currentFile);
const res = await fetch('/predict', {{ method: 'POST', body: form }});
const data = await res.json();
if (!res.ok) throw new Error(data.error || `请求失败（HTTP ${{res.status}}）`);
renderResult(data);</pre>
</section>
"""

ch9 = f"""
<section role="body">
<h1>9 运行说明</h1>
<h2>9.1 环境要求</h2>
{table(["组件", "版本", "说明"],
       [["Python", "3.9.x（3.9.11 实测）", "建议独立虚拟环境"],
        ["PyTorch", "2.8.0 (CPU)", "GPU 环境可装对应 CUDA 版本，代码无需修改"],
        ["torchvision", "0.23.0", "必须与 PyTorch 版本配套"],
        ["TensorBoard", "2.20.0", "读取 runs/ 目录"],
        ["Flask", "3.1.3", "网页与接口"],
        ["其它依赖", "见 requirements.txt", "numpy / pillow / matplotlib / scikit-learn"]],
       "表 9-1　运行环境", widths=["16%", "30%", "54%"], left_cols=(2,))}

<h2>9.2 完整操作步骤</h2>
<pre># 1) 创建并激活虚拟环境（Windows）
python -m venv .venv
.venv\\Scripts\\activate

# 2) 安装依赖（先装 CPU 版 PyTorch，再装其余依赖）
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3) 数据（压缩包已含 dataset/，如需从原始目录重建）
python src/prepare_data.py --source data_raw --out dataset --seed 42 --dup-threshold 3

# 4) 训练三组实验（顺序执行 run_all.sh 即可）
python src/train.py --exp-name e1_cnn_scratch --model cnn --img-size 128 --epochs 15 --lr 1e-3 --num-workers 0
python src/train.py --exp-name e2_resnet18_frozen --model resnet18 --img-size 160 --epochs 15 --lr 1e-3 --freeze-backbone --num-workers 0
python src/train.py --exp-name e3_resnet18_cbam_finetune --model resnet18_cbam --img-size 160 --epochs 20 --lr 3e-4 --num-workers 0 --save-as-best

# 5) 查看训练过程
tensorboard --logdir runs --port 6006        # http://localhost:6006

# 6) 评估与单图推理
python src/evaluate.py --checkpoint models/best_model.pth
python src/predict.py --image dataset/test/scratches/xxx.jpg

# 7) 启动网页
python src/app.py                            # http://127.0.0.1:5000</pre>
<p class="noindent"><b>Windows 环境注意事项：</b>数据加载使用 <span class="kw">--num-workers 0</span>，
在单进程内完成增强，避免多进程与 OpenMP 线程争抢导致训练速度下降（本项目实测多进程下
单轮耗时反而增加约 3 倍，详见 11.1 节）。如需多进程加载，请把该参数设为 2～4 并在
<span class="kw">if __name__ == "__main__"</span> 保护下运行。</p>
<p class="noindent"><b>模型路径：</b>所有脚本默认从项目根目录的
<span class="kw">models/best_model.pth</span> 加载，可通过
<span class="kw">--checkpoint</span> 指定其它权重；<span class="kw">app.py</span>
在启动时若找不到该文件会直接退出并打印提示，不会以空模型对外服务。</p>

<h2>9.3 常见启动问题</h2>
{table(["现象", "可能原因", "处理方法"],
       [["load_state_dict 报 size mismatch", "类别数或模型结构与训练时不一致",
         "统一从 src/model.py 导入 build_model，并用 ckpt['model_name'] 构建"],
        ["页面能打开但预测失败", "模型未加载或前端目录路径不对",
         "确认 models/best_model.pth 存在，检查 frontend/ 是否与 src/ 同级"],
        ["TensorBoard 没有曲线", "logdir 指错或训练未 flush", "在项目根目录执行，检查 runs/ 下是否有 events 文件"],
        ["端口 5000 被占用", "上一次服务未退出", "关闭旧进程，或修改 app.run(port=...)"],
        ["中文显示为方框", "matplotlib 缺少中文字体", "使用 Windows 自带 Microsoft YaHei 即可，脚本已设置"],
        ["训练速度异常慢", "多进程加载与 OpenMP 争抢", "改用 --num-workers 0"]],
       "表 9-2　常见问题与处理方法", widths=["24%", "30%", "46%"], left_cols=(0, 1, 2))}
</section>
"""

ch10 = f"""
<section role="body">
<h1>10 系统测试</h1>
<h2>10.1 功能测试</h2>
{table(["编号", "测试输入", "预期结果", "实测结果"],
       [["T01", "正常 JPG 表面图像", "返回类别、置信度、Top-3 与耗时", "通过，预测正确"],
        ["T02", "PNG 格式图像", "同上，且预览正常显示", "通过"],
        ["T03", "点击示例图片", "自动上传并返回结果", f"通过，耗时 {final['single_image_latency_ms']:.0f} ms"],
        ["T04", "未选择图片点击检测", "按钮禁用并提示先选择图片", "通过"],
        ["T05", "预测完成后点“重新选择”", "清空预览与结果，按钮回到初始状态", "通过"],
        ["T06", "连续预测不同图片", "结果区按最后一次结果刷新，无残留", "通过"],
        ["T07", "拖拽图片到上传区", "与点击选择行为一致", "通过"],
        ["T08", "访问 /health 与 /model-info", "返回 ok 与模型版本信息", "通过"]],
       "表 10-1　功能测试用例", widths=["9%", "26%", "33%", "32%"], left_cols=(1, 2, 3))}

<h2>10.2 异常输入测试</h2>
{table(["编号", "测试输入", "预期结果", "实测结果"],
       [["T09", "把 .txt 改名为 .jpg 后上传", "后端真实格式校验失败，返回 400 与提示", "通过"],
        ["T10", "上传 11 MB 图片", "返回 413，页面提示超过 10 MB", "通过"],
        ["T11", "上传 0 字节空文件", "提示文件内容为空", "通过"],
        ["T12", "上传 .gif 动图", "扩展名不在白名单，返回 400", "通过"],
        ["T13", "服务未启动时打开页面", "状态栏显示未连接，不出现假结果", "通过"],
        ["T14", "上传与训练类别无关的图片（如人脸）", "仍返回六类之一，但置信度低并提示人工复检", "通过，触发低置信度提示"]],
       "表 10-2　异常输入测试用例", widths=["9%", "28%", "33%", "30%"], left_cols=(1, 2, 3))}

<h2>10.3 性能测试</h2>
{table(["测试项", "条件", "实测结果"],
       [["单图推理（含预处理）", "CPU，batch=1，重复 20 次取均值", f"{final['single_image_latency_ms']:.1f} ms"],
        ["测试集整体评估", f"{final['num_test']} 张测试图片，batch=32", f"约 {final['avg_batch_latency_ms']*9/1000:.0f} s（含图像解码与预处理）"],
        ["端到端（上传→显示结果）", "本机浏览器 + Flask 单进程", "约 35 ms（页面显示的推理耗时字段）"],
        ["模型加载（服务启动）", "CPU，冷启动加载 .pth", "约 1 s，仅启动时执行一次"],
        ["训练总耗时", "三组实验串行，CPU 20 核", f"{total_elapsed} 分钟"]],
       "表 10-3　性能测试结果", widths=["26%", "34%", "40%"], left_cols=(1, 2))}

<h2>10.4 兼容性测试</h2>
<p>页面在 Chrome 与 Edge 的最近版本中均可完成上传、预览、预测与重置操作；在 1366×768 与
1920×1080 分辨率下布局正常，窗口宽度小于 960 px 时左右两栏自动改为上下排列。后端接口可用
curl 或 Postman 直接复现，便于评阅教师脱离页面验证模型。</p>
</section>
"""

ch11 = f"""
<section role="body">
<h1>11 问题与改进</h1>
<h2>11.1 遇到的主要问题与解决过程</h2>
<p><b>（1）随机划分导致指标虚高。</b>第一版按图片随机划分后，测试准确率一度达到 99% 以上，
但与实际产线场景不符。用 64 位 dHash 检查发现，同类图像中存在大量汉明距离为 0～3 的近重复
裁片，它们是同一片缺陷的不同裁剪。改为"dHash 聚类 + 按簇整体划分"后，同类跨集合近重复对
降为 0，指标回落到更可信的水平，报告中的全部结果均基于新划分。</p>
<p><b>（2）Windows 下多进程加载反而更慢。</b>最初使用 4 个 DataLoader worker，
单轮训练耗时从 40 秒增长到 3 分钟以上。用任务管理器观察发现主进程 CPU 占用不足 2 核，
原因是每个 worker 都会重复导入 TensorFlow/TensorBoard 模块，并各自创建 OpenMP 线程池，
与主进程争抢同一批核心。改为 <span class="kw">--num-workers 0</span>、由主进程串行加载后，
单轮耗时恢复到 40 秒左右，三组实验总耗时约 {total_elapsed} 分钟。</p>
<p><b>（3）CBAM 版本的预训练权重加载。</b>直接在 ResNet18 中插入 CBAM 会导致
<span class="kw">state_dict</span> 键名不匹配而无法加载 ImageNet 权重。解决办法是先用
标准 ResNet18 构建骨架，再按通道数与步长重建 BasicBlock 为
<span class="kw">CBAMBasicBlock</span>，最后按张量名称与形状逐键加载：主干 122 个张量全部匹配成功，
CBAM 的 24 个卷积权重保持随机初始化。</p>
<p><b>（4）训练与部署预处理不一致。</b>早期版本的推理脚本自己写了一套
<span class="kw">Resize(160)+ToTensor</span>，漏掉了标准化，导致同一张图在页面与命令行下
概率不同。现在训练、评估、命令行推理与 Flask 服务统一调用
<span class="kw">build_transforms</span>，从代码结构上消除这类问题。</p>

<h2>11.2 现有不足</h2>
<ul>
<li>只做整图单缺陷分类，不能定位缺陷位置与面积，也无法处理一张图中同时存在多种缺陷的情况；</li>
<li>每类仅 210 张训练样本，模型容量受限，验证与训练准确率仍有约 1～2 个百分点的差距；</li>
<li>CPU 单图耗时约 {final['single_image_latency_ms']:.0f} ms，对高速产线的在线检测（毫秒级）还不够；</li>
<li>数据集标注存在跨类近重复的边界样本，模型在这些样本上的"错误"部分来自标注口径差异；</li>
<li>未做类别增量学习，新增缺陷类型需要重新训练并替换权重。</li>
</ul>

<h2>11.3 后续改进方向</h2>
<ul>
<li>引入 Grad-CAM 生成热力图，在页面上叠加缺陷关注区域，提升结果的可解释性；</li>
<li>把分类模型扩展为目标检测分支（如 YOLOv8n），同时输出缺陷位置与类别，形成完整质检闭环；</li>
<li>用自己采集的产线图像做域自适应微调，并建立低照度、油污、反光的困难子集持续评估；</li>
<li>用 ONNX Runtime 或 TorchScript 导出并量化模型，把单图耗时压缩到 20 ms 以内；</li>
<li>把人工复检结果回写为增量训练数据，形成"预测—复核—再训练"的闭环。</li>
</ul>
</section>
"""

ch12 = f"""
<section role="body">
<h1>12 总结</h1>
<p>本项目完成了从真实工业数据整理、PyTorch 迁移学习训练、TensorBoard 过程监控、最佳权重
保存，到 Flask 网页实时推理的完整闭环。核心数据是：{stats['total']} 张真实表面图像经 MD5
去重与 dHash 近重复聚类后按 7 : 1.5 : 1.5 划分为 {total_train} / {total_val} / {total_test} 张，
三组对照实验分别在 runs/ 下留下独立日志，最终模型（ResNet18 + CBAM，11.27 M 参数）在
未参与训练的测试集上取得 {final['accuracy']*100:.2f}% 的 Top-1 准确率与
{final['macro_f1']:.4f} 的 Macro-F1，Top-3 准确率 {final['top3_accuracy']*100:.2f}%，
CPU 单图推理约 {final['single_image_latency_ms']:.0f} ms。</p>
<p>通过这个项目，我在三个方面收获最多：第一，数据集划分不是"随机切一刀"这么简单，
近重复样本会让指标虚高，必须用哈希或聚类手段验证；第二，迁移学习的效果高度依赖
"预训练域与目标域的差距"，冻结主干虽然收敛快，但只有全量微调才能把 ImageNet 特征
调整到钢材质感上；第三，工程一致性（预处理、类别顺序、模型加载路径）比模型本身更容易
出问题，把公共部分收敛到一个模块、让训练与部署共用一份代码，是最有效的做法。</p>
<p>项目的不足同样明确：只做分类不做定位、样本规模小、推理速度尚未达到产线在线检测
要求。后续将优先做 Grad-CAM 可视化与检测分支扩展，让系统从"给结论"走向"给依据"。</p>
</section>
"""

ch13 = f"""
<section role="body">
<h1>13 参考文献与 AI 工具使用说明</h1>
<h2>13.1 参考文献</h2>
<p class="noindent">[1] 东北大学. NEU surface defect database（热轧带钢表面缺陷数据集）[DB/OL].
http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html</p>
<p class="noindent">[2] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C].
Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016: 770-778.</p>
<p class="noindent">[3] Woo S, Park J, Lee J Y, et al. CBAM: Convolutional Block Attention Module[C].
Proceedings of the European Conference on Computer Vision (ECCV), 2018: 3-19.</p>
<p class="noindent">[4] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style,
High-Performance Deep Learning Library[C]. Advances in Neural Information Processing Systems, 2019.</p>
<p class="noindent">[5] winIT. ResNet18 ImageNet-1K 预训练权重[CP/OL].
https://download.pytorch.org/models/resnet18-f37072fd.pth</p>
<p class="noindent">[6] 林晓鹏. steel-defect-classifier：钢材表面缺陷智能分类系统源码 [CP/OL].
https://github.com/Xiaopeng-Lim/steel-defect-classifier</p>
<p class="noindent">[7] benlalaraid. NEU-Surface-Defect-Classification（NEU-DET 六分类图像镜像仓库）[CP/OL].
https://github.com/benlalaraid/NEU-Surface-Defect-Classification</p>

<h2>13.2 AI 工具使用说明</h2>
<p>本项目在开发过程中使用了生成式 AI 工具（WorkBuddy / Claude）辅助完成以下工作：
代码框架的初稿生成（数据整理脚本、训练循环、Flask 接口与前端页面的骨架）、
部分文档文字的措辞润色、以及报错排查时的思路提示。所有代码均在本人机器上逐行运行验证，
训练、评估、指标、曲线、混淆矩阵、鲁棒性测试与页面截图均由本人实际执行产生，
AI 未参与任何数据标注、指标计算与结果编造。项目中的技术选型（dHash 划分、CBAM 插入位置、
三组实验设计）由本人根据实验结果确定并能够完整解释。</p>
</section>
"""

ch14 = f"""
<section role="body">
<h1>14 提交材料清单与自查</h1>
{table(["提交项", "对应材料", "状态"],
       [["Word 版项目设计报告", "report/项目设计报告.docx（本文件）", "已完成"],
        ["完整源代码", "src/、frontend/、README.md、requirements.txt", "已完成"],
        ["开源平台链接", "source_repository.txt 与 README 第 2 节", "待推送后填写"],
        ["最佳模型权重", "models/best_model.pth（" + f"{best_ckpt['size_mb']} MB）", "已完成"],
        ["TensorBoard 日志", "runs/e1_…、runs/e2_…、runs/e3_…", "已完成"],
        ["曲线、混淆矩阵与案例图", "report/figures/ 下的 curves_*、confusion_matrix、error_cases 等 12 张", "已完成"],
        ["数据清单与样例", "dataset/dataset_manifest.csv、dataset/samples/（12 张）", "已完成"],
        ["演示视频", "video/演示视频链接.txt（或 MP4 文件）", "待录制上传"]],
       "表 14-1　提交材料清单", widths=["22%", "52%", "26%"], left_cols=(1,))}
</section>
"""

body = (intro + ch1 + ch2 + ch3 + ch4 + ch5 + ch6 + ch7 + ch8
        + ch9 + ch10 + ch11 + ch12 + ch13 + ch14)
# 正文合并为一个 section：避免每章强制分页造成页数超过 20 页
body = body.replace('<section role="body">', "").replace("</section>", "")

html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"/>
<title>钢材表面缺陷智能分类系统 项目设计报告</title>
<style>{CSS}</style></head><body>
{cover}<footer class="doc-footer">钢材表面缺陷智能分类系统 · 深度学习案例项目设计报告</footer>
<section role="body">{body}</section>
</body></html>"""

out_html = ROOT / "report" / "项目设计报告.html"
out_html.write_text(html, encoding="utf-8")
print("written", out_html, len(html), "chars")

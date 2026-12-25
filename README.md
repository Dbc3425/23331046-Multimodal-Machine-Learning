# 多模态机器学习大作业

| 实验 | 报告 | 结果 |
| --- | --- | --- |
| 一、基于图文匹配的噪声标签检测 | [实验一报告](experiment1/report.pdf) | [检测结果](experiment1/results/noisy_labels.json) |
| 二、本地文献与图像管理助手的设计与实现 | [实验二报告](experiment2/report.pdf) | [运行截图和结果文件](experiment2/results/) |

## 运行环境

实验环境为 Ubuntu、Python 3.10、PyTorch 2.7.1 和 RTX 3090。以下命令在仓库根目录下运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

仓库里没有放原始数据和模型权重。第一次运行时会从 Hugging Face 下载对应的模型。没有显卡也可以用 CPU 跑，建索引会慢一些。

## 实验一　噪声标签检测

把课程提供的 `Experiment1` 文件夹和仓库放在同一级目录下。程序直接读取其中的 `experiment_1_infos.json` 和 `Experiment1_Image.zip`，不需要解压图片。

```bash
python -m experiment1.detect ../Experiment1
```

[检测程序](experiment1/detect.py)用 [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) 计算每张图和 97 个类别名称的相似度。441 张图里有 58 张的预测和原标注不同，比题目给出的错标数量多了 8 张。我用最高分减去原标注的得分，按差值从大到小选了前 50 张。

报告第 3 页对比了排在第 50 和第 51 位的两张图。第 50 张拍的是卡丁车，原标注却是黄貂鱼。第 51 张是一只戴着粉色羽毛围巾的狗，模型选了柯利犬，但原标注“羽毛围巾”也说得通。

[noisy_labels.json](experiment1/results/noisy_labels.json) 里的 `true_label` 是模型预测的类别。课程数据没有附标准答案，所以没法算出这 50 张的准确率。[audit.csv](experiment1/results/audit.csv) 里保留了全部图片的原标注、预测和得分，方便逐张核对。

## 实验二　本地文献与图像管理助手

### 导入论文和图片

第一条命令下载作业附录里的 50 篇论文和 COCO128。已经有数据的话，可以跳过下载，直接把后两条命令里的目录换成自己的。

```bash
python -m experiment2.prepare data
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
```

论文用 PyMuPDF 按页提取文字，再分段交给 [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) 编码。我把文件路径、页码、原文和向量一起存在 SQLite 里，这样搜到论文时也能看到具体是哪一页。默认索引在 `.library/index.sqlite3`，目录里增删了文件就再跑一次对应的索引命令。

### 查论文和搜图

```bash
python main.py search_paper "Transformer 的核心架构是什么？" -k 3
python main.py search_paper "实时目标检测 YOLO" --files-only
python main.py search_image "长颈鹿" -k 3 --html data/image.html
```

第一条命令的首项是 *Attention Is All You Need* 第 2 页。这篇论文在本地叫 `1706.03762.pdf`，文件名和题名里都没有 Transformer，靠正文才搜得到。只想看文件路径可以像第二条那样加 `--files-only`。

搜图用的是和实验一相同的 [SigLIP 2 编码器](assistant/encoders.py)。最后一条命令运行后，打开 `data/image.html` 就能看到排名前三的图片。

![用“长颈鹿”搜到的前三张图片](experiment2/results/image.png)

### 单篇分类和批量整理

**归档会移动 PDF。** 下面用论文副本和单独的数据库做测试，保留原来的目录和索引。

```bash
mkdir -p data/demo/single data/demo/batch
cp data/papers/1706.03762.pdf data/demo/single/
cp data/papers/*.pdf data/demo/batch/

python main.py --db data/demo.sqlite3 add_paper data/demo/single/1706.03762.pdf --topics "CV,NLP,RL"

topics="CV,NLP,Multimodal,Generative,RL,Robotics"
python main.py --db data/demo.sqlite3 organize_papers data/demo/batch --topics "$topics" --dry-run
python main.py --db data/demo.sqlite3 organize_papers data/demo/batch --topics "$topics"
```

`--topics` 后面可以填自己的分类，用逗号隔开。程序根据论文开头和摘要选一个最接近的主题。单独添加的那篇论文分到了 [NLP 目录](experiment2/results/single.png)。[批量整理的结果](experiment2/results/batch.png)里也有分错的，比如 DINOv3 被放进了 Generative，所以建议先用 `--dry-run` 看一下每篇论文会被分到哪里。

### 测试结果

用前面下载的 50 篇论文和 128 张图片建好索引后，可以运行下面的命令复现评测。评测程序会检查索引，里面不能混入其他文件。

```bash
python -m experiment2.evaluate data
```

我给 8 个中文问题各选了一篇目标论文，其中 6 篇排在第一，另外 2 篇排在第二。搜图时用了 71 个在图库里有对应标注的中文类别名，其中 62 个在前三张图里就找到了目标。每次查询的排名都在 [benchmark.json](experiment2/results/benchmark.json) 里。

我还试了把中文查询词换成英文。比如搜“甜甜圈”，第一张符合标注的图片排在第 73 位，换成“donut”后，同一张图就排到了第 1 位。报告最后一页还对比了“长颈鹿”和“剪刀”两组词。

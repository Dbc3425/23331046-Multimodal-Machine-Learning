"""Evaluate a dedicated benchmark index. No reference labels enter the index."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from assistant.encoders import encoder
from assistant.library import Library

COCO = """人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通信号灯 消防栓 停车标志 停车收费表 长椅 鸟 猫 狗 马 羊 牛
大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪 运动球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子
葡萄酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床
餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷""".split()
QUERIES = {
    "Transformer 的核心架构是什么？": "1706.03762",
    "深度残差网络如何解决图像识别中的退化问题？": "1512.03385",
    "利用图像和自然语言配对预训练视觉模型": "2103.00020",
    "用于目标检测的实时单阶段网络 YOLO": "1506.02640",
    "通过近端策略优化训练强化学习智能体": "1707.06347",
    "BERT 预训练如何使用掩码语言模型？": "1810.04805",
    "机器人视觉语言动作模型 OpenVLA": "2406.09246",
    "通过去噪扩散概率模型生成图像": "2006.11239",
}


def report(rows):
    return {"queries": len(rows), **{f"hits_at_{k}": sum(0 < row["rank"] <= k for row in rows)
                                   for k in (1, 3, 5)}, "details": rows}


def evaluate(lib, data):
    root = data.resolve()
    photos = root / "coco128/images/train2017"
    labels = root / "coco128/labels/train2017"
    indexed = {Path(path) for path, in lib.conn.execute("SELECT path FROM files")}
    expected = set(photos.glob("*.jpg")) | set((root / "papers").glob("*.pdf"))
    if len(expected) != 178 or indexed != expected or not labels.is_dir():
        raise ValueError("Expected a dedicated index with 50 PDFs and all 128 images, plus COCO labels on disk")
    paper_rows = []
    for text, target in QUERIES.items():
        hits = lib.search("paper", text, 50)
        ids = [Path(h["path"]).stem for h in hits]
        paper_rows.append(dict(query=text, target=target, rank=ids.index(target)+1, top5=ids[:5]))
    # Batch all category prompts, using the same cosine ranking as search_image.
    paths, blobs = zip(*lib.conn.execute("""SELECT path,vector FROM files JOIN chunks USING(path)
                                          WHERE kind='image' ORDER BY path"""))
    matrix = np.stack([np.frombuffer(b, "<f4") for b in blobs])
    scores = encoder("image").texts(COCO) @ matrix.T
    candidates = {Path(p).stem for p in paths}
    annotated = {p.stem for p in labels.glob("*.txt")}
    image_rows = []
    for i, text in enumerate(COCO):
        relevant = {p.stem for p in labels.glob("*.txt") if any(
            line.split()[0] == str(i) for line in p.read_text().splitlines() if line.strip())}
        relevant &= candidates
        if not relevant:
            continue
        ranked = [Path(paths[j]).stem for j in np.argsort(-scores[i], kind="stable")]
        image_rows.append(dict(query=text, category=i, positives=len(relevant),
                               rank=min(ranked.index(k)+1 for k in relevant), top5=ranked[:5]))
    images = report(image_rows)
    images.update(unmatched_images=sorted(candidates-annotated), unmatched_labels=sorted(annotated-candidates))
    return dict(papers=report(paper_rows), images=images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--db", type=Path, default=Path(os.getenv("MM_DB", ".library/index.sqlite3")))
    parser.add_argument("--out", type=Path, default=Path("experiment2/results/benchmark.json"))
    args = parser.parse_args()
    library = Library(args.db)
    try:
        result = evaluate(library, args.data)
    finally:
        library.close()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for name, stats in result.items():
        print(name, {k: v for k, v in stats.items() if k != "details"})

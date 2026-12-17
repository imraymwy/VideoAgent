# P2 检索协议（运行前冻结）

BBB 使用 tests/gt/retrieval_target_human.json 的八条用户人工区间，逐字使用 query。排除尚未签署的剧情真值。另生成六个各 10 秒的合成区间，依次为黑底红圆、蓝方、右移红圆、绿方、左移黄圆、蓝方。合成正例固定为 “a blue square” [10,20) 和 [50,60)、“a red circle moving to the right” [20,30)、“a green square on black” [30,40)、“a yellow circle moving left” [40,50)。不存在目标 “a white horse crossing a river” 仅在合成片测试。
 
所有分支使用同一 10 秒不重叠窗口、同一题、K=1/3/5。视觉每 2 秒预算采样，最多 300 帧。每段视觉分取其中最高帧余弦，文本取 caption 余弦。两路分别排序，全列表 RRF(k=60)，同分以段顺序打破。正例命中要求预测段与任一标注 IoU ≥0.5。Recall@K 定义为有至少一次命中的查询比例；MRR 用完整序列首命中，另报 Top1 对任一真值最大 IoU。分视频报告。负例独列 Top1、得分、返回数，不将原始相似度解释为存在概率。一次全片冷建、一次热建及一次逐题三模式在线检索；报告实际资源、计时范围和失败。先验不要求 Hybrid 胜出。

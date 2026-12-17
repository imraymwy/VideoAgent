# Phase 3 Qwen3-VL 正式对照

分母按标注事件计数。边界误差仅统计匹配项。墙钟为每题观察阶段中位数（秒）。图像 tokens 为供应商实际记录。

|视频|候选分支|方法|候选命中|验证命中|平均 tIoU|定位误差秒|证据精度|负例误报|帧|调用|图像 tokens|墙钟秒|重复率|
|---|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
|synthetic|visual|E0|5/5|3/5|0.012|4.900|3/3|0/1|10|10|820|6.24|0.000|
|synthetic|visual|E1|5/5|5/5|1.000|0.000|20/20|0/1|40|10|3280|10.88|0.000|
|synthetic|visual|E2|5/5|5/5|1.000|0.000|16/16|0/1|30|15|2460|11.29|0.000|
|synthetic|text|E0|5/5|3/5|0.012|4.900|3/3|0/1|10|10|820|5.12|0.000|
|synthetic|text|E1|5/5|5/5|1.000|0.000|20/20|0/1|40|10|3280|10.34|0.000|
|synthetic|text|E2|5/5|4/5|0.800|0.000|14/14|0/1|28|14|2296|9.82|0.000|
|bbb|visual|E0|3/8|2/8|0.001|2.992|2/5|—|16|16|8192|11.88|0.000|
|bbb|visual|E1|3/8|0/8|0.000|—|0/10|—|64|16|32768|29.86|0.000|
|bbb|visual|E2|3/8|0/8|0.000|—|0/12|—|38|19|19456|19.90|0.000|
|bbb|text|E0|4/8|0/8|0.000|—|0/2|—|16|16|8192|13.22|0.000|
|bbb|text|E1|4/8|0/8|0.000|—|0/4|—|64|16|32768|28.64|0.000|
|bbb|text|E2|4/8|0/8|0.000|—|0/8|—|36|18|18432|17.94|0.000|
|extra|visual|E0|3/3|0/3|0.000|—|0/0|0/1|4|4|328|5.20|0.000|
|extra|visual|E1|3/3|1/3|0.083|0.500|2/2|0/1|16|4|1312|10.24|0.000|
|extra|visual|E2|3/3|1/3|0.083|0.500|4/4|0/1|12|6|984|9.69|0.000|
|extra|text|E0|3/3|0/3|0.000|—|0/0|0/1|4|4|328|4.79|0.000|
|extra|text|E1|3/3|1/3|0.083|0.500|2/2|0/1|16|4|1312|10.70|0.000|
|extra|text|E2|3/3|1/3|0.083|0.500|4/4|0/1|12|6|984|10.38|0.000|

## 证据完整性与用量

- synthetic 共 69 次观察。区间标签 {'relevant': 31, 'rejected': 0, 'uncertain': 38}。其中 28 次没有可用的逐帧观察记录。
- bbb 共 101 次观察。区间标签 {'relevant': 21, 'rejected': 0, 'uncertain': 80}。其中 38 次没有可用的逐帧观察记录。
- extra 共 28 次观察。区间标签 {'relevant': 12, 'rejected': 0, 'uncertain': 16}。其中 4 次没有可用的逐帧观察记录。

- E0：60 次视觉调用，60 张输入帧，18680 图像 tokens，22171 文本输入 tokens，6186 输出 tokens。
- E1：60 次视觉调用，240 张输入帧，74720 图像 tokens，25960 文本输入 tokens，16731 输出 tokens。
- E2：78 次视觉调用，156 张输入帧，44612 图像 tokens，30342 文本输入 tokens，12508 输出 tokens。

观察模型 qwen3-vl-plus。Controller 调用为 0。金额未取得账单。

## 负例结果

- synthetic / visual / E0：insufficient。
- synthetic / visual / E1：insufficient。
- synthetic / visual / E2：insufficient。
- synthetic / text / E0：insufficient。
- synthetic / text / E1：insufficient。
- synthetic / text / E2：insufficient。
- extra / visual / E0：insufficient。
- extra / visual / E1：insufficient。
- extra / visual / E2：insufficient。
- extra / text / E0：insufficient。
- extra / text / E1：insufficient。
- extra / text / E2：insufficient。

## 建库与在线检索

- synthetic / visual：建库 0.09 秒，缓存命中 False，确认描述调用 0 次，在线检索合计 18.83 秒。
- synthetic / text：建库 0.01 秒，缓存命中 True，确认描述调用 0 次，在线检索合计 2.24 秒。
- bbb / visual：建库 2.30 秒，缓存命中 True，确认描述调用 0 次，在线检索合计 8.67 秒。
- bbb / text：建库 1.94 秒，缓存命中 False，确认描述调用 0 次，在线检索合计 10.48 秒。
- extra / visual：建库 0.01 秒，缓存命中 True，确认描述调用 0 次，在线检索合计 0.09 秒。
- extra / text：建库 21.59 秒，缓存命中 False，确认描述调用 4 次，在线检索合计 0.94 秒。

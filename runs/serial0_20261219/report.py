from pathlib import Path
import json
root=Path(__file__).resolve().parent
def read(file):return json.loads((root/file).read_text())
pair=read('paired.json')
names=['balanced_accuracy','precision','recall','f1','auroc','rmse']
lines=['# 2026-12-19 补充实验','',
'主机名为 user，无法从系统确认 gpu4 别名。两张 RTX 5090 的 UUID 与驱动版本见 device.csv 和 device1.csv。运行环境与每轮 GPU 初始状态见各目录的元数据。','','## 物理卡 0 · Table 1','',
'固定 270 个测试 ID，320 K，batch 1，chunk 128，recycles 3，分类阈值 0.5，去对角上三角，按蛋白等权。两轮均经过 evaluate_mdcath_table1.py 的权重检查，dynamic 和 frequency 头无缺失键和形状不匹配。','',
'|组别|平衡准确率|精确率|召回率|F1|AUROC|RMSE|','|---|---|---|---|---|---|---|']
def row(label,vals):lines.append('|'+label+'|'+'|'.join(vals)+'|')
for key,label in [('v2','V2'),('epoch97','第 97 轮'),('delta','自训减 V2')]:
    row(label,[f'{pair[m][key]:.5f}' for m in names])
lines+=['',f"RMSE 配对差中位数为 {pair['rmse']['median_delta']:+.5f}，其中 {pair['rmse']['increased']}/270 个样本上升。逐样本结果见 [paired.csv](paired.csv)。同卡复测能验证差异是否存在，不能单独定位训练或校准原因。",'','|组别|加载秒数|同步推理总秒数|脚本内计时秒数|峰值分配 MiB|','|---|---|---|---|---|']
for key in ['v2','epoch97']:
    meta=read(key+'/run_metadata.json')
    assert meta['physical_gpu']['index']==0 and not meta['resumed']
    assert (meta['chunk_size'],meta['num_recycles'],meta['batch_size'],meta['temperature_kelvin'])==(128,3,1,320)
    row(key,[f'{meta[k]:.2f}' for k in ['model_load_seconds','inference_seconds_sum','total_wall_seconds_this_process','peak_gpu_memory_allocated_mib']])
lines+=['','加载时间受文件缓存影响，比较推理速度时单独列出。','','## 物理卡 1 · 补充表 6–7','',
'发布包 val.csv 与本地 270 个 ID 及顺序一致，与测试集无交集。V2 单次前向提取五档预测。下表为均值 ± 标准误。','',
'|K|平衡准确率|精确率|召回率|F1|AUROC|RMSE|','|---|---|---|---|---|---|---|']
for t,r in read('validation/summary.json')['results'].items():
    row(t,[f"{r[m]['mean']:.4f} ± {r[m]['sem']:.4f}" for m in names])
lines+=['','[与论文逐项比较](validation/paper_comparison.csv)。450 K 平衡准确率高于论文的 0.557。模型输出与标签对称，标签对角线全为负。按每个样本的真负数分别假设对角线全错和全对，整矩阵均值范围为 0.7024–0.7516，无法仅用对角线解释差异。原因仍待核查。','','## 物理卡 1 · Table 4 试跑','',
'从 [BioEmu 官方基准](https://github.com/microsoft/bioemu-benchmarks/tree/63edbfa2ee5f489d66a4bece96f242a1d28e567d) 选取每组两个可对齐的目标。使用公开参考结构和 tests/test_data/samples_example 的五帧轨迹。未重新生成 BioEmu 构象，示例分数只用于验证流程。选择范围和帧数见 [清单](pilot/manifest.json)。','',
'依据[补充说明 2 第 3.1 节](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-76361-2/MediaObjects/41467_2026_76361_MOESM1_ESM.pdf)，前三组用两态 Cα 距离跨越 7.5 和 8.5 Å 定义动态接触。P67701 只评分共同的第 2–138 位。口袋另统计至少一个残基位于指定区间的残基对。局部解折叠只评估涉及标注区的原生接触（<8 Å）的召回率。统一采用去对角上三角，包含相邻残基，V2 用 320 K 输出。','',
'|组别与范围|平衡准确率|精确率|召回率|F1|','|---|---|---|---|---|']
pilot=read('pilot/summary.json')
for k,r in pilot['groups'].items():
    if k.endswith('V2'):
        row(k.split('/ESM')[0],[f"{r[m]['mean']:.4f} ± {r[m]['sd']:.4f}" if m in r else '—' for m in names[:4]])
lines+=['','上表为 V2 两个目标的均值 ± 样本标准差。单目标同步推理 0.76–2.30 秒。[逐目标评分和计时](pilot/scores.csv)中口袋的两个范围复用同一次推理。样本量小，不外推整表。','',
'运行记录保留了最初的 queue.sh，验证集随后由 gpu1.sh 接管。复跑时在 esmdynamic 目录使用 gpu0.sh 和 gpu1.sh，先将输出路径换为新的目录并复制脚本。prepare.py 接收上述固定版本的基准仓库根目录。pair.py 和 check_val.py 分别生成配对和验证核查结果，diagonal.py 核查对角线影响。']
(root/'结果.md').write_text('\n'.join(lines)+'\n')

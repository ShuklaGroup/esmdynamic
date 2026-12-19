from stats import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
assert len(data)==7
monitor=list(csv.reader((root/'monitor.csv').open()))
names=['128 A','64 A','64 B','128 B','V2','Low memory','ESMFold']
colors=['#154b7e','#cb5218','#ed965d','#508ec2','#154b7e','#cb5218','#037767']
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
lines=['# RTX 5090 推理性能对照 · 2026-12-19','',
'每轮新进程，首样本预热一次，再按原顺序完整计时 270 个 mdCATH 测试样本。batch 1、recycles 3、固定种子 0。0 号卡按 128 → 64 → 64 → 128 重复，1 号卡固定分块 128。两卡独立比较。','',
'所有轮次启动时均检查显存占用 ≤512 MiB、利用率 0%。每约 10 秒采样一次计算进程数。下表末列为评估循环内出现多个计算进程的采样点数 / 总采样点数，不能证明采样间隔内独占。时延受共享负载影响，不能将差值全部归因于配置。','',
'|卡|配置|中位秒|P95 秒|峰值 MiB|推理合计秒|循环秒|循环样本/秒|多进程采样|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for i,label in enumerate(labels):
    m=meta[label]
    gpu=m['initial']['index']
    obs=[int(r[-1]) for r in monitor if int(r[1])==gpu and m['end']-m['loop_s']<=float(r[0])<=m['end']]
    s=next(r for r in stats if r['label']==label and r['group']=='all')
    lines.append(f"|{gpu}|{names[i]}|{s['median']:.3f}|{s['p95']:.3f}|{s['peak']:.1f}|{s['inference_s']:.1f}|{s['loop_s']:.1f}|{s['loop_throughput']:.3f}|{sum(n>1 for n in obs)}/{len(obs)}|")
    rows=data[label]
    for j,field in enumerate(['seconds','peak']):
        ax=axes[j,gpu]
        x=np.array([r['length'] for r in rows])
        y=np.array([r[field] for r in rows])
        if j:y/=1024
        bins=(x-1)//64
        points=[(np.median(x[bins==b]),np.median(y[bins==b]) if not j else max(y[bins==b])) for b in sorted(set(bins))]
        ax.plot(*zip(*points),marker='o',ms=4,label=names[i],color=colors[i],ls='--' if i in [2,3] else '-')
for g in range(2):
    axes[0,g].set_title(['GPU 0  /  Chunk size','GPU 1  /  Inference mode'][g],loc='left',weight='bold')
    axes[0,g].legend(frameon=False,ncol=2,fontsize=9)
    axes[1,g].set_xlabel('Sequence length (residues)')
    for j in range(2):
        axes[j,g].set_ylabel(['Median latency (s)','Peak allocated (GiB)'][j])
        axes[j,g].grid(axis='y',alpha=.2)
        axes[j,g].spines[['right','top']].set_visible(False)
fig.savefig(root/'length.png',dpi=180)
fig.savefig(root/'length.pdf')
lines+=['','同步计时包含序列编码、前向和选定结果回传。V2 常规模式调用 Table 1 的双头推理函数，取回 320 K 两个矩阵。low_memory 使用原生接口，包含主干和预测头在 CPU/GPU 间搬移、额外输出回传和模型恢复。ESMFold 仅加载主干，回传最后一轮坐标。三者输出范围不同。循环耗时还包括读入、记录以及双头任务的评分，比较模型耗时请用同步计时。峰值按 PyTorch 进程内最大分配量统计。','','![按长度分组的推理时延与显存](length.png)','','图中每 64 个残基分一档，横坐标为档内实际长度中位数。长序列较少。','','## 长度分组与首样本敏感性','','每格为中位秒 / P95 秒 / 峰值 MiB。','','|配置|≤128（145）|129–256（103）|>256（22）|去掉首样本（269）|','|---|---|---|---|---|']
for label,name in zip(labels,names):
    lines.append('|'+name+'|'+'|'.join(f"{s['median']:.3f} / {s['p95']:.3f} / {s['peak']:.1f}" for s in stats if s['label']==label and s['group']!='all')+'|')
lines+=['','[完整时间表](timing.csv) · [按 ID 配对](paired.csv) · [六项指标对照](quality.csv) · [监控记录](monitor.csv)','',
'监控字段按顺序为 Unix 时间、卡号、利用率百分比、已用 MiB、温度、SM MHz、功率 W、计算进程数。每轮目录下的 samples.csv 和 meta.json 保存原始数据。']
(root/'性能对照.md').write_text('\n'.join(lines)+'\n')

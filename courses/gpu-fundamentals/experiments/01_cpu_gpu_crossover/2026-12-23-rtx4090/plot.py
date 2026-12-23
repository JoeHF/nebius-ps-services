from pathlib import Path
import json, csv, statistics as st
from collections import defaultdict
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
font=font_manager.FontProperties(fname='/System/Library/Fonts/Hiragino Sans GB.ttc')
runs=defaultdict(list)
for path in sorted(Path('raw').glob('*.json')):
    if path.name == "boundary-probes.json": continue
    d=json.loads(path.read_text())
    if not isinstance(d,dict) or 'sizes' not in d.get('measurements',{}): continue
    assert d['correctness']['allclose']
    for row in d['measurements']['sizes']:
        runs[row['elements']].append([1000*v for v in (row['cpu_median_ms'],row['gpu_resident']['median_ms'],row['gpu_with_transfers_median_ms'])])
boundary=Path("raw/boundary-probes.json")
if boundary.exists():
    for sample in json.loads(boundary.read_text()):
        for row in sample:
            runs[row["elements"]].append([1000*v for v in (row["cpu_median_ms"],row["gpu_resident"]["median_ms"],row["gpu_with_transfers_median_ms"])])
xs=sorted(runs)
ys=[[st.median(v[i] for v in runs[x]) for x in xs] for i in range(3)]
with open('timing.csv','w', newline='') as f:
    w=csv.writer(f, lineterminator='\n');w.writerow(['elements','rounds','cpu_us','resident_us','transfer_us','resident_wins','transfer_wins'])
    for j,x in enumerate(xs):
        row=[x,len(runs[x]),*[round(y[j],4) for y in ys],sum(b<a for a,b,c in runs[x]),sum(c<a for a,b,c in runs[x])]
        w.writerow(row);print(*row)
fig,ax=plt.subplots(figsize=(12,6.6))
fig.subplots_adjust(left=.09,right=.97,top=.79,bottom=.16)
ink='#1a3047'
fig.text(.08,.91,'RTX 4090 与 CPU 的向量运算耗时',fontproperties=font,fontsize=21,color=ink)
fig.text(.08,.85,'FP32     /     x × y + x     /     各轮中位数的中位数     /     双对数坐标，越低越快',fontproperties=font,fontsize=12,color='#526579')
ax.set_xscale('log');ax.set_yscale('log')
for i,(y,label,color) in enumerate(zip(ys,['CPU','GPU · 常驻显存','GPU · 含往返传输'],['#1260AC','#00856C','#CA5521'])):
    ax.plot(xs,y,label=label,color=color,marker=['o','s','^'][i],lw=2,ms=5,mec='white',mew=.6)
for i in (1,2):
    for j in range(1,len(xs)):
        if (ys[0][j-1]>ys[i][j-1])!=(ys[0][j]>ys[i][j]):
            ax.axvspan(xs[j-1],xs[j],color=('#00856C' if i==1 else '#CA5521'),alpha=.14)
ax.annotate('32,768 → 32,769',xy=(32769,27),xytext=(5700,530),arrowprops=dict(arrowstyle='->',color=ink),color=ink)
ax.legend(prop=font,loc='upper left',frameon=False)
ax.grid(which='major',color='#dce6ed');ax.set_axisbelow(True)
ax.set_xticks([1024,4096,16384,65536,262144,1e6,4e6,16e6,32e6],['1,024','4,096','16,384','65,536','262,144','1M','4M','16M','32M'])
ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
ax.set_ylabel('耗时 (μs)',fontproperties=font);ax.set_xlabel('向量元素数',fontproperties=font)
ax.spines[:].set_visible(False);ax.tick_params(colors=ink)
fig.text(.09,.035,'箭头标出首次反超。绿色和橙色区间分别表示常驻显存和含传输相对 CPU 的快慢反转。',fontproperties=font,color='#526579')
fig.savefig('crossover.png',dpi=175)

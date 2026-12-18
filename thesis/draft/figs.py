import json,os,glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image, ImageDraw, ImageFont
S='/tmp/claude-1000/-home-nakao-research-diffusion-model/e6e10632-323a-4c43-b044-a9ec81d9e8a3/scratchpad/fig/'
jp=[f for f in fm.findSystemFonts() if 'NotoSansCJK' in f and 'Regular' in f][0]
fm.fontManager.addfont(jp); plt.rcParams['font.family']=fm.FontProperties(fname=jp).get_name()
h=json.load(open(S+'wm_hist.json'))
fig,ax=plt.subplots(figsize=(6,3.6))
for n,c,m in (('Top','tab:red','o'),('Bottom','tab:blue','s'),('Strided','tab:green','^')):
    x,y=zip(*h[n]['bce1_ema']); ax.plot(x,[v*1e5 for v in y],marker=m,color=c,label=n,ms=4)
ax.set_xlabel('2次学習のエポック'); ax.set_ylabel(r'1次透かしの損失 $E_R$ ($\times 10^{-5}$)'); ax.grid(alpha=.3); ax.legend(); ax.set_xlim(0,15)
fig.tight_layout(); fig.savefig(S+'fig_wm1_bce.png',dpi=200)
# FID vs epoch
fig,ax=plt.subplots(figsize=(5,3.2))
ax.plot([30,30,60],[58.5,60.7,43.9],'ko'); ax.plot([30,60],[59.6,43.9],'k--',alpha=.5)
for x,y in ((30,58.5),(30,60.7),(60,43.9)): ax.annotate(f'{y}',(x,y),textcoords='offset points',xytext=(8,-3))
ax.set_xlabel('1次学習のエポック数'); ax.set_ylabel('FID'); ax.set_xticks([30,60]); ax.set_xlim(20,70); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(S+'fig_fid_epoch.png',dpi=200)
font=ImageFont.truetype(jp,30)
def grid(rows,classes,out,n=4,size=160):
    lw=230; W=lw+size*n*2; H=50+size*len(rows)
    g=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(g)
    for k,c in enumerate(classes): d.text((lw+size*n*k+size*n//2-60,8),c,fill='black',font=font)
    for i,(label,r) in enumerate(rows):
        d.text((10,50+size*i+size//2-18),label,fill='black',font=font)
        for k,c in enumerate(classes):
            dd=glob.glob(f'content/runs/{r}/raw_generate_final_check/class_{k}_*')[0]
            for j in range(n):
                im=Image.open(f'{dd}/image_{j}.png').convert('RGB').resize((size,size),Image.LANCZOS)
                g.paste(im,(lw+size*(n*k+j),50+size*i))
    g.save(S+out)
grid([('透かしなし','lambda0_b'),('Top','top_lam0.01_b'),('Bottom','2026-12-06_bottom_lam0.01'),('Strided','2026-12-06_strided_lam0.01')],['bedroom','cat'],'fig_gen1.png')
grid([('透かしなし','2nd_nowm'),('Top','2nd_top_lam0.01_b'),('Bottom','2nd_bottom_lam0.01'),('Strided','2nd_strided_lam0.01')],['church_outdoor','dog'],'fig_gen2.png')
grid([('30エポック','lambda0_b'),('60エポック','lambda0_60ep')],['bedroom','cat'],'fig_gen_epoch.png')
print(os.listdir(S))

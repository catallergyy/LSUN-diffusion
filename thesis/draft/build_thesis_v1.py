import re,os,pypandoc,docx
from docx.shared import Mm,Pt
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
S='/tmp/claude-1000/-home-nakao-research-diffusion-model/e6e10632-323a-4c43-b044-a9ec81d9e8a3/scratchpad/'
R={
'ho':'J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS, 2020.',
'dhariwal':'P. Dhariwal, A. Nichol, "Diffusion Models Beat GANs on Image Synthesis", NeurIPS, 2021.',
'rombach':'R. Rombach, et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR, 2022.',
'dreambooth':'N. Ruiz, Y. Li, V. Jampani, Y. Pritch, M. Rubinstein, K. Aberman, "DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation", CVPR, pp.22500-22510, 2023.',
'lora':'E. J. Hu, et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR, 2022.',
'uchida':'Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh, "Embedding Watermarks into Deep Neural Networks", ACM ICMR, pp.269-277, 2017.',
'furukawa':'R. Furukawa, et al., "Weight grouping method for generation management of watermarks for white-box DNN models", Proc. SPIE 13164, International Workshop on Advanced Imaging Technology (IWAIT) 2024, 131640Z, May 2024.',
'boenisch':'F. Boenisch, "A Systematic Review on Model Watermarking for Neural Networks", Frontiers in Big Data, vol.4, 729663, 2021.',
'lisurvey':'Y. Li, H. Wang, M. Barni, "A Survey of Deep Neural Network Watermarking Techniques", Neurocomputing, vol.461, pp.171-193, 2021.',
'adi':'Y. Adi, et al., "Turning Your Weakness Into a Strength: Watermarking Deep Neural Networks by Backdooring", USENIX Security, 2018.',
'deepsigns':'B. D. Rouhani, H. Chen, F. Koushanfar, "DeepSigns: An End-to-End Watermarking Framework for Ownership Protection of Deep Neural Networks", ASPLOS, 2019.',
'liuwdm':'Y. Liu, et al., "Watermarking Diffusion Model", arXiv:2305.12502, 2023.',
'sleepermark':'Z. Wang, et al., "SleeperMark: Towards Robust Watermark against Fine-Tuning Text-to-image Diffusion Models", CVPR, 2025.',
'stablesig':'P. Fernandez, et al., "The Stable Signature: Rooting Watermarks in Latent Diffusion Models", ICCV, 2023.',
'treering':'Y. Wen, et al., "Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust", NeurIPS, 2023.',
'gaussian':'Z. Yang, K. Zeng, K. Chen, H. Fang, W. Zhang, N. Yu, "Gaussian Shading: Provable Performance-Lossless Image Watermarking for Diffusion Models", CVPR, pp.12162-12171, 2024.',
'wouaf':'C. Kim, K. Min, M. Patel, S. Cheng, Y. Yang, "WOUAF: Weight Modulation for User Attribution and Fingerprinting in Text-to-Image Diffusion Models", CVPR, pp.8974-8983, 2024.',
'aqualora':'W. Feng, et al., "AquaLoRA: Toward White-box Protection for Customized Stable Diffusion Models via Watermark LoRA", ICML, PMLR vol.235, pp.13423-13444, 2024.',
'wangattack':'T. Wang, F. Kerschbaum, "Attacks on Digital Watermarks for Deep Neural Networks", IEEE ICASSP, pp.2622-2626, 2019.',
'mccloskey':'M. McCloskey, N. J. Cohen, "Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem", Psychology of Learning and Motivation, vol.24, 1989.',
'lipiracy':'H. Li, et al., "Piracy Resistant Watermarks for Deep Neural Networks", arXiv:1910.01226, 2019.',
'ewc':'J. Kirkpatrick, et al., "Overcoming Catastrophic Forgetting in Neural Networks", PNAS, vol.114, no.13, 2017.',
'snip':'N. Lee, T. Ajanthan, P. H. S. Torr, "SNIP: Single-shot Network Pruning based on Connection Sensitivity", ICLR, 2019.',
'lin':'S. Lin, B. Liu, J. Li, X. Yang, "Common Diffusion Noise Schedules and Sample Steps are Flawed", WACV, 2024.',
'dpm':'C. Lu, et al., "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models", arXiv:2211.01095, 2022.',
'unet':'O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI, 2015.',
'diffusers':'Hugging Face, "Diffusers: UNet2DModel", https://huggingface.co/docs/diffusers/api/models/unet2d',
'cfg':'J. Ho, T. Salimans, "Classifier-Free Diffusion Guidance", arXiv:2207.12598, 2022.',
'lsun':'F. Yu, et al., "LSUN: Construction of a Large-scale Image Dataset using Deep Learning with Humans in the Loop", arXiv:1506.03365, 2015.',
'clip':'A. Radford, et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML, 2021.',
'fid':'M. Heusel, et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium", NeurIPS, 2017.',
}
md=open(S+'thesis.md').read()
order=[]
for k in re.findall(r'\{\{(\w+)\}\}',md):
    if k!='REFERENCES' and k not in order: order.append(k)
assert set(order)<=set(R), set(order)-set(R)
print('未使用:',set(R)-set(order))
md=re.sub(r'\{\{(\w+)\}\}',lambda m: m.group(0) if m.group(1)=='REFERENCES' else f'【{order.index(m.group(1))+1}】',md)
md=md.replace('{{REFERENCES}}','\n\n'.join(f'::: {{custom-style="Reference"}}\n【{i+1}】 {R[k]}\n:::' for i,k in enumerate(order)))
open(S+'thesis_num.md','w').write(md)
out=S+'修士論文_草稿v1.docx'
os.chdir(S)
pypandoc.convert_file('thesis_num.md','docx',outputfile=out,extra_args=['--toc','--toc-depth=2','-M','toc-title=目次','--resource-path='+S])
d=docx.Document(out)
for s in d.sections:
    s.page_width,s.page_height=Mm(210),Mm(297); s.top_margin,s.bottom_margin,s.left_margin,s.right_margin=Mm(35),Mm(30),Mm(30),Mm(30)
def font(st,ja,en,size=None,bold=None):
    st.font.name=en
    if size: st.font.size=Pt(size)
    if bold is not None: st.font.bold=bold
    rpr=st.element.get_or_add_rPr(); rf=rpr.find(qn('w:rFonts'))
    if rf is None: rf=rpr.makeelement(qn('w:rFonts'),{}); rpr.append(rf)
    for a in ('w:ascii','w:hAnsi'): rf.set(qn(a),en)
    rf.set(qn('w:eastAsia'),ja)
    for a in ('w:asciiTheme','w:hAnsiTheme','w:eastAsiaTheme'):
        if rf.get(qn(a)): del rf.attrib[qn(a)]
    st.font.color.rgb=docx.shared.RGBColor(0,0,0)
names=[s.name for s in d.styles]
for n in ('Normal','Body Text','First Paragraph','Compact','Table','Image Caption','Table Caption','Captioned Figure'):
    if n in names: font(d.styles[n],'MS 明朝','Times New Roman',10.5)
for n,sz in (('Title',18),('Heading 1',14),('Heading 2',12),('TOC Heading',14)):
    if n in names: font(d.styles[n],'MS ゴシック','Arial',sz,True)
d.styles['Heading 1'].paragraph_format.page_break_before=True
for n in ('Body Text','First Paragraph'):
    pf=d.styles[n].paragraph_format; pf.first_line_indent=Pt(10.5); pf.space_before=Pt(0); pf.space_after=Pt(3); pf.line_spacing=1.25
for n in ('Image Caption','Table Caption'):
    if n in names: d.styles[n].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER; d.styles[n].font.italic=False
# 表に罫線
for t in d.tables:
    t.style=d.styles['Table Grid'] if 'Table Grid' in names else t.style
    tblPr=t._tbl.tblPr; b=tblPr.find(qn('w:tblBorders'))
    if b is None:
        b=tblPr.makeelement(qn('w:tblBorders'),{}); tblPr.append(b)
        for e in ('top','left','bottom','right','insideH','insideV'):
            x=b.makeelement(qn('w:'+e),{qn('w:val'):'single',qn('w:sz'):'4',qn('w:color'):'000000'}); b.append(x)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.first_line_indent=Pt(0)
# 【図…】【要…】を目立たせる
for p in d.paragraphs:
    if p.text.startswith('【'):
        p.paragraph_format.first_line_indent=Pt(0)
        for r in p.runs: r.font.color.rgb=docx.shared.RGBColor(0xC0,0,0)
rs=d.styles['Reference']; font(rs,'MS 明朝','Times New Roman',9.5)
rs.paragraph_format.left_indent=Pt(24); rs.paragraph_format.first_line_indent=Pt(-24); rs.paragraph_format.space_after=Pt(2)
st=d.settings.element; u=st.makeelement(qn('w:updateFields'),{qn('w:val'):'true'}); st.append(u)
d.save(out); print('saved',out)

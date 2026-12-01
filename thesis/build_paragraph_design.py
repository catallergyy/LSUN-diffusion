# -*- coding: utf-8 -*-
"""修論の段落設計メモ。サンプル（thesis/段落設計.docx）をひな形にして、スタイルをそのまま使う。"""
import copy, re, sys
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SAMPLE, OUT = sys.argv[1], sys.argv[2]
doc = Document(SAMPLE)

# コメント・画像の関係を外す（本文は全部作り直すので）
for rid, rel in list(doc.part.rels.items()):
    if "comments" in rel.reltype or rel.reltype.endswith("/image"):
        del doc.part.rels[rid]

body = doc.element.body
paras = doc.paragraphs
title, date, name = paras[0], paras[1], paras[2]
num_pr = None
for p in paras:
    if p.style.name == "List Paragraph":
        num_pr = copy.deepcopy(p._p.pPr.find(qn("w:numPr")))
        break
keep = {title._p, date._p, name._p}
for el in list(body):
    if el.tag == qn("w:sectPr") or el in keep:
        continue
    body.remove(el)


def set_text(p, text):
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    p.runs[0].text = text


set_text(title, "修論作成における段落設計用メモ")
set_text(date, "2026年12月1日")
set_text(name, "中尾　匡芳")

TODO = re.compile(r"(【要確認[^】]*】)")


def add(text, style="Normal", indent=True):
    p = doc.add_paragraph(style=style)
    if style == "Normal" and indent:
        p.paragraph_format.first_line_indent = Pt(10.5)
    for part in TODO.split(text):
        if not part:
            continue
        r = p.add_run(part)
        if TODO.fullmatch(part):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def H1(t): add(t, "Heading 1")
def H2(t): add(t, "Heading 2")


def paras_(*items):
    for i, t in enumerate(items):
        add(f"{'①②③④⑤⑥⑦⑧⑨'[i]} {t}")


add("（凡例）①②…は節の中の段落の順番．1段落＝1行で，その段落に書く内容だけを書く．【n】は参考文献の番号．"
    "黄色の【要確認】は，書く前に実験記録やコードで確かめる点．", indent=False)

H1("1. 緒論（2ページ）")
H2("1.1 研究背景")
paras_(
    "拡散モデルが画像・音声などの生成で急速に発展し，多様なモデルが提案されている【1】【2】【3】．",
    "学習済みモデルを再学習して派生モデルを作る開発が普及し，派生の連鎖が木構造になる．この連鎖を「世代」と定義する．",
    "DNNには出自を証明する仕組みがなく，出所の不確かなモデルの利用が著作権・セキュリティ上の問題になっている．",
    "対策として，重みに透かしを埋め込みモデル自身に出自を証明させる内田方式がある【4】．",
)
H2("1.2 研究課題")
paras_(
    "拡散モデルは画風適応などで頻繁に再学習され，最新世代の来歴の証明には中間世代の透かしも必要になる（図1.1 世代と透かしの共存）．",
    "既存研究は単一の透かしの頑健性が中心で，複数の透かしの共存・世代管理は扱われていない．課題は「透かし同士の干渉」と「生成品質の劣化」の2点．",
)
H2("1.3 研究目的と本論文の構成")
paras_(
    "目的は再学習を経ても前の世代の透かしが残る埋め込み方法の確立であり，勾配に着目した重み選択GGWEを提案する．",
    "本研究の貢献（拡散モデルへの適用，GGWEと3つの選択方法，2世代の共存の実証，仮説と逆の知見）をまとめる．",
    "本論文の2章では～，3章では～を記す（構成）．",
)

H1("2. 従来の研究（4ページ）")
H2("2.1 DNNモデルに対する電子透かし")
paras_(
    "モデルの透かしはブラックボックス型とホワイトボックス型に分かれる．ブラックボックス型の例と長所・短所【5】．",
    "ホワイトボックス型の例として内田方式【4】とDeepSigns【6】．重みが公開され再学習される前提ではホワイトボックス型が適する．",
)
H2("2.2 拡散モデルに対する電子透かし")
paras_(
    "Liuらは鍵となる文字列と透かし画像を組にして学習させ，鍵の入力で透かしを出力させた【7】．複数透かしは未検証．",
    "SleeperMarkは再学習後も出力画像から透かしを復元できるが，単一の権利者を想定している【8】．",
    "生成画像に透かしを入れる手法（Stable Signature【9】，Tree-Ring【10】）は画像の出所が目的で，モデルの世代管理とは対象が違う．",
)
H2("2.3 再学習耐性と多重透かし")
paras_(
    "Liらは性能に影響しない重みを探して埋め込み，再学習による破滅的忘却【12】を防いだが，単一の透かしのみが対象【11】．",
    "勾配などから重みの重要度を推定する研究（EWC【13】，SNIP【14】）があり，本研究で勾配に着目する着想の背景になる．",
    "古川らはDNN分類モデルで多重透かしと世代管理を検討したが【15】，拡散モデルでは検証されていない．",
)
H2("2.4 従来方式の問題点")
paras_(
    "関連研究を表2.1（対象モデル・方式・再学習耐性・多重透かし）で整理する．",
    "問題点1：拡散モデルで複数世代の透かしの共存を扱った研究がない．問題点2：埋め込む重みの選び方が再学習耐性にどう効くか分かっていない．",
    "本研究は2つの問題点をGGWEによる重み選択と2世代の学習実験で扱い，6章で解決できたかを確認する．",
)

H1("3. 基礎技術（6ページ）")
H2("3.1 拡散モデル（DDPM）")
paras_(
    "拡散過程の説明と式（xₜ＝√ᾱₜx₀＋√(1−ᾱₜ)ε），線形スケジュール，T＝1000【1】．",
    "学習はノイズの予測であり，その損失を「本来の損失E₀」と定義する（式）．",
    "生成はノイズから1ステップずつ除去する．確率的なので同じクラスでも毎回違う画像になる．",
)
H2("3.2 U-Net")
paras_(
    "エンコーダ・デコーダ・スキップ接続の構造と各ブロックの中身（図3.1 U-Netの構成）【16】．",
    "U-Netの選定理由：入出力が同じ大きさ，代表的な拡散モデルが採用，diffusersで構成を明示して再現できる【17】．",
)
H2("3.3 クラス条件付き生成とCFG")
paras_(
    "クラスラベルを条件として与える生成と，CFGのためのnull label（学習時に10%で置き換え）．",
    "CFGの式とガイダンススケールの意味（多様性とクラスらしさのトレードオフ）【18】．",
)
H2("3.4 内田方式の電子透かし")
paras_(
    "埋め込み：重みW（1×m），秘密鍵X（m×b），σ(WX)と透かしパターンのBCEで透かし損失E_Rを作る（図3.2）．",
    "全体の損失E＝E₀＋λE_Rとλの役割．鍵と透かしパターンはシード値を固定した乱数．",
    "検出：同じ鍵でσ(WX)を計算し0.5で0/1に判定，正解率を求める．100%と50%の意味．",
)
H2("3.5 評価指標")
paras_(
    "FIDの定義と式．小さいほど良い．生成画像の枚数で値が偏る【19】．",
    "ISの定義と式．大きいほど良い．2クラスのみの生成では解釈に注意が要る【20】．",
)

H1("4. 提案方式（5ページ）")
H2("4.1 概要と問題設定")
paras_(
    "1次学習で1次透かし，2次学習（再学習）で2次透かしを埋め込む．2次学習では1次透かしを保護しない現実的な設定とする．",
    "2つの透かしに同じ層の重ならない重みの集合S₁，S₂を割り当てる．問題は「S₁をどう選べば再学習後も残るか」．",
)
H2("4.2 勾配に着目する理由")
paras_(
    "勾配は重みごとに大きさと向きが違い，透かしの学習では本来の勾配と透かしの勾配の合成で重みが更新される（図4.1）．",
    "λが小さいと本来の勾配が支配的になる（図4.2）．ここから仮説「勾配の小さい重みに埋めた透かしほど残る」を立てる．",
    "勾配に着目する価値：通常の学習で同時に得られ追加コストがほぼない，学習の性質に基づいて耐性を制御できる．",
)
H2("4.3 勾配感度の計測")
paras_(
    "1次学習の第1エポックで対象層の各重みの勾配の絶対値を累積し（式），降順に並べる．絶対値をとる理由も書く．",
)
H2("4.4 3つの重み選択方法")
paras_(
    "Top-gradients・Bottom-gradients・Strided-gradientsの定義と選ぶ位置の式（図4.3）．",
    "2次透かしの位置S₂の選び方．【要確認：実装では2次学習の第1エポックで勾配を測り直し，S₁を除いて選んでいる．図4.3の説明と合わせる】",
)
H2("4.5 提案方式の手順")
paras_(
    "手順1〜5（勾配の計測→S₁の決定→1次透かしの埋め込み→2次学習でS₂に埋め込み→検出）をまとめる．",
)

H1("5. 実験（8ページ）")
H2("5.1 実験方法")
paras_(
    "目的は共存性（2次学習後の両透かしの正解率）と生成品質（FID・ISを透かしなしと比べる）の評価．",
    "流れ：1次学習（トラック・鹿）→2次学習（航空機・猫）．条件は3つの選択方法と透かしなしの4つ．",
)
H2("5.2 用いるデータ")
paras_(
    "CIFAR-10（32×32）を用いる【21】．2クラスに限る理由と，動物と人工物を選んだ理由（再学習でドメインが変わる状況の模擬）．",
    "枚数と前処理．【要確認：1クラスあたりの枚数，[−1,1]への正規化，データ拡張の有無】",
)
H2("5.3 実験設定")
paras_(
    "モデル構成（表5.1：U-Net，チャネル数，ブロック構成，総パラメータ数75,371,267）．",
    "学習設定（表5.2：600エポック，学習率1e-4／1e-5，AdamW【22】，T＝1000，CFG 3.0）．【要確認：1次学習のバッチサイズ】",
    "透かし設定（表5.3：層up_blocks.3.resnets.2.conv2，N＝147,456，m＝18,000，b＝4,096，シード値）．【要確認：λの値】",
    "埋め込み層の選定理由と予備実験（3か所に埋め込んで差がなかったこと）．",
    "評価方法：FID・ISの計算条件【23】，正解率，2次学習中の1次透かしの損失の記録．【要確認：FIDに使った生成画像の枚数】",
)
H2("5.4 実験結果")
paras_(
    "生成品質（表5.4，表5.5）：1次学習後は透かしありのFIDが241〜243，透かしなし186．2次学習後は大小が逆転．",
    "生成画像（図5.1）：目視では同程度の画質で破綻はない．【要確認：各モデル数枚ずつ並べた図に差し替える】",
    "透かしの正解率（表5.6，表5.7）：1次学習後はすべて100%．2次学習後の1次透かしはTop 100%，Bottom 93.48%，Strided 99.32%，2次透かしは99.85%以上．",
    "2次学習中の1次透かしの損失（図5.2〜5.4）：Topは約1.9×10⁻⁵のまま，Stridedは約0.015，Bottomは約0.23まで増加．【要確認：3つを同じ軸，直線で描き直す】",
)

H1("6. 考察（4ページ）")
H2("6.1 提案方式の効果")
paras_(
    "3つの選択方法すべてで，保護処理なしで2世代の透かしが共存した（2.4の問題点1への答え）．",
    "再学習耐性の順序Top＞Strided＞Bottomが正解率と損失の両方で一貫しており，選択方法で耐性が変わる（問題点2への答え）．",
)
H2("6.2 仮説と逆になった理由")
paras_(
    "4.2の仮説（勾配の小さい重みの透かしほど残る）と逆の結果になったことをはっきり書く．",
    "考えられる理由（透かしの定着の強さ，学習初期の勾配と再学習時の更新のずれ，重みのスケール）と，それを確かめる方法．",
)
H2("6.3 生成品質への影響")
paras_(
    "1次学習後のFIDの悪化（約55）は，透かしの埋め込みと生成品質のトレードオフを示す．",
    "2次学習後のFIDの逆転は解釈を保留する．生成画像の枚数と乱数による値のばらつきを示す必要がある．【要確認：生成画像の枚数】",
    "既存研究（DDPMのCIFAR-10でのFID 3.17【1】）と直接比較できない理由（2クラス，生成枚数，参照画像）．",
)
H2("6.4 本研究の限界と今後への洞察")
paras_(
    "限界：低解像度の2クラスのみ，2世代まで，埋め込み層は1つ，勾配は第1エポックのみ，各条件1回の試行，再学習以外の攻撃は未評価．",
    "今後：高解像度データ（LSUNなど）での検証，他の層への埋め込み，勾配の時間変化の調査，3世代以上への拡張．",
)

H1("7. 結論（1ページ）")
paras_(
    "扱った問題（拡散モデルの多重透かしと世代管理）と提案方式GGWEの概要．",
    "実験結果のまとめ（2世代の共存，Topで1次透かし100%，仮説と逆の知見，生成品質とのトレードオフ）．",
    "今後の課題．",
)

H1("謝辞")
add("本研究を進めるにあたって，ご指導いただいた大阪工業大学 情報科学部 情報ネットワーク学科 インテリジェントメディア通信研究室の酒澤茂之教授に厚く感謝申し上げます．"
    "【要確認：所属（大学院の研究科・専攻名）】")

H1("参考文献")
add("【要確認：書き方は定例ゼミのPowerPointに合わせる（サンプルのコメントより）】", indent=False)
refs = [
    'J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS, 2020.',
    'P. Dhariwal, A. Nichol, "Diffusion Models Beat GANs on Image Synthesis", NeurIPS, 2021.',
    'Z. Kong, et al., "DiffWave: A Versatile Diffusion Model for Audio Synthesis", ICLR, 2021.',
    'Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh, "Embedding Watermarks into Deep Neural Networks", ACM ICMR, pp.269-277, 2017.',
    'Y. Adi, et al., "Turning Your Weakness Into a Strength: Watermarking Deep Neural Networks by Backdooring", USENIX Security, 2018.',
    'B. D. Rouhani, H. Chen, F. Koushanfar, "DeepSigns: An End-to-End Watermarking Framework for Ownership Protection of Deep Neural Networks", ASPLOS, 2019.',
    'Y. Liu, et al., "Watermarking Diffusion Model", arXiv:2305.12502, 2023.',
    'Z. Wang, et al., "SleeperMark: Towards Robust Watermark against Fine-Tuning Text-to-image Diffusion Models", CVPR, 2025.',
    'P. Fernandez, et al., "The Stable Signature: Rooting Watermarks in Latent Diffusion Models", ICCV, 2023.',
    'Y. Wen, et al., "Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust", NeurIPS, 2023.',
    'H. Li, et al., "Piracy Resistant Watermarks for Deep Neural Networks", arXiv:1910.01226, 2019.',
    'M. McCloskey, N. J. Cohen, "Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem", Psychology of Learning and Motivation, vol.24, 1989.',
    'J. Kirkpatrick, et al., "Overcoming Catastrophic Forgetting in Neural Networks", PNAS, vol.114, no.13, 2017.',
    'N. Lee, T. Ajanthan, P. H. S. Torr, "SNIP: Single-shot Network Pruning based on Connection Sensitivity", ICLR, 2019.',
    '古川 竜, 他, 「電子透かしを用いた深層ニューラルネットワークの世代管理に関する実験的評価」, 信学技報, vol.124, no.414, EMM2024-117, pp.1-3, 2025.【要確認：題目・著者】',
    'O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI, 2015.',
    'Hugging Face, "Diffusers: UNet2DModel", https://huggingface.co/docs/diffusers/api/models/unet2d',
    'J. Ho, T. Salimans, "Classifier-Free Diffusion Guidance", arXiv:2207.12598, 2022.',
    'M. Heusel, et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium", NeurIPS, 2017.',
    'T. Salimans, et al., "Improved Techniques for Training GANs", NeurIPS, 2016.',
    'A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", Technical Report, University of Toronto, 2009.',
    'I. Loshchilov, F. Hutter, "Decoupled Weight Decay Regularization", ICLR, 2019.',
    'C. Szegedy, et al., "Rethinking the Inception Architecture for Computer Vision", CVPR, 2016.',
]
for r in refs:
    p = add(r, "List Paragraph")
    if num_pr is not None:
        p._p.get_or_add_pPr().insert(0, copy.deepcopy(num_pr))

H1("付録")
add("学習・透かし埋め込み・検出のプログラム（必ずしも載せなくてよい）．")
H1("概要")
add("<ここまで書き上げた後，最後に書く．論文の先頭に置く．>")

doc.save(OUT)
print("saved", OUT)

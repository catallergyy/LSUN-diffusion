# -*- coding: utf-8 -*-
"""修士論文ドラフト（日本語 Word）を生成する。数値は wifs_v6.docx とコードから取ったものだけを使う。"""
import re, sys
from docx import Document
from docx.shared import Pt, Mm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MEDIA = sys.argv[1]
OUT = sys.argv[2]
MINCHO, GOTHIC, LATIN = "游明朝", "游ゴシック", "Times New Roman"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.top_margin = sec.bottom_margin = Mm(30)
sec.left_margin, sec.right_margin = Mm(30), Mm(25)


def set_font(style_or_run, ea, latin=LATIN, size=None, bold=None):
    f = style_or_run.font
    f.name = latin
    if size: f.size = Pt(size)
    if bold is not None: f.bold = bold
    rpr = style_or_run.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for k in ("w:ascii", "w:hAnsi"): rf.set(qn(k), latin)
    rf.set(qn("w:eastAsia"), ea)


st = doc.styles
set_font(st["Normal"], MINCHO, size=10.5)
pf = st["Normal"].paragraph_format
pf.line_spacing = 1.5; pf.space_after = Pt(0); pf.space_before = Pt(0)
for name, size, before, after in (("Heading 1", 16, 0, 18), ("Heading 2", 13, 12, 6), ("Heading 3", 11, 8, 4)):
    s = st[name]
    set_font(s, GOTHIC, latin="Arial", size=size, bold=True)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(after)
    s.paragraph_format.keep_with_next = True
    s.paragraph_format.line_spacing = 1.2
st["Heading 1"].paragraph_format.page_break_before = True

TODO = re.compile(r"(【要確認[^】]*】)")


def runs(p, text, bold=False, italic=False, size=None):
    for part in TODO.split(text):
        if not part: continue
        r = p.add_run(part)
        r.bold = bold; r.italic = italic
        if size: r.font.size = Pt(size)
        if TODO.fullmatch(part):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def P(text, indent=True, align=None):
    p = doc.add_paragraph()
    if indent: p.paragraph_format.first_line_indent = Pt(10.5)
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    return runs(p, text)


chap = [0]; secn = [0]; sub = [0]; fig = [0]; tab = [0]; eqn = [0]


def H1(t):
    chap[0] += 1; secn[0] = 0; fig[0] = 0; tab[0] = 0; eqn[0] = 0
    doc.add_heading(f"第{chap[0]}章　{t}", level=1)


def H1u(t):  # 番号なし章（概要・謝辞・参考文献）
    doc.add_heading(t, level=1)


def H2(t):
    secn[0] += 1; sub[0] = 0
    doc.add_heading(f"{chap[0]}.{secn[0]}　{t}", level=2)


def H3(t):
    sub[0] += 1
    doc.add_heading(f"{chap[0]}.{secn[0]}.{sub[0]}　{t}", level=3)


def EQ(text):
    eqn[0] += 1
    p = doc.add_paragraph()
    tabs = p.paragraph_format.tab_stops
    tabs.add_tab_stop(Mm(77.5), WD_TAB_ALIGNMENT.CENTER)
    tabs.add_tab_stop(Mm(155), WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3)
    r = p.add_run("\t" + text); set_font(r, MINCHO, latin="Cambria Math")
    p.add_run(f"\t({chap[0]}.{eqn[0]})")
    return f"式({chap[0]}.{eqn[0]})"


def caption(text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8); p.paragraph_format.keep_with_next = False
    r = runs(p, text, size=9.5)
    return p


def FIG(fname, cap, width_mm):
    fig[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(f"{MEDIA}/{fname}", width=Mm(width_mm))
    caption(f"図{chap[0]}.{fig[0]}　{cap}")
    return f"図{chap[0]}.{fig[0]}"


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def TABLE(cap, rows, widths=None, note=None):
    tab[0] += 1
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.keep_with_next = True; c.paragraph_format.space_before = Pt(6)
    runs(c, f"表{chap[0]}.{tab[0]}　{cap}", size=9.5)
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            p = cell.paragraphs[0]; p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (j > 0 or i == 0) else WD_ALIGN_PARAGRAPH.LEFT
            runs(p, str(v), bold=(i == 0), size=9.5)
            if i == 0: shade(cell, "E7E6E6")
            if widths: cell.width = Mm(widths[j])
    if note:
        n = doc.add_paragraph(); runs(n, note, size=9)
        n.paragraph_format.space_after = Pt(8)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return f"表{chap[0]}.{tab[0]}"


def BUL(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing = 1.5
        runs(p, it)


def field(p, instr):
    r = p.add_run()
    a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin")
    b = OxmlElement("w:instrText"); b.set(qn("xml:space"), "preserve"); b.text = instr
    c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "（Word で開いて右クリック→「フィールドの更新」で目次が表示されます）"
    d = OxmlElement("w:fldChar"); d.set(qn("w:fldCharType"), "end")
    r._r.append(a); r._r.append(b); r._r.append(c); r._r.append(t); r._r.append(d)


def center(text, size, bold=False, before=0, after=0, font=MINCHO):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
    r = runs(p, text, bold=bold, size=size)
    for rr in p.runs: set_font(rr, font, size=size)
    return p


# ====================== 表紙 ======================
center("【要確認：年度】年度　修士論文", 14, before=60)
center("拡散モデルにおける勾配に基づく", 20, bold=True, before=70, font=GOTHIC)
center("重みパラメータ選択を用いた多重電子透かし", 20, bold=True, after=10, font=GOTHIC)
center("A Multi-Watermarking Method for Diffusion Models", 13, before=10)
center("using Gradient-Based Strided Parameter Selection", 13)
center("【要確認：所属（大学・研究科・専攻）】", 12, before=150)
center("【要確認：学籍番号】　中尾 匡芳", 13, before=10)
center("指導教員　【要確認：酒澤 茂之 教授】", 12, before=10)
center("【要確認：提出日】", 12, before=10)

# ====================== 概要 ======================
H1u("概要")
P("近年，拡散モデル（Diffusion Model）は画像・音声などの生成において高い性能を示し，公開された学習済みモデルを基盤として再学習（ファインチューニング）を行い，派生モデルを作成する開発形態が広く普及している．派生が繰り返されるとモデルは世代を重ねた木構造を形成するが，深層学習モデルそのものには出自や来歴を証明する仕組みがない．最新世代のモデルの来歴を証明するには，第1世代だけでなく中間世代の開発者情報もモデル内に保持されている必要があり，複数の電子透かしが互いに干渉せずに共存する多重電子透かし技術が求められる．")
P("本研究では，内田らによるホワイトボックス型電子透かし手法を拡散モデルに適用し，透かしを埋め込む重みパラメータを学習中に生じる勾配の大きさに基づいて選択するGradient-Guided Weight Embedding（GGWE）を提案する．GGWEでは，1次学習の最初の1エポックで対象層の各重みに生じた勾配の絶対値を累積し，その大小で重みを整列したうえで，勾配が大きい重みを用いるTop-gradients，小さい重みを用いるBottom-gradients，順位を1つおきに用いるStrided-gradientsの3つの選択方法を比較した．1次透かしを埋め込まなかった残りの重みは，再学習時の2次透かしの埋め込みに用いる．")
P("CIFAR-10の2クラス（トラック・鹿）で1次学習を行い，別の2クラス（航空機・猫）で2次学習（再学習）を行った結果，3つの選択方法すべてで2次学習後の1次透かしの検出正解率は90%以上を保ち，2次透かしも99.85%以上で検出でき，2世代の透かしが共存することを確認した．特にTop-gradientsでは，1次透かしの保護処理を一切行わずに再学習しても，1次透かしの正解率は100%を維持し，1次透かしに対する損失は他の2手法より約3〜4桁小さく推移した．この結果は，勾配が大きい重み，すなわち本来の学習で大きく更新される重みに埋め込んだ透かしほど再学習に対して強いことを示しており，「本来の学習に支配される重みに埋め込んだ透かしは失われやすい」という当初の仮説とは逆の傾向であった．一方，透かしの埋め込みは1次学習直後のFIDを悪化させ，生成品質とのトレードオフが存在することも明らかになった．")
p = P("キーワード：拡散モデル，電子透かし，多重透かし，モデルの来歴管理，勾配，再学習耐性", indent=False)

H1u("Abstract")
P("Diffusion models are increasingly released as pre-trained models and fine-tuned into derivative models, which forms a generation tree of models. Since a neural network has no built-in mechanism to prove its provenance, proving the full lineage of the latest model requires that watermarks from every generation coexist in its weights without interfering with each other. This thesis applies the white-box watermarking scheme of Uchida et al. to a class-conditional diffusion model and proposes Gradient-Guided Weight Embedding (GGWE), which selects the weights that carry each watermark according to the magnitude of the training gradient accumulated over the first epoch. Three selection strategies, Top-gradients, Bottom-gradients and Strided-gradients, are compared; the remaining weights are used for the second-generation watermark embedded during fine-tuning. In experiments on two-class subsets of CIFAR-10, all strategies kept the first-generation watermark above 90% bit accuracy after fine-tuning, while the second-generation watermark was extracted with at least 99.85% accuracy. Top-gradients preserved the first watermark at 100% without any explicit protection, and its first-watermark loss stayed three to four orders of magnitude lower than those of the other strategies. This indicates, contrary to our initial hypothesis, that watermarks embedded in weights with large task gradients are more robust to fine-tuning. Embedding also degraded FID after the first training, revealing a trade-off with image quality.", indent=False)
P("Keywords: diffusion model, DNN watermarking, multiple watermarks, model provenance, gradient, fine-tuning robustness", indent=False)

# ====================== 目次 ======================
H1u("目次")
field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u')

# ====================== 第1章 ======================
H1("序論")
H2("研究背景")
P("近年，生成AIの分野において拡散モデル（Diffusion Model）が急速な発展を遂げている[1–5]．拡散モデルは，データに少しずつノイズを加える過程の逆をニューラルネットワークで学習し，完全なガウスノイズから段階的にノイズを取り除くことでデータを生成する．この枠組みは高品質な画像生成で敵対的生成ネットワーク（GAN）を上回る性能を示し[4]，画像にとどまらず音声生成[6]など幅広い領域で活用されている．")
P("拡散モデルの学習には大規模なデータと計算資源が必要である．そのため，既存の学習済みモデルを基盤として再学習（ファインチューニング）を行い，目的に合わせたモデルを作成する開発形態が広く普及している．再学習はゼロからの学習と比べて計算コストを大幅に削減できるため，基盤モデルから派生モデルが作られ，さらにその派生モデルから新たなモデルが作られるという連鎖が生じる．その結果，モデルの系譜は木構造を形成する．本論文では，この再学習による派生の連鎖を世代と定義し，初期モデルを第1世代，そこから派生するごとに第2世代，第3世代と呼ぶ．")
P("一方，深層学習モデルそのものには，その出自や来歴を証明する組み込みの仕組みが存在しない．オープンソースとして公開されたモデルを基に次世代のモデルを開発する際，開発者は出所の確かでないモデルを利用せざるを得ない場合があり，著作権保護やセキュリティの観点から信頼性の欠如が課題となっている．この課題に対し，Uchidaら[9]はモデル内部の重みに電子透かしとして作成者情報などを埋め込み，モデル自身が出自を証明できるようにする手法を提案した．")

H2("研究課題")
P("画像生成を行う拡散モデルでは，実写風やアニメ風など特定のドメインへ画風を適応させる目的で頻繁に再学習が行われる．あるモデルが複数世代にわたって派生を繰り返す状況を想定すると，最新のモデル（例えば第3世代）の出自を完全に証明するためには，図1.1に示すように第1世代だけでなく中間の世代（第2世代）の来歴情報もモデル内に保持されている必要がある．したがって，派生が続く状況では，複数世代の電子透かしがモデル内部で互いに干渉せずに共存し，世代を超えて来歴を管理できる多重電子透かし技術が不可欠となる．")
FIG("image1.png", "世代を重ねたモデルにおける電子透かしの共存", 140)
P("しかし，拡散モデルに対する既存の電子透かし研究の多くは，単一の透かしの頑健性を高めることに主眼を置いており，複数の透かしの共存や世代管理に着目した研究は極めて限られている（第2章）．多重透かしを実現するうえでの主な課題は次の2点である．")
BUL([
    "干渉：後の世代の透かしを埋め込む操作や，それに伴う再学習によるパラメータ更新が，前の世代の透かしを上書き・破壊してしまうこと．",
    "生成品質：透かしを埋め込むことでモデル本来の生成性能が劣化すること．",
])

H2("研究目的と貢献")
P("本研究の目的は，拡散モデルにおいて複数世代の電子透かしを共存させ，再学習を経ても前の世代の透かしを検出できる埋め込み方法を確立することである．そのために本研究では，学習中の重みパラメータに生じる勾配の大きさ（感度）に着目し，透かしを埋め込む重みを選択するGradient-Guided Weight Embedding（GGWE）を提案する．本研究の主な貢献は次のとおりである．")
BUL([
    "内田方式[9]のホワイトボックス型電子透かしを，クラス条件付き拡散モデル（U-Net）に適用し，2世代の透かしを同一の層の異なる重みに埋め込む枠組みを構築した．",
    "1次学習の初期に得られる勾配の大きさに基づいて透かしを埋め込む重みを選択する方法GGWEを提案し，3つの選択方法（Top-gradients，Bottom-gradients，Strided-gradients）を定義した．",
    "CIFAR-10を用いた2世代の学習実験により，すべての選択方法で2世代の透かしが共存すること，特にTop-gradientsでは保護処理なしで1次透かしが100%維持されることを示した．",
    "勾配が大きい重みに埋め込んだ透かしほど再学習に強いという，当初の仮説とは逆の知見を得て，透かしの再学習耐性が本来の学習勾配によって変化することを明らかにした．",
])

H2("本論文の構成")
P("本論文の構成は以下のとおりである．第2章では，DNNおよび拡散モデルに対する電子透かしの関連研究を整理し，本研究の位置づけを述べる．第3章では，本研究の基礎となる拡散モデル，U-Net，Classifier-Free Guidance，内田方式の電子透かし，および評価指標について説明する．第4章では提案手法GGWEについて述べる．第5章では実験の設定と結果を示し，第6章で結果について考察する．最後に第7章で本論文をまとめ，今後の課題を述べる．")

# ====================== 第2章 ======================
H1("関連研究")
P("本研究の目的は，再学習を経たモデルについてその開発者（各世代の作成者）を識別することである．本章では，開発者の識別を目的としたDNNモデルへの電子透かしの研究を整理し，拡散モデルを対象とした研究の動向と，多重透かし・世代管理に関する研究を紹介する．")
H2("DNNモデルへの電子透かしの分類")
P("モデルに対する電子透かしは，検証時に観察できる情報によって，ブラックボックス型とホワイトボックス型に大別される．ブラックボックス型は，モデルの入力と出力しか観察できない環境を想定し，特定の入力（トリガー）に対する出力に透かしを表す方式である．Adiら[11]は，バックドアとして特定の入力に対して所定のラベルを出力するよう学習させることで，分類モデルに透かしを埋め込む手法を提案した．ブラックボックス型はモデルの重みを入手できない状況でも検証できる利点がある一方，埋め込める情報量が少なく，トリガーの設計に依存する．")
P("ホワイトボックス型は，モデル内部の重みを観察できる環境を想定し，重みそのものから透かしを抽出する方式である．Uchidaら[9]は，学習時の損失関数に正則化項を加え，特定の層の重みに秘密鍵で検出可能な偏りを持たせることで透かしを埋め込む手法を提案した（3.4節）．Rouhaniら[10]のDeepSignsは，重みではなく中間層の活性化の分布に透かしを埋め込む．ホワイトボックス型は多くのビットを埋め込むことができ，埋め込み強度を調整しやすい．本研究のように，モデルの重みが公開され再学習されることを前提とする場面では，ホワイトボックス型が適している．")
H2("再学習に対する透かしの頑健性")
P("モデルに埋め込んだ透かしは，その後の再学習によるパラメータ更新で失われるおそれがある．これは，ニューラルネットワークが新しいタスクを学習すると以前に学習した内容を忘れてしまう破滅的忘却（catastrophic forgetting）[18, 26]と同じ構造の問題である．Liら[12]は，透かしが再学習で上書きされる問題に対し，1次学習時に実際にパラメータの値を変化させて分類精度への影響を比較し，精度に影響しないパラメータを見つけてそこに透かしを埋め込むことで，再学習時の破滅的忘却を防いだ．しかし，この手法は単一の透かしの生存率を高めることを目的としており，複数の透かしの共存は想定されていない．")
P("破滅的忘却の研究では，各パラメータがタスクにとってどれだけ重要かを推定し，重要なパラメータの変化を抑えるElastic Weight Consolidation（EWC）[18]が提案されている．また，ネットワークの枝刈りの分野では，損失に対する勾配を用いて各結合の重要度（感度）を推定するSNIP[19]などが知られている．これらの研究は，勾配がパラメータの役割を知る手がかりになることを示しており，本研究で勾配に着目して透かしの埋め込み先を選ぶ発想の背景となっている．")
H2("拡散モデルに対する電子透かし")
P("拡散モデルを対象とした電子透かしとして，Liuら[13]は，意味を持たない文字列（鍵）と透かし画像を組にして学習させ，鍵が入力されたときに透かしを出力させる手法を提案した．しかし，複数の透かしの共存については検証されていない．Wangら[14]は，text-to-image型のStable Diffusionにおいて，透かし情報をモデルの通常の意味表現から分離して学習させる手法SleeperMarkを提案した．この手法はトリガープロンプトと専用の抽出器を用いることで，再学習後であっても出力画像から高い精度で透かしメッセージを復元できる．ただし，単一の権利者による透かしの埋め込みを想定しており，複数世代にわたる透かしの生存は十分に検証されていない．")
P("このほか，生成画像そのものに透かしを入れる手法として，潜在拡散モデルのデコーダを再学習して全生成画像に透かしを含めるStable Signature[15]や，初期ノイズのフーリエ空間にパターンを埋め込むTree-Ring[16]がある．これらは生成された画像の出所を示すことを主な目的としており，モデル自体の来歴を世代ごとに管理することを目的とする本研究とは対象が異なる．")
H2("多重透かしと世代管理")
P("本研究と同じく内田方式を用いた研究として，古川ら[17]はDNNモデル（分類モデル）に複数の透かしを共存させ，世代管理を行うことを目指した電子透かしの埋め込みを行っている．しかし，拡散モデルにおける検証はまだ行われていない．拡散モデルは，ノイズ除去を多数のステップで反復する生成過程を持ち，出力が入力と同じ大きさの画像である点で分類モデルと大きく異なるため，分類モデルで得られた知見がそのまま当てはまるとは限らない．")
H2("本研究の位置づけ")
P("表2.1に，主な関連研究と本研究の比較を示す．本研究は，拡散モデルを対象としたホワイトボックス型の電子透かしにおいて，複数世代の透かしの共存を扱う点に新規性がある．また，透かしの埋め込み先を学習中の勾配に基づいて選択する点も，既存研究にはない特徴である．")
TABLE("関連研究と本研究の比較", [
    ["手法", "対象モデル", "方式", "再学習耐性", "多重透かし"],
    ["Uchidaら[9]", "DNN（分類）", "ホワイトボックス", "検証あり", "×"],
    ["Adiら[11]", "DNN（分類）", "ブラックボックス", "検証あり", "×"],
    ["Liら[12]", "DNN（分類）", "ホワイトボックス", "重視", "×"],
    ["Liuら[13]", "拡散モデル", "ブラックボックス", "—", "×"],
    ["SleeperMark[14]", "拡散モデル（T2I）", "ブラックボックス", "重視", "×"],
    ["古川ら[17]", "DNN（分類）", "ホワイトボックス", "検証あり", "○"],
    ["本研究", "拡散モデル", "ホワイトボックス", "検証あり", "○"],
], widths=[32, 32, 32, 28, 26], note="【要確認：各文献の「再学習耐性」「多重透かし」の評価は原論文で確認すること】")

# ====================== 第3章 ======================
H1("基礎技術")
P("本章では，本研究の基礎となる技術として，拡散モデル（DDPM），ネットワーク構造であるU-Net，クラス条件付き生成とClassifier-Free Guidance，内田方式の電子透かし，および生成画像の評価指標について説明する．")
H2("拡散モデル（DDPM）")
P("拡散モデルはノイズ除去を学習する生成モデルである[1, 2]．本研究では，Hoら[1]のDenoising Diffusion Probabilistic Model（DDPM）を用いる．DDPMは，データにノイズを少しずつ加えていく拡散過程（forward process）と，ノイズからデータを復元する逆過程（reverse process）からなる．")
H3("拡散過程")
P("学習データの画像をx₀とし，時刻t = 1, …, Tでノイズの強さを表す係数βₜを定める．拡散過程では，各時刻で次の式に従ってガウスノイズを加える．")
EQ("q(xₜ | xₜ₋₁) = N( xₜ ; √(1−βₜ) xₜ₋₁ , βₜ I )")
P("αₜ = 1 − βₜ，ᾱₜ = α₁α₂⋯αₜ とおくと，任意の時刻tのノイズ付き画像xₜは，x₀から直接次のように表せる．")
e = EQ("xₜ = √ᾱₜ x₀ + √(1−ᾱₜ) ε,　ε ~ N(0, I)")
P(f"{e}より，tが大きくなるほど元の画像の成分は小さくなり，t = Tではほぼ純粋なガウスノイズとなる．本研究ではT = 1000とし，βₜは1.0×10⁻⁴から0.02まで線形に増加させる（線形スケジュール）[1]．")
H3("学習とサンプリング")
P("逆過程では，ニューラルネットワークεθ(xₜ, t)によって，ノイズ付き画像xₜに加えられたノイズεを予測する．学習では，画像x₀，時刻t，ノイズεをランダムに選び，次の損失を最小化する．")
e0 = EQ("E₀ = E_{x₀, t, ε} [ ‖ ε − εθ(xₜ, t) ‖² ]")
P(f"本論文では{e0}を，透かしの損失と区別するために本来の損失（original loss）E₀と呼ぶ．ネットワークは入力画像と同じ大きさのテンソル（ノイズの予測）を出力する必要がある．生成時は，xₜ ~ N(0, I)から始めて，予測したノイズを使って1ステップずつノイズを取り除き，x₀を得る．各ステップで新たな乱数を加える確率的なサンプリングを行うため，同じ条件（同じクラス）を与えても，初期ノイズや途中の乱数が異なれば毎回異なる画像が生成される．")
H2("U-Net")
P("拡散モデルのノイズ予測ネットワークには，入力と同じ空間サイズの出力を得る必要があることから，一般にU-Net[8]が用いられる[1, 4]．U-Netは，画像を段階的に縮小して特徴を抽出するエンコーダ（Downblock）と，段階的に拡大して元の解像度に戻すデコーダ（Upblock）からなり，同じ解像度のエンコーダとデコーダの間をスキップ接続で結ぶ（図3.1）．スキップ接続により，縮小の過程で失われる細かい空間情報をデコーダに直接渡すことができるため，画素単位で正確なノイズを予測する必要があるノイズ除去に適している．")
P("本研究でU-Netを採用する理由は次の2点である．第1に，DDPM[1]をはじめとする代表的な拡散モデルがU-Netを採用しており，本研究の結果を一般的な拡散モデルの構成に対する知見として位置づけられるためである．第2に，Hugging Faceのdiffusersライブラリ[24]がクラス条件付きのU-Net（UNet2DModel）を提供しており，構成を明示して再現可能な実験を行えるためである．")
FIG("image3.png", "本研究で用いるU-Netの構成", 140)
P("U-Netの各ブロックは，残差ブロック（resnet），Self-Attention（attention），ダウンサンプリングまたはアップサンプリング層からなる．各残差ブロックは2つの3×3畳み込み層（conv1, conv2）を持ち，時刻tとクラスラベルの埋め込みが加えられる．具体的な構成は5.3節で示す．")
H2("クラス条件付き生成とClassifier-Free Guidance")
P("本研究のモデルは，クラスラベルyを条件として与えるクラス条件付き生成を行う．クラスの指定に忠実な画像を生成するため，Classifier-Free Guidance（CFG）[7]を用いる．CFGでは，学習時に一定の確率でクラスラベルを「条件なし」を表すラベル（null label）に置き換えることで，1つのネットワークに条件付きのノイズ予測と条件なしのノイズ予測の両方を学習させる．生成時には，次の式でガイダンススケールwを用いて両者を組み合わせる．")
EQ("ε̃θ(xₜ, t, y) = εθ(xₜ, t, ∅) + w · ( εθ(xₜ, t, y) − εθ(xₜ, t, ∅) )")
P("w = 1のときは通常の条件付き生成となり，w > 1とすると条件付きの予測と条件なしの予測の差が強調される．これにより，生成の多様性を抑える代わりに，クラス固有の特徴をより際立たせた画像が生成される．本研究ではw = 3.0とした．")
H2("内田方式による電子透かし")
P("本研究では，Uchidaら[9]の手法（以下，内田方式）を基に電子透かしの埋め込みを行う．内田方式は，埋め込みの手順が単純であること，また埋め込み強度や埋め込むビット数を柔軟に調整できることから，本研究のベースラインとして採用した．図3.2に埋め込みの概要を示す．")
FIG("image2.png", "内田方式による電子透かし埋め込みの損失関数", 125)
H3("埋め込み")
P("まず，複数の層からなるモデルのうち，特定の層の重みパラメータを透かしの埋め込み対象とし，そのうちm個の重みを取り出して1×mのベクトルWとする．次に，m×bの大きさを持つ秘密鍵（共通鍵）Xを生成する．ここでbは埋め込むビット数である．埋め込む透かしパターンを b ビットの0/1系列 t = (t₁, …, t_b) とし，WとXの積にシグモイド関数σを適用した値 y = σ(WX) と t との差を，バイナリクロスエントロピーで測った透かし損失E_Rを定義する．")
EQ("E_R = − (1/b) Σⱼ [ tⱼ log yⱼ + (1 − tⱼ) log(1 − yⱼ) ],　y = σ(WX)")
P("この透かし損失を，モデル本来の目的である画像生成のための損失E₀と同時に最小化する．")
e = EQ("E = E₀ + λ E_R")
P(f"ここでλは透かしの埋め込み強度を調整するパラメータである．{e}を最小化するように学習することで，生成性能を保ちながら重みの中に透かしが埋め込まれる．本研究では，秘密鍵Xは標準正規分布に従う乱数，透かしパターンtは0と1が等確率で現れる乱数とし，それぞれシード値を固定して生成する．")
H3("検出")
P("透かしの検出では，検出対象のモデルから，埋め込みに用いた層の重みを取り出し，埋め込み時と同じ位置のm個の重みからWを作る．埋め込み時と同じシード値を用いて同じ秘密鍵Xと透かしパターンtを再生成し，y = σ(WX)を計算する．yの各要素について，0.5を超えていれば1，そうでなければ0と判定してbビットの出力を得る．得られた出力と透かしパターンtを比較し，一致したビットの割合を透かしの正解率（検出精度）とする．正解率が100%であれば透かしが完全に検出されたことを，50%付近であれば透かしの情報が失われ偶然の一致しかないことを意味する．")
H2("生成画像の評価指標")
H3("FID")
P("Fréchet Inception Distance（FID）[20]は，画像認識モデルInception-v3[22]を用いて，実画像の集合と生成画像の集合の特徴の分布の距離を測る指標である．それぞれの画像集合の特徴の平均μ，共分散行列Σを求め，次の式で計算する．")
EQ("FID = ‖ μ_r − μ_g ‖² + Tr( Σ_r + Σ_g − 2 (Σ_r Σ_g)^{1/2} )")
P("ここで添字rは実画像，gは生成画像を表す．FIDは値が小さいほど生成画像の分布が実画像の分布に近く，品質と多様性が高いと評価できる．なお，FIDは計算に用いる画像の枚数に強く依存し，枚数が少ないほど値が大きく偏ることが知られている．")
H3("Inception Score")
P("Inception Score（IS）[21]は，生成画像のみを用いる評価指標である．Inception-v3に生成画像を分類させ，各画像がどれだけ自信を持って1つのクラスに分類されるか（品質）と，生成画像全体がさまざまなクラスに分散しているか（多様性）の2つの観点から，次の式で評価する．")
EQ("IS = exp( E_x [ KL( p(y | x) ‖ p(y) ) ] )")
P("ISは値が大きいほど性能が良いと評価できる．ただし，ISはImageNetの1000クラスに対する分類結果に基づくため，本研究のように2クラスのみを生成するモデルでは多様性の項が小さくなり，値の解釈には注意が必要である．")

# ====================== 第4章 ======================
H1("提案手法：Gradient-Guided Weight Embedding")
P("本章では，提案手法であるGradient-Guided Weight Embedding（GGWE）について説明する．GGWEの基本的な考え方は，1次透かしを，2次透かしの埋め込みやそれに伴う再学習の影響を受けにくい重みパラメータに埋め込むことである．そのような重みを見つける手がかりとして，学習中に各重みに生じる勾配に着目する．")
H2("問題設定")
P("第1世代のモデルの開発者は，ゼロからの学習（1次学習）と同時に1次透かしを埋め込む．第2世代の開発者は，第1世代のモデルを別のデータで再学習（2次学習）し，同時に自身の2次透かしを埋め込む．このとき，第2世代の開発者は1次透かしの存在を考慮せず，1次透かしを保護する処理は行わないものとする．目標は，2次学習後のモデルから，1次透かしと2次透かしの両方を高い正解率で検出できること，かつ生成性能を大きく損なわないことである．")
P("本研究では，2つの透かしを同じ層の重みに埋め込み，互いに重複しない重みの集合を割り当てる．対象層の重みの総数をN，1次透かしに用いる重みの数をmとし，1次透かしに用いる重みの位置の集合をS₁とする．2次透かしには，S₁以外の残りの重みすべて（N−m個）を用い，その集合をS₂とする（S₁ ∩ S₂ = ∅，S₁ ∪ S₂ = 対象層の全重み）．問題は，S₁をどのように選べば，2次学習を経ても1次透かしが保たれるかである．")
H2("勾配に着目する理由")
P("学習では，誤差逆伝播法（バックプロパゲーション）によって各重みに損失の勾配が生じ，その勾配に従って重みが更新される．勾配の大きさは重みごとに異なり，損失を減らすうえで大きく値を変える必要がある重みには大きな勾配が，あまり変える必要がない重みには小さな勾配が生じる．勾配は大きさだけでなく向きも持つため，ある重みの位置にベクトルが生じるとみなすことができる．")
P("透かしを埋め込む学習では，図4.1のように，本来の学習による勾配（以下，本来の勾配）と，透かし損失による勾配（以下，透かしの勾配）の2つが生じ，重みはその合成ベクトルの方向に更新される．")
FIG("image4.png", "透かし埋め込み時に重みに生じる勾配のイメージ", 130)
P("埋め込み強度λを小さく設定することを踏まえると，透かしの勾配は本来の勾配と比べて小さく，ほぼ一定であると考えられる．このとき，図4.2のように合成された勾配の大部分を本来の勾配が占め，透かしの埋め込みが重みの更新に与える影響は無視できるほど小さくなる．")
FIG("image5.png", "本来の勾配が大きい場合の勾配の合成のイメージ", 125)
P("この考察から，本研究では次の仮説を立てた．本来の勾配が大きい重みは本来の学習によって大きく更新されるため，そこに埋め込んだ透かしは再学習によって上書きされやすい．逆に，本来の勾配が小さい重みは再学習でもあまり更新されないため，そこに埋め込んだ透かしは保たれやすい．この仮説を検証するため，勾配の大小に基づく複数の選択方法を設計し，1次透かしの生存率を比較する．")
P("勾配に基づいて重みを選ぶことには，次の利点がある．第1に，Liら[12]のように重みを1つずつ変化させて性能への影響を調べる方法と比べ，勾配は通常の学習の誤差逆伝播で同時に得られるため，追加の計算コストがほとんどかからない．第2に，勾配は本来のタスクに対する各重みの役割を直接反映しており，EWC[18]やSNIP[19]と同様に，どの重みが学習によって変化しやすいかを推定する手がかりになる．これにより，透かしの再学習耐性を，ランダムな選択ではなくモデルの学習の性質に基づいて制御できる可能性がある．")
H2("勾配感度の計測")
P("GGWEでは，1次学習の最初の1エポックの間，透かしを埋め込む対象層の各重みwᵢ（i = 1, …, N）について，各ミニバッチの本来の損失E₀に対する勾配の絶対値を累積し，その重みの勾配感度gᵢとする．")
e = EQ("gᵢ = Σ_{k ∈ 第1エポック} | ∂E₀⁽ᵏ⁾ / ∂wᵢ |")
P(f"ここでE₀⁽ᵏ⁾はk番目のミニバッチにおける本来の損失である．第1エポックでは透かし損失を加えずに本来の損失のみで学習し，{e}の累積を行う．絶対値をとるのは，ミニバッチごとに勾配の符号が変わっても打ち消し合わず，その重みがどれだけ大きく動かされようとしたかを測るためである．第1エポックの終了時に，gᵢを降順に並べ，順位r = 1, 2, …, Nに対応する重みの位置をπ(r)とする（π(1)が最も勾配感度の大きい重み）．")
H2("3つの重み選択方法")
P("図4.3に示すように，整列した重みから1次透かしに用いる位置S₁を選ぶ方法として，次の3つを定義する．")
FIG("image6.png", "勾配感度に基づく重みの整列と3つの選択方法（青：1次透かし，橙：2次透かし）", 140)
BUL([
    "Top-gradients：勾配感度が大きい上位m個の重みを1次透かしに用いる．S₁ = { π(r) | r = 1, …, m }．",
    "Bottom-gradients：Top-gradientsの逆で，勾配感度が小さい下位m個の重みを1次透かしに用いる．S₁ = { π(r) | r = N−m+1, …, N }．",
    "Strided-gradients：整列した順に1つおきに重みを選び，1次透かしに用いる．S₁ = { π(r) | r = 1, 3, 5, …, 2m−1 }．本実験の対象層は重みが36,864個なので，1次透かしの重み（奇数番目）とそれ以外の重みが，層のほぼ全体（上位36,000位まで）にわたって交互に並ぶ．",
])
P("どの選択方法でも，2次透かしにはS₁以外の残りの重みすべてを用いる．すなわち，3つの方法の違いは1次透かしをどの重みに埋め込むかだけであり，2次透かしの埋め込み方は共通である．")
H2("2次透かしの埋め込み")
P("2次学習では，第1世代のモデルを初期値として，新しいデータで再学習を行う．このとき，2次透かし用に別のシード値で秘密鍵X₂（(N−m)×bの大きさ）と透かしパターンt₂を生成し，残りの重みすべてS₂を用いて次の損失を最小化する．")
EQ("E⁽²⁾ = E₀ + λ E_R(W_{S₂}, X₂, t₂)")
P("2次学習の損失には1次透かしの損失は含めない．すなわち，1次透かしを保護する処理は一切行わず，1次透かしが保たれるかどうかは，S₁の選び方と再学習の性質のみによって決まる．これは，第2世代の開発者が第1世代の透かしの存在や埋め込み位置を知らない現実的な状況を想定したものである．なお，評価のために，2次学習中も1次透かしの損失E_R(W_{S₁}, X₁, t₁)を学習には用いずに記録した．")
H2("アルゴリズムの流れ")
P("GGWEによる2世代の透かしの埋め込みと検出の流れを以下にまとめる．")
for i, s in enumerate([
    "1次学習の第1エポック：本来の損失E₀のみで学習し，対象層の各重みの勾配の絶対値を累積して勾配感度gᵢを得る．",
    "第1エポック終了時：gᵢを降順に整列し，選択方法（Top／Bottom／Strided）に従ってS₁を決める．S₁の位置を保存する．",
    "1次学習の第2エポック以降：E = E₀ + λE_R(W_{S₁}, X₁, t₁) を最小化して1次透かしを埋め込む．",
    "2次学習：第1世代のモデルを初期値とし，S₁以外の残りの重みすべてをS₂として，E⁽²⁾ = E₀ + λE_R(W_{S₂}, X₂, t₂) を最小化して2次透かしを埋め込む．",
    "検出：保存した位置S₁，S₂と，シード値から再生成した鍵・透かしパターンを用いて，各透かしの正解率を計算する．",
], 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Mm(8); p.paragraph_format.first_line_indent = Mm(-6)
    runs(p, f"手順{i}　{s}")

# ====================== 第5章 ======================
H1("実験")
H2("実験の目的")
P("本章では，GGWEの3つの選択方法について，次の2点を評価する．")
BUL([
    "共存性：2次学習（再学習と2次透かしの埋め込み）を経た後も，1次透かしが高い正解率で検出できるか．また2次透かしも検出できるか．",
    "生成品質：透かしの埋め込みによって，画像生成の性能が大きく損なわれていないか．",
])
H2("データセット")
P("データセットにはCIFAR-10[23]を用いた．CIFAR-10は32×32画素のカラー画像からなる10クラスの画像データセットである．計算資源と学習時間を抑えるため，生成対象を2クラスに限定した．1次学習ではトラックと鹿の2クラスを用い，2次学習では航空機と猫の2クラスを用いた．どちらも，動物と人工物という視覚的に大きく異なる特徴を持つ2クラスを意図的に選んでいる．1次学習と2次学習で異なるクラスを用いることで，画風やドメインを変える再学習を模擬している．")
P("【要確認：各クラスの使用枚数（全5,000枚／クラスか，一部か），前処理（[−1, 1]への正規化，データ拡張の有無）】")
H2("モデル構成")
P("拡散モデルのノイズ予測ネットワークには，Hugging Faceのdiffusersライブラリ[24]が提供するUNet2DModelを用いた．構成を表5.1に示す．エンコーダはDownBlock2Dと3つのAttnDownBlock2Dからなり，デコーダはその逆順の構成である（図3.1）．クラス埋め込みは2クラスとnull label（CFG用の条件なしラベル）の3種類とした．総パラメータ数は約2,696万である．")
TABLE("U-Netの構成", [
    ["項目", "設定"],
    ["入出力", "3チャネル（RGB），32×32画素【要確認】"],
    ["各解像度のチャネル数", "(64, 128, 256, 256)"],
    ["各ブロックの残差ブロック数", "2（デコーダ側は3）"],
    ["Down blocks", "DownBlock2D, AttnDownBlock2D ×3"],
    ["Up blocks", "AttnUpBlock2D ×3, UpBlock2D"],
    ["Attentionのヘッド次元", "8"],
    ["クラス埋め込み", "3種類（クラス0, クラス1, null label）"],
    ["総パラメータ数", "26,955,651"],
], widths=[60, 90], note="【要確認：構成は 2026-10-06 の透かし入りチェックポイント（watermarked_model.pth）の重みの形から読み取ったもの．論文の実験と同じ構成か確認すること】")
H2("学習の設定")
P("学習の設定を表5.2に示す．拡散過程はT = 1000ステップの線形スケジュールとした．CFGのため，学習時に10%の確率でクラスラベルをnull labelに置き換えた．1次学習・2次学習ともに600エポック学習した．")
TABLE("学習の設定", [
    ["項目", "1次学習", "2次学習"],
    ["データ", "CIFAR-10 トラック・鹿", "CIFAR-10 航空機・猫"],
    ["初期値", "ランダム（スクラッチ）", "1次学習後のモデル"],
    ["エポック数", "600", "600"],
    ["バッチサイズ", "【要確認：64 または 32】", "32"],
    ["学習率", "1×10⁻⁴", "1×10⁻⁵"],
    ["最適化手法", "AdamW[25]（weight decay 1×10⁻⁴）", "同左"],
    ["拡散ステップ数T", "1000（β: 1×10⁻⁴→0.02，線形）", "同左"],
    ["CFGの条件なし学習の確率", "0.1", "0.1"],
    ["生成時のガイダンススケールw", "3.0", "3.0"],
], widths=[50, 52, 48])
H2("電子透かしの設定")
P("透かしの埋め込み位置には，U-Netの出力に最も近い層である，最上段のUpblock内の最後の残差ブロックの2番目の畳み込み層（diffusersにおける up_blocks.3.resnets.2.conv2，64→64チャネル，3×3）を選んだ．この層の重みの数はN = 36,864である．")
P("埋め込み位置を決めるため，予備実験として，この層に加え，その対岸にあたる最上段のDownblock内で最も入力に近い畳み込み層，およびmidblock内の中間の畳み込み層の3か所に透かしを埋め込み比較した．その結果，生成画像の目視での品質，透かしの検出精度ともに大きな差は見られなかった．そこで本研究では，透かしの埋め込みによる出力への影響が最も直接的に現れ，観察しやすいと考えられる出力側の層を対象とした．【要確認：予備実験のデータ（FID・正解率）を載せるか，記述を「観察しやすさ」の理由のみにするか】")
P("透かしの設定を表5.3に示す．1次透かしにはm = 18,000個の重みを用い，2次透かしには残りの18,864個の重みすべてを用いた．どちらもb = 4,096ビットを埋め込んだ．Strided-gradientsでは1つおきに選ぶため，2m = 36,000個の重みが必要であり，対象層の重みの数（36,864個）はこれを満たす．")
TABLE("電子透かしの設定", [
    ["項目", "1次透かし", "2次透かし"],
    ["埋め込み層", "up_blocks.3.resnets.2.conv2", "同左"],
    ["層の重みの数N", "36,864", "36,864"],
    ["使用する重みの数", "18,000（m）", "18,864（N−m，残りすべて）"],
    ["埋め込みビット数b", "4,096", "4,096"],
    ["秘密鍵Xのシード値", "0", "1"],
    ["透かしパターンtのシード値", "123", "124"],
    ["埋め込み強度λ", "【要確認】", "【要確認】"],
    ["重みの選び方", "1次学習の第1エポックの勾配感度で選択", "残りすべて（選択なし）"],
], widths=[52, 52, 46])
H2("評価方法")
P("生成品質の定量評価として，FIDとISを用いた．比較対象として，同じ設定で透かしを埋め込まずに学習したモデル（透かしなし）も評価した．評価は1次学習終了後と2次学習終了後の両方で行い，それぞれその時点の学習データの2クラスを生成対象とした．FIDの実画像側には各学習で用いたクラスの画像を用いた．【要確認：FID・ISの計算に用いた生成画像の枚数（実装では100枚）と実画像の枚数】また，定性評価として生成画像を目視で比較した．")
P("透かしの共存性の評価として，3.4.2項の方法で検出した出力と透かしパターンとの正解率を，1次学習終了後（1次透かし）と2次学習終了後（1次透かし・2次透かし）に計算した．さらに，1次透かしが2次学習の過程でどのように変化するかを調べるため，2次学習中の1次透かしの損失E_R(W_{S₁}, X₁, t₁)を記録した．")

H2("実験結果")
H3("生成品質")
P("1次学習終了後と2次学習終了後の生成品質を表5.4，表5.5に示す．")
TABLE("1次学習終了後の生成品質（トラック・鹿）", [
    ["", "Top-gradients", "Bottom-gradients", "Strided-gradients", "透かしなし"],
    ["FID ↓", "243", "242", "241", "186"],
    ["IS ↑", "4.84", "4.20", "4.51", "3.83"],
], widths=[20, 33, 35, 35, 27])
TABLE("2次学習終了後の生成品質（航空機・猫）", [
    ["", "Top-gradients", "Bottom-gradients", "Strided-gradients", "透かしなし"],
    ["FID ↓", "208", "162", "164", "246"],
    ["IS ↑", "3.75", "4.30", "3.70", "4.23"],
], widths=[20, 33, 35, 35, 27])
P("1次学習終了後（表5.4）では，透かしを持たないモデルがFID 186，IS 3.83であったのに対し，透かしを埋め込んだ3手法はいずれもFIDが241〜243となり，透かしなしより約55〜57悪化した．3手法の間のFIDの差は2以内であり，選択方法による違いはほとんど見られなかった．ISは3手法とも透かしなしより高い値（4.20〜4.84）となった．")
P("2次学習終了後（表5.5）では，透かしなしのモデルのFIDが246と1次学習終了後より悪化した．一方，透かしを埋め込んだモデルではFIDが改善し，Bottom-gradientsで162，Strided-gradientsで164，Top-gradientsで208となり，いずれも透かしなしのモデルを下回った（良好な値となった）．ISは3.70〜4.30の範囲であった．")
P("2次学習終了後の航空機クラスの生成画像の例を図5.1に示す．元のCIFAR-10の画像が32×32画素と低解像度であるため，すべての生成画像で画質は粗いが，目視ではいずれも同程度の粗さであり，透かしの有無や選択方法による明らかな破綻は見られなかった．また，3.1.2項で述べたとおり拡散モデルは確率的なサンプリングを行うため，同じクラスを指定しても生成される航空機の形や背景は毎回異なり，学習データの画像とも完全には一致しない．図5.1の各モデルの生成結果の違いは主にこの確率的なサンプリングによるものであり，画像1枚ずつの見た目の違いから品質の優劣を判断することはできない．")
FIG("image9.png", "2次学習終了後の航空機クラスの生成画像（左から透かしなし，Top-gradients，Bottom-gradients，Strided-gradients）", 150)
P("【要確認：各モデルについて複数枚（例えば各8枚）を並べた図に差し替えると，定性評価としての説得力が上がる】")
H3("透かしの正解率")
P("1次学習終了後の1次透かしの正解率を表5.6に，2次学習終了後の1次透かしと2次透かしの正解率を表5.7に示す．")
TABLE("1次学習終了後の透かしの正解率", [
    ["", "Top-gradients", "Bottom-gradients", "Strided-gradients"],
    ["1次透かし", "100%", "100%", "100%"],
], widths=[30, 38, 40, 40])
TABLE("2次学習終了後の透かしの正解率", [
    ["", "Top-gradients", "Bottom-gradients", "Strided-gradients"],
    ["1次透かし", "100%", "93.48%", "99.32%"],
    ["2次透かし", "100%", "99.85%", "100%"],
], widths=[30, 38, 40, 40])
P("1次学習終了後は，3手法すべてで1次透かしの正解率が100%であり，透かしが完全に埋め込まれた．2次学習終了後は，3手法すべてで1次透かし・2次透かしともに90%以上の正解率を示し，2世代の透かしが共存できることを確認した．選択方法による差を見ると，Top-gradientsでは1次透かしの正解率が100%のまま全く劣化しなかったのに対し，Bottom-gradientsでは100%から93.48%へと6.52ポイント低下した．Strided-gradientsは99.32%で，その中間であった．2次透かしは3手法とも99.85%以上で検出できた．4,096ビットのうち，Bottom-gradientsでは約267ビット，Strided-gradientsでは約28ビットが反転したことになる．")
H3("2次学習中の1次透かしの損失")
P("2次学習中の1次透かしの損失（バイナリクロスエントロピー）の推移を図5.2〜図5.4に示す．2次学習では1次透かしの損失を学習に用いていないため，この損失は再学習によって1次透かしがどれだけ崩れていくかを表す．")
FIG("image12.png", "2次学習中の1次透かしの損失（Top-gradients）", 120)
FIG("image13.png", "2次学習中の1次透かしの損失（Bottom-gradients）", 120)
FIG("image14.png", "2次学習中の1次透かしの損失（Strided-gradients）", 120)
P("【要確認：縦軸の範囲が図ごとに異なり，図5.2は0から始まっていない．3手法を同じ図に対数軸で重ねるか，縦軸を0始まりの線形軸にそろえること．また点の間を曲線で補間せず直線で結ぶこと（指導教員コメント「0から始まる理由」「リニアにする」への対応）】")
P("3手法とも，2次学習が進むにつれて1次透かしの損失は単調に増加した．しかし，その大きさは手法によって大きく異なった．Top-gradientsでは，損失は2次学習開始時の約1.85×10⁻⁵から600エポック後の約1.95×10⁻⁵まで，ごくわずかに増加しただけであった．一方，Strided-gradientsでは約0から約0.015へ，Bottom-gradientsでは約0から約0.23へと増加し，600エポック時点でTop-gradientsとの差はそれぞれ約3桁，約4桁に達した．Bottom-gradientsとStrided-gradientsでは，特に300エポック付近から増加が速くなった．")

# ====================== 第6章 ======================
H1("考察")
H2("多重透かしの共存")
P("実験の結果，GGWEの3つの選択方法すべてにおいて，2次学習後に1次透かし・2次透かしともに90%以上の正解率で検出できた．2次学習では1次透かしの保護処理を一切行っていないにもかかわらず，1次透かしが高い正解率で残ったことは，同じ層の重ならない重みに透かしを割り当てるという単純な構成でも，拡散モデルにおいて2世代の透かしが共存できることを示している．")
P("ただし，正解率が90%台であっても，誤りビットが存在することは来歴の証明において問題となりうる．Bottom-gradientsでは4,096ビット中約267ビットが反転しており，ランダムな一致（50%）とは明確に区別できるものの，世代をさらに重ねた場合に正解率がどこまで低下するかは本実験では検証していない．")
H2("選択方法による再学習耐性の違い")
P("第4章では，本来の勾配が大きい重みに埋め込んだ透かしは再学習で上書きされやすく，勾配が小さい重みに埋め込んだ透かしは保たれやすいという仮説を立てた．しかし実験結果は逆であり，勾配が大きい重みを用いたTop-gradientsで1次透かしが最もよく保たれ（正解率100%，損失の増加もごくわずか），勾配が小さい重みを用いたBottom-gradientsで最も劣化した．勾配の大小が交互に混ざるStrided-gradientsは，正解率・損失ともに両者の中間であった．このように，正解率と損失の推移の両方で，Top ＞ Strided ＞ Bottom という一貫した順序が得られたことから，透かしの再学習耐性は，埋め込む重みの本来の勾配の大きさと関係していると考えられる．")
P("仮説と逆の結果になった理由として，次の可能性が考えられる．【要確認：以下は推察であり，追加実験での検証が必要】")
BUL([
    "透かしの定着の強さの違い：勾配が大きい重みは学習中に大きく動きやすいため，1次学習で透かし損失によっても大きく動かされ，シグモイドの出力が0または1に近い，余裕のある状態まで透かしが埋め込まれた可能性がある．Top-gradientsでは2次学習開始時の1次透かしの損失が約1.85×10⁻⁵と小さい値から始まっており，各ビットが判定の境界（0.5）から十分離れていたため，再学習で多少重みが動いても判定が反転しなかったと考えられる．",
    "勾配の大きい重みの役割の変化：勾配感度は1次学習の第1エポックという学習初期に計測したものである．学習初期に勾配が大きい重みと，学習が進んだ後や別のデータでの再学習で大きく更新される重みが一致するとは限らない．再学習で実際に大きく動いたのが，むしろ1次学習初期に勾配が小さかった重みであった可能性がある．",
    "スケールの違い：勾配が小さい重みは値そのものが小さい，あるいは出力への寄与が小さい可能性があり，再学習による小さな変化でも相対的に大きな影響を受け，透かしの判定が反転しやすかった可能性がある．",
])
P("これらの可能性を切り分けるには，2次学習前後での各重みの変化量を，選択方法ごとのS₁について直接比較する分析や，後続のエポックや2次学習における勾配の分布の変化を調べる分析が必要である．")
H2("仮説の検証")
P("第4章の仮説の前提として，透かし損失は本来の損失と比べて無視できるほど小さく，その寄与は一定であるとした．画像生成への影響については，2次学習後の生成画像に目視で大きな破綻がなかったことから，この前提はある程度成り立っていたと考えられる．一方で，選択方法によって1次透かしの損失の推移が3〜4桁も異なったことから，透かしの埋め込みに対しては，どの重みを選ぶかの影響が強く反映されることが分かった．すなわち，透かしの勾配は本来の勾配に対して小さくとも，その効き方は埋め込む重みの性質によって大きく変わる．この点は，勾配に着目して重みを選ぶことに意味があることを示している．")
H2("生成品質への影響")
P("1次学習終了後，透かしを埋め込んだ3手法のFIDは透かしなしより約55〜57悪化した．これは，透かし損失を加えることで重みの自由度の一部が透かしのために使われ，モデルの出力分布が訓練データの分布からわずかに離れたためと考えられ，透かしの埋め込みと生成品質の間にトレードオフが存在することを示している．3手法の間のFIDの差は小さく，1次学習終了時点では，どの重みを選ぶかは生成品質にほとんど影響しなかった．")
P("2次学習終了後には，透かしなしのモデルのFIDが悪化し，透かしを埋め込んだモデルのFIDが改善するという逆転が見られた．この原因について，透かしの定着した重みが再学習の更新から迂回され，生成機能が保護されたという解釈も考えられるが，本実験の結果だけからは断定できない．【要確認：次の点を確認してから解釈を書くこと】FIDの計算に用いた生成画像の枚数が少ない場合，FIDは大きく偏り，また同じモデルでも乱数によって値がばらつく．本研究の実装ではFIDを100枚の生成画像で計算しており【要確認】，この枚数ではモデル間の数十程度の差が乱数のばらつきの範囲に含まれる可能性がある．各モデルについて乱数を変えて複数回評価し，ばらつきの大きさを示す必要がある．")
H2("既存研究との比較")
P("CIFAR-10における代表的な拡散モデルの性能として，DDPM[1]は学習データ全体（10クラス・50,000枚）を用い，50,000枚の生成画像でFID 3.17，IS 9.46を報告している．本研究のFID（162〜246）やIS（3.70〜4.84）はこれと大きく異なるが，両者は直接比較できない．本研究では，(1)2クラスのみを学習・生成している，(2)FIDの計算に用いた生成画像の枚数が少ない【要確認】，(3)実画像側も2クラスに限られている，という点で評価条件が異なるためである．特に(2)によりFIDは大きく偏り，(1)によりISの多様性の項は小さくなる．本研究のFID・ISは，同じ条件で学習・評価した透かしなしのモデルとの相対比較として解釈すべきである．")
H2("本研究の限界")
BUL([
    "解像度とデータ：32×32画素の低解像度画像の2クラスのみで検証しており，高解像度の画像や多クラスの生成で同様の結果が得られるかは未検証である．",
    "世代数：検証は2世代までであり，3世代以上透かしを重ねた場合の共存性は未検証である．",
    "埋め込み層：埋め込み先は出力に最も近い畳み込み層1つに限定している．",
    "勾配の計測時期：勾配感度は1次学習の第1エポックのみで計測しており，後続のエポックや再学習での勾配の変化は考慮していない．",
    "評価の統計的信頼性：各条件の学習は1回ずつであり，FIDも少数の生成画像で計算しているため，結果のばらつきを評価できていない．",
    "攻撃への耐性：再学習以外の攻撃（枝刈り，量子化，透かしの上書きを狙った攻撃など）に対する耐性は評価していない．",
])

# ====================== 第7章 ======================
H1("結論")
H2("まとめ")
P("本研究では，拡散モデルの電子透かしにおいて，複数世代にわたる透かしの共存と世代管理を目的として，学習中の勾配の大きさに基づいて透かしを埋め込む重みを選択するGGWEを提案した．内田方式の電子透かしをクラス条件付き拡散モデルのU-Netに適用し，1次学習の第1エポックで計測した勾配感度に基づくTop-gradients，Bottom-gradients，Strided-gradientsの3つの選択方法を比較した．")
P("CIFAR-10の2クラスで1次学習を行い，別の2クラスで再学習する実験の結果，3つの選択方法すべてで2次学習後の1次透かしの正解率は90%以上，2次透かしは99.85%以上となり，2世代の透かしが共存することを確認した．特にTop-gradientsでは，1次透かしの保護処理を行わずに再学習しても，1次透かしの正解率は100%を維持し，1次透かしの損失は他の手法より3〜4桁小さく推移した．この結果は，勾配の大きい重みに埋め込んだ透かしは再学習で失われやすいという当初の仮説に反しており，本来の学習勾配の違いによって透かしの再学習耐性が変化することを示した．一方，透かしの埋め込みによって1次学習後のFIDは悪化し，生成品質とのトレードオフが存在することも確認した．")
H2("今後の課題")
BUL([
    "高解像度データセットでの検証：256×256画素のLSUNなど，より高解像度で多様なデータセットにおいて同様の傾向が得られるかを検証する．",
    "埋め込み位置の検討：U-Net内の他の層（Downblock，midblock，Attention層など）にGGWEで埋め込んだ場合の生成品質と透かしの耐性を調べる．",
    "勾配の時間変化の調査：1次学習の後続のエポックや2次学習で勾配の分布がどのように変化するかを調べ，仮説と逆の結果になった理由を明らかにする．",
    "3世代以上への拡張：透かしを3世代以上重ねた場合の共存性と，世代ごとの重みの割り当て方を検討する．",
    "評価の信頼性向上：十分な枚数の生成画像でFIDを計算し，乱数を変えた複数回の実験で結果のばらつきを示す．",
])

# ====================== 謝辞・参考文献 ======================
H1u("謝辞")
P("【要確認：謝辞を記入】本研究を進めるにあたり，終始ご指導いただいた指導教員の酒澤茂之先生に深く感謝いたします．")
H1u("参考文献")
refs = [
    'J. Ho, A. Jain, and P. Abbeel, "Denoising Diffusion Probabilistic Models," in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020.',
    'J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan, and S. Ganguli, "Deep Unsupervised Learning using Nonequilibrium Thermodynamics," in Proc. International Conference on Machine Learning (ICML), 2015.',
    'Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole, "Score-Based Generative Modeling through Stochastic Differential Equations," in Proc. International Conference on Learning Representations (ICLR), 2021.',
    'P. Dhariwal and A. Nichol, "Diffusion Models Beat GANs on Image Synthesis," in Advances in Neural Information Processing Systems (NeurIPS), vol. 34, 2021.',
    'R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, "High-Resolution Image Synthesis with Latent Diffusion Models," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.',
    'Z. Kong, W. Ping, J. Huang, K. Zhao, and B. Catanzaro, "DiffWave: A Versatile Diffusion Model for Audio Synthesis," in Proc. International Conference on Learning Representations (ICLR), 2021 (arXiv:2009.09761).',
    'J. Ho and T. Salimans, "Classifier-Free Diffusion Guidance," NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications, arXiv:2207.12598, 2022.',
    'O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in Proc. Medical Image Computing and Computer-Assisted Intervention (MICCAI), 2015.',
    'Y. Uchida, Y. Nagai, S. Sakazawa, and S. Satoh, "Embedding Watermarks into Deep Neural Networks," in Proc. ACM International Conference on Multimedia Retrieval (ICMR), pp. 269–277, 2017.',
    'B. D. Rouhani, H. Chen, and F. Koushanfar, "DeepSigns: An End-to-End Watermarking Framework for Ownership Protection of Deep Neural Networks," in Proc. ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), 2019.',
    'Y. Adi, C. Baum, M. Cisse, B. Pinkas, and J. Keshet, "Turning Your Weakness Into a Strength: Watermarking Deep Neural Networks by Backdooring," in Proc. USENIX Security Symposium, 2018.',
    'H. Li, E. Wenger, S. Shan, B. Y. Zhao, and H. Zheng, "Piracy Resistant Watermarks for Deep Neural Networks," arXiv:1910.01226, 2019.',
    'Y. Liu, Z. Li, M. Backes, Y. Shen, and Y. Zhang, "Watermarking Diffusion Model," arXiv:2305.12502, 2023.',
    'Z. Wang et al., "SleeperMark: Towards Robust Watermark against Fine-Tuning Text-to-image Diffusion Models," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025.',
    'P. Fernandez, G. Couairon, H. Jégou, M. Douze, and T. Furon, "The Stable Signature: Rooting Watermarks in Latent Diffusion Models," in Proc. IEEE/CVF International Conference on Computer Vision (ICCV), 2023.',
    'Y. Wen, J. Kirchenbauer, J. Geiping, and T. Goldstein, "Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust," in Advances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023.',
    '古川 竜 他, "電子透かしを用いた深層ニューラルネットワークの世代管理に関する実験的評価," 電子情報通信学会技術研究報告, vol. 124, no. 414, EMM2024-117, pp. 1–3, 2025年3月.【要確認：和文題目・著者名】',
    'J. Kirkpatrick et al., "Overcoming Catastrophic Forgetting in Neural Networks," Proceedings of the National Academy of Sciences (PNAS), vol. 114, no. 13, pp. 3521–3526, 2017.',
    'N. Lee, T. Ajanthan, and P. H. S. Torr, "SNIP: Single-shot Network Pruning based on Connection Sensitivity," in Proc. International Conference on Learning Representations (ICLR), 2019.',
    'M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium," in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017.',
    'T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen, "Improved Techniques for Training GANs," in Advances in Neural Information Processing Systems (NeurIPS), vol. 29, 2016.',
    'C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception Architecture for Computer Vision," in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.',
    'A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Technical Report, University of Toronto, 2009.',
    'P. von Platen et al., "Diffusers: State-of-the-art Diffusion Models," GitHub repository, https://github.com/huggingface/diffusers, 2022. / Hugging Face, "UNet2DModel," https://huggingface.co/docs/diffusers/api/models/unet2d.',
    'I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in Proc. International Conference on Learning Representations (ICLR), 2019.',
    'M. McCloskey and N. J. Cohen, "Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem," Psychology of Learning and Motivation, vol. 24, pp. 109–165, 1989.',
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Mm(9); p.paragraph_format.first_line_indent = Mm(-9)
    p.paragraph_format.line_spacing = 1.2; p.paragraph_format.space_after = Pt(3)
    runs(p, f"[{i}]\t{r}", size=9.5)

# ページ番号（フッター中央）
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run()
for typ, txt in (("begin", None), (None, "PAGE"), ("separate", None), ("end", None)):
    if typ:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    r._r.append(e)
sec.different_first_page_header_footer = True

# 開いたときにフィールド（目次）を更新するよう指示
upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
doc.settings.element.append(upd)
doc.save(OUT)
print("saved", OUT)

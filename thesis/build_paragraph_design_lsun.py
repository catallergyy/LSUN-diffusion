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
set_text(date, "2026年12月8日")
set_text(name, "中尾　匡芳")

TODO = re.compile(r"(【(?:要確認|要検討|未定|想定)[^】]*】)")


CITED = []


def add(text, style="Normal", indent=True):
    CITED.append(text)
    p = doc.add_paragraph(style=style)
    if style == "Normal" and indent:
        p.paragraph_format.first_line_indent = Pt(10.5)
    for part in TODO.split(text):
        if not part:
            continue
        r = p.add_run(part)
        if TODO.fullmatch(part):
            r.font.highlight_color = WD_COLOR_INDEX.TURQUOISE if part[1:3] in ("未定", "想定") else WD_COLOR_INDEX.YELLOW
    return p


def H1(t): add(t, "Heading 1")
def H2(t): add(t, "Heading 2")


def paras_(*items):
    for i, t in enumerate(items):
        add(f"{'①②③④⑤⑥⑦⑧⑨'[i]} {t}")



add("（凡例）①②…は節の中の段落の順番．1段落＝1行で，その段落に書く内容だけを書く．【n】は参考文献の番号．"
    "黄色の【要確認】【要検討】は書く前に確かめる・決める点．水色の【未定】【想定】は実験がまだで，結果が出たら書き換える点．", indent=False)
add("（方針）主実験をLSUN（256×256，bedroom・cat）で行う．CIFAR-10の結果（WIFS投稿）は4章の予備実験として短く載せる．", indent=False)

H1("1. 緒論（2ページ）")
H2("1.1 研究背景")
paras_(
    "拡散モデルが画像・音声などの生成で急速に発展し，高解像度の画像を生成できるようになっている【@ddpm】【@dhariwal】【@ldm】．",
    "学習済みモデルを再学習して派生モデルを作る開発が普及し（DreamBooth【@dreambooth】，LoRA【@lora】など），派生の連鎖が木構造になる．この連鎖を「世代」と定義する．",
    "DNNには出自を証明する仕組みがなく，出所の不確かなモデルの利用が著作権・セキュリティ上の問題になっている．",
    "対策として，重みに透かしを埋め込みモデル自身に出自を証明させる内田方式がある【@uchida】．",
)
H2("1.2 研究課題")
paras_(
    "拡散モデルは画風適応などで頻繁に再学習され，最新世代の来歴の証明には中間世代の透かしも必要になる（図1.1 世代と透かしの共存）．",
    "既存研究は単一の透かしの頑健性が中心で，複数の透かしの共存・世代管理は扱われていない．課題は「透かし同士の干渉」と「生成品質の劣化」の2点．",
    "筆者らはCIFAR-10（32×32）で手法を検証したが，実用的な解像度のモデルで同じ結果になるかは分かっていない．",
)
H2("1.3 研究目的と本論文の構成")
paras_(
    "目的は再学習を経ても前の世代の透かしが残る埋め込み方法の確立であり，勾配に着目した重み選択GGWEを提案し，256×256のLSUNで検証する．",
    "対象範囲：正規の利用者による通常の再学習を想定し，その後も透かしが残ることを「再学習耐性」と定義する．悪意のある除去攻撃は対象外とする．",
    "本研究の貢献（GGWEと3つの選択方法，高解像度の拡散モデルでの2世代の共存の検証，選択方法と再学習耐性の関係）をまとめる．【想定：結果に合わせて書き直す】",
    "本論文の2章では～，3章では～を記す（構成）．",
)

H1("2. 従来の研究（4ページ）")
H2("2.1 DNNモデルに対する電子透かし")
paras_(
    "モデルの透かしはブラックボックス型とホワイトボックス型に分かれる（サーベイ【@boenisch】【@li_survey】）．ブラックボックス型の例と長所・短所【@adi】．",
    "ホワイトボックス型の例として内田方式【@uchida】とDeepSigns【@deepsigns】．重みが公開され再学習される前提ではホワイトボックス型が適する．",
)
H2("2.2 拡散モデルに対する電子透かし")
paras_(
    "Liuらは鍵となる文字列と透かし画像を組にして学習させ，鍵の入力で透かしを出力させた【@liu】．複数透かしは未検証．",
    "SleeperMarkは再学習後も出力画像から透かしを復元できるが，単一の権利者を想定している【@sleepermark】．",
    "生成画像に透かしを入れる手法（Stable Signature【@stablesig】，Tree-Ring【@treering】，Gaussian Shading【@gshading】）は画像の出所が目的で，モデルの世代管理とは対象が違う．",
    "重みに情報を持たせる手法としてWOUAF（利用者ごとの重み変調で生成画像から利用者を識別）【@wouaf】やAquaLoRA（LoRAに透かしを入れるホワイトボックス型）【@aqualora】があるが，いずれも1世代の権利者・利用者の識別が対象．",
    "拡散モデル以前の生成モデルでは，GANの所有権保護の枠組みがある【@ong】．",
)
H2("2.3 再学習耐性と多重透かし")
paras_(
    "再学習で重みが変わると既存の透かしは弱まりうる．さらに内田方式では，新しい透かしの上書きで元の透かしが失われうる【@wang_attack】．世代ごとに透かしを追加するには，透かし同士の共存が必要になる．",
    "Liらは性能に影響しない重みを探して埋め込み，再学習による破滅的忘却【@mccloskey】を防いだが，単一の透かしのみが対象【@li_piracy】．",
    "勾配などから重みの重要度を推定する研究（EWC【@ewc】，SNIP【@snip】）があり，本研究で勾配に着目する着想の背景になる．",
    "古川らはDNN分類モデルで多重透かしと世代管理を検討したが【@furukawa】，拡散モデルでは検証されていない．",
)
H2("2.4 従来方式の問題点")
paras_(
    "関連研究を表2.1（対象モデル・方式・再学習耐性・多重透かし）で整理する．",
    "問題点1：拡散モデルで複数世代の透かしの共存を扱った研究がない．問題点2：埋め込む重みの選び方が再学習耐性にどう効くか分かっていない．",
    "本研究は2つの問題点を，GGWEによる重み選択と高解像度の2世代の学習実験で扱い，6章で解決できたかを確認する．",
)

H1("3. 基礎技術（7ページ）")
H2("3.1 拡散モデル（DDPM）")
paras_(
    "拡散モデルは，画像に少しずつノイズを加えて壊す拡散過程と，その逆にノイズを取り除いて画像に戻す逆過程からなる生成モデルである【@ddpm】．学習するのは逆過程で，ノイズを加えた画像から，加えたノイズを予測する．学習後は純粋なノイズから新しい画像を生成できる（図3.1 拡散過程と逆過程）．",
    "拡散過程の式（xₜ＝√ᾱₜx₀＋√(1−ᾱₜ)ε）と，ノイズの強さを決める線形スケジュール，T＝1000．",
    "学習はノイズの予測であり，予測と実際のノイズの二乗誤差を「本来の損失E₀」と定義する（式）．",
    "生成はx_Tからx₀まで少しずつノイズを除去する．最初のノイズが毎回違うため，同じクラスでも違う画像になる．",
)
H2("3.2 ノイズスケジュールと初期ノイズ")
paras_(
    "線形スケジュールでは最後の時刻にも元画像が√ᾱ_T＝0.0064倍残り，学習と生成で条件がずれる【@lin】．このずれは生成画像の色の偏りとして現れる．",
    "対策にはzero terminal SNRとv-prediction【@progdist】で学習し直す方法がある．本研究では比較の結果（5.3節），生成時に初期ノイズの色ごとの平均を0にする方法を用いる．",
)
H2("3.3 高速なサンプリング（DPM-Solver++）")
paras_(
    "1000ステップの生成は遅いため，少ないステップで生成できるDPM-Solver++を使う【@dpmpp】．本研究では25ステップ．",
)
H2("3.4 U-Net")
paras_(
    "拡散モデルでノイズを予測するネットワークにはU-Netを用いる【@unet】．入力と出力が同じ大きさで，ノイズを加えた画像から同じ大きさのノイズを予測する用途に合う．",
    "構造：画像を縮小して全体の特徴を捉えるエンコーダ，元の大きさに戻すデコーダ，細部の情報を渡すスキップ接続からなる（図3.2 本研究のU-Netの構成）．",
    "本研究での構成：diffusersのUNet2DModel【@diffusers】を用いる．6段，128〜512チャネル，約1.14億パラメータ．透かしは最後のアップブロックの畳み込み層（重み147,456個）に埋め込む．",
)
H2("3.5 クラス条件付き生成とCFG")
paras_(
    "指定したクラスの画像を生成するため，クラスラベルを条件としてU-Netに与える．CFGは，そのクラスらしさをさらに強める方法である【@cfg】．",
    "仕組み：学習時にラベルを一定の確率で「条件なし」（null label）に置き換え，条件あり・なしの両方の予測を1つのモデルで学習する．生成時は ε̃＝ε_なし＋s(ε_あり−ε_なし) を用いる（式）．",
    "ガイダンススケールsを大きくするとクラスらしさが増し，多様性が減る．本研究では置き換えの確率を10%，s＝5.0とする．",
)
H2("3.6 内田方式の電子透かし")
paras_(
    "内田方式は，モデルの所有権を示すビット列を，学習しながら重みに埋め込む方式である【@uchida】．検出には重みと秘密鍵を使う（ホワイトボックス型）．",
    "埋め込み：重みW（1×m）と秘密鍵X（m×b）からσ(WX)を計算し，透かしパターンとのBCEを透かし損失E_Rとする（図3.3，式）．",
    "全体の損失E＝E₀＋λE_Rを最小化する．λは透かしの強さで，大きいほど埋め込みやすいが，生成品質に影響しうる．",
    "検出：同じ鍵でσ(WX)を計算し，0.5を境に0/1を判定する．正解率100%は完全な検出，約50%は透かしがない状態（偶然の一致）を表す．",
    "本研究での使い方：内田方式はフィルタ方向に平均した重みを使うが，本研究は勾配で選んだ個々の重みを使う（4章）．鍵と透かしパターンはシード値を固定した乱数で作る．",
)
H2("3.7 評価指標")
paras_(
    "本研究は，生成品質と透かしの残り具合の2つを評価する．",
    "生成品質：FIDは，生成画像と実画像の特徴量の分布の距離で，小さいほど良い（式）【@fid】．値は生成枚数と参照画像で変わるため，同じ条件同士で比べる．参照には学習に使わない画像を用いる．",
    "透かし：正解率（正しく検出できたビットの割合）を用い，2次学習の後に1次・2次の両方を測る．正解率が同じ場合は，透かし損失E_Rで余裕の大きさを比べる．",
)

H1("4. 提案方式（6ページ）")
H2("4.1 概要と問題設定")
paras_(
    "1次学習で1次透かし，2次学習（再学習）で2次透かしを埋め込む．2次学習では1次透かしを保護しない現実的な設定とする．",
    "1次透かしには同じ層のm個の重みS₁を使い，2次透かしには同じ層の残りの重みすべて（N−m個）を使う．問題は「S₁をどう選べば再学習後も残るか」．",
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
    "2次透かしは選択方法によらず同じ層の残りの重みすべてを使う．3つの方法の違いは1次透かしの位置だけであることを明記する．",
)
H2("4.5 提案方式の手順")
paras_(
    "手順1〜5（勾配の計測→S₁の決定→1次透かしの埋め込み→2次学習で同じ層の残りの重みすべてに埋め込み→検出）をまとめる．",
)
H2("4.6 予備実験（CIFAR-10）")
paras_(
    "設定：CIFAR-10の2クラス（トラック・鹿→航空機・猫），32×32，対象層の重み36,864個，m＝18,000，b＝4,096，600エポック．",
    "結果：2次学習後の1次透かしはTop 100%，Bottom 93.48%，Strided 99.32%，2次透かしは99.85%以上で，2世代が共存した（表4.1）．",
    "1次透かしの損失はTopが他より3〜4桁小さく，仮説と逆の傾向だった．これを高解像度で確かめることが5章の目的になる．",
)

H1("5. 実験（10ページ）")
H2("5.1 実験方法")
paras_(
    "目的は，256×256の拡散モデルでの共存性（2次学習後の両透かしの正解率）と生成品質（透かしなしとのFIDの差）の評価．",
    "流れ：1次学習（bedroom・cat）→2次学習（church_outdoor・dog）．別データで再学習してドメインの変化を模擬する．条件は3つの選択方法と透かしなし（λ＝0）の4つ．",
    "比較の公平さ：3つの選択方法は，同じ第1エポック（λ＝0，勾配の計測）の続きから学習し，違いを1次透かしの位置だけにする．",
)
H2("5.2 用いるデータ")
paras_(
    "LSUN【@lsun】の4クラス．1次学習はbedroom・cat，2次学習はchurch_outdoor・dog．256×256にそろえ，学習では左右反転でデータを増やす．",
    "cat・dog・church_outdoorには文字入りの画像や人物など不適切な画像が混ざるため，CLIP【@clip】で「そのクラスの写真らしさ」の点数を付け，重複（類似度0.97以上）を除いて上位15,000枚を選んだ（表5.1 選別前後の枚数）．",
    "枚数：各クラス学習用1万枚，FIDの参照用（学習に使わない）5,000枚．選別した3クラスは上位15,000枚をランダムに分け，bedroomは同じ配布元から続けて取得し，学習用と参照用の分布をそろえた．",
)
H2("5.3 ベースモデルの構築（透かしなし）")
paras_(
    "モデル構成（表5.2：6段のU-Net，チャネル数(128,128,256,256,512,512)，Attentionは16×16と中間ブロックのみ，約1.14億パラメータ）と，CIFAR-10版からの変更点．",
    "予備検討（各クラス500枚，600エポック）での生成品質の改善（表5.3）：最初のFID 144.2→CFGの調整（最良はスケール6付近で127.7）→左右反転で120.6．※参照は学習画像1,000枚なので，本実験のFIDとは比べられない．",
    "色の偏り（画像全体がピンクや青に寄る）の原因：初期ノイズの色ごとの平均を元画像の色として読んでいた（相関0.97）．生成時に平均を0にするとFIDは118.9→91.7．",
    "zero terminal SNRで学習し直すとFIDは140.5で，改善しなかった（平均を0にしても146.2）．CFGの補正を入れていない影響も考えられる．そこで，通常の学習と，生成時に初期ノイズの平均を0にする方法を採用した．",
    "本実験の学習設定（表5.4：バッチ16，AdamW，学習率1e-4，bf16，EMA 0.9995，DGX Spark（GB10））．1次学習は2万枚・30エポック（37,500ステップ，約21時間），2次学習は15エポック（約11時間）．ステップ数は予備検討の600エポック（約37,800ステップ）とほぼ同じ．",
)
H2("5.4 透かしの設定")
paras_(
    "透かし設定（表5.5：層up_blocks.5.resnets.2.conv2，N＝147,456，1次透かしm＝72,000（CIFAR-10と同じく層の約半分），2次透かしは残り75,456個すべて，b＝4,096，λ＝0.01，シード値）．",
    "λの決定：Topで0.01と0.1を4エポックまで比べた．どちらも埋め込み開始から1エポックで正解率100%，本来の損失E₀もλ＝0とほぼ同じだったため，生成品質への影響がより小さいと考えられる0.01を選んだ．",
    "埋め込み層の選定理由（出力に近い畳み込み層）とCIFAR-10の予備実験との対応．",
    "2次学習は，1次学習後のEMA重み（生成に使う重み）から始める．1次透かしは保護せず，2次透かしを第1エポックから埋め込む．",
)
H2("5.5 評価方法")
paras_(
    "FID：生成枚数は1次学習後2,000枚，2次学習後1,000枚（DPM-Solver++ 25ステップ，CFGスケール5.0，初期ノイズの平均0，EMA重み）．参照は学習に使わない2クラス計1万枚．枚数とクラスが違うため，1次と2次の値は直接比べない．",
    "FIDのばらつき：透かしなしの1次学習をもう1回行い，学習し直したときの差を調べる．【未定：結果】",
    "正解率：1次学習後（1次透かし）と2次学習後（1次・2次透かし）．2次学習中は，1次透かしの正解率と透かし損失E_Rをエポックごとに記録する．",
)
H2("5.6 実験結果")
paras_(
    "1次学習後の生成品質（表5.6）：FIDは透かしなし58.5，Top 71.9，Bottom・Strided【未定】．",
    "2次学習後の生成品質（表5.7）：FIDはTop 72.4，Bottom・Strided・透かしなし【未定】．",
    "生成画像（図5.1）：各モデルの1次（bedroom・cat）と2次（church_outdoor・dog）を数枚ずつ並べる．【未定】",
    "透かしの正解率（表5.8，表5.9）：Topは1次学習後の1次透かし，2次学習後の1次・2次透かしがすべて100%．Bottom・Strided【未定】．",
    "2次学習中の1次透かしの損失（図5.2：3方法を同じ軸の1枚に重ねる）：Topは8.0×10⁻⁵→1.1×10⁻⁴とわずかに増えた．Bottom・Strided【未定】．",
)

H1("6. 考察（5ページ）")
H2("6.1 提案方式の効果")
paras_(
    "高解像度でも保護処理なしで2世代の透かしが共存したか（2.4の問題点1への答え）．【想定：CIFAR-10と同じく90%以上】",
    "選択方法による再学習耐性の順序がCIFAR-10（Top＞Strided＞Bottom）と同じか（問題点2への答え）．【未定】",
)
H2("6.2 解像度・モデル規模による違い")
paras_(
    "CIFAR-10（32×32，約2,700万パラメータ）とLSUN（256×256，約1.14億パラメータ）で結果を比べ，違いがあればその理由を考える．【未定】",
)
H2("6.3 仮説と逆になった理由")
paras_(
    "4.2の仮説（勾配の小さい重みの透かしほど残る）と逆の結果になったことを示す．【想定：LSUNでも同じなら】",
    "考えられる理由（透かしの定着の強さ，学習初期の勾配と再学習時の更新のずれ，重みのスケール）と，2次学習の前後での重みの変化量による確認．【未定】",
)
H2("6.4 生成品質への影響")
paras_(
    "透かしの埋め込みによるFIDの悪化の大きさと，選択方法による違い．【未定】",
    "既存研究のLSUNのFIDと直接比較できない理由（2クラス，学習枚数，選別したcat画像，参照画像の違い）．",
)
H2("6.5 本研究の限界と今後への洞察")
paras_(
    "限界：2クラスのみ，2世代まで，埋め込み層は1つ，勾配は第1エポックのみ，悪意のある除去攻撃への耐性は対象外．【要確認：最終的な実験範囲に合わせる】",
    "今後：3世代以上への拡張，他の層への埋め込み，勾配の時間変化の調査，text-to-imageなど大規模モデルへの適用．",
)

H1("7. 結論（1ページ）")
paras_(
    "扱った問題（拡散モデルの多重透かしと世代管理）と提案方式GGWEの概要．",
    "実験結果のまとめ（CIFAR-10の予備実験とLSUNの本実験での共存性と選択方法による耐性の違い，生成品質）．【未定】",
    "今後の課題．",
)

H1("謝辞")
add("本研究を進めるにあたってご指導いただいた酒澤茂之教授に厚く感謝申し上げます．【要確認：所属・文面】")

H1("参考文献")
REFS = {
    'ddpm': 'J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS, 2020.',
    'dhariwal': 'P. Dhariwal, A. Nichol, "Diffusion Models Beat GANs on Image Synthesis", NeurIPS, 2021.',
    'ldm': 'R. Rombach, et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR, 2022.',
    'uchida': 'Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh, "Embedding Watermarks into Deep Neural Networks", ACM ICMR, pp.269-277, 2017.',
    'adi': 'Y. Adi, et al., "Turning Your Weakness Into a Strength: Watermarking Deep Neural Networks by Backdooring", USENIX Security, 2018.',
    'deepsigns': 'B. D. Rouhani, H. Chen, F. Koushanfar, "DeepSigns: An End-to-End Watermarking Framework for Ownership Protection of Deep Neural Networks", ASPLOS, 2019.',
    'liu': 'Y. Liu, et al., "Watermarking Diffusion Model", arXiv:2305.12502, 2023.',
    'sleepermark': 'Z. Wang, et al., "SleeperMark: Towards Robust Watermark against Fine-Tuning Text-to-image Diffusion Models", CVPR, 2025.',
    'stablesig': 'P. Fernandez, et al., "The Stable Signature: Rooting Watermarks in Latent Diffusion Models", ICCV, 2023.',
    'treering': 'Y. Wen, et al., "Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust", NeurIPS, 2023.',
    'li_piracy': 'H. Li, et al., "Piracy Resistant Watermarks for Deep Neural Networks", arXiv:1910.01226, 2019.',
    'mccloskey': 'M. McCloskey, N. J. Cohen, "Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem", Psychology of Learning and Motivation, vol.24, 1989.',
    'ewc': 'J. Kirkpatrick, et al., "Overcoming Catastrophic Forgetting in Neural Networks", PNAS, vol.114, no.13, 2017.',
    'snip': 'N. Lee, T. Ajanthan, P. H. S. Torr, "SNIP: Single-shot Network Pruning based on Connection Sensitivity", ICLR, 2019.',
    'furukawa': '古川 竜, 他, 「電子透かしを用いた深層ニューラルネットワークの世代管理に関する実験的評価」, 信学技報, vol.124, no.414, EMM2024-117, pp.1-3, 2025.【要確認：題目・著者】',
    'lin': 'S. Lin, B. Liu, J. Li, X. Yang, "Common Diffusion Noise Schedules and Sample Steps are Flawed", WACV, 2024.',
    'progdist': 'T. Salimans, J. Ho, "Progressive Distillation for Fast Sampling of Diffusion Models", ICLR, 2022.',
    'dpmpp': 'C. Lu, et al., "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models", arXiv:2211.01095, 2022.',
    'unet': 'O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI, 2015.',
    'diffusers': 'Hugging Face, "Diffusers: UNet2DModel", https://huggingface.co/docs/diffusers/api/models/unet2d',
    'cfg': 'J. Ho, T. Salimans, "Classifier-Free Diffusion Guidance", arXiv:2207.12598, 2022.',
    'fid': 'M. Heusel, et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium", NeurIPS, 2017.',
    'lsun': 'F. Yu, et al., "LSUN: Construction of a Large-scale Image Dataset using Deep Learning with Humans in the Loop", arXiv:1506.03365, 2015.',
    'clip': 'A. Radford, et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML, 2021.',
    'dreambooth': 'N. Ruiz, Y. Li, V. Jampani, Y. Pritch, M. Rubinstein, K. Aberman, "DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation", CVPR, pp.22500-22510, 2023.',
    'lora': 'E. J. Hu, et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR, 2022.',
    'boenisch': 'F. Boenisch, "A Systematic Review on Model Watermarking for Neural Networks", Frontiers in Big Data, vol.4, 729663, 2021.',
    'li_survey': 'Y. Li, H. Wang, M. Barni, "A Survey of Deep Neural Network Watermarking Techniques", Neurocomputing, vol.461, pp.171-193, 2021.',
    'wang_attack': 'T. Wang, F. Kerschbaum, "Attacks on Digital Watermarks for Deep Neural Networks", IEEE ICASSP, pp.2622-2626, 2019.',
    'ong': 'D. S. Ong, C. S. Chan, K. W. Ng, L. Fan, Q. Yang, "Protecting Intellectual Property of Generative Adversarial Networks from Ambiguity Attacks", CVPR, pp.3630-3639, 2021.',
    'wouaf': 'C. Kim, K. Min, M. Patel, S. Cheng, Y. Yang, "WOUAF: Weight Modulation for User Attribution and Fingerprinting in Text-to-Image Diffusion Models", CVPR, pp.8974-8983, 2024.',
    'aqualora': 'W. Feng, et al., "AquaLoRA: Toward White-box Protection for Customized Stable Diffusion Models via Watermark LoRA", ICML, PMLR vol.235, pp.13423-13444, 2024.',
    'gshading': 'Z. Yang, K. Zeng, K. Chen, H. Fang, W. Zhang, N. Yu, "Gaussian Shading: Provable Performance-Lossless Image Watermarking for Diffusion Models", CVPR, pp.12162-12171, 2024.',
}
# 本文で最初に出てきた順に番号を振る
order = []
for t in CITED:
    for k in re.findall(r"@([a-z_]+)", t):
        if k not in order:
            order.append(k)
unused = [k for k in REFS if k not in order]
assert not unused, f"本文で引用していない文献: {unused}"
for k in order:
    p = add(REFS[k], "List Paragraph")
    if num_pr is not None:
        p._p.get_or_add_pPr().insert(0, copy.deepcopy(num_pr))

H1("付録")
add("学習・透かし埋め込み・検出・画像選別（CLIP）のプログラム（必ずしも載せなくてよい）．")
H1("概要")
add("<ここまで書き上げた後，最後に書く．論文の先頭に置く．>")

num = {k: i + 1 for i, k in enumerate(order)}
for para in doc.paragraphs:
    for r in para.runs:
        if "@" in r.text:
            r.text = re.sub(r"【@([a-z_]+)】", lambda m: f"【{num[m.group(1)]}】", r.text)
doc.save(OUT)
print("saved", OUT)

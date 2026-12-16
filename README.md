# GPU 解剖ノート（gpu-kaibou）

Triton の短いカーネル（足し算・ポインタ追い・softmax・行列積・FlashAttention）を、コンパイルの各段（TTIR → TTGIR → LLVM IR → PTX → SASS）と RTX 5070 での実測で読み、GPU のアーキテクチャを理解するサイト。

- 公開: https://gpu-kaibou.web.app （Firebase `fukuoka-cs-study` の Hosting サイト `gpu-kaibou`、相乗り）
- 教材の元は `~/ai_read_book`（PMPP 第 5 版、PTX ISA 8.7、CUDA C++ Programming Guide 13.4、Blackwell ホワイトペーパー、Jia ほか）。本の文は載せず、節の名前と番号だけを書く。

## 作り

- `src/<slug>.html` … 本文。先頭の `<!--title: …-->` `<!--desc: …-->`。`{{v:名前}}` は `data/facts.json`、`{{chart:名前}}` は `data/charts.json` の図
- `build.py` … `src` → `public`（ナビ・前後・足、最後に ops の seo.py。`--no-seo` で飛ばす）
- `tools/kernels.py` … カーネル 5 本（＋読むだけの 2 本）
- `tools/dump.py` … GPU を使わずに sm_120（と sm_80・89・90）向けにコンパイルし、各段を `data/ir/` に書く（`data/ir/summary.json` にレジスタ・共有メモリ・命令の数）
- `tools/measure.py` … RTX 5070 での計測。段ごとに `data/bench/<段>.json`。済んだ段は飛ばす
- `tools/run_gpu.sh` … GPU が 2 分空いたら measure.py を回し、研究の実験（vla-bench など）や sm120-ci が始まったら 5 秒以内に止めて待つ。06:20〜12:00 は回さない
- `tools/facts.py` … bench と ir から facts.json・charts.json（mm_cfg・stages は `*_run*.json` も合わせて 3 回の中央値。回ごとに 5〜10% ぶれる）
- `tools/stages_sass.py` … 行列積を段数 1〜3 でコンパイルし、ループの命令とレジスタを数える（段数 1 が遅くない理由＝128 レジスタで 1 SM に 2 ブロック）
- 「測ると」の文は結果を見て `src/*.html` に手で書いた。測り直したら文も見直す
- `tools/charts.py` ＋ `public/charts.js` … SVG の図・表・ホバー
- `public/occ.js` … 占有率の計算機（式は jikkou のページと同じ。ドライバの答えと照合済み）
- `tools/og/og.html` → headless Chrome で `public/og.png`

Python は `~/personal/gpu-portfolio/.venv`（torch 2.11+cu130、Triton 3.6.0）を `-I` で。

## 作り直す

```
~/personal/gpu-portfolio/.venv/bin/python -I tools/dump.py      # GPU 不要
bash tools/run_gpu.sh                                             # GPU（測り直す段の json を消してから）
python3 tools/facts.py && python3 build.py
npx firebase-tools deploy --only hosting                          # サンドボックスの外で
```

## 注意

- ncu の計数器はこのドライバでは管理者だけ（RmProfilingAdminOnly=1）。時間とコンパイル結果から推す。
- dump の IR には手元のパスが入るので、本文に貼るときは消す（`#loc` の行は載せない）。

# MuseRooms Wake Word

[![CI](https://img.shields.io/github/actions/workflow/status/muserooms/wakeword/test.yml?branch=main&label=CI)](https://github.com/muserooms/wakeword/actions/workflows/test.yml)
[![Coverage](https://img.shields.io/codecov/c/github/muserooms/wakeword?branch=main&label=coverage&logo=codecov&logoColor=white)](https://codecov.io/gh/muserooms/wakeword)

[English](../../README.md)

[MuseRooms](https://github.com/muserooms/android)で使う、自分専用のウェイクワード（「ねえミューズ」など）を学習するプログラムです。**録音した本人の声だけ**に反応し、ほかの人が同じ言葉を言っても会話は始まりません。

開発中です。これを使うMuseRooms側の機能は、まだリリースしていません。

## 使い方

自分で実行する必要はありません。Museに「ウェイクワードを変えたい」と頼むと、次の順で進みます。

1. Museが、どの言葉にするかを尋ねます。
2. Echo Showに短い文が25個ほど順に表示されるので、読み上げます。
3. 画面で「送信」を押すと、録音がMuseに送られます。
4. MuseがVMでこのプログラムを実行します。Museが使えるPCがあり、あなたが許可した場合は、PCで実行します。
5. MuseがEcho Showに結果を送ります。画面で「変更」を押すと、新しいウェイクワードに切り替わります。

## 手動で実行する

LinuxまたはmacOS、Python 3.10〜3.14（onnxruntimeが3.15にまだ対応していないため）、ディスクの空き3GBが必要です。メモリの空きは1.5GBを目安にしてください。足りないときは、そのことを表示して学習を続けます。システムに止められたら、同じコマンドをもう一度実行してください。

```sh
sh train.sh voice.zip wake.mrwake
```

`voice.zip`は、Echo Showから送られるファイルです。初回は約1GBの公開ファイルを`work/materials`にダウンロードし、1つずつチェックサムを確認します。`train.sh`は、PCに入っているPythonのうち、必要なパッケージをインストールできるものを自動で選びます。`PYTHON=python3.13 sh train.sh …`のように指定することもできます。途中で止まったときは、同じコマンドをもう一度実行すると続きから再開します。

最後に`GOOD`か、`NOT GOOD`とその理由が表示されます。`NOT GOOD`のモデルは使わないでください。

zipの代わりに、自分で用意したWAVファイルも使えます。

```sh
python -m wakeword train --phrase ねえミューズ --reading "ねえ ミューズ" \
  --owner word/ --sentences sentences/ --talk talk/ --out wake.mrwake
```

読みはかなで指定します。英語の言葉も同じで、「Hey Jolly」なら「ヘイ ジョリー」とします。プログラムが扱うのは日本語の音だけで、これまでに確かめたのも日本語の言葉です。英語の言葉がどれくらい正しく反応するかは、まだ確かめていません。

## 仕組み

- Googleの音声の埋め込みモデルで、80ミリ秒ごとの音を96個の数値に変換します。[openWakeWord](https://github.com/dscripka/openWakeWord)と同じ方式です。
- 本人の録音に残響や雑音を加え、音量も変えて、小さなニューラルネットワークで学習します。
- それ以外はすべて「反応しない音」として学習します。2,000通りの合成音声による同じ言葉、似た言葉、本人のほかの言葉、会話、部屋の音です。
- 録音の一部を除いた学習を5回行い、除いた録音で成績を確認します。Echo Showで反応するしきい値は、この結果から決まります。

「ほかの人の声」は、まだ合成音声でしか確認していません。鍵の代わりにはなりません。本人の声の録音や、よく似た声には反応する可能性があります。

## 声のデータ

- どこにも送信しません。通信するのは、`python -m wakeword materials`で表示されるファイルのダウンロードだけです。
- 展開した録音は、学習が終わると削除します。元のzipは自分で削除してください。
- 次回のために`work/`に残すデータに、本人の声から作ったものはありません。
- `wake.mrwake`に音声は入っていませんが、本人の声から学習した数値が入っています。公開しないでください。

## ライセンス

[MIT](../../LICENSE)です。ダウンロードするファイルには、それぞれのライセンスがあります。音声の埋め込みモデルはApache-2.0、LibriTTS-R、FLEURS、DEMANDはCC BY 4.0、Kokoro Speech DatasetはCC0です。openWakeWordが配布する学習済みモデルとデータは非商用のため、使っていません。

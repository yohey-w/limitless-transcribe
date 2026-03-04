# limitless-transcribe

Limitless Pendant の録音音声を取得し、OpenAI `gpt-4o-transcribe-diarize` で話者分離付きトランスクリプトを Markdown 出力する。

## セットアップ

```bash
# 仮想環境作成
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# 依存ライブラリ
pip install -r requirements.txt
```

**ffmpeg** が PATH に必要（pydub の Ogg Opus 処理に使用）。

## 環境変数

`.env.example` を `.env` にコピーして API キーを設定：

```
LIMITLESS_API_KEY=xxx
OPENAI_API_KEY=xxx
```

## 使い方

```bash
python transcribe.py --start 2026-03-04T10:00:00 --end 2026-03-04T12:00:00 --output transcript.md
```

| オプション | 説明 |
|-----------|------|
| `--start` | 開始日時（ISO 8601） |
| `--end` | 終了日時（ISO 8601） |
| `--output` | 出力 Markdown ファイルパス |
| `--debug` | 各チャンクの生レスポンスを JSON 保存 |

## 処理フロー

1. Limitless API から指定時間範囲の音声を Ogg Opus で取得
2. 25MB / 1400秒 以内にチャンク分割
3. 各チャンクを OpenAI `gpt-4o-transcribe-diarize` で文字起こし
4. タイムスタンプをオフセット補正して結合 → Markdown 出力

途中でエラーが発生した場合、それまでの結果を部分保存する。

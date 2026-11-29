# 한국어 누락 단어 위치 탐지 및 복원

문장에서 빠진 단어를 `[MASK]` 표시 없이 찾아 복원한다. 자세한 내용은 [word_restore/README.md](word_restore/README.md).

## 구조

- `data/`: 원본 데이터 (`train.csv`, `test.csv`, `K-NCT_v1.4.json`)
- `note/`: 데이터와 KLUE-BERT MLM 동작 살펴보기
- `word_restore/`: 데이터셋 만들기, 위치 찾기 방법, 실험 결과

# 출처

- 한국어 맞춤법 교정 데이터 (`train.csv`, `test.csv`): [KoreaSpellingCorrection](https://huggingface.co/datasets/gayom/KoreaSpellingCorrection/tree/main)
- K-NCT 데이터: [seonminkoo/K-NCT](https://github.com/seonminkoo/K-NCT)
- 단어 복원 모델: [KLUE-BERT](https://huggingface.co/klue/bert-base), [KLUE-RoBERTa-large](https://huggingface.co/klue/roberta-large)

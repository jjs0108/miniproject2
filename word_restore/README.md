# 빠진 단어 복원 (MASK 없이)

기존 오픈소스 `klue/bert-base`는 빠진 자리에 `[MASK]`가 있어야만 단어를 복원할 수 있다.
실제 문장에는 `[MASK]` 표시가 없으므로, 빠진 위치를 스스로 찾아서 복원하도록 개선한다.

## 데이터셋

단어가 빠진 문장 데이터셋은 따로 없어서 `../data`의 맞춤법 데이터 정답 문장에서 직접 만든다 (`make_dataset.ipynb`).

1. 정답 문장만 남기고 중복 제거, 5~25어절 문장만 사용
2. test에서 train과 같은 문장 제외
3. Kiwi 형태소 분석으로 일반명사(NNG) 하나로만 된 두 글자 이상 어절을 찾아 하나를 지움
4. 학습 13,732문장, 검증 2,000문장, 테스트 2,000문장 + K-NCT에서 실제로 말이 빠진 문장 70개

## 방법

**1. 학습 없이 위치 찾기** (`restore_nomask.py`)

1. 단어 사이의 모든 자리에 `[MASK]`를 하나씩 넣어 본다
2. 두 글자 이상 한글 단어가 가장 자신 있게 들어가는 자리 5개를 고른다 (1단계)
3. 그 5개 자리에 단어를 채워 보고, 완성된 문장이 가장 자연스러운(PLL) 자리를 고른다 (2단계)

**2. 위치 찾기 head 학습** (`kaggle_gap.ipynb`)

- BERT 출력 위에 `Linear(768→1)`을 붙여 각 어절의 첫 토큰(맨 끝 자리는 `[SEP]`)에 "빠진 자리" 점수를 매긴다
- 위치 손실 + MLM 손실(빠진 단어 맞히기)을 함께 학습한다
- 점수가 가장 높은 자리에 `[MASK]` 1~3개를 넣고 MLM으로 단어를 채운다

## 결과

test 2,000문장 (자세한 표: `results/kaggle_results.md`)

| 방법 | 위치 정확도 | 위치+단어 | 단어 (위치 알려 줌) |
|---|---|---|---|
| 무작위 | 10.9% | - | - |
| 학습 없음 (방법 1) | 44.5% | 13.9% | 20.3% |
| BERT 학습 | 62.4% | 17.9% | 26.8% |
| RoBERTa-large + 데이터 늘리기 | **70.3%** | **25.6%** | **35.9%** |

## 실행

```bash
# 데이터셋 만들기 (CPU, dataset/ 폴더에 CSV 저장)
jupyter nbconvert --to notebook --execute make_dataset.ipynb

# 학습 없는 방법 (train.csv 100문장)
python restore_nomask.py ../data/train.csv results/restore_nomask_100.csv 100
```

`kaggle_gap.ipynb`는 Kaggle(GPU T4 x2, Internet On)에서 `data/` 폴더를 Dataset으로 추가해 실행한다. 실험 6개에 약 1시간.

## 데모

`demo.ipynb`: 문장을 넣으면 빠진 위치 후보 3개와 복원한 문장을 보여 준다. GPU 없이 CPU에서도 동작한다.

모델 폴더(약 420MB)는 GitHub 용량 제한으로 저장소에 없어서 `word_restore_model.zip`으로 따로 전달한다.

**Colab** (설치 필요 없음)

1. 구글 드라이브 `내 드라이브`에 `word_restore_model.zip`을 올린다
2. [Colab에서 demo.ipynb 열기](https://colab.research.google.com/github/jjs0108/miniproject2/blob/main/word_restore/demo.ipynb)
3. 위에서부터 실행 (첫 셀에서 드라이브 연결을 허용), 마지막 셀의 문장을 바꿔 시연

**로컬**

1. 압축을 풀어 `word_restore/model/`에 넣는다
2. `pip install -r requirements.txt`
3. `demo.ipynb`를 위에서부터 실행

데모 모델은 `kaggle_gap.ipynb`와 같은 코드로 학습한 BERT + 데이터 늘리기 모델이다 (test 위치 정확도 64.9%, 위치+단어 17.6%).

## 파일

- `make_dataset.ipynb`: 전처리 과정을 포함한 데이터셋 만들기
- `restore_nomask.py`: 방법 1 (학습 없이 위치 찾기)
- `kaggle_gap.ipynb`: 방법 2 학습과 실험 6개 비교
- `demo.ipynb`: 데모 시연
- `dataset/`: 만든 데이터셋 (학습·검증·테스트·K-NCT)
- `results/restore_nomask_100.csv`: 방법 1 결과 100문장
- `results/kaggle_results.md`: Kaggle 실험 결과 표

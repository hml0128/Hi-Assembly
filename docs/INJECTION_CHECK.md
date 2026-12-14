# 회의록 문맥을 일부러 바꾸면 모델이 알아챌까?

이 실험은 국회 회의록에서 양쪽 진영이 같은 단어를 쓴 문장을 모아 한쪽 문장 일부의 출처를 바꾼다. **정답은 문장을 바꿨는지 여부**다. 원래 문장의 의미가 같은지, 의원들이 실제로 다른 뜻을 의도했는지는 별도 검토가 필요하다.

## 평가 기준

팀의 LM 비교 제안에 맞춰 가장 까다로운 조건을 먼저 본다. 분포가 가까운 명사의 문장을 가져와 5%, 10%, 20% 바꾼 경우다. 주 점수는 각 비율의 ROC AUC를 같은 가중치로 평균한 값이다. 보조 분석에서 35%, 50%와 임의의 먼 명사도 공개한다.

- 기본 비교는 시간 참조 방식으로 진영을 구분하는 TR(M2)과 회의록 소량 추가 학습 모델의 평균 벡터 거리(PRT)다. 추가 학습 전후의 차이도 같이 본다.
- C1에서 추가 학습 모델과 TR 간 AUC 차이의 95% 구간 하한이 0보다 크고, 추가 학습 모델의 C2와 C3 AUC가 각각 0.60 이상인지 본다. 세 조건을 모두 만족해야 주 방법 변경을 검토한다. 이 실험만으로 실제 의미 변화나 모델 간 동등성을 판정하지 않는다.
- 시드 0은 개발용으로 분리한다. 시드 1~3에서 비율마다 최대 300건을 합쳐 모든 양성과 대조군 사이 순위로 AUC를 계산한다. 같은 표적어와 시드끼리 비교한 승률도 별도로 낸다. 동점은 0.5승이다.
- 같은 표적어가 반복될 수 있어 표적어 단위로 짝을 유지한 채 1,000회 재표집한다. 구간은 선택한 자료와 모델에 조건부인 백분위 구간이다. 기증어·회의·발언의 공유, 학습을 다시 했을 때의 차이는 반영하지 못한다. 팀 설계의 비율별 DeLong 검정과 구별한다.

## 어떤 문장을 바꾸나

21대 의원 발언 중 날짜별 소속을 확인한 두 진영을 사용한다. 매 발언에서 길이 조건을 만족하는 문장 하나를 해시로 고른다. 정당과 여야 표지, 의원 명단에 있는 이름을 가리고 같은 문장은 한 번만 둔다. 예비 실험은 2022년 표본을 사용한다. 확대 실험은 전체 수집 자료 중 21대에서 중복 제거 전 진영별 최대 9만 문장을 뽑는다.

형태소 분석 결과 일반명사 중 독립적으로 쓰인 비율이 절반 이상인 단어를 후보로 삼는다. 대상 문장에는 해당 표기가 한 번만 등장한다. 원문을 합친 빈도 상위 5천 내용어를 바탕으로 좌우 3개 내용어의 동시 출현 행렬을 만들고 PPMI와 100차원 SVD를 적용한다. 후보 명사 사이 코사인 유사도 순위가 11~50인 단어를 가까운 기증어로, 51위 이하를 임의 기증어로 쓴다. 교체 전후 받침 유형과 조사, 교체 후 형태소 분석 결과를 확인한다. 이 검사는 문장의 자연스러움이나 의미까지 보장하지 않는다.

표적어마다 민주계 A, 보수계 B에 같은 수의 문장을 뽑는다. 예비는 각 20건, 확대는 각 60건이다. A는 고정하고 B만 다음처럼 바꾼다. 비율을 올릴 때 이전에 고른 문장을 포함한다.

| 조건 | B에서 하는 작업 |
|---|---|
| 주입 | 원래 문장 k개를 빼고, 다른 문장에서 기증어 한 곳을 표적어로 바꾼 문장 k개를 넣는다. 표적어 횟수가 일정하다. |
| C1 원본 | 같은 표적어의 편집 전 문장을 모두 유지한다. |
| C2 빈도 | 주입 때 뺀 k개 문장만 삭제한다. |
| C3 위원회 | 표적어 용례 수가 가장 많은 위원회 층에서 해당 비율만큼 최소 한 문장을 뺀다. 빈도도 함께 달라질 수 있다. |

## 팀 제안과 구현 범위

원본 단어 하나에 대해 네 조건을 따로 만든다. 기증어와 표적어를 한 말뭉치 안에서 동시에 편집하거나 모든 위원회 문서를 제거하는 실험과는 다르다. 같은 단어의 자연스러운 진영 차이를 대조군에 유지할 수 있다. 반면 다른 어휘의 손실률이나 전체 말뭉치 수준 오염을 이 결과로 검증할 수 없다.

TR과 원시 PPMI는 시드·조건별로 표적 문장들에서 다시 계산한다. 다른 단어의 문장에 우연히 나타난 표적어는 집계하지 않도록 초점 위치만 별도로 표시한다. 문맥 어휘는 상위 2,500개다. 빈도 점수는 두 표본의 표적어 수 비율에 로그를 취한 절댓값이다. 원본과 주입은 항상 동점이고, 문장을 뺀 대조군은 항상 빈도 차이가 커지므로 이 점수는 조작 확인용이다.

KLUE-RoBERTa 기본 모델과 별도 2016년 회의에서 64스텝 추가 학습한 모델을 고정해 같은 문장의 표적 위치를 읽는다. 마지막 네 층과 해당 부분 토큰의 벡터를 평균해 단위 길이로 맞춘다. PRT는 양쪽 평균 벡터의 코사인 거리, APD는 양쪽 문장 간 모든 코사인 거리의 평균이다. 주입 조건마다 추가 학습하는 L1의 전체 검증은 남아 있다. 고정 인코더로 추출하는 시간과 TR 재학습 시간을 직접 비용 순위로 비교하지 않는다.

부자연스러운 문장이 신호가 될 수 있고 시작부터 진영별 용법이 다를 수 있다. 실험 결과를 실제 인물의 발언으로 인용하지 않는다. 원문, 교체 문장, 벡터와 체크포인트는 로컬 dataset에만 둔다.

## 재현 방법

결과만 볼 때는 [요약](../results/ASSEMBLY_FINDINGS.md)을 읽거나 [결과 ZIP](../results/Hi-Assembly-results.zip)을 내려받아 압축을 풀고 두 폴더 안의 `report.html`을 연다. Python 설치는 재실행할 때만 필요하다.

재실행할 때는 Python 3.11 가상환경에서 저장소 루트를 기준으로 아래 명령을 실행한다. 언어모델 실험에는 추가 패키지 세 개가 필요하다. 실험 당시에는 PyTorch 2.11.0+cu128을 사용했다. GPU가 없으면 이후 명령의 `--device cuda`를 `--device cpu`로 바꾼다.

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 transformers==4.57.3 safetensors==0.8.0
```

[예비 자료 준비](CONTEXT_COMPARISON.md)와 [KLUE 모델 준비](../results/agenda_pilot/README.md)를 먼저 마친다. 예비 비교에는 2022년 회의 표본과 로컬 기본·추가 학습 모델이 필요하다.

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python scripts/p3_compare/injection_corpus.py
python scripts/p3_compare/injection_prepare.py
python scripts/p3_compare/injection_lm.py --device cuda
python scripts/p3_compare/injection_evaluate.py
python scripts/p3_compare/injection_audit.py
python scripts/p3_compare/injection_report.py
```

새로 복제한 저장소에는 이전 실행의 완료 상태와 요약이 들어 있다. 이 파일들을 로컬 실행 상태와 혼동하지 않도록 **새 복제본에서 전체 실험을 처음 돌릴 때만** 다음 세 파일을 별도로 보관한다. 기존 작업 폴더에서 수집을 이어갈 때는 이 단계를 건너뛴다.

```powershell
New-Item -ItemType Directory -Path dataset/published-run
Move-Item -LiteralPath results/full_corpus/status.json -Destination dataset/published-run/corpus-status.json
Move-Item -LiteralPath results/full_responsibility/status.json -Destination dataset/published-run/responsibility-status.json
Move-Item -LiteralPath results/full_responsibility/summary.json -Destination dataset/published-run/responsibility-summary.json
```

아래 순서대로 실행하면 이미 받은 회의는 건너뛴다. 원문 수집은 한 번에 한 요청씩 하며, 회의 수에 따라 몇 시간이 걸린다. 원문을 받는 동안 다른 터미널에서 파일명이 `full_`로 시작하는 스크립트에 각각 `--follow`를 추가해 실행해도 된다. 나머지는 해당 입력이 완성된 뒤 실행한다.

```powershell
New-Item -ItemType Directory -Force logs
python -u scripts/p1_collect/crawl_minutes.py 2>&1 | Tee-Object -FilePath logs/full_crawl_latest.log
python scripts/p3_compare/full_corpus.py
python scripts/p3_compare/audit_corpus.py
python scripts/p3_compare/full_responsibility.py
python scripts/p3_compare/full_bill_pairs.py
python scripts/p3_compare/full_transfer.py
python scripts/p3_compare/repeat_speakers.py
python scripts/p3_compare/transfer_report.py
foreach ($part in 'all','new') {
    $dir = "dataset/full_responsibility/bill_pairs/$part"
    python scripts/p3_compare/rate_pairs.py --input "$dir/blind_pairs.csv" --out "$dir/meaning_review.html"
}
python scripts/p3_compare/full_pipeline.py --device cuda
python scripts/p3_compare/verify_full_sample.py
```

수집 로그와 실패 목록을 회의 목록과 대조하고, HTTP 400·404로 텍스트를 받지 못한 회의는 결과에 따로 표시한다. 일시적 오류가 남으면 수집 명령을 다시 실행하고 후속 명령을 이어서 실행한다. 기존 완성 자료와 다른 데이터가 확인되면 덮어쓰지 않고 중지한다. 확대 실험 단계별 완료 기록은 `dataset/injection_full/pipeline.json`에 남는다. 중단 뒤 같은 명령을 다시 실행하면 검증된 단계를 재사용한다.

## 실제 발언에서의 확인

2017년과 2022년 5월 10일 전후 각 12개월에서 ‘책임’의 첫 용례를 발언당 한 건씩 쓴다. 원래 회의 목록에 수록된 날짜만 포함한다. 국회의원 식별에는 해당 회의 안의 사진과 이름 등 단서를 사용한다. 다른 회의에만 식별 정보가 있으면 빠질 수 있다.

- [기존 문맥 비교](CONTEXT_COMPARISON.md)와 같은 의원 분리 방식으로 교체 전 발언에서 학습해 교체 전·후에 평가한다. 동일 회의·의원의 다른 발언과 비교한다. 별도로 예비 표본에 속한 회의 전체를 뺀 뒤 재학습한다. 해당 의원이 새 회의에서 다시 등장할 수 있다.
- 전체 자료에서만 의원별 진영을 999번 섞어 로지스틱 회귀를 다시 학습한다. 두 연도 전후 총 네 검정에 Holm 보정을 적용한다. 교체 전은 높은 방향, 교체 후는 양쪽 방향으로 검정한다. 전후 차이 자체를 검정한 값은 아니다.
- 전후 모두 등장한 의원에 대한 추가 확인에서는 원래 모델의 예측값 중 해당 의원들의 값만 사용한다. 의원을 양 시기에 한 쌍으로 묶어 진영별로 1,000회 재표집하고, 교체 후와 전의 AUC 차이에 대한 95% 구간을 계산한다.
- 같은 회의의 단독 법안에서 양 진영 발언이 모두 확인되는 경우를 별도로 센다. 전체와 이전 검토 발언 제외 표본을 독립적으로 매칭하므로 합산하지 않는다. 표본이 적으면 의미 차이를 가르는 근거로 사용하기 어렵다.
- 합성 실험 AUC는 문맥을 편집한 경우를, 실제 발언 AUC는 의원의 진영을 구분한다. 서로 다른 질문에 대한 두 수치를 직접 비교할 수 없다.

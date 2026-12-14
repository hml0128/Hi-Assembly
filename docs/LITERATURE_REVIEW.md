# 국회에서 ‘공정’의 쓰임은 정당을 따라갈까, 여야 역할을 따라갈까?

**Hi-Assembly 선행연구 조사** · 2026년 12월 14일 · [참고문헌 35편 내려받기](assembly_references.bib)

국회의원이 “이 채용은 공정하다”와 “이 채용은 공정하지 않다”라고 말했다고 하자. 같은 기준으로 채용을 평가하면서 결론만 달리했을 수 있다. 반면 한 사람이 “심사 기준을 미리 공개해야 공정하다”고 하고 다른 사람이 “같은 성과에는 같은 보상이 공정하다”고 했다면 둘 다 찬성하는 말투여도 강조한 기준은 다르다. **이 두 경우를 구별하는 능력**이 연구의 설득력을 결정한다. 예문은 설명용으로 구성했다.

## 우선 읽을 연구

| 팀이 답하려는 질문 | 논문에서 확인한 근거 | 먼저 볼 곳 |
| --- | --- | --- |
| 진영을 잘 맞히면 의미 차이일까? | 한국 17~20대에서 언어로 진영을 구별하는 지표가 커진 시기가 있다. 같은 대수에서 이념 격차와 적대감을 분리한 연구는 두 추세가 엇갈린다고 보고했다. | [Han 그림 3](https://www.cambridge.org/core/journals/journal-of-east-asian-studies/article/elite-polarization-in-south-korea-evidence-from-a-natural-language-processing-model/09D7430A00F4FAF085751A9594BD4DDC) · [김서연 초록](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003351005) |
| 정권이 바뀌면 분류가 어떻게 되나? | 캐나다에서 같은 회기 안의 의원 분류 정확도는 83.8%였으나, 36대에서 학습해 39대에 적용하면 44.9%였다. 해당 시험에서 표본이 더 많은 정당만 골라도 55.8%였다. | [Hirst 외 표 1·3·5](https://www.cs.toronto.edu/pub/gh/Hirst-etal-T2PP-2014.pdf#page=12) |
| 정당과 집권 여부는 어떻게 따로 시험하나? | 처음 보는 의원에게 일반화하는 시험과 같은 의원의 역할이 바뀐 발언을 시험하는 설계를 구분했다. | [Çöltekin 외 §2–3](https://aclanthology.org/2024.parlaclarin-1.14/) |
| 여야가 바뀔 때 특정 의제의 표현을 본 선례가 있나? | 유럽 8개국에서 집권·퇴진과 이민 담론의 변화를 정당별·연도별로 분석했다. | [Wagner 외 그림 4](https://www.cogitatiopress.com/politicsandgovernance/article/download/9609/4301#page=14) |
| 같은 단어의 문맥 차이를 어떻게 보여주나? | 미국 의회의 ‘이민’을 정당별로 비교해 집단 간 거리를 재고 개혁과 법 집행에 가까운 실제 용례를 제시했다. | [Rodriguez 외 표 4–5](https://www.cambridge.org/core/journals/american-political-science-review/article/embedding-regression-models-for-contextspecific-description-and-inference/4C90013E5C714C8483ED95CC699022FB) |
| 부정어를 빼면 충분한가? | 같은 쟁점의 찬반에 따라 핵심 명사의 문맥 표현에도 차이가 나타났다. 실제 용례 쌍을 보고 사람이 의미 유사도를 평가하는 방법을 함께 볼 만하다. | [Garí Soler 외 표 2](https://aclanthology.org/2022.coling-1.347/) · [DURel 표 3](https://aclanthology.org/N18-2027/) |

## 선행연구를 함께 읽으면 보이는 차이

### 한국 국회에서 지표에 따라 결론이 달라진다

[Han(2022)](https://www.cambridge.org/core/journals/journal-of-east-asian-studies/article/elite-polarization-in-south-korea-evidence-from-a-natural-language-processing-model/09D7430A00F4FAF085751A9594BD4DDC)은 법사위 외 소위원회 자료로 학습한 분류기를 법사위 제2소위에 적용해 2016년 하반기 이후 진영 구분 지표가 높아졌다고 보고했다. [박세훈·송병권(2024)](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003157997)은 13~21대 **본회의** 문서를 임베딩해 정당보다 시기 차이가 크다고 보고했다. [김서연(2026)](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003351005)은 17~20대 **위원회** 회의록에서 이념 격차의 감소와 당파적 적대감의 증가를 함께 보고했다. 표본, 측정 단위, 모형이 달라 이 차이의 원인을 회의 종류 하나로 확정하기는 어렵다.

서로 다른 이유로 분류 성능이 높아질 수 있다. [김정연·양준석(2025)](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003200655)은 야당이 자주 선택한 의제를, [김정연(2025)](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003233576)은 비판과 설명의 어조 차이를, [조은미 외(2024)](https://kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003141121)는 같은 의원도 위원회와 직책에 따라 이념 추정치가 달라질 수 있음을 보여준다. 처음에는 **같은 회의 유형과 같은 위원회에서 양쪽이 실제로 발언한 구간**을 비교하는 편이 해석하기 쉽다.

### ‘정당별 의미 분석’과 ‘정권 교체 비교’에는 각각 선례가 있다

[Azarbonyad 외(2017)](https://arxiv.org/pdf/1711.05603)은 영국 정당별 단어 임베딩을, [Rodriguez 외(2023)](https://www.cambridge.org/core/journals/american-political-science-review/article/embedding-regression-models-for-contextspecific-description-and-inference/4C90013E5C714C8483ED95CC699022FB)는 미국 의회의 개별 용례 벡터를 이용했다. [Kraft·Klemmensen(2024)](https://www.cambridge.org/core/journals/british-journal-of-political-science/article/lexical-ambiguity-in-political-rhetoric-why-morality-doesnt-fit-in-a-bag-of-words/BF369893D8B6B6FDF8292366157D84C1)은 영국에서 공정성 관련 어휘군을 언급한 비율이 비슷해도 사용한 맥락은 다를 수 있음을 보였다. [김정연(2021)](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002759053)은 한국 법사위의 행정부 교체 전후 변화를, [Wagner 외(2025)](https://www.cogitatiopress.com/politicsandgovernance/article/download/9609/4301#page=14)는 유럽 정당이 집권하거나 퇴진할 때의 이민 담론을 분석했다.

이 조사에서 팀이 내세울 만한 차별점은 **한국의 두 차례 정권 교체를 이용해, 개념어별 쓰임의 방향이 유지될지 뒤집힐지 2017년 자료로 정한 뒤 2022년 자료에서 시험하고, 같은 의원·유사 의제에서도 그 결과가 남는지 검증하는 조합**이다. [전진영(2024)](https://kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003118094)이 다룬 21대에서는 다수당과 집권당을 따로 기록하는 것이 특히 중요하다. 두 사건만으로 정당·지위·의원 구성·시기의 영향을 완전히 분리할 수는 없다. 학계 최초라는 주장도 유보한다.

### 거리만 재면 뒤집힘을 놓친다

가상의 ‘절차 강조’ 점수를 생각해 보자. 두 진영 평균 차이의 절댓값이 같은 두 경우다.

| 시점 | A 진영 | B 진영 | 격차의 크기 | A에서 B를 뺀 값 |
| --- | ---: | ---: | ---: | ---: |
| 교체 전 | 0.8 | 0.2 | 0.6 | +0.6 |
| 교체 후, 같은 방향 | 0.7 | 0.1 | 0.6 | +0.6 |
| 교체 후, 반대 방향 | 0.1 | 0.7 | 0.6 | −0.6 |

[공용 엔진](../src/core/README.md)의 두 진영 사이 거리만 보면 두 상황을 구별하기 어렵다. [연구 설계 4절](../연구%20방향%20재검토%20-%20장%20반전과%20사건%20대칭.md)은 전후 차이의 비율을 제안한다. 같은 의미축을 유지하고 **부호가 있는 차이와 불확실성**을 먼저 제시하자. 교체 전 값이 0에 가까우면 비율이 불안정하므로 ‘판정 보류’로 남긴다. 교체마다 다시 만든 군집의 0번·1번에 같은 뜻을 임의로 부여해서도 안 된다. 이 예시와 판정 방법은 팀 자료를 위한 제안이다.

## 먼저 검증해 볼 실험

아래 내용은 문헌에 근거해 제안하는 소규모 실험이다. 이번 조사에서는 국회 자료로 아래 실험을 실행하지 않았다.

1. **분석 대상을 먼저 고른다.** [예비 집계](GATE_COUNTS.md)에서 30개 중 19개가 임시 표본 조건을 충족했다. ‘공정’으로 먼저 분류 기준을 만들고 ‘책임’과 ‘예산’으로 다른 성격의 단어에도 적용해 본다. ‘예산’도 실제 차이가 있을 수 있어 무조건 0이어야 하는 정답으로 두지 않는다. ‘공정(工程)’과 기관명은 제외하고 ‘불공정’은 별도 집계한다. [토큰화 근거](TOKENIZER.md)와 [이혜용·방영심(2023)](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002954977)을 같이 본다.
2. **시점을 분리한다.** 2017년 자료에서 단어·축·문맥 폭·정규화·판정 조건을 확정한다. 2022년 자료는 이미 표본 수를 확인했으므로 ‘의미 결과를 유보한 검증’이라고 기록한다. 2022년 교체 직전 자료로 그 시점의 모델을 다시 학습할 경우, 이를 2017년에 학습한 모델의 장기 예측과 구별한다. 2022년 교체 전후를 함께 사용해 만든 임베딩은 기술적 비교로 표시하고, 예측 시험의 어휘·가중치 학습에는 교체 이후 자료를 넣지 않는다. [Hirst 외(2014)](https://www.cs.toronto.edu/pub/gh/Hirst-etal-T2PP-2014.pdf#page=12) · [Çöltekin 외(2024)](https://aclanthology.org/2024.parlaclarin-1.14/) · [Shoemark 외(2019)](https://aclanthology.org/D19-1007/)
3. **두 가지 분할을 비교한다.** 각 교체 안에서 전후 모두 발언한 동일 의원을 따라간다. 별도로 교체 전 학습 의원과 교체 후 평가 의원을 분리한다. 같은 발언의 중복 용례와 일부 의원의 장시간 발언을 점검한다. 탈당·분당과 위원장직 변경이 있는 의원을 제외해도 같은지 보고한다. [조은미 외(2024)](https://kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003141121) · [Çöltekin 외(2024)](https://aclanthology.org/2024.parlaclarin-1.14/)
4. **입장 단서의 역할을 비교한다.** [정당명·여야 표현](MASKING.md)을 먼저 가린다. 같은 평가 표본에 ① 찬반·부정 표현만, ② 목표어 주변 전체, ③ 찬반·부정 표현을 가린 주변, ④ 같은 회의·발언자의 목표어 없는 대조 문장을 입력한다. 문자 또는 단어 TF-IDF와 로지스틱 회귀를 우선 사용하고, 명사만 쓴 조건과 선형 SVM을 추가 비교한다. ③에서도 성능이 남을 수 있는 이유로 비판적인 명사와 안건명이 있다. 가능한 범위에서 의제를 맞춘 결과도 낸다. [Çöltekin 외(2024)](https://aclanthology.org/2024.parlaclarin-1.14/) · [Navarretta·Hansen(2025)](https://cris.brighton.ac.uk/ws/portalfiles/portal/60194662/CLARIN2025_ConferenceProceedings.pdf#page=183) · [Matsuo·Fukumoto(2026)](https://repository.essex.ac.uk/41569/1/legislators-sentiment-analysis-supervised-by-legislators.pdf#page=1) · [Garí Soler 외(2022)](https://aclanthology.org/2022.coling-1.347/) · [Gentzkow 외(2019)](https://web.stanford.edu/~gentzkow/research/politext.pdf#page=2)
5. **‘공정’ 용례 쌍을 독립적으로 읽는다.** 초기 점검용으로 2017년 전후 각 시기에서 같은 진영 30쌍과 다른 진영 30쌍을 뽑아 총 120쌍을 두 명이 각각 평가한다. 같은 진영 안은 양쪽을 균등하게 나눈다. 가능하면 동일 안건·다른 의원으로 묶고 짝을 만들 수 없는 비율도 기록한다. 평가자는 진영·이름·날짜·모델 점수를 보지 않는다. 120쌍은 작업량 예시로, 문헌이 보장한 적정 표본 수는 아니다. [이혜용·방영심(2023)](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002954977) · [Schlechtweg 외(2018)](https://aclanthology.org/N18-2027/) · [Schlechtweg 외(2020)](https://aclanthology.org/2020.semeval-1.1/)
6. **결과를 분리해서 읽는다.** 정당 분류는 교체 전 별도 의원 평가와 교체 후 평가의 ROC-AUC·균형 정확도 및 다수 클래스 기준선을 보고한다. 같은 진영을 양성으로 고정한다. 교체 전 AUC가 0.5를 안정적으로 넘고 교체 후 0.5 아래로 내려가면 점수 순서가 반전됐다는 단서다. 표본 불균형이 있는 일반 정확도에는 같은 기준을 쓰지 않는다. 개념어 해석은 같은 의제·비슷한 입장에서 진영 내 쌍과 진영 간 쌍의 의미 점수가 실제로 다른지 별도로 확인한다. 의원 단위로 다시 뽑은 신뢰구간, 가짜 교체일, 여러 단어의 거짓발견률 보정을 함께 점검한다. [Hirst 외(2014)](https://www.cs.toronto.edu/pub/gh/Hirst-etal-T2PP-2014.pdf#page=12) · [Lopez-Paz·Oquab(2017)](https://openreview.net/pdf?id=SJkXfE5xx#page=1) · [Schlechtweg 외(2018)](https://aclanthology.org/N18-2027/) · [Liu 외(2021)](https://aclanthology.org/2021.eval4nlp-1.11/)

### 사람에게 물을 질문과 기록 방식

| 항목 | 기록 방식 |
| --- | --- |
| 두 용례의 ‘공정’은 얼마나 가까운 뜻인가? | 1 전혀 다름 · 2 약간 관련 · 3 매우 유사 · 4 같은 뜻 · 0 판단 불가. 0은 평균에서 제외하고 비중을 별도 보고한다. |
| 각 발언에서 무엇을 공정의 기준으로 드는가? | 절차 공개, 능력에 따른 배분, 균등 배분, 기타, 복합, 기준 불명. 분류를 뒷받침하는 구절을 표시한다. |
| 같은 사안을 말하는가? | 동일 안건, 같은 분야의 다른 안건, 다른 분야, 판단 불가. |
| 무엇을 지지하거나 비판하는가? | 평가 대상을 적고 대상별 찬성, 반대, 혼합, 명시 없음으로 기록한다. ‘공정’이라는 가치에 동의하면서 특정 정책에 반대할 수 있다. |

의미 점수는 평가자 간 순위 상관과 원점수 분포를, 범주형 응답은 일치율과 불일치 사례를 함께 본다. 진영 간 차이가 사건 하나에 집중되면 해당 사건을 빼고도 유지되는지 확인한다. 합성 실험의 AUC는 주입한 변화와 대조어를 구별한 정도이고, 진영 분류 AUC는 정당 라벨을 구별한 정도다. 어느 쪽도 사람의 의미 판단을 대신하지 않는다. [기존 합성 실험 코드](../src/core/synthetic.py) · [Schlechtweg 외(2018)](https://aclanthology.org/N18-2027/) · [Dubossarsky 외(2019)](https://aclanthology.org/P19-1044/) · [Del Tredici 외(2019)](https://aclanthology.org/N19-1210/) · [Umarova 외(2025)](https://aclanthology.org/2025.emnlp-main.1791/)

### 팀에서 논의 중인 네 가지 선택

| 선택 | 문헌과 자료를 고려한 제안 | 확인할 위험 |
| --- | --- | --- |
| 진영 | 주요 두 계열로 시작하고 확대 분류 결과도 제시한다. | 포함 정당에 따라 차이가 달라지는지, 2017년 분당 전후에도 같은지 확인한다. [Han(2022)](https://www.cambridge.org/core/journals/journal-of-east-asian-studies/article/elite-polarization-in-south-korea-evidence-from-a-natural-language-processing-model/09D7430A00F4FAF085751A9594BD4DDC) |
| 공정과 불공정 | 공정과 불공정은 각각 세고 두 단어를 하나로 묶은 결과도 비교한다. | 단어 형태가 반대여도 같은 공정 기준을 가리킬 수 있다. [이혜용·방영심(2023)](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002954977) |
| 시장 | 경제 의미와 직책 의미를 가르는 규칙을 검증할 때까지 주 분석에서 유보한다. | [현재 토큰화 점검](TOKENIZER.md)에서 두 용법이 섞여 있다. |
| 의안 분석 | 단어 분석 기준을 먼저 확정한다. 의안 목록과 선정 규칙은 별도 분석 전에 기록한다. | 의안 자료 들여오기 전에는 위원회와 회의 유형만으로 같은 의제가 보장되지 않는다. [김정연·양준석(2025)](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003200655) |

이 네 선택은 팀의 연구 설계에 대한 제안이다. 논문이 한국어 전처리 규칙이나 특정 정당의 포함 여부를 결정해 주지는 않는다. 두 번의 정권 교체에서 변화가 늦게 보이더라도 뉴스 지속, 회의 일정, 의원 구성 변화가 설명할 수 있다. 물리 모형은 관찰할 패턴을 고르는 데 쓰고 히스테리시스와 임계지수는 이번 관측만으로 단정하지 않는다. [Macy 외(2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8685663/) · [Leonard 외(2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8685731/)

## 문헌별 근거와 읽을 위치

한국어와 영어로 ‘국회 회의록·당파성·여야 지위·정권 교체·공정 담론’, ‘government opposition parliamentary speech’, ‘partisan word meaning’, ‘semantic change stance’, ‘word usage relatedness’, ‘semantic shift permutation’ 등을 검색했다. 기존 연구 설계에 인용된 논문과 새로 찾은 논문 중 팀의 분석 단위·자료·검증에 직접 연결되는 자료를 선별했다. KCI, DBpia, 학회 및 출판사, ACL Anthology, 저자 공개본을 이용했다. 모든 데이터베이스를 전수 조사한 체계적 문헌고찰은 아니다.

**35편 중 26편**은 본문의 방법·표·결론 중 관련 대목을 확인했다. **9편**은 공개 초록과 서지 중심으로 확인해 ‘초록’으로 표시했다. 번호는 아래 목록의 순서다. 각 제목에서 원문이나 출판사·학술 DB로 이동할 수 있다. [BibTeX 서지](assembly_references.bib)도 같은 순서다. 정정 공지는 별도 편수에 넣지 않았다.

### 한국 국회와 한국어 ‘공정’ 담론

**01. Han (2022)** · [Elite Polarization in South Korea: Evidence from a Natural Language Processing Model](https://www.cambridge.org/core/journals/journal-of-east-asian-studies/article/elite-polarization-in-south-korea-evidence-from-a-natural-language-processing-model/09D7430A00F4FAF085751A9594BD4DDC)<br>
Journal of East Asian Studies · 그림 1·3–5

법사위 이외 상임위 소위원회 발언으로 BERT를 학습하고 법사위 제2소위에서 소속 진영을 추정했다. 17~20대 추세에서 2016년 하반기 이후 구분 지표가 급상승했다. 어느 개념어의 쓰임 때문인지는 별도 문제다.

**02. 박세훈·송병권 (2024)** · [자연어 처리 기법을 통한 국회의원 발언의 당파성 분석: 제13대부터 제21대까지의 국회 본회의 회의록을 중심으로](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003157997)<br>
한국정당학회보 · **초록**

13~21대 본회의 문서 임베딩에서는 양대 정당의 차이보다 시기 차이가 두드러졌다. 발언 시기와 회의 유형을 맞춘 뒤에도 개별 단어가 갈리는지 보는 근거다.

**03. 김서연 (2026)** · [Disaggregating Elite Polarization: Ideological and Affective Dimensions in the Korean National Assembly](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003351005)<br>
한국정치학회보 · **초록**

17~20대 위원회 회의록에서 Sentence-BERT로 측정한 이념 격차는 감소하고 감성 분석으로 측정한 당파적 적대감은 증가했다고 보고했다. 서로 다른 기준으로 측정한 두 추세를 구분해야 한다.

**04. 김정연 (2021)** · [한국 국회의 이념성향 변화에 대한 패턴 탐색: 자동화된 텍스트 스케일링 방법의 적용](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002759053)<br>
정보화정책 · **초록**

법사위 회의록의 Wordfish 추정치가 행정부 교체 전후에 움직였다. 한국에서 정권 교체와 발언 양상을 연결한 선례다. 초록에서 확인되는 분석 단위는 이념성향 추정치다.

**05. 조은미 외 (2024)** · [워드피쉬(Wordfish)를 활용한 국회의원의 이념 측정과 상임위원회 간 의원의 이념 격차 분석: 제19대-20대 국회 상임위원회 회의록을 중심으로](https://kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003141121) · [본문](https://www.basicdata.kr/media/research_journals/9_3.pdf#page=39)<br>
연구방법논총 · 결과·논의

19~20대 상임위 발언의 Wordfish 점수에서 위원장직과 위원회 간 격차가 연관됐다. 같은 의원을 추적해도 진행자 역할과 소속 상임위 변화를 따로 확인할 이유가 있다.

**06. 김정연 (2025)** · [대정부질문의 언어 전략: NLP 기반 품사 분석을 중심으로](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003233576)<br>
커뮤니케이션학 연구 · **초록**

이명박·문재인 정부 대정부질문의 형용사·동사·부사를 분석했다. 야당은 비판적 표현, 여당은 정책을 설명하고 정당화하는 표현을 선호했다. 여야를 맞히는 단서가 어조에 있을 수 있다.

**07. 김정연·양준석 (2025)** · [국회의원들은 무엇을 질문하는가?: 제14-21대 한국 국회 대(對)정부질문 텍스트 분석을 중심으로](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003200655) · [본문](https://sips.re.kr/wp-content/uploads/2025/05/%ED%98%84%EB%8C%80%EC%A0%95%EC%B9%98%EC%97%B0%EA%B5%AC-2025-%EB%B4%84-%EC%A0%9C18%EA%B6%8C-%EC%A0%9C1%ED%98%B8_2.-%EA%B9%80%EC%A0%95%EC%97%B0%EC%99%B8-1.pdf)<br>
현대정치연구 · 그림 3·결론

14~21대 대정부질문에 구조적 토픽 모형을 적용했다. 20대 등 여러 대수에서 야당이 외교·안보·북한 관련 의제를 더 다뤘다. ‘안보’ 주변 문맥의 차이에는 서로 다른 안건을 고른 효과가 섞일 수 있다.

**08. 이혜용·방영심 (2023)** · [‘공정’의 어휘 의미와 담론 의미 - MZ세대를 중심으로 -](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002954977)<br>
이화어문논집 · **초록**

포털·뉴스와 MZ세대 담론에서 능력에 따른 배분, 양적 분배, 절차의 투명성, 논리성, 합리성 등을 구분했다. 국회 용례의 분류 후보로 삼고 분류 불가와 복수 기준을 허용한다.

**09. 김종우·김왕배 (2022)** · [‘공정’ 가치 담론에 관한 대중매체의 정파성과 감정 동학: 주요 일간지 사설을 중심으로](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002856719)<br>
담론201 · **초록**

주요 일간지 사설에서 공정을 다루는 의제와 분노·공포 표현이 매체별로 달랐다. 사설의 분류를 국회의원에게 그대로 적용하기는 어렵다.

**10. 전진영 (2024)** · [제21대 국회 의원안의 성공요인: 단점-분점 시기 당적의 영향력 차이](https://kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003118094)<br>
의정연구 · **초록**

21대 발의 의원안 23,655건을 분석했다. 2022년 집권 세력이 바뀌고 원내 다수당이 유지된 시기에 당적과 가결의 관계가 달라졌다. 발언 자료에서도 집권당과 다수당을 각각 기록할 이유다.

### 여야 지위와 정당의 구분

**11. Hirst 외 (2014)** · [Text to Ideology or Text to Party Status?](https://www.cs.toronto.edu/pub/gh/Hirst-etal-T2PP-2014.pdf#page=12)<br>
From Text to Political Positions: Text Analysis Across Disciplines · 표 1·3·5

캐나다 의원별 영어 발언을 묶고 질의와 토론을 합쳐 상위 500단어를 유지한 SVM 실험이다. 두 회기 각각 내부의 정확도는 83.8%였다. 36대에서 학습해 39대에 적용하면 44.9%, 역방향은 36.8%였다. 해당 시험의 더 많은 표본이 속한 정당만 예측한 기준선은 각각 55.8%, 65.5%다.

**12. Çöltekin 외 (2024)** · [Multilingual Power and Ideology Identification in the Parliament: A Reference Dataset and Simple Baselines](https://aclanthology.org/2024.parlaclarin-1.14/)<br>
ParlaCLARIN IV · §2–3·표 2

이념과 집권 여부를 별도 과제로 두었다. 이념 분류는 의원이 겹치지 않게, 지위 분류는 가능한 경우 같은 의원이 반대 역할을 할 때 평가했다. 영국 문자 단위 TF-IDF 로지스틱 회귀의 시험 macro-F1은 각각 74.9%, 70.9%였다.

**13. Navarretta·Hansen (2025)** · [Is a Party in Government or in Opposition?](https://cris.brighton.ac.uk/ws/portalfiles/portal/60194662/CLARIN2025_ConferenceProceedings.pdf#page=183) · [저자 소속대학 서지](https://researchprofiles.ku.dk/en/publications/is-a-party-in-government-or-in-opposition/)<br>
CLARIN Annual Conference Proceedings 2025 · 표 1–3

2014~2022년 덴마크 두 정당의 발언을 합쳐 여야를 예측했다. TF-IDF와 SVM의 macro-F1은 0.77, DanBERT는 0.82였다. 무작위 분할을 사용해 미래의 정권 교체에도 성능이 유지되는지는 알 수 없다.

**14. Rheault·Cochrane (2020)** · [Word Embeddings for the Analysis of Ideological Placement in Parliamentary Corpora](https://doi.org/10.1017/pan.2019.26)<br>
Political Analysis · 그림 3·표 2

미국·영국·캐나다 의회 텍스트로 정당 위치를 추정했다. 영국에서는 두 번째 축이 여야와 관련됐지만 캐나다에서는 연방제 관련 입장이 두드러졌다. 한국에서도 임베딩 축의 뜻을 실제 발언으로 확인해야 한다.

**15. Wagner 외 (2025)** · [Opposition to Government and Back: How Illiberal Parties Shape Immigration Discourse and Party Competition](https://www.cogitatiopress.com/politicsandgovernance/article/download/9609/4301#page=14)<br>
Politics and Governance · 표 1·그림 4

유럽 8개국 발언 869,080건으로 정당·연도 조합별 임베딩 638개를 추정했다. 극우로 분류한 정당의 이민 담론은 집권 시 완화되고 퇴진 시 강경해지는 경향을 보였다. 퇴진 시 정당군 사이 변화량 차이가 유의했다. 이민 쟁점의 위치 변화와 개별 단어의 용법 반전은 서로 다른 측정 대상이다.

**16. Louwerse·van Well (2026)** · [Opposition Distinctiveness in Parliaments: A Longitudinal Analysis](https://www.cambridge.org/core/journals/government-and-opposition/article/opposition-distinctiveness-in-parliaments-a-longitudinal-analysis/4417623AA0DDF318555F81FF5D6B6FED)<br>
Government and Opposition · 분석·결론

1945~2020년 캐나다·덴마크·네덜란드·영국의 여야를 비교했다. 표결에서 거리가 줄어든 일부 경향과 달리 발언의 감성 격차는 특히 영국·캐나다에서 커졌다. 표결과 발언의 일치를 검증 기준으로 강제할 근거가 약하다.

**17. Hix·Noury (2016)** · [Government-Opposition or Left-Right? The Institutional Determinants of Voting in Legislatures](https://www.cambridge.org/core/journals/political-science-research-and-methods/article/abs/governmentopposition-or-leftright-the-institutional-determinants-of-voting-in-legislatures/DB12FFA0B0B127BE76BC59007236212C)<br>
Political Science Research and Methods · **초록**

16개 입법부의 표결을 비교했다. 다수의 제도적 조건에서 여야 지위가 중요한 설명력이 있었고 정부 구성에 따른 예외도 있었다. 표결에 바탕을 둔 비교정치 근거다.

**18. Matsuo·Fukumoto (2026)** · [Legislators’ Sentiment Analysis Supervised by Legislators](https://repository.essex.ac.uk/41569/1/legislators-sentiment-analysis-supervised-by-legislators.pdf#page=1)<br>
Political Science Research and Methods · 학습 자료 구성

일본 의회의 법안 찬반 토론에서 발언자가 직접 밝힌 입장으로 학습 자료를 만들고 발언의 가운데 3분의 1만 모델에 입력했다. 한국에서도 발언이 특정 법안이나 정책을 명시적으로 평가하는지 따로 기록할 수 있다.

**19. Izumi·Medeiros (2021)** · [Government and Opposition in Legislative Speechmaking: Using Text-As-Data to Estimate Brazilian Political Parties’ Policy Positions](https://www.cambridge.org/core/journals/latin-american-politics-and-society/article/abs/government-and-opposition-in-legislative-speechmaking-using-textasdata-to-estimate-brazilian-political-parties-policy-positions/CA9C1DCB945B8C2FF08B46631EBC444E) · [정정 공지](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/5FE892F88F8D07A8A1DF84D41E95A994/S1531426X21000662a.pdf/government_and_opposition_in_legislative_speechmaking_using_textasdata_to_estimate_brazilian_political_parties_policy_positions_corrigendum.pdf#page=1)<br>
Latin American Politics and Society · **초록**

브라질 상원의 발언 약 64,000건을 감성 분석으로 분류했다. 대통령과 당 지도부의 영향이 발언에서도 나타난다고 보고했다. 대통령제 사례로 참고한다. 그림 1은 [2022년 정정본](https://doi.org/10.1017/lap.2021.66)을 사용해야 한다.

### 정당별 문맥·찬반·주제의 차이

**20. Rodriguez 외 (2023)** · [Embedding Regression: Models for Context-Specific Description and Inference](https://www.cambridge.org/core/journals/american-political-science-review/article/embedding-regression-models-for-contextspecific-description-and-inference/4C90013E5C714C8483ED95CC699022FB)<br>
American Political Science Review · 그림 5·표 4–5

미국 111~114대 의회에서 용례마다 문맥 벡터를 만들고 정당·성별을 설명변수로 회귀했다. 비교 대상 중 ‘이민’의 정당 차이가 가장 컸다. 개혁과 법 집행이라는 차이를 이웃 단어와 실제 문장으로 확인했다.

**21. Kraft·Klemmensen (2024)** · [Lexical Ambiguity in Political Rhetoric: Why Morality Doesn't Fit in a Bag of Words](https://www.cambridge.org/core/journals/british-journal-of-political-science/article/lexical-ambiguity-in-political-rhetoric-why-morality-doesnt-fit-in-a-bag-of-words/BF369893D8B6B6FDF8292366157D84C1)<br>
British Journal of Political Science · 영국 연설 비교

영국 군주 연설과 당 대표 연설에서 공정성 관련 어휘군의 사용 비율 차이는 통상적인 유의수준에 못 미쳤으나 문장 문맥은 갈렸다. 청중과 연설 유형도 중요했다. 영어의 어휘군과 한국어 ‘공정’ 한 단어의 범위는 다르다.

**22. Azarbonyad 외 (2017)** · [Words are Malleable: Computing Semantic Shifts in Political and Media Discourse](https://arxiv.org/pdf/1711.05603)<br>
CIKM · 표 3

영국 대처 정부 시기 하원 발언 640,184건에서 정당별 임베딩을 정렬하고 주변 단어를 비교했다. 정당 분류 F1은 기본 SVM 0.758, 결합 방식 0.806이었다. 이 점수의 정답은 발언 정당이다.

**23. Garí Soler 외 (2022)** · [One Word, Two Sides: Traces of Stance in Contextualized Word Representations](https://aclanthology.org/2022.coling-1.347/)<br>
COLING · §3.2·표 2

영어 찬반 자료 네 종류에서 같은 논제의 같은 단어도 입장에 따라 BERT 표현 유사도가 조금씩 달랐다. 주제의 핵심 명사도 영향을 받았다. 명사만 남기는 실험이 입장 정보를 완전히 지운다고 가정하기 어렵다.

**24. Gentzkow 외 (2019)** · [Measuring Group Differences in High-Dimensional Choices: Method and Application to Congressional Speech](https://web.stanford.edu/~gentzkow/research/politext.pdf#page=2)<br>
Econometrica · 그림 5–7

1873~2016년 미국 의회에서 발언만으로 정당을 추정하는 난도를 분석했다. 가능한 표현 수에 비해 표본이 적을 때의 편향을 다루며, 22개 주제에 걸쳐 주제 선택과 주제 내 표현 차이를 구분했다.

### 의미 변화 측정과 검증

**25. Lopez-Paz·Oquab (2017)** · [Revisiting Classifier Two-Sample Tests](https://openreview.net/pdf?id=SJkXfE5xx#page=1)<br>
ICLR · §2

두 표본의 출처를 별도 평가 자료에서 구분하는 분류기로 분포 차이를 검사한다. 이름, 논제, 문체 중 하나만 체계적으로 달라도 구분이 가능하다. 같은 진영 발언이 반복되는 의회 자료는 독립 표본 가정을 따로 점검해야 한다.

**26. Schlechtweg 외 (2018)** · [Diachronic Usage Relatedness (DURel): A Framework for the Annotation of Lexical Semantic Change](https://aclanthology.org/N18-2027/)<br>
NAACL-HLT · 척도·표 3

독일어 22단어의 용례 1,320쌍을 평가자 5명이 1~4점으로 평정하고 판단 불가는 0으로 구별했다. 평가자 쌍 사이의 스피어만 상관은 0.57~0.68이었다. 같은 시기 안과 시기 사이를 비교한 구조를 진영 안과 진영 사이로 확장할 수 있다.

**27. Schlechtweg 외 (2020)** · [SemEval-2020 Task 1: Unsupervised Lexical Semantic Change Detection](https://aclanthology.org/2020.semeval-1.1/)<br>
SemEval · 과제 정의·주석

4개 언어에서 용례를 사람이 비교해 단어 의미의 생성·소멸 여부와 변화 정도의 순위를 별개로 평가했다. 이번 과제도 차이의 크기와 정권 교체 뒤 방향을 별도로 평가할 수 있다.

**28. Dubossarsky 외 (2019)** · [Time-Out: Temporal Referencing for Robust Modeling of Lexical Semantic Change](https://aclanthology.org/P19-1044/)<br>
ACL · 표 2

목표어에 시기 표시를 붙이고 주변어는 공유하는 방식이다. 합성 실험에서 정렬 방식 대비 SGNS의 F1은 0.67에서 0.74로 올랐고 PPMI는 양쪽 모두 0.69였다. 저장소의 PPMI와 SVD 결합 성능은 따로 검증해야 한다.

**29. Dubossarsky 외 (2017)** · [Outta Control: Laws of Semantic Change and Inherent Biases in Word Representation Models](https://aclanthology.org/D17-1118/)<br>
EMNLP · 대조 실험

시기를 섞거나 재표집해 실제 시간 변화가 사라진 조건에서도 빈도와 변화량 사이의 관계가 나타났다. 낮은 빈도에서 발생하는 가짜 차이를 대조할 근거다.

**30. Del Tredici 외 (2019)** · [Short-Term Meaning Shift: A Distributional Exploration](https://aclanthology.org/N19-1210/)<br>
NAACL-HLT · §5

축구 팬 커뮤니티에서 코사인 거리와 사람의 변화 판단 간 상관은 0.49였다. 한 감독의 이야기로 용례가 쏠려도 큰 변화처럼 보일 수 있었다. 국회에서도 특정 사건을 뺀 뒤 결과가 유지되는지 확인할 이유다.

**31. Liu 외 (2021)** · [Statistically Significant Detection of Semantic Shifts using Contextual Word Embeddings](https://aclanthology.org/2021.eval4nlp-1.11/)<br>
Eval4NLP · 표 3·결론

단어별 순열검정에 거짓발견률(FDR) 보정을 결합했다. 리버풀 팬 자료에서 보정 후 유의한 대상은 3분의 1 미만이었다. 여러 단어를 동시에 시험하면 다중비교 문제가 커진다.

**32. Umarova 외 (2025)** · [Current Semantic-change Quantification Methods Struggle with Discovery in the Wild](https://aclanthology.org/2025.emnlp-main.1791/)<br>
EMNLP · 전체 어휘 평가·사람 검증

선별한 후보에서의 성능과 전체 어휘에서 변화한 단어를 찾아내는 성능이 달랐다. 리버풀 팬 자료에서 대다수 방법의 상위 후보 중 실제 변화로 판정된 비율은 절반 미만이었다. 결과를 본 뒤 흥미로운 단어를 고르면 별도의 탐색 결과로 남긴다.

**33. Shoemark 외 (2019)** · [Room to Glo: A Systematic Comparison of Semantic Change Detection Approaches with Word Embeddings](https://aclanthology.org/D19-1007/)<br>
EMNLP-IJCNLP · §5·실험 결과

한 달 자료에서 시계열을 재구성하고 인공 단어의 빈도와 주변 분포를 조절했다. 기준 시점의 선택이 중요했고 전체 추이를 활용하는 방법이 유리했다. 교체 전후 두 평균과 함께 분기별 추세를 살펴볼 근거다.

### 양극화의 동역학과 해석 범위

**34. Macy 외 (2021)** · [Polarization and Tipping Points](https://pmc.ncbi.nlm.nih.gov/articles/PMC8685663/)<br>
Proceedings of the National Academy of Sciences · 그림 2–4

의견 동역학 시뮬레이션에서 충격을 키우거나 줄일 때 서로 다른 경로를 따르는 조건을 보였다. 반전 지연을 해석할 때 참고할 이론적 모형이다.

**35. Leonard 외 (2021)** · [The Nonlinear Feedback Dynamics of Asymmetric Political Polarization](https://pmc.ncbi.nlm.nih.gov/articles/PMC8685731/)<br>
Proceedings of the National Academy of Sciences · 그림 1·동역학 모형

미국 의회 표결 기반 이념 지표와 여론을 이용해 자기강화 및 비대칭적 양극화를 설명했다. 정당별 변화 속도가 다를 수 있다는 가설을 준다. 국회 발언에 적용하려면 언어 지표와 모형 변수의 관계를 따로 검증해야 한다.

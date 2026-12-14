# results/ — 국회 프로젝트 실험 결과

## 2017년 정권 교체와 진영 분류

[P2 비교 결과와 해석](p2_f1/README.md) · [오프라인 보고서와 표](p2_f1/P2-F1-results.zip) · [실험 설계](../docs/P2_COMPARISON.md)

23개 개념어 중 교체 전 기준을 넘은 16개를 비교했다. 교체 후 진영 분류 정확도가 50% 미만인 단어는 지위어 4개 중 0개, 정체성어 12개 중 1개였다.

## ‘책임’ 보조 실험

[결과 요약](ASSEMBLY_FINDINGS.md) · [그래프와 집계 ZIP](Hi-Assembly-results.zip) · [실제 발언 분석](full_responsibility/README.md) · [합성 실험](injection_full/README.md) · [재현 방법](../docs/INJECTION_CHECK.md)

## 기존 실험

스크립트가 쓰는 JSON입니다. 손으로 고치지 않고, 보고서·문서의 숫자는 여기서 가져옵니다.

| 파일 | 내용 | 만드는 스크립트 |
|---|---|---|
| `tokenizers.json` | 토크나이저 후보 5개의 속도·어휘 수·개념어 회수율·접두사 보존 (`docs/TOKENIZER.md`) | `scripts/p2_prep/compare_tokenizers.py` |
| `gate_counts.json` | 장 반전 설계 관문: 후보 개념어 30개의 진영(임시)×정권 교체(2017·2022) 전후 12개월·분기별 용례·화자 수, '공정' 2019 주간 계열, 자녀+입시 언급 주간 계열. 정규식 근사치 | `scripts/p2_prep/gate_counts.py` |

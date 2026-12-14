"""국회 발언의 찬반·평가·부정 표현을 분리하는 비교 실험용 사전.

StanceTokenizer로 문맥을 한 번 정한 뒤 split_cues로 같은 문맥을 나눈다.
기존 Tokenizer의 결과만으로는 탈락한 부정 보조 용언을 복원할 수 없다.

단서는 입장 라벨이 아니다. '이의가 없다'의 형식적 부정, '반대하지 않는다'의
부정 범위, 양보절이나 인용문의 실제 화자·대상은 판정하지 않는다. 단서를
제외한 뒤에도 다른 명사 선택이나 의제에 찬반 정보가 남을 수 있다.
"""
from __future__ import annotations

from collections.abc import Iterable

from .tokenizer import Tokenizer


# 내용어 필터에서 빠지는 형태소를 복원한다. '안'은 안건(案)·내부(內),
# '못'은 명사로도 쓰이므로 부정부사에만 품사 표지를 붙인다.
_MARKERS = {
    ("안", "MAG"): "안/MAG",
    ("못", "MAG"): "못/MAG",
    ("아니", "VCN"): "아니다",
    ("않", "VX"): "않다",
    ("못하", "VX"): "못하다",
    ("말", "VX"): "말다",
    ("아니하", "VX"): "아니하다",
    ("지만", "EC"): "지만/EC",
    ("더라도", "EC"): "더라도/EC",
    ("그러나", "MAJ"): "그러나",
    ("하지만", "MAJ"): "하지만",
    ("그렇지만", "MAJ"): "그렇지만",
}

# 결과나 진영 정보를 참조하지 않고 정한 단어 목록. 접두사가 붙은 개념어
# ('불공정', '불평등' 등)는 일괄적으로 부정 단서로 분류하지 않는다.
CUE_TERMS = frozenset({
    *_MARKERS.values(),
    "찬성", "반대", "동의", "이의", "지지", "반발", "수용", "거부", "환영", "규탄",
    "긍정", "부정", "인정", "부인", "찬사", "비판", "비난", "우려", "유감", "반박",
    "타당", "부당", "적절", "부적절", "불합리", "불가", "불가능", "미흡",
    # 같은 형용사도 문맥에 따라 적절/XR + 하/XSA 또는 적절하/VA로 분석된다.
    "타당하다", "부당하다", "적절하다", "부적절하다", "불합리하다", "불가능하다", "미흡하다",
    "좋다", "나쁘다", "옳다", "그르다", "잘못", "잘못되다", "없다", "안되다",
})


class StanceTokenizer(Tokenizer):
    """기본 토크나이저의 마스크·접두사·문장 경계 처리를 공유한다."""

    def _morphs(self, tokens):
        out = []
        start = 0
        for index, token in enumerate(tokens):
            marker = _MARKERS.get((token.form, token.tag.split("-")[0]))
            if marker is not None:
                out.extend(super()._morphs(tokens[start:index]))
                out.append(marker)
                start = index + 1
        out.extend(super()._morphs(tokens[start:]))
        return out


def split_cues(tokens: Iterable[str]) -> tuple[list[str], list[str]]:
    """정확히 일치하는 단서와 나머지를 각각 원래 순서와 중복을 유지해 반환한다."""
    cues, rest = [], []
    for token in tokens:
        (cues if token in CUE_TERMS else rest).append(token)
    return cues, rest

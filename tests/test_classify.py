from tiktok_phone.classify import NicheClassifier
from tiktok_phone.config import load_profile


def prof():
    return load_profile({"niche": {"include": {"keywords": ["treino"], "hashtags": ["gym"]},
                                   "exclude": {"keywords": ["receita"]}}})


def test_text_rules():
    c = NicheClassifier(prof())
    ev = c.text_evidence(["Meu treino de hoje", "#gym #fyp"])
    assert ev.score > 2 and not ev.ad
    d = c.decide(ev, [], final=True)
    assert d.label == "watch"
    ev = c.text_evidence(["Receita de bolo"])
    assert c.decide(ev, [], final=True).label == "skip"


def test_ad_and_live():
    c = NicheClassifier(prof())
    assert c.text_evidence(["Loja X", "Publicidade"]).ad
    assert c.decide(c.text_evidence(["LIVE agora", "Fulano"]), [], final=True).kind == "live"


def test_photo_post_is_carousel():
    from tiktok_phone.classify import PHOTO_RE
    assert PHOTO_RE.search("meutreinador • Foto")
    assert PHOTO_RE.search("someone · Photo")
    assert not PHOTO_RE.search("Fotografia de treino")


def test_community_card_is_skipped():
    from tiktok_phone.classify import NicheClassifier
    from tiktok_phone.config import load_profile
    c = NicheClassifier(load_profile("profiles/fitness.yaml"), clip=None)
    tev = c.text_evidence(["!: Comunidade", "Mais em: Treino fitness ›", "#gym #treino",
                           "Não tenho interesse", "Acessar a Comunida..."])
    assert tev.community
    d = c.decide(tev, [], True)
    assert d.label == "skip" and d.kind == "community"


def test_visual_only_needs_stronger_evidence():
    import numpy as np
    from tiktok_phone.classify import NicheClassifier, TextEvidence
    from tiktok_phone.config import load_profile
    c = NicheClassifier(load_profile("profiles/fitness.yaml"), clip=None)
    c.visual_margin = lambda embs: (0.73, ["clip:0.230/0.214"])      # p ~ 0.675
    d = c.decide(TextEvidence(), [np.zeros(3)], True)
    assert d.label == "skip" and "visual_only_weak" in d.reasons
    c.visual_margin = lambda embs: (3.2, ["clip:strong"])           # p ~ 0.96
    assert c.decide(TextEvidence(), [np.zeros(3)], True).label == "watch"


def test_paid_partnership_is_not_an_ad():
    from tiktok_phone.classify import NicheClassifier
    from tiktok_phone.config import load_profile
    c = NicheClassifier(load_profile("profiles/fitness.yaml"), clip=None)
    assert not c.text_evidence(["PROVADOR SHEIN", "Parceria paga"]).ad
    assert c.text_evidence(["Patrocinado", "Saiba mais"]).ad

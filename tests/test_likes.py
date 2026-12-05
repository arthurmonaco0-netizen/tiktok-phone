import random
from tiktok_phone.config import Likes
from tiktok_phone.likes import LikePlanner, like_count, parse_count


def test_parse_count():
    assert parse_count("4.443") == 4443
    assert parse_count("79,1 mil") == 79100
    assert parse_count("1,2 mi") == 1200000
    assert parse_count("12.3K") == 12300
    assert parse_count("881") == 881
    assert parse_count("Perfil") is None


def test_like_count_takes_topmost_rail_number():
    ocr = [{"text": "4.443", "box": (0.85, 0.72, 0.96, 0.74)},
           {"text": "79,1 mil", "box": (0.85, 0.58, 0.97, 0.59)},
           {"text": "Perfil", "box": (0.85, 0.93, 0.92, 0.94)}]
    assert like_count(ocr) == 79100


def test_planner_spacing_and_threshold():
    pl = LikePlanner(Likes(), random.Random(1))
    liked = []
    for n in range(1, 3001):
        assert not pl.want(n, True, 4999)          # below 5 mil never
        if pl.want(n, True, 10_000):
            liked.append(n)
            pl.done(n)
    gaps = [b - a for a, b in zip(liked, liked[1:])]
    assert min(gaps) >= 7 and max(gaps) <= 23
    assert 12 <= sum(gaps) / len(gaps) <= 18
    assert len(set(gaps)) > 5                      # not a fixed rhythm


def test_rail_likes_picks_count_under_heart():
    from tiktok_phone.likes import rail_likes
    assert rail_likes([{"text": "S.634", "box": (0.2, 0.55, 0.8, 0.62)}]) == 5634
    assert rail_likes([{"text": "+", "box": (0.3, 0.0, 0.6, 0.1)},
                       {"text": "24", "box": (0.3, 0.55, 0.6, 0.62)}]) == 24
    assert rail_likes([]) is None

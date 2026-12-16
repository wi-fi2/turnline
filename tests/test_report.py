from turnline.report import replay_paired_table


def ep(file, *turns):
    return {
        "file": file,
        "turns": [{"turn": i + 1, "status": s, "marks_ms": {"tts_first_audio": ms} if ms else {}} for i, (s, ms) in enumerate(turns)],
    }


def test_paired_replay_uses_every_episode_and_the_jointly_answered_subset():
    fixed = {
        "summary": {"policy": "fixed"},
        "episodes": [ep("a", ("done", 1000)), ep("b", ("interrupted", None), ("done", 1500)), ep("c", ("done", 900))],
    }
    model = {
        "summary": {"policy": "model"},
        "episodes": [ep("a", ("done", 1200)), ep("b", ("done", 1300)), ep("c", ("interrupted", None), ("done", 2000))],
    }
    rows = replay_paired_table([fixed, model]).splitlines()[2:]
    # (a) all three episodes, last turn; (b) only episode "a" had its first turn answered under both.
    assert rows[0].split("|")[2:8] == [" 3 ", " 1000 / 1450 ", "  ", " 1 ", " 1000 / 1000 ", "  "]
    assert rows[1].split("|")[2:8] == [" 3 ", " 1300 / 1930 ", " +200 ", " 1 ", " 1200 / 1200 ", " +200 "]

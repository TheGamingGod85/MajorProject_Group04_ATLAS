"""F01: raw user instructions → clear, actionable tasks."""

from major_browser_agent.understanding import understand, format_understanding


def test_detects_browser_intent_from_action_verb():
    u = understand("play Blinding Lights on YouTube Music")
    assert u.kind == "browser"
    assert u.site == "music.youtube.com"
    assert "Blinding Lights" in u.goal


def test_extracts_explicit_url():
    u = understand("go to https://github.com/foo/bar and star the repo")
    assert u.kind == "browser"
    assert u.site.startswith("https://github.com")


def test_strips_politeness_and_filler():
    u = understand("Please could you open Gmail for me")
    assert u.goal.lower().startswith("open gmail")
    assert u.kind == "browser"
    assert u.site == "mail.google.com"


def test_splits_compound_instruction_into_sub_goals():
    u = understand("Go to YouTube, search for cats, and play the first result")
    assert u.steps == ["Go to YouTube", "search for cats", "play the first result"]


def test_splits_on_then_and_semicolon():
    u = understand("open wikipedia; then search for otters")
    assert u.steps == ["open wikipedia", "search for otters"]


def test_does_not_split_when_clauses_are_not_actions():
    u = understand("search for photos of cats and dogs")
    assert u.steps == []


def test_greeting_is_not_a_browser_task():
    u = understand("hello there, how are you?")
    assert u.kind == "conversation"
    assert u.site is None
    assert u.steps == []


def test_empty_input_is_safe():
    u = understand("   ")
    assert u.kind == "conversation"


def test_formatted_block_carries_site_and_sub_goals():
    block = format_understanding(
        understand("open youtube, search for lo-fi, and play the first video")
    )
    assert "[Task understanding]" in block
    assert "browser task" in block
    assert "youtube.com" in block
    assert "Sub-goals:" in block

from app.knowledge import KnowledgeBase, default_kb, load_articles, tokenize


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("Why is MY transfer pending?") == ["transfer", "pending"]


def test_articles_are_split_by_heading():
    titles = {a.title for a in load_articles()}
    assert {"Lost or stolen card", "Pending transactions", "Settlement period"} <= titles


def test_search_finds_the_right_article():
    top_article, _ = default_kb().search("my card was stolen")[0]
    assert top_article.title == "Lost or stolen card"


def test_search_pending_transfer():
    titles = [a.title for a, _ in default_kb().search("transfer still pending")]
    assert "Pending transactions" in titles


def test_search_returns_nothing_for_unrelated_query():
    assert default_kb().search("pizza recipe") == []


def test_empty_knowledge_base_is_safe():
    assert KnowledgeBase([]).search("anything") == []

"""Boolean retrieval sederhana di atas inverted index (AND / OR / NOT)."""


def _docs(index, term):
    return set(index[term]["postings"]) if term in index else set()


def boolean_and(index, terms):
    sets = [_docs(index, t) for t in terms]
    return set.intersection(*sets) if sets else set()


def boolean_or(index, terms):
    return set.union(*[_docs(index, t) for t in terms]) if terms else set()


def boolean_not(index, all_docs, term):
    return set(all_docs) - _docs(index, term)

from itertools import combinations

from sklearn.metrics.pairwise import cosine_similarity


def get_cosine(vec1, vec2):
    return cosine_similarity([vec1], [vec2])[0][0]


def generate_edge_links(word_vectors, df, vocabulary, edges_threshold=0.8):
    """Use the fitted vectorizer's indices, even for a partial embedding vocabulary."""
    edges = set()
    for document in df["cleaned_text"]:
        words = sorted({w for w in document if w in vocabulary and w in word_vectors})
        if len(words) < 2:
            continue
        similarity = cosine_similarity([word_vectors[w] for w in words])
        for i, j in combinations(range(len(words)), 2):
            if similarity[i, j] > edges_threshold:
                edges.add((vocabulary[words[i]], vocabulary[words[j]]))
    return sorted(edges)

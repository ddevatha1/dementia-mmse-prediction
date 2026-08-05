# dementia_utils/functions.py

import math
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import spacy
try:
    from fastcoref import FCoref
    _have_fastcoref = True
except Exception:
    FCoref = None
    _have_fastcoref = False

# Lazily initialize heavy NLP models; fall back if unavailable
coref_model = None
if _have_fastcoref:
    try:
        coref_model = FCoref()
    except Exception:
        coref_model = None

try:
    nlp = spacy.load('en_core_web_sm')
except Exception:
    nlp = None

# Assume SBERT model is already loaded
from sentence_transformers import SentenceTransformer
_sbert_model = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# 1) Sentence-to-Sentence Embedding Similarity (mean only)
# -----------------------------
def adjacent_cosine_similarity(sentences: list) -> float:
    """
    Compute mean cosine similarity between adjacent sentences.
    """
    if len(sentences) < 2:
        return 0.0
    
    embeddings = [_sbert_model.encode(s, show_progress_bar=False) for s in sentences]
    sims = []
    for i in range(len(embeddings) - 1):
        a = embeddings[i].reshape(1, -1)
        b = embeddings[i + 1].reshape(1, -1)
        sims.append(float(cosine_similarity(a, b)[0, 0]))
    return float(np.mean(sims)) if sims else 0.0


# -----------------------------
# 2) Windowed / Global Embedding Coherence
# -----------------------------
def windowed_embedding_coherence(sentences: list) -> float:
    """
    Compute average pairwise similarity within sliding windows.
    """

    window = max(2, round(len(sentences) / 4))

    if len(sentences) < 2:
        return 0.0
    
    embeddings = [_sbert_model.encode(s, show_progress_bar=False) for s in sentences]
    scores = []
    for i in range(len(embeddings) - window + 1):
        window_emb = embeddings[i:i+window]
        pair_sims = []
        for j in range(window):
            for k in range(j+1, window):
                a = window_emb[j].reshape(1, -1)
                b = window_emb[k].reshape(1, -1)
                pair_sims.append(float(cosine_similarity(a, b)[0, 0]))
        scores.append(np.mean(pair_sims))
    return float(np.mean(scores)) if scores else 0.0


# -----------------------------
# 2b) Sentence-to-Sentence Embedding Variance (NEW - HIGH ROI)
# -----------------------------
def sentence_embedding_variance(sentences: list) -> float:
    """
    Compute variance of sentence-to-sentence similarity changes.
    Higher variance indicates more erratic semantic progression (cognitive decline indicator).
    """
    if len(sentences) < 3:
        return 0.0
    
    embeddings = _sbert_model.encode(sentences, show_progress_bar=False)
    sims = []
    for i in range(len(embeddings) - 1):
        a = embeddings[i].reshape(1, -1)
        b = embeddings[i + 1].reshape(1, -1)
        sims.append(float(cosine_similarity(a, b)[0, 0]))
    
    return float(np.var(sims)) if len(sims) > 1 else 0.0


# -----------------------------
# 2c) Global Coherence (First vs Last Sentence Similarity - HIGH ROI)
# -----------------------------
def global_coherence(sentences: list) -> float:
    """
    Compute similarity between first and last sentence.
    Lower values indicate topic wandering (cognitive decline indicator).
    """
    if len(sentences) < 2:
        return 0.0
    
    first_emb = _sbert_model.encode(sentences[0], show_progress_bar=False).reshape(1, -1)
    last_emb = _sbert_model.encode(sentences[-1], show_progress_bar=False).reshape(1, -1)
    
    return float(cosine_similarity(first_emb, last_emb)[0, 0])


# -----------------------------
# 2d) Semantic Progression Slope
# -----------------------------
def semantic_progression_slope(sentences: list) -> float:
    """
    Compute the linear trend of semantic similarity over the transcript.
    Declining trend may indicate cognitive fatigue or topic drift.
    """
    if len(sentences) < 3:
        return 0.0
    
    embeddings = _sbert_model.encode(sentences, show_progress_bar=False)
    # Compute similarity of each sentence to the first sentence
    first_emb = embeddings[0].reshape(1, -1)
    sims = []
    for i in range(1, len(embeddings)):
        curr_emb = embeddings[i].reshape(1, -1)
        sims.append(float(cosine_similarity(first_emb, curr_emb)[0, 0]))
    
    if len(sims) < 2:
        return 0.0
    
    # Fit linear regression to get slope
    x = np.arange(len(sims))
    slope = np.polyfit(x, sims, 1)[0]
    return float(slope)


# -----------------------------
# 3) Intra-Sentence Repetition
# -----------------------------
def intra_sentence_repetition(sentences: list) -> float:
    """
    Fraction of repeated content-word lemmas within each sentence.
    Assumes input is list of lists of content-word lemmas.
    """
    if not sentences:
        return 0.0
    
    fractions = []
    for sent in sentences:
        if not sent:
            continue
        counts = Counter(sent)
        repeated = sum(1 for v in counts.values() if v > 1)
        fractions.append(repeated / len(sent))
    return float(np.mean(fractions)) if fractions else 0.0


# -----------------------------
# 4) Lexical / Content-Word Overlap
# -----------------------------
def lexical_overlap(sentences: list) -> float:
    """
    Compute Jaccard similarity between adjacent sentences.
    Assumes input is list of sets of content-word lemmas.
    """
    if len(sentences) < 2:
        return 0.0
    overlaps = []
    for i in range(len(sentences)-1):
        s1, s2 = set(sentences[i]), set(sentences[i+1])
        if not s1 or not s2:
            continue
        overlaps.append(len(s1 & s2) / len(s1 | s2))
    return float(np.mean(overlaps)) if overlaps else 0.0


# -----------------------------
# 5) Disfluency & Filler Rate
# -----------------------------
def filler_rate(sentences: list) -> float:
    """
    sentences: list of strings (participant speech)
    """
    if not sentences:
        return 0.0
    fillers = {"um", "uh", "you know", "like", "well", "so", "hmm", "ah", "er"}
    total_tokens = 0
    total_fillers = 0
    for sentence in sentences:
        tokens = sentence.lower().split()
        total_tokens += len(tokens)
        total_fillers += sum(1 for t in tokens if t in fillers or (t.startswith("&-") and t[2:] in fillers))
    return total_fillers / total_tokens if total_tokens > 0 else 0.0


# 6) Coref Chain Metrics

# -----------------------------
# 6a) Average Chain Length  
# -----------------------------
def avg_chain_len(sentences: list):
    if coref_model is None:
        return 0.0

    corpus = " ".join(sentences)

    result = coref_model.predict([corpus])[0]
    clusters = result.clusters

    lens = list()
    for cluster in clusters:
        lens.append(len(cluster))
    
    return np.mean(lens) if lens else 0.0


# -----------------------------
# 6b) Coreference Density  
# -----------------------------
def coref_density(sentences: list):
    if coref_model is None:
        return 0.0

    corpus = " ".join(sentences)

    total_len = len(corpus.split())
    result = coref_model.predict([corpus])[0]

    num_mentions = sum(len(chain) for chain in result.clusters)

    return num_mentions / total_len if total_len > 0 else 0.0


# -----------------------------
# 6c) Singleton Ratio
# -----------------------------
def singleton_ratio(sentences: list):
    if coref_model is None:
        return 0.0

    corpus = " ".join(sentences)

    result = coref_model.predict([corpus])[0]
    total_len = len(result.clusters)

    numerator = sum(1 for chain in result.clusters if len(chain) == 1)
    return numerator / total_len if total_len else 0.0


# -----------------------------
# 6d) Entity Transition / Entropy
# -----------------------------
def entity_transition_entropy(sentences: list) -> float:
    """
    Compute entropy of entity transitions.
    transitions: list of strings like 'S', 'O', 'X' per sentence.
    Metric: mean entropy score across all mentioned entities (coref resolved)
    """

    if coref_model is None or nlp is None:
        return 0.0

    # coreference resolution model
    text = " ".join(sentences)

    result = coref_model.predict(
        texts = [text],
    )[0]

    words_list = [f"{word} " for word in text.split()]

    spans_list = dict()

    for i, entities in enumerate(result.clusters):
        mentions_list = []
        for entity in entities:
            _, span = result.char_map[entity]
            mentions_list.append(span)
        spans_list[i] = mentions_list

    indices_dict = dict()

    for id, spans in spans_list.items():
        indices = list()
        for span in spans:
            start, end = span
            for i, word in enumerate(words_list):
                if end <= 0:
                    indices.append(i-1)
                    break
                else:
                    end -= len(word)
        indices_dict[id] = indices

    text_no_punct = " ".join(t.text for t in nlp(text) if not t.is_punct)
    doc = nlp(text_no_punct)

    entity_grid = list() # list of lists, each ent stores a list of roles

    for id, indices in indices_dict.items():
        roles = list()
        for i in indices:
            token = doc[i]
            if 'subj' in token.dep_:
                roles.append('S')
            elif 'obj' in token.dep_:
                roles.append('O')
            elif 'conj' in token.dep_:
                head_dep = token.head
                while 'conj' in head_dep.dep_:
                    head_dep = head_dep.head
                if 'subj' in head_dep.dep_:
                    roles.append('S')
                elif 'obj' in head_dep.dep_:
                    roles.append('O')
                else:
                    roles.append('X')    
        entity_grid.append(roles)

    transition_scores = list()

    for roles in entity_grid:
        if len(roles) == 0:
            continue
        transitions = list()
        for i in range(len(roles)-1):
            transitions.append(f'{roles[i]}{roles[i+1]}')
        set_transitions = set(transitions)
        entropy_sum = 0
        for item in set_transitions:
            p_t = transitions.count(item) / len(transitions)
            entropy_sum += (p_t * math.log2(p_t))
        transition_scores.append(-entropy_sum)
    
    return np.mean(transition_scores) if transition_scores else 0.0


# -----------------------------
# Additional Features for Random Forest Model
# -----------------------------

# 1. Lexical Richness / Vocabulary Degradation
def type_token_ratio(tokens: list) -> float:
    """Type-Token Ratio: measures lexical diversity."""
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def mattr(tokens: list, window: int = 50) -> float:
    """Moving Average Type-Token Ratio (handles text length bias)."""
    if len(tokens) < window:
        return type_token_ratio(tokens)
    
    scores = []
    for i in range(len(tokens) - window + 1):
        window_tokens = tokens[i:i+window]
        scores.append(len(set(window_tokens)) / window)
    return float(np.mean(scores)) if scores else 0.0


def content_word_ratio(doc) -> float:
    """Ratio of content words (NOUN, VERB, ADJ, ADV) to total words."""
    if nlp is None:
        return 0.0
    if isinstance(doc, str):
        doc = nlp(doc)
    content = [t for t in doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}]
    return len(content) / len(doc) if len(doc) else 0.0


# 2. Pronoun Usage
def pronoun_noun_ratio(doc) -> float:
    """Pronoun to noun ratio (higher in dementia)."""
    if nlp is None:
        return 0.0
    if isinstance(doc, str):
        doc = nlp(doc)
    pron = sum(1 for t in doc if t.pos_ == "PRON")
    noun = sum(1 for t in doc if t.pos_ in {"NOUN", "PROPN"})
    return pron / noun if noun else 0.0


# 3. Syntactic Complexity
def mean_sentence_length(sentences: list) -> float:
    """Mean sentence length in words."""
    if not sentences:
        return 0.0
    lengths = [len(s.split()) for s in sentences if s.strip()]
    return float(np.mean(lengths)) if lengths else 0.0


def avg_dependency_depth(doc) -> float:
    """Average dependency tree depth (lower in dementia)."""
    if nlp is None:
        return 0.0
    if isinstance(doc, str):
        doc = nlp(doc)
    depths = []
    for token in doc:
        depth = 0
        head = token
        while head.head != head:
            head = head.head
            depth += 1
        depths.append(depth)
    return float(np.mean(depths)) if depths else 0.0


# 4. Semantic Drift
def topic_drift(sentences: list) -> float:
    """Sentence to overall topic similarity (lower = more drift)."""
    if len(sentences) < 2:
        return 0.0
    
    embeddings = _sbert_model.encode(sentences, show_progress_bar=False)
    doc_embedding = np.mean(embeddings, axis=0).reshape(1, -1)
    
    sims = cosine_similarity(embeddings, doc_embedding)
    return float(np.mean(sims))


# 5. Idea Density
def idea_density(doc) -> float:
    """Propositions per word (reduced in dementia)."""
    if nlp is None:
        return 0.0
    if isinstance(doc, str):
        doc = nlp(doc)
    propositions = sum(
        1 for t in doc
        if t.pos_ in {"VERB", "ADJ", "ADV", "ADP"}
    )
    return propositions / len(doc) if len(doc) else 0.0


# 6. Inter-sentence Repetition
def inter_sentence_repetition(sentences: list) -> float:
    """Cross-sentence word repetition rate."""
    if not sentences:
        return 0.0
    
    seen = set()
    repeats = 0
    total = 0

    for sent in sentences:
        words = sent.lower().split()
        total += len(words)
        for w in words:
            if w in seen:
                repeats += 1
            seen.add(w)

    return repeats / total if total else 0.0


# 7. Fragment Detection
def fragment_ratio(doc) -> float:
    """Ratio of sentences without verbs (incomplete sentences)."""
    if nlp is None:
        return 0.0
    if isinstance(doc, str):
        doc = nlp(doc)
    frags = sum(1 for s in doc.sents if not any(t.pos_ == "VERB" for t in s))
    total = len(list(doc.sents))
    return frags / total if total else 0.0


# 8. Named Entity Usage
def named_entity_rate(doc) -> float:
    """Named entity rate (lower in dementia)."""
    if nlp is None:
        return 0.0
    if isinstance(doc, str):
        doc = nlp(doc)
    ents = len(doc.ents)
    tokens = len(doc)
    return ents / tokens if tokens else 0.0


# 9. Generic Word Usage
GENERIC_WORDS = {"thing", "stuff", "something", "that", "this"}

def generic_word_rate(tokens: list) -> float:
    """Rate of generic/vague words (higher in dementia)."""
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t.lower() in GENERIC_WORDS) / len(tokens)


# 10. Sentence Start Repetition
def sentence_start_repetition(sentences: list) -> float:
    """Rate of repeated sentence starts."""
    if not sentences:
        return 0.0
    starts = [s.split()[0].lower() for s in sentences if s.split()]
    if not starts:
        return 0.0
    counts = Counter(starts)
    repeats = sum(v for v in counts.values() if v > 1)
    return repeats / len(starts)


# ============================================================================
# COMPREHENSIVE FEATURE EXTRACTION FUNCTION
# ============================================================================

def extract_all_features(sentences: list, doc_text: str = None) -> dict:
    """
    Extract all linguistic features from a list of sentences.
    Returns a feature dictionary containing all available features.
    
    Args:
        sentences: List of sentence strings
        doc_text: Optional full document text (if None, will join sentences)
    
    Returns:
        Dictionary with feature names as keys and feature values as floats
    """
    if not sentences:
        return {
            'adjacent_cosine_sim': 0.0,
            'windowed_coherence': 0.0,
            'intra_sent_repetition': 0.0,
            'lexical_overlap': 0.0,
            'filler_rate': 0.0,
            'avg_chain_len': 0.0,
            'coref_density': 0.0,
            'singleton_ratio': 0.0,
            'entity_transition_entropy': 0.0,
            'type_token_ratio': 0.0,
            'mattr': 0.0,
            'content_word_ratio': 0.0,
            'pronoun_noun_ratio': 0.0,
            'avg_dependency_depth': 0.0,
            'idea_density': 0.0,
            'fragment_ratio': 0.0,
            'named_entity_rate': 0.0,
            'mean_sentence_length': 0.0,
            'topic_drift': 0.0,
            'inter_sent_repetition': 0.0,
            'generic_word_rate': 0.0,
            'sentence_start_repetition': 0.0,
        }
    
    # Prepare text
    text = " ".join(sentences)
    if doc_text is None:
        doc_text = text
    
    # Parse with spaCy if available
    doc = None
    tokens = []
    content_lemmas = []
    
    if nlp is not None:
        try:
            doc = nlp(doc_text)
            tokens = [t.text for t in doc]
            content_lemmas = [t.lemma_ for t in doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}]
        except Exception:
            doc = None
            tokens = text.split()
            content_lemmas = []
    else:
        tokens = text.split()
    
    features = {}
    
    # ===== Embedding-based features =====
    try:
        features['adjacent_cosine_sim'] = adjacent_cosine_similarity(sentences)
    except Exception:
        features['adjacent_cosine_sim'] = 0.0
    
    try:
        features['windowed_coherence'] = windowed_embedding_coherence(sentences)
    except Exception:
        features['windowed_coherence'] = 0.0
    
    try:
        features['topic_drift'] = topic_drift(sentences)
    except Exception:
        features['topic_drift'] = 0.0
    
    # ===== Repetition features =====
    try:
        # Prepare content word lemmas per sentence for intra-sentence repetition
        sent_lemmas = []
        if nlp is not None:
            for s in sentences:
                try:
                    s_doc = nlp(s)
                    s_lemmas = [t.lemma_ for t in s_doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}]
                    sent_lemmas.append(s_lemmas)
                except Exception:
                    sent_lemmas.append([])
        features['intra_sent_repetition'] = intra_sentence_repetition(sent_lemmas)
    except Exception:
        features['intra_sent_repetition'] = 0.0
    
    try:
        features['inter_sent_repetition'] = inter_sentence_repetition(sentences)
    except Exception:
        features['inter_sent_repetition'] = 0.0
    
    try:
        features['sentence_start_repetition'] = sentence_start_repetition(sentences)
    except Exception:
        features['sentence_start_repetition'] = 0.0
    
    # ===== Lexical features =====
    try:
        # Lexical overlap needs sets of content words per sentence
        sent_sets = []
        if nlp is not None:
            for s in sentences:
                try:
                    s_doc = nlp(s)
                    s_lemmas = [t.lemma_ for t in s_doc if t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}]
                    sent_sets.append(s_lemmas)
                except Exception:
                    sent_sets.append([])
        features['lexical_overlap'] = lexical_overlap(sent_sets)
    except Exception:
        features['lexical_overlap'] = 0.0
    
    # ===== Disfluency features =====
    try:
        features['filler_rate'] = filler_rate(sentences)
    except Exception:
        features['filler_rate'] = 0.0
    
    # ===== Coreference features =====
    try:
        features['avg_chain_len'] = avg_chain_len(sentences)
    except Exception:
        features['avg_chain_len'] = 0.0
    
    try:
        features['coref_density'] = coref_density(sentences)
    except Exception:
        features['coref_density'] = 0.0
    
    try:
        features['singleton_ratio'] = singleton_ratio(sentences)
    except Exception:
        features['singleton_ratio'] = 0.0
    
    try:
        features['entity_transition_entropy'] = entity_transition_entropy(sentences)
    except Exception:
        features['entity_transition_entropy'] = 0.0
    
    # ===== Lexical richness features =====
    try:
        features['type_token_ratio'] = type_token_ratio(tokens)
    except Exception:
        features['type_token_ratio'] = 0.0
    
    try:
        features['mattr'] = mattr(tokens, window=50)
    except Exception:
        features['mattr'] = 0.0
    
    # ===== Syntactic and semantic features =====
    if doc is not None:
        try:
            features['content_word_ratio'] = content_word_ratio(doc)
        except Exception:
            features['content_word_ratio'] = 0.0
        
        try:
            features['pronoun_noun_ratio'] = pronoun_noun_ratio(doc)
        except Exception:
            features['pronoun_noun_ratio'] = 0.0
        
        try:
            features['avg_dependency_depth'] = avg_dependency_depth(doc)
        except Exception:
            features['avg_dependency_depth'] = 0.0
        
        try:
            features['idea_density'] = idea_density(doc)
        except Exception:
            features['idea_density'] = 0.0
        
        try:
            features['fragment_ratio'] = fragment_ratio(doc)
        except Exception:
            features['fragment_ratio'] = 0.0
        
        try:
            features['named_entity_rate'] = named_entity_rate(doc)
        except Exception:
            features['named_entity_rate'] = 0.0
    else:
        features['content_word_ratio'] = 0.0
        features['pronoun_noun_ratio'] = 0.0
        features['avg_dependency_depth'] = 0.0
        features['idea_density'] = 0.0
        features['fragment_ratio'] = 0.0
        features['named_entity_rate'] = 0.0
    
    # ===== Other features =====
    try:
        features['mean_sentence_length'] = mean_sentence_length(sentences)
    except Exception:
        features['mean_sentence_length'] = 0.0
    
    try:
        features['generic_word_rate'] = generic_word_rate(tokens)
    except Exception:
        features['generic_word_rate'] = 0.0
    
    return features

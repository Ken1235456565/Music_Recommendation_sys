# Candidate-owned data-cleaning functions recovered from the CSYE7105 course notebook.
import re, html, heapq
import pandas as pd

CONFIG_2023 = {'project_root': '.', 'review_path': 'data/raw/Digital_Music.jsonl.gz', 'meta_path': 'data/raw/meta_Digital_Music.jsonl.gz', 'output_dir': 'local_evidence/course_outputs', 'review_progress_every': 200000, 'top_k_reviews': 5, 'min_char_len': 20, 'min_word_len': 5, 'max_review_words': 120, 'num_workers': 8, 'review_batch_size': 20000, 'keep_english_only': True, 'chunk_words': 180, 'overlap_words': 40, 'flush_every_items': 5000, 'chunk_progress_every_items': 10000}

def safe_str(x):
    """将输入安全转成字符串"""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return str(x)

def clean_basic_text(text):
    """
    基础文本清洗：
    1. 转字符串
    2. HTML反转义
    3. 去掉html标签
    4. 压缩多余空白
    """
    text = safe_str(text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def list_to_text(x, sep=" | "):
    """将 list / str / None 统一转成字符串"""
    if x is None:
        return ""
    if isinstance(x, list):
        vals = [clean_basic_text(i) for i in x if clean_basic_text(i)]
        return sep.join(vals)
    return clean_basic_text(x)

def normalize_category(x):
    """将 category 转成层级字符串"""
    if x is None:
        return ""
    if isinstance(x, list):
        vals = [clean_basic_text(i) for i in x if clean_basic_text(i)]
        return " > ".join(vals)
    return clean_basic_text(x)

def word_count(text):
    """统计单词数"""
    text = safe_str(text).strip()
    if not text:
        return 0
    return len(text.split())

def truncate_by_words(text, max_words=120):
    """按词数截断评论"""
    words = safe_str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])

def normalize_spaces(text):
    """统一空白"""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

LOW_VALUE_WORDS = {
    "delivery", "delivered", "shipping", "shipped", "seller", "sellers",
    "package", "packaging", "packaged", "arrived", "arrival", "mail",
    "box", "condition", "damaged", "broken", "refund", "return",
    "ordered", "order", "purchase", "purchased", "bought", "price",
    "cheap", "cheaper", "amazon", "prime", "service"
}

MUSIC_WORDS = {
    "song", "songs", "track", "tracks", "album", "albums", "record", "disc",
    "cd", "lyrics", "lyrical", "melody", "melodies", "tune", "tunes",
    "music", "musical", "vocals", "vocal", "voice", "singing", "singer",
    "harmony", "harmonies", "guitar", "piano", "drums", "drumming",
    "bass", "rhythm", "instrumental", "instruments", "acoustic", "electric",
    "rock", "pop", "jazz", "blues", "gospel", "christian", "country",
    "folk", "classical", "contemporary", "chorus", "verse", "sound",
    "style", "genre", "arrangement", "arrangements", "performance",
    "performances", "listen", "listening", "emotional", "uplifting",
    "inspiring", "relaxing", "soothing", "powerful", "beautiful",
    "moving", "energetic", "spiritual", "worship"
}

def score_review_text(text):
    """
    对 reviewText 做规则评分：
    - 尽量保留真正谈音乐内容的评论
    - 压制物流/卖家/包装类评论
    """
    text = clean_basic_text(text)
    if not text:
        return -999

    wc = word_count(text)
    cc = len(text)

    if cc < CONFIG_2023["min_char_len"] or wc < CONFIG_2023["min_word_len"]:
        return -999

    text_lower = text.lower()
    tokens = re.findall(r"[a-zA-Z']+", text_lower)

    music_hits = sum(1 for t in tokens if t in MUSIC_WORDS)
    low_value_hits = sum(1 for t in tokens if t in LOW_VALUE_WORDS)

    score = 0

    if wc >= 8:
        score += 1
    if wc >= 15:
        score += 2
    if wc >= 30:
        score += 2
    if wc >= 50:
        score += 1

    score += music_hits * 3
    score -= low_value_hits * 3

    strong_music_phrases = [
        "if you like", "if you enjoy", "fans of", "sounds like",
        "reminds me of", "lyrics are", "vocals are", "guitar work",
        "piano work", "acoustic sound", "beautiful songs", "great songs"
    ]
    for phrase in strong_music_phrases:
        if phrase in text_lower:
            score += 3

    strong_low_value_phrases = [
        "fast shipping", "great seller", "arrived on time",
        "well packaged", "as described", "good condition", "packaged well"
    ]
    for phrase in strong_low_value_phrases:
        if phrase in text_lower:
            score -= 4

    if music_hits == 0 and low_value_hits >= 2:
        score -= 6

    if wc < 12 and music_hits == 0:
        score -= 3

    generic_phrases = {
        "love it", "great cd", "very good", "good cd", "great album",
        "excellent", "awesome", "perfect", "nice", "good", "love this",
        "great", "very nice"
    }
    if text_lower in generic_phrases:
        score -= 10

    return score

def normalize_for_dup(text):
    """
    轻量重复判定用：
    不做复杂近似匹配，只做非常轻的规范化
    """
    text = clean_basic_text(text).lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def make_dup_key(text, keep_words=40):
    """
    生成轻量dup key：
    只取清洗后前若干词，避免功能过重
    """
    text = normalize_for_dup(text)
    words = text.split()
    if not words:
        return ""
    return " ".join(words[:keep_words])

def should_keep_duplicate_by_rating(existing_ratings, current_rating):
    """
    轻量版规则：
    - 如果 dup key 已经出现过
    - 且当前 rating 与已保留 rating 全部相同 -> 视为重复，不再保留
    - 只要当前 rating 和已保留 rating 中至少有一个不同 -> 允许保留
    """
    if not existing_ratings:
        return True
    return current_rating not in existing_ratings

def build_final_text(row):
    """
    将 meta 字段和精选评论拼成最终 text
    结构保持和2018训练输入一致
    """
    parts = []

    if safe_str(row.get("title")):
        parts.append(f"Title: {row['title']}")
    if safe_str(row.get("brand")):
        parts.append(f"Brand: {row['brand']}")
    if safe_str(row.get("category_text")):
        parts.append(f"Category: {row['category_text']}")
    if safe_str(row.get("feature_text")):
        parts.append(f"Features: {row['feature_text']}")
    if safe_str(row.get("description_text")):
        parts.append(f"Description: {row['description_text']}")
    if safe_str(row.get("selected_reviews_text")):
        parts.append(f"Representative reviews: {row['selected_reviews_text']}")

    return "\n".join(parts).strip()

def split_text_into_word_chunks(text, chunk_words=180, overlap_words=40):
    """
    按词切块：固定窗口 + overlap
    """
    text = normalize_spaces(text)
    if not text:
        return []

    words = text.split()
    n = len(words)

    if n == 0:
        return []

    if n <= chunk_words:
        return [" ".join(words)]

    step = chunk_words - overlap_words
    if step <= 0:
        raise ValueError("chunk_words must be greater than overlap_words")

    chunks = []
    start = 0

    while start < n:
        end = min(start + chunk_words, n)
        chunk_text = " ".join(words[start:end]).strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end == n:
            break

        start += step

    return chunks

CELL2_MIN_CHAR_LEN = 8

CELL2_MIN_WORD_LEN = 2

COMMON_ENGLISH_WORDS = {
    "the", "and", "is", "it", "this", "that", "to", "of", "for", "in",
    "on", "with", "was", "are", "be", "have", "has", "had", "i", "you",
    "he", "she", "they", "we", "my", "your", "his", "her", "their",
    "a", "an", "as", "at", "from", "by", "or", "not", "but", "if",
    "love", "great", "good", "bad", "album", "song", "songs", "music",
    "cd", "record", "track", "tracks", "sound", "beautiful", "best",
    "very", "really", "just", "so", "one", "all"
}

def is_probably_english_fast(text):
    """
    轻量英语过滤：
    - 主要看英文字母比例
    - 非ASCII字符比例
    - 常见英文词命中
    不是完美检测，但速度快很多，适合大规模清洗
    """
    text = clean_basic_text(text)
    if not text:
        return False

    # 很短的评论，只要基本是ASCII并且有英文字母，就放过
    if len(text) < 20:
        ascii_chars = sum(1 for c in text if ord(c) < 128)
        alpha_chars = sum(1 for c in text if c.isalpha() and c.isascii())
        if len(text) == 0:
            return False
        return (ascii_chars / len(text) >= 0.9) and (alpha_chars >= 2)

    total_chars = len(text)
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    alpha_chars = sum(1 for c in text if c.isalpha() and c.isascii())
    non_ascii_chars = total_chars - ascii_chars

    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    english_word_hits = sum(1 for t in tokens if t in COMMON_ENGLISH_WORDS)

    ascii_ratio = ascii_chars / total_chars if total_chars else 0
    alpha_ratio = alpha_chars / total_chars if total_chars else 0
    non_ascii_ratio = non_ascii_chars / total_chars if total_chars else 0

    # 经验规则：足够像英文就保留
    if ascii_ratio >= 0.95 and alpha_ratio >= 0.45:
        return True

    if non_ascii_ratio <= 0.05 and english_word_hits >= 2:
        return True

    if ascii_ratio >= 0.9 and english_word_hits >= 3:
        return True

    return False

def process_review_batch_2023_fast(review_batch):
    """
    输入：一批原始review对象（list of dict）
    输出：处理后的候选评论列表（list of dict）
    2023字段适配：
    - asin
    - text
    - rating
    """
    processed = []

    for obj in review_batch:
        try:
            asin = clean_basic_text(obj.get("asin"))
            review_text = clean_basic_text(obj.get("text"))
            rating_raw = obj.get("rating", None)

            if not asin or not review_text:
                continue

            try:
                rating = float(rating_raw) if rating_raw is not None else None
            except Exception:
                rating = None

            # 2023短评较多，先用放宽后的最小阈值过滤
            if len(review_text) < CELL2_MIN_CHAR_LEN or word_count(review_text) < CELL2_MIN_WORD_LEN:
                continue

            # 轻量英语过滤
            if CONFIG_2023["keep_english_only"]:
                if not is_probably_english_fast(review_text):
                    continue

            # 原评分函数
            review_score = score_review_text(review_text)

            # 2023短评兜底逻辑
            if review_score < 0:
                text_lower = review_text.lower()
                wc = word_count(review_text)

                tokens = re.findall(r"[a-zA-Z']+", text_lower)
                music_hits = sum(1 for t in tokens if t in MUSIC_WORDS)
                low_value_hits = sum(1 for t in tokens if t in LOW_VALUE_WORDS)

                fallback_score = 0
                if wc >= 2:
                    fallback_score += 1
                if wc >= 5:
                    fallback_score += 1

                fallback_score += music_hits * 3
                fallback_score -= low_value_hits * 3

                if text_lower in {"love it", "love it!", "love!!", "great", "great album", "good cd"}:
                    fallback_score += 1

                review_score = fallback_score

            if review_score < 0:
                continue

            review_text = truncate_by_words(review_text, CONFIG_2023["max_review_words"])
            dup_key = make_dup_key(review_text)

            processed.append({
                "asin": asin,
                "review_text": review_text,
                "rating": rating,
                "review_score": review_score,
                "word_count": word_count(review_text),
                "char_count": len(review_text),
                "dup_key": dup_key
            })

        except Exception:
            continue

    return processed

def merge_batch_results_into_heaps(
    batch_results,
    asin_top_reviews,
    asin_dup_rating_map
):
    kept_count = 0
    duplicate_skipped = 0

    for rec in batch_results:
        asin = rec["asin"]
        review_text = rec["review_text"]
        rating = rec["rating"]
        review_score = rec["review_score"]
        wc = rec["word_count"]
        cc = rec["char_count"]
        dup_key = rec["dup_key"]

        existing_ratings = asin_dup_rating_map[asin][dup_key]

        # 轻量版规则：
        # dup_key相同且rating也已存在 -> 跳过
        # dup_key相同但rating不同 -> 允许保留
        if dup_key and not should_keep_duplicate_by_rating(existing_ratings, rating):
            duplicate_skipped += 1
            continue

        asin_dup_rating_map[asin][dup_key].add(rating)

        entry = (review_score, wc, cc, review_text, rating)
        heap = asin_top_reviews[asin]

        if len(heap) < CONFIG_2023["top_k_reviews"]:
            heapq.heappush(heap, entry)
        else:
            if entry > heap[0]:
                heapq.heapreplace(heap, entry)

        kept_count += 1

    return kept_count, duplicate_skipped

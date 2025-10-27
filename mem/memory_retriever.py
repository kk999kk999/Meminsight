from typing import List, Dict, Tuple
from .config import Config


# from sklearn.feature_extraction.text import TfidfVectorizer  # 用于关键词权重计算
class PoliticalMemoryRetriever:
    def __init__(self, agent_id: str, memory_db: Dict):
        self.agent_id = agent_id
        self.memory_db = memory_db  # 引用智能体的记忆库
        self.topic_keywords = Config.TOPIC_KEYWORDS

    def retrieve_persona(self) -> Dict:
        """检索当前智能体的人设属性"""
        return self.memory_db.get("persona_attributes", {})

    # def _extract_keywords(self, text: str, top_n: int = 5) -> List[str]:
    #     """
    #     增强版关键词提取：结合词性+TF-IDF权重，提取核心词汇（名词+动词+形容词）
    #     相比原函数仅提取名词，覆盖更多语义特征
    #     """
    #     doc = self.nlp(text)
    #     # 保留核心词性（名词、动词、形容词），过滤停用词和标点
    #     candidate_words = [
    #         token.lemma_ for token in doc
    #         if token.pos_ in ["NOUN", "VERB", "ADJ"] and not token.is_stop and not token.is_punct
    #     ]
    #     if not candidate_words:
    #         return []
    #
    #     # 用TF-IDF计算关键词权重（基于当前文本的词频）
    #     tfidf_matrix = self.tfidf.fit_transform([" ".join(candidate_words)])
    #     word_weights = dict(zip(
    #         self.tfidf.get_feature_names_out(),
    #         tfidf_matrix.toarray()[0]
    #     ))
    #
    #     # 按权重排序，取Top N关键词
    #     sorted_words = sorted(word_weights.items(), key=lambda x: x[1], reverse=True)
    #     return [word for word, _ in sorted_words[:top_n]]
    def retrieve_stance(self, topic: str) -> List[Dict]:
        """检索与指定议题相关的历史立场"""
        relevant_stances = []
        for comment in self.memory_db.get("history_comments", []):
            if comment.get("topic") == topic or \
                    any(keyword in comment.get("content", "") for keyword in self.topic_keywords.get(topic, [])):
                relevant_stances.append(comment.get("stance_attributes", {}))
        return relevant_stances[:Config.TOP_K]  # 限制返回数量

    def get_context_for_generation(self, topic: str) -> str:
        """生成用于评论的上下文（人设+相关历史立场）"""
        persona = self.retrieve_persona()
        stance_history = self.retrieve_stance(topic)

        context_parts = []
        if persona:
            context_parts.append(f"你的人设：{persona}")

        if stance_history:
            context_parts.append(f"你过去对{topic}相关议题的立场：")
            for i, stance in enumerate(stance_history, 1):
                context_parts.append(
                    f"  {i}. 立场：{stance.get('核心议题立场', '未知')}，理由：{stance.get('表态逻辑', '无')}")

        return "\n".join(context_parts) if context_parts else "无相关历史记录"

    def check_consistency(self, new_comment: str, topic: str) -> Tuple[bool, str]:
        """检查新评论与历史立场是否一致"""
        persona = self.retrieve_persona()
        stance_history = self.retrieve_stance(topic)

        # 1. 检查是否符合人设（简单示例：检查用词偏好）
        preferred_terms = persona.get("用词偏好", "").split(",")
        # if preferred_terms and all(term.strip() not in new_comment for term in preferred_terms if term.strip()):
        #     return False, f"未使用人设中偏好的词汇：{', '.join(preferred_terms)}"
        preferred_terms = [term.strip() for term in persona.get("用词偏好", "").split(",") if term.strip()]
        # 仅当有有效偏好词汇时才检查
        if preferred_terms and all(term not in new_comment for term in preferred_terms):
            return False, f"未使用人设中偏好的词汇：{', '.join(preferred_terms)}"

        # 2. 检查是否与历史立场冲突
        if stance_history:
            recent_stance = stance_history[0].get("核心议题立场", "")
            if "反对" in recent_stance and "支持" in new_comment:
                return False, f"与历史立场冲突：之前反对相关议题，现在表达支持"
            if "支持" in recent_stance and "反对" in new_comment:
                return False, f"与历史立场冲突：之前支持相关议题，现在表达反对"

        return True, "符合历史立场"

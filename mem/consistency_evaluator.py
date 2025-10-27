from typing import Dict, List, Tuple
import re
from .config import Config
from .attribute_miner import PoliticalAttributeMiner
from .keyword_manager import KeywordManager


class ConsistencyEvaluator:
    def __init__(self, agent_id: str, memory_db: Dict):
        self.agent_id = agent_id
        self.memory_db = memory_db
        self.persona = memory_db.get("persona_attributes", {})
        self.attribute_miner = PoliticalAttributeMiner(agent_id)
        self.keyword_manager = KeywordManager(agent_id)

    def evaluate_consistency(self, new_comment: str, topic: str) -> Tuple[Dict, float]:
        new_keywords = self.keyword_manager.keyword_history[-1] if self.keyword_manager.keyword_history else {}
        if not new_keywords:
            return {"人设设定一致性": 0.0, "立场连贯性": 0.0, "逻辑自洽性": 0.0}, 0.0

        similarities = self.keyword_manager.calculate_similarity(new_keywords, topic)

        # 评估维度调整：突出逻辑连贯性
        persona_score = self._evaluate_persona_consistency(new_keywords, similarities["persona_similarity"])
        stance_score = self._evaluate_stance_consistency(new_keywords, similarities["stance_similarity"], topic)
        logic_score = round(similarities["stance_similarity"] * 10, 1)  # 逻辑连贯性直接关联立场关键词相似度

        # 调整权重：立场和逻辑占比提升至70%（强化记忆一致性）
        scores = {
            "人设设定一致性": persona_score,
            "立场连贯性": stance_score,
            "逻辑自洽性": logic_score
        }
        overall_score = round(
            scores["人设设定一致性"] * 0.3 +  # 人设占比30%
            scores["立场连贯性"] * 0.4 +  # 立场占比40%
            scores["逻辑自洽性"] * 0.3,  # 逻辑占比30%
            1
        )

        return scores, overall_score

    def _evaluate_persona_consistency(self, new_keywords: Dict, persona_sim: float) -> float:
        """人设关键词仅保留与立场相关的，匹配度更严格"""
        persona_terms = [t.strip() for t in self.persona.get("用词偏好", "").split(",") if t.strip()]
        total_persona_terms = len(persona_terms)
        if total_persona_terms == 0:
            return 6.0

        # 仅计算与立场相关的人设词的匹配率（更严格）
        relevant_persona_terms = [pt for pt in persona_terms if pt in " ".join(new_keywords["stance_keywords"])]
        term_ratio = len(relevant_persona_terms) / total_persona_terms if total_persona_terms > 0 else 0
        return round((term_ratio * 0.5 + persona_sim * 0.5) * 10, 1)

    def _evaluate_stance_consistency(self, new_keywords: Dict, stance_sim: float, topic: str) -> float:
        """直接基于核心立场关键词评估，更聚焦"""
        # 从立场关键词中提取核心立场（如"反对"）
        core_terms = {"支持", "反对", "中立", "有条件支持"}
        new_core_stance = [kw for kw in new_keywords["stance_keywords"] if kw in core_terms]
        if not new_core_stance:
            return 5.0

        # 历史核心立场匹配度
        history_core_stances = []
        for comm in self.memory_db.get("history_comments", []):
            if comm.get("topic") == topic:
                hist_stance_attr = comm.get("stance_attributes", {})
                hist_core = hist_stance_attr.get("核心议题立场", "").strip().lower()
                if hist_core in core_terms:
                    history_core_stances.append(hist_core)

        if not history_core_stances:
            return 7.0

        # 核心立场完全匹配才计数（强化一致性要求）
        match_count = sum(1 for h in history_core_stances if h in new_core_stance)
        stance_match_ratio = match_count / len(history_core_stances)

        # 综合核心立场匹配和关键词相似度
        return round((stance_match_ratio * 0.6 + stance_sim * 0.4) * 10, 1)  # 核心立场占比提升至60%
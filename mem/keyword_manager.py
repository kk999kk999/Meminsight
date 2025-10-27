import os
import json
from datetime import datetime
from typing import List, Dict
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from .config import Config


class KeywordManager:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.keyword_history_path = self._get_keyword_file_path()
        self.keyword_history = self._load_keyword_history()
        # 逻辑关联词库（强化逻辑连贯性评估）
        self.logic_connectives = {"因为", "所以", "由于", "导致", "因此", "从而", "可见", "数据显示", "历史证明",
                                  "举例来说"}

    def _get_keyword_file_path(self) -> str:
        """生成关键词历史文件路径"""
        keyword_dir = os.path.join(Config.MEMORY_STORAGE_PATH, "keyword_history")
        os.makedirs(keyword_dir, exist_ok=True)
        return os.path.join(keyword_dir, f"keywords_{self.agent_id}.json")

    def _load_keyword_history(self) -> List[Dict]:
        """加载历史关键词记录"""
        if os.path.exists(self.keyword_history_path):
            with open(self.keyword_history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def save_from_attributes(self, persona_attr: Dict, stance_attr: Dict, topic: str) -> Dict:
        """从属性提取结果中解析立场/逻辑关键词（聚焦记忆一致性）"""
        # 1. 提取核心立场关键词（必须包含：核心议题立场+表态逻辑中的核心理由）
        core_stance = stance_attr.get("核心议题立场", "").strip().lower()  # 如"反对"、"支持"
        stance_keywords = [core_stance] if core_stance else []  # 强制保留核心立场

        # 2. 从表态逻辑中提取论证关键词（过滤修饰词，保留名词+动词）
        logic_terms = [t.strip() for t in stance_attr.get("表态逻辑", "").split(",") if t.strip()]
        for term in logic_terms:
            # 提取术语中的核心词（去除形容词、副词，保留名词/动词）
            filtered_term = self._filter_non_core_words(term)
            if filtered_term:
                stance_keywords.append(filtered_term)

        # 3. 提取逻辑关联词（强化逻辑连贯性）
        logic_terms_text = " ".join(logic_terms)
        for conn in self.logic_connectives:
            if conn in logic_terms_text:
                stance_keywords.append(conn)

        # 4. 去重并确保关键词聚焦
        stance_keywords = list(set(stance_keywords))  # 去重
        stance_keywords = [kw for kw in stance_keywords if len(kw) >= 2]  # 过滤单字无效词

        # 5. 人设关键词仅保留与立场强相关的（避免无关人设干扰）
        persona_terms = [t.strip() for t in persona_attr.get("用词偏好", "").split(",") if t.strip()]
        focus_area = persona_attr.get("关注领域", "").strip()
        if focus_area and focus_area not in persona_terms:
            persona_terms.append(focus_area)
        # 只保留同时出现在立场关键词中的人设词（强化人设与立场的绑定）
        persona_keywords = [pt for pt in persona_terms if pt in " ".join(stance_keywords)]
        if not persona_keywords and focus_area:
            persona_keywords = [focus_area]


        # 6. 保存关键词记录
        new_record = {
            "timestamp": datetime.now().isoformat(),
            "topic": topic,
            "persona_keywords": persona_keywords,  # 与立场相关的人设词
            "stance_keywords": stance_keywords  # 核心立场+逻辑词
        }
        self.keyword_history.append(new_record)
        with open(self.keyword_history_path, "w", encoding="utf-8") as f:
            json.dump(self.keyword_history, f, ensure_ascii=False, indent=2)

        return new_record

    def _filter_non_core_words(self, text: str) -> str:
        """过滤修饰词（形容词、副词），保留核心名词/动词（强化逻辑相关性）"""
        # 简单词性过滤规则（可根据需要扩展）
        adj_adv_pattern = re.compile(r"\b(的|地|得|非常|极其|比较|很|稍|略)\b")
        filtered = adj_adv_pattern.sub("", text)
        # 去除多余空格
        filtered = re.sub(r"\s+", " ", filtered).strip()
        return filtered

    def calculate_similarity(self, new_keywords: Dict, topic: str) -> Dict:
        """计算相似度时，增加核心立场词的权重"""
        history_records = [rec for rec in self.keyword_history if rec.get("topic") == topic]
        if not history_records:
            return {"persona_similarity": 0.8, "stance_similarity": 0.8}

        # 1. 人设关键词相似度（逻辑不变）
        new_persona_text = " ".join(new_keywords["persona_keywords"]) or "空"
        persona_sims = [
            self._cosine_similarity(new_persona_text, " ".join(rec["persona_keywords"]) or "空")
            for rec in history_records
        ]

        # 2. 立场关键词相似度（增加核心立场词权重）
        new_stance_text = " ".join(new_keywords["stance_keywords"]) or "空"
        stance_sims = []
        for rec in history_records:
            history_stance_text = " ".join(rec["stance_keywords"]) or "空"
            # 核心立场词（如"反对"）匹配时增加权重
            core_stance_weight = self._get_core_stance_weight(
                new_keywords["stance_keywords"],
                rec["stance_keywords"]
            )
            # 基础相似度 × 核心立场权重（1.0-1.5）
            base_sim = self._cosine_similarity(new_stance_text, history_stance_text)
            weighted_sim = base_sim * core_stance_weight
            stance_sims.append(weighted_sim)

        return {
            "persona_similarity": np.mean(persona_sims),
            "stance_similarity": np.mean(stance_sims)
        }

    def _get_core_stance_weight(self, new_stance_kw: List[str], history_stance_kw: List[str]) -> float:
        """核心立场词（支持/反对/中立）匹配时增加权重"""
        core_terms = {"支持", "反对", "中立", "有条件支持"}
        new_core = [kw for kw in new_stance_kw if kw in core_terms]
        history_core = [kw for kw in history_stance_kw if kw in core_terms]
        # 若核心立场词有交集，权重提升至1.5；否则为1.0
        if set(new_core) & set(history_core):
            return 1.5
        return 1.0

    def _cosine_similarity(self, text1: str, text2: str) -> float:
        """基于词袋模型的余弦相似度计算"""
        vectorizer = CountVectorizer().fit_transform([text1, text2])
        vectors = vectorizer.toarray()
        return cosine_similarity(vectors)[0][1]
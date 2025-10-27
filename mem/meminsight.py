import os
import json
from typing import List, Dict, Tuple
from .data_preprocessor import PoliticalDataPreprocessor
from .attribute_miner import PoliticalAttributeMiner
from .memory_retriever import PoliticalMemoryRetriever
from .consistency_evaluator import ConsistencyEvaluator
from .score_tracker import ScoreTracker
from .keyword_manager import KeywordManager  # 新增导入
from .config import Config

class PoliticalMemInsight:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.preprocessor = PoliticalDataPreprocessor(agent_id)
        self.attribute_miner = PoliticalAttributeMiner(agent_id)
        self.memory_db = self._load_memory_db()
        self.retriever = PoliticalMemoryRetriever(agent_id, self.memory_db)
        self.evaluator = ConsistencyEvaluator(agent_id, self.memory_db)
        self.score_tracker = ScoreTracker(agent_id)
        self.keyword_manager = KeywordManager(agent_id)  # 初始化关键词管理器

    def initialize_agent_memory(self, initial_comments: List[str]):
        """初始化智能体记忆（首次创建时运行）"""
        processed_comments = self.preprocessor.process_raw_comments(initial_comments)
        persona_attributes = self._aggregate_persona(processed_comments)
        self.memory_db["persona_attributes"] = persona_attributes
        self.memory_db["history_comments"] = processed_comments
        self._save_memory_db()

    def add_new_comment(self, new_comment: str) -> Tuple[bool, str]:
        """新增评论时，提取属性后联动保存关键词，返回(是否原始一致, 最终评论内容)"""
        processed = self.preprocessor.process_raw_comments([new_comment])[0]
        topic = processed["topic"]
        # 1. 提取立场属性
        stance_attr = self.attribute_miner.extract_stance_attributes(new_comment, topic)
        # 2. 获取人设属性
        persona_attr = self.memory_db.get("persona_attributes", {})
        # 3. 保存关键词（无论是否一致都保存，用于评分）
        self.keyword_manager.save_from_attributes(persona_attr, stance_attr, topic)
        # 4. 一致性校验
        is_consistent, reason = self.retriever.check_consistency(new_comment, topic)
        if not is_consistent:
            print(f"[记忆校验] 评论不一致：{reason}")
            # 生成修正后的评论（这里简化处理，实际可调用LLM修正）
            corrected_comment = self._correct_inconsistent_comment(new_comment, topic, reason)
            processed["content"] = corrected_comment
            processed["stance_attributes"] = self.attribute_miner.extract_stance_attributes(corrected_comment, topic)
            self.memory_db["history_comments"].append(processed)
            self._save_memory_db()
            return False, corrected_comment  # 返回修正后的评论
        # 5. 一致的评论直接保存
        processed["stance_attributes"] = stance_attr
        self.memory_db["history_comments"].append(processed)
        self._save_memory_db()
        return True, new_comment

    def _correct_inconsistent_comment(self, comment: str, topic: str, reason: str) -> str:
        """生成修正后的评论（可调用LLM实现，这里简化为示例）"""
        # 实际应用中可替换为调用大模型进行修正
        history_stance = self.retriever.retrieve_stance(topic)
        recent_stance = history_stance[0].get("核心议题立场", "") if history_stance else "中立"
        return comment.replace("反对", recent_stance).replace("支持", recent_stance)

    def get_relevant_history(self, topic: str) -> str:
        """获取与议题相关的历史记忆"""
        return self.retriever.get_context_for_generation(topic)

    # def evaluate_comment(self, new_comment: str, topic: str) -> Tuple[Dict, float]:
    #     """评估新评论的一致性并保存评分"""
    #     scores, overall = self.evaluator.evaluate_consistency(new_comment, topic)
    #     self.score_tracker.save_new_score(scores, overall, topic)
    #     return scores, overall
    def evaluate_comment(self, new_comment: str, topic: str) -> Tuple[Dict, float, str]:
        scores, overall = self.evaluator.evaluate_consistency(new_comment, topic)
        self.score_tracker.save_new_score(scores, overall, topic)
        # 生成图表状态信息（示例）
        plot_status = "图表已更新" if len(self.score_tracker.score_history) >= 2 else "评分不足，未生成图表"
        return scores, overall, plot_status

    def generate_memory_report(self) -> Tuple[str, str]:
        """生成记忆能力趋势报告"""
        return self.score_tracker.generate_trend_report()

    def _aggregate_persona(self, initial_comments: List[Dict]) -> Dict:
        """从初始评论聚合人设属性"""
        if not initial_comments:
            return {}
        persona_list = [
            self.attribute_miner.extract_persona_attributes(comm["content"])
            for comm in initial_comments
        ]
        return persona_list[0] if persona_list else {}

    def _load_memory_db(self) -> Dict:
        """加载智能体的记忆库"""
        try:
            file_path = self._get_memory_file_path()
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {"persona_attributes": {}, "history_comments": []}

    def _save_memory_db(self):
        """保存智能体的记忆库"""
        file_path = self._get_memory_file_path()
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.memory_db, f, ensure_ascii=False, indent=2)

    def _get_memory_file_path(self) -> str:
        """生成当前智能体的记忆文件路径"""
        os.makedirs(Config.MEMORY_STORAGE_PATH, exist_ok=True)
        return os.path.join(Config.MEMORY_STORAGE_PATH, f"memory_{self.agent_id}.json")
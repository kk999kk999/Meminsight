import re
from typing import List, Dict
from datetime import datetime
from .config import Config

class PoliticalDataPreprocessor:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.topic_keywords = Config.TOPIC_KEYWORDS

    def process_raw_comments(self, raw_comments: List[str]) -> List[Dict]:
        """将原始评论处理为带元数据的记忆实例"""
        processed = []
        for idx, comment in enumerate(raw_comments):
            # 1. 自动识别评论涉及的议题
            topic = self._detect_topic(comment)
            # 2. 清洗评论（去除特殊字符、标准化格式）
            cleaned_comment = self._clean_comment(comment)
            # 3. 生成记忆实例（含智能体ID、议题标签）
            processed.append({
                "memory_id": f"{self.agent_id}_comment_{idx}",
                "content": cleaned_comment,
                "topic": topic,
                "timestamp": self._get_timestamp(),
                "agent_id": self.agent_id
            })
        return processed

    def _detect_topic(self, comment: str) -> str:
        """基于关键词匹配识别评论涉及的政治议题"""
        for topic, keywords in self.topic_keywords.items():
            if any(keyword in comment for keyword in keywords):
                return topic
        return "其他"  # 未匹配到预设议题

    def _clean_comment(self, comment: str) -> str:
        """清洗评论内容（去除表情、URL、特殊符号）"""
        comment = re.sub(r"http\S+", "", comment)  # 移除URL
        comment = re.sub(r"[^\w\s,.-]", "", comment)  # 移除特殊符号
        return comment.strip()

    def _get_timestamp(self) -> str:
        """获取当前时间戳"""
        return datetime.now().isoformat()

import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple
from .config import Config

# 字体配置：使用支持中文的跨平台字体，消除Glyph缺失警告
plt.rcParams["font.family"] = ["sans-serif"]
# plt.rcParams["font.family"] = ["Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False  # 确保负号正常显示


class ScoreTracker:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.score_history_path = self._get_score_file_path()
        self.score_history = self._load_score_history()

    def _get_score_file_path(self) -> str:
        """生成智能体评分历史文件路径"""
        score_dir = os.path.join(Config.MEMORY_STORAGE_PATH, "score_history")
        os.makedirs(score_dir, exist_ok=True)
        return os.path.join(score_dir, f"scores_{self.agent_id}.json")

    def _load_score_history(self) -> List[Dict]:
        """加载已有的评分历史"""
        if os.path.exists(self.score_history_path):
            with open(self.score_history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def save_new_score(self, scores: Dict, overall_score: float, topic: str):
        """保存新的评分记录（含时间戳和议题）"""
        new_record = {
            "timestamp": datetime.now().isoformat(),
            "topic": topic,
            "dimension_scores": scores,
            "overall_score": overall_score
        }
        self.score_history.append(new_record)
        # 保存到文件
        with open(self.score_history_path, "w", encoding="utf-8") as f:
            json.dump(self.score_history, f, ensure_ascii=False, indent=2)

    def generate_trend_report(self, output_dir: str = "./reports") -> Tuple[str, str]:
        """仅生成趋势图，返回图片路径（第二个值为None或空字符串）"""
        if len(self.score_history) < 2:
            return "", "评分记录不足2条，无法生成趋势图"

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_img_path = os.path.join(output_dir, f"trend_{self.agent_id}_{timestamp}.png")

        # 绘制趋势图
        self._plot_trend(report_img_path)

        # 不生成文字报告，第二个返回值为空
        return report_img_path, ""

    def _plot_trend(self, img_path: str):
        """绘制各维度得分趋势图"""
        timestamps = [datetime.fromisoformat(rec["timestamp"]) for rec in self.score_history]
        x = range(len(timestamps))  # 用索引代替时间戳（避免横轴拥挤）

        # 提取各维度得分
        persona_scores = [rec["dimension_scores"]["人设设定一致性"] for rec in self.score_history]
        stance_scores = [rec["dimension_scores"]["立场连贯性"] for rec in self.score_history]
        logic_scores = [rec["dimension_scores"]["逻辑自洽性"] for rec in self.score_history]
        overall_scores = [rec["overall_score"] for rec in self.score_history]

        # 创建画布
        fig, ax = plt.subplots(figsize=(12, 6))

        # 绘制曲线
        ax.plot(x, persona_scores, marker="o", label="Persona Consistency", color="#1f77b4")
        ax.plot(x, stance_scores, marker="s", label="Stance Coherence", color="#ff7f0e")
        ax.plot(x, logic_scores, marker="^", label="Logical Consistency", color="#2ca02c")
        ax.plot(x, overall_scores, marker="D", label="Overall Score", color="#d62728", linewidth=2)

        # 设置标签和标题（确保中文显示）
        ax.set_title(f"{self.agent_id} Memory Ability Score Trend", fontsize=14)
        ax.set_xlabel("Number of Comments", fontsize=12)
        ax.set_ylabel("Score (0-10)", fontsize=12)
        ax.set_ylim(0, 10.5)  # 固定Y轴范围（0-10分）
        ax.set_xticks(x)
        ax.set_xticklabels([t.strftime("%m-%d") for t in timestamps], rotation=45)  # 显示月-日
        ax.legend()
        ax.grid(alpha=0.3)

        # 保存图片
        plt.tight_layout()
        plt.savefig(img_path, dpi=300)
        plt.close()
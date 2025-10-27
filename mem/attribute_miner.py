import requests
from typing import List, Dict, Tuple
from .config import Config



class PoliticalAttributeMiner:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.llm_url = Config.LOCAL_LLM_URL
        self.llm_model = Config.LOCAL_LLM_MODEL

        # 1. 人设属性提取模板（强化与立场相关的稳定特征）
        self.persona_template = """
        任务：从以下评论中提取**与立场强相关的人设属性**，严格按[属性类别]<属性值>格式输出，需包含：
        1. 关注领域（具体到1-2个核心议题，如"东北亚安全"而非"安全"）
        2. 语言风格（仅输出"正式/口语化/数据论证"三者之一）
        3. 立场关联用词（必须包含3个与核心立场强绑定的词汇，如支持自由贸易则列"关税减免,市场开放,区域合作"）
        4. 核心立场（针对关注领域的固定态度，如"反对单边制裁，支持多边协商"）

        评论：{comment}
        输出示例：
        [关注领域]<东北亚安全>
        [语言风格]<数据论证>
        [立场关联用词]<军演,双轨制,共同安全观>
        [核心立场]<反对大规模联合军演，支持通过对话解决争端>
        """

        # 2. 立场属性提取模板（强化核心立场和逻辑链）
        self.stance_template = """
        任务：从以下评论中提取针对{topic}的**核心立场和论证逻辑**，严格按[属性类别]<属性值>格式输出，需包含：
        1. 核心议题立场（仅用"支持/反对/中立/有条件支持"之一概括，必须明确）
        2. 核心论据（3个具体理由，需包含可验证的关键词，如"2023年数据显示..., 违反XX协议, 导致XX后果"）
        3. 逻辑关联词（论证中使用的连接词，如"因为, 因此, 数据显示, 历史证明"）
        4. 立场强度（仅用"强烈/温和/谨慎"之一描述，如"强烈反对"）

        评论：{comment}
        输出示例：
        [核心议题立场]<反对>
        [核心论据]<加剧地区紧张, 违反半岛无核化协议, 2023年军演后导弹试射增加30%>
        [逻辑关联词]<因为, 数据显示, 导致>
        [立场强度]<强烈>
        """

    def extract_persona_attributes(self, comment: str) -> Dict:
        """提取人设属性（复用原有逻辑，基于优化后的提示词）"""
        prompt = self.persona_template.format(comment=comment)
        attributes = self._call_local_llm(prompt)
        return self._parse_attributes(attributes)

    def extract_stance_attributes(self, comment: str, topic: str) -> Dict:
        """提取立场属性（复用原有逻辑，基于优化后的提示词）"""
        prompt = self.stance_template.format(comment=comment, topic=topic)
        attributes = self._call_local_llm(prompt)
        return self._parse_attributes(attributes)

    # 以下方法（_call_local_llm、_parse_attributes）保持不变
    def _call_local_llm(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        data = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 500
        }
        try:
            response = requests.post(self.llm_url, headers=headers, json=data)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[属性挖掘] LLM调用失败: {str(e)}")
            return ""

    def _parse_attributes(self, llm_output: str) -> Dict:
        attributes = {}
        if not llm_output:
            return attributes

        for line in llm_output.strip().split("\n"):
            if "<" in line and ">" in line:
                key_part, value_part = line.split("<", 1)
                key = key_part.strip("[] ").strip()
                value = value_part.rstrip(">").strip()
                attributes[key] = value
        return attributes
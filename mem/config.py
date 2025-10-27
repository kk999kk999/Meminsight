class Config:
    # 本地大模型配置（无需密钥）
    LOCAL_LLM_URL = "http://127.0.0.1:1234/v1/chat/completions"  # LM Studio默认地址
    LOCAL_LLM_MODEL = "deepseek-chat"  # 与LM Studio中加载的模型名称一致

    # 记忆检索配置
    TOP_K = 5  # 检索返回的记忆数量
    ATTRIBUTE_MATCH_THRESHOLD = 2  # 属性匹配的最小数量阈值

    # 政治议题关键词库
    TOPIC_KEYWORDS = {
        "安全": ["军演", "导弹", "安全", "防务", "冲突"],
        "经济": ["贸易", "关税", "GDP", "经济", "合作"],
        "社会": ["民众", "商圈", "文化", "交流", "生活"],
        "外交": ["峰会", "谈判", "协议", "合作", "关系"]
    }

    # 记忆存储路径（每个智能体独立文件）
    MEMORY_STORAGE_PATH = "./agent_memories/"

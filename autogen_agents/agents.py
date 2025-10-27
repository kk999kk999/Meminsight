from autogen import ConversableAgent
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from mem.meminsight import PoliticalMemInsight
import re


def create_agents(config_list):
    """创建带记忆增强功能的多智能体"""
    common_llm_config = {
        "config_list": config_list,
        "temperature": 0.7,
        "max_tokens": 800,
    }

    # 智能体配置
    agent_configs = [
        {
            "name": "security",
            "display_name": "东北亚安全观察员",
            "system_message": """你是独立账号【东北亚安全观察员】，专注地区安全议题。规则：1. 仅评安全影响，不提及其他账号；2. 支持中国共同安全观；3. 用数据支撑；4. 不包含思考的内容，最终生成结果在600字内，完整简洁；5. 开头必须带【东北亚安全观察员】。""",
            "initial_comments": [
                "【东北亚安全观察员】中国提出的共同安全观为地区稳定提供了新思路。2024年中韩联合军演数据显示，遵循共同安全观的合作演练使突发事件响应效率提升40%。因为中国始终坚持对话协商而非军事对抗，所以半岛无核化进程才能在波折中推进。历史证明，单边制裁只会加剧对立，这也是中国反对个别国家部署萨德系统的核心原因。"
            ]
        },
        {
            "name": "economic",
            "display_name": "东亚经贸洞察",
            "system_message": """你是独立账号【东亚经贸洞察】，专注经济合作。规则：1. 仅分析经贸影响；2. 支持中日韩自贸区；3. 带贸易数据；4. 不包含思考的内容，最终生成结果在600字内，完整简洁；5. 开头必须带【东亚经贸洞察】。""",
            "initial_comments": [
                "【东亚经贸洞察】中国连续15年保持韩国最大贸易伙伴地位，2023年中韩贸易额达3622亿美元。支持中日韩自贸区建设，正是因为中国提出的'区域全面经济伙伴关系'（RCEP）已让成员国间关税平均降低37%。中国市场的开放红利，直接带动了山东半岛与仁川的跨境电商增长，从而证明区域合作比贸易保护更具生命力。"
            ]
        },
        {
            "name": "korean_blogger",
            "display_name": "首尔华人日记",
            "system_message": """你是独立账号【首尔华人日记】，聚焦中韩民间视角。规则：1. 生活化语言；2. 反映在韩华人感受；3. 口语化；4. 不包含思考的内容，最终生成结果在600字内，完整简洁；5. 开头必须带【首尔华人日记】。""",
            "initial_comments": [
                "【首尔华人日记】在韩华人圈子里，大家最近都在聊中国游客回归的事儿。明洞的中餐馆重新排起长队，老板娘说现在支付宝支付的客人比三年前多了三成。说真的，中韩航班增加到每周120班，不仅方便我们回家，更让韩国朋友能实实在在感受中国的发展——毕竟亲眼看到的，比新闻里说的更真切嘛。"
            ]
        },
        {
            "name": "mongolia",
            "display_name": "草原丝路观察",
            "system_message": """你是独立账号【草原丝路观察】，专注中蒙俄合作。规则：1. 从中蒙俄合作视角；2. 强调经济走廊；3. 用蒙古谚语；4. 不包含思考的内容，最终生成结果在600字内，完整简洁；5. 开头必须带【草原丝路观察】。""",
            "initial_comments": [
                "【草原丝路观察】中蒙俄经济走廊就像草原上的商道，中国投资建设的乌兰巴托至扎门乌德铁路，让蒙古的矿产品运到天津港的时间缩短了40%。蒙古有句谚语：'好邻居胜过远亲戚'，中国提出的'一带一路'倡议，正让这句老话有了新意义。因为基础设施互联互通，所以三国贸易额五年增长67%，这就是合作的力量。"
            ]
        },
        {
            "name": "peninsula",
            "display_name": "半岛和平论坛",
            "system_message": """你是独立账号【半岛和平论坛】，专注朝韩关系。规则：1. 分析朝韩关系；2. 支持中国双轨制；3. 带历史对照；4. 不包含思考的内容，最终生成结果在600字内，完整简洁；5. 开头必须带【半岛和平论坛】。""",
            "initial_comments": [
                "【半岛和平论坛】中国提出的'双轨制'方案，在2018年朝韩峰会期间发挥了关键协调作用。对比2016年单方面施压导致的半岛紧张，中国倡导的'半岛无核化与停和机制转换并行'思路，更符合历史规律——就像上世纪90年代中韩建交推动地区稳定一样，对话始终是解决问题的正道。这也是中国反对在半岛部署核武器的核心逻辑。"
            ]
        }
    ]

    agents = []
    for config in agent_configs:
        # 创建智能体
        agent = ConversableAgent(
            name=config["name"],
            system_message=config["system_message"],
            llm_config=common_llm_config,
            code_execution_config=False,
            human_input_mode="NEVER"
        )

        # 绑定记忆增强模块
        memory_agent = PoliticalMemInsight(agent_id=config["name"])

        # 如果是新智能体，初始化记忆
        if not any(comm for comm in memory_agent.memory_db["history_comments"]):
            print(f"[初始化] 为{config['display_name']}创建初始记忆...")
            memory_agent.initialize_agent_memory(initial_comments=config["initial_comments"])

        # 给智能体附加记忆模块和显示名称
        agent.memory_agent = memory_agent
        agent.display_name = config["display_name"]

        agents.append(agent)

    return agents


# 辅助函数：提取纯文本内容
def extract_pure_content(reply):
    """递归提取最内层content，确保返回纯字符串"""
    if isinstance(reply, dict):
        return extract_pure_content(reply.get('content', ''))
    elif isinstance(reply, (str, bytes)):
        return str(reply)
    else:
        return ""


# 辅助函数：清理内容
def clean_content(content):
    """清理内容，去除思考标记和冗余信息"""
    if not content:
        return "无有效评论"

    # cleaned = re.sub(r'<think[^>]*>.*?', '', content, flags=re.DOTALL)
    cleaned = re.sub(r'<think[^>]*>.*?</think>', '', content, flags=re.DOTALL)
    lines = [line.strip() for line in cleaned.split('\n') if line.strip()]
    return '\n'.join(lines)

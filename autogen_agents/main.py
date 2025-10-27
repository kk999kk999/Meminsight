import sys
import os
import time
from autogen import config_list_from_json

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents import create_agents, extract_pure_content, clean_content


def get_northeast_news():
    print("\n=== 请输入时事政治新闻 ===")
    news = input("新闻内容：(示例：韩国宣布将与美国举行2024年度‘自由护盾’联合军演)\n").strip()
    if not news:
        news = "韩国宣布将与美国举行2024年度‘自由护盾’联合军演，规模为五年最大，朝鲜方面表示将采取‘超强硬应对措施’。"
    return news


def run_commentary():
    # 加载模型配置
    config_list = config_list_from_json(env_or_file="./OAI_CONFIG_LIST")
    agents = create_agents(config_list)
    news = get_northeast_news()

    print("\n" + "=" * 60)
    print(f"评论主题：{news}")
    print("=" * 60 + "\n")

    # 遍历智能体生成评论
    for idx, agent in enumerate(agents):
        print(f"--- 处理账号{idx + 1}：{agent.display_name} ---")

        # 1. 检索历史记忆
        topic = agent.memory_agent.preprocessor._detect_topic(news)
        history_context = agent.memory_agent.get_relevant_history(topic=topic)
        print(f"\n[历史检索] 关联议题：{topic}，历史记录：\n{history_context}")

        # 2. 生成评论
        print("\n[生成评论] 正在生成...")
        raw_reply = agent.generate_reply(
            messages=[{"role": "user",
                       "content": f"针对新闻：{news}\n结合历史：{history_context}\n按规则评论，600字左右，不包含思考内容。"}],
            sender=agent
        )

        # 3. 清理评论（去除模型思考过程）
        pure_content = extract_pure_content(raw_reply)
        final_output = clean_content(pure_content)

        # 4. 保存评论+评估+更新趋势图
        if final_output:
            # 调用修改后的 add_new_comment，获取是否一致和最终评论
            is_consistent, saved_comment = agent.memory_agent.add_new_comment(new_comment=final_output)

            # 无论是否一致，都使用保存的评论（原始或修正）进行评分
            scores, overall, plot_status = agent.memory_agent.evaluate_comment(saved_comment, topic)
            print(
                f"\n[评分结果] 人设：{scores['人设设定一致性']} | 立场：{scores['立场连贯性']} | 逻辑：{scores['逻辑自洽性']} | 综合：{overall}")
            print(f"[图表状态] {plot_status}")

            if not is_consistent:
                print("[警告] 评论不符合立场，已修正并保存")

        # 5. 显示最终评论
        print("\n[最终评论]")
        print(final_output)
        print("\n" + "-" * 60 + "\n")
        time.sleep(1)

    # 最终显示所有智能体的趋势图路径
    print("\n--- 生成记忆能力趋势报告 ---")
    for agent in agents:
        # 调用生成报告的方法（返回图片和文本路径）
        img_path, txt_path = agent.memory_agent.generate_memory_report()
        if img_path:
            print(f"{agent.display_name} 报告已生成：")
            print(f"  趋势图：{img_path}")
            print(f"  分析文本：{txt_path}")
        else:
            print(f"{agent.display_name} {txt_path}")  # 输出错误信息


if __name__ == "__main__":
    run_commentary()
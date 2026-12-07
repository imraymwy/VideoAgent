
from agent.graph_agent import GraphAgent
from langgraph.errors import GraphRecursionError


def main():

    agent = GraphAgent()

    print("=" * 55)
    print("Video Intelligence Agent v0.6")
    print("Multi-Expert Agent + Artifact Management")
    print("输入 exit 退出")
    print("输入 reset 开启新会话")
    print("=" * 55)

    while True:

        user_input = input("\nUser: ").strip()

        if user_input.lower() == "exit":
            break

        if user_input.lower() == "reset":

            agent.reset()

            print("[System] 已开启新会话")

            continue

        if not user_input:
            continue

        try:

            answer = agent.run(user_input)

            print(f"\nAgent: {answer}")

        except GraphRecursionError:

            print(
                "[Error] 达到最大图执行步数，"
                "任务可能尚未完成。"
            )

            agent.reset()

        except Exception as exc:

            print(f"[Error] {exc}")

            agent.reset()


if __name__ == "__main__":
    main()

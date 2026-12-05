
from agent.simple_agent import SimpleAgent


def main():

    agent = SimpleAgent()

    print("=" * 50)
    print("Video Intelligence Agent v0.1")
    print("输入 exit 退出")
    print("=" * 50)

    while True:

        user_input = input("\nUser: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        try:
            answer = agent.run(user_input)
            print(f"\nAgent: {answer}")

        except Exception as exc:
            print(f"\n[Error] {exc}")


if __name__ == "__main__":
    main()

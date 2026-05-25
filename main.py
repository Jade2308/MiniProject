import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
STREAMLIT_APP = PROJECT_ROOT / "src" / "streamlit.py"


def run_command(cmd):
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode == 0


def run_generate_visuals():
    return run_command([sys.executable, "-m", "src.visuals"])


def run_recs_smoke_test():
    return run_command([sys.executable, "-m", "src.recs"])


def run_streamlit():
    inline_launcher = (
        "import asyncio,sys; "
        "from streamlit.web import cli as stcli; "
        "policy=getattr(asyncio,'WindowsSelectorEventLoopPolicy',None); "
        "policy and asyncio.set_event_loop_policy(policy()); "
        "sys.argv=['streamlit','run',sys.argv[1]]+sys.argv[2:]; "
        "raise SystemExit(stcli.main())"
    )
    return run_command([sys.executable, "-c", inline_launcher, str(STREAMLIT_APP)])


def run_all_non_blocking():
    print("\nRunning: visuals generation")
    ok1 = run_generate_visuals()
    print("Status:", "OK" if ok1 else "FAILED")

    print("\nRunning: recommender smoke test")
    ok2 = run_recs_smoke_test()
    print("Status:", "OK" if ok2 else "FAILED")

    return ok1 and ok2


def print_menu():
    print("\n=== Movie Recommender CLI ===")
    print("1) Build Visuals")
    print("2) Smoke Test")
    print("3) Launch Streamlit")
    print("4) Run Core")
    print("q) Exit")


def handle_choice(choice):
    if choice == "1":
        ok = run_generate_visuals()
        print("Completed." if ok else "Failed.")
        return True
    if choice == "2":
        ok = run_recs_smoke_test()
        print("Completed." if ok else "Failed.")
        return True
    if choice == "3":
        ok = run_streamlit()
        print("Streamlit exited successfully." if ok else "Streamlit exited with errors.")
        return True
    if choice == "4":
        success = run_all_non_blocking()
        print("\nCompleted all selected tasks." if success else "\nOne or more tasks failed.")
        return True
    if choice in {"q", "Q", "exit"}:
        print("Bye.")
        return False

    print("Invalid choice. Select 1-4 or q.")
    return True


def main():
    keep_running = True
    while keep_running:
        print_menu()
        try:
            choice = input("Select an option [1-4/q]: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nTerminated. Bye.")
            break
        keep_running = handle_choice(choice)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTerminated. Bye.")

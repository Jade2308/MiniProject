import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
STREAMLIT_APP = PROJECT_ROOT / "src" / "streamlit_app.py"


def run_command(cmd):
    print(f"\n> {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode == 0


def run_generate_visuals():
    return run_command([sys.executable, "-m", "src.generate_comparison_visuals"])


def run_recs_smoke_test():
    return run_command([sys.executable, "-m", "src.recs"])


def run_streamlit():
    return run_command([sys.executable, "-m", "streamlit", "run", str(STREAMLIT_APP)])


def run_all_non_blocking():
    ok1 = run_generate_visuals()
    ok2 = run_recs_smoke_test()
    return ok1 and ok2


def print_menu():
    print("\nMovie Recommender CLI")
    print("1. Generate comparison visuals")
    print("2. Run content-based recommender smoke test")
    print("3. Launch Streamlit app")
    print("4. Run all (1 + 2)")
    print("5. Exit")


def main():
    while True:
        print_menu()
        choice = input("Select an option [1-5]: ").strip()

        if choice == "1":
            run_generate_visuals()
        elif choice == "2":
            run_recs_smoke_test()
        elif choice == "3":
            run_streamlit()
        elif choice == "4":
            success = run_all_non_blocking()
            if success:
                print("Completed all selected tasks.")
            else:
                print("One or more tasks failed.")
        elif choice == "5":
            print("Bye.")
            break
        else:
            print("Invalid choice. Please select 1-5.")


if __name__ == "__main__":
    main()
